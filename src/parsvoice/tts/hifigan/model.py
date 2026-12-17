"""Mini HiFi-GAN generator and discriminators.

The generator turns a mel spectrogram into a waveform. Each transposed
convolution multiplies time by its stride. The product of those strides is
the mel hop, so one mel frame becomes one hop of audio.

After every upsample, multi-receptive-field fusion averages residual blocks
whose kernels and dilations see different time spans. A final tanh keeps the
waveform inside ``[-1, 1]``.

The multi-period discriminator reshapes the waveform into a 2-D image with a
fixed period and convolves along time. The multi-scale discriminator does the
same on the raw waveform, a once-pooled copy, and a twice-pooled copy.

Widths are smaller than Kong et al. 2020. The differences are listed in
``docs/hifigan-mini.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

LRELU_SLOPE = 0.1


@dataclass(frozen=True)
class HiFiGANMiniConfig:
    """Compact HiFi-GAN widths and loss weights."""

    upsample_rates: tuple[int, ...] = (8, 8, 2, 2)
    upsample_kernel_sizes: tuple[int, ...] = (16, 16, 4, 4)
    upsample_initial_channel: int = 64
    resblock_kernel_sizes: tuple[int, ...] = (3, 7, 11)
    resblock_dilation_sizes: tuple[tuple[int, ...], ...] = ((1, 3, 5), (1, 3, 5), (1, 3, 5))
    periods: tuple[int, ...] = (2, 3, 5, 7, 11)
    mpd_channels: tuple[int, ...] = (8, 32, 64, 64, 64)
    msd_channels: tuple[int, ...] = (16, 32, 64, 64)
    learning_rate: float = 2e-4
    adam_beta1: float = 0.8
    adam_beta2: float = 0.99
    lambda_feature: float = 2.0
    lambda_mel: float = 45.0
    segment_frames: int = 8

    def __post_init__(self) -> None:
        if len(self.upsample_rates) != len(self.upsample_kernel_sizes):
            raise ValueError("Each upsample rate needs a kernel size.")
        if len(self.resblock_kernel_sizes) != len(self.resblock_dilation_sizes):
            raise ValueError("Each residual kernel needs a dilation list.")
        if self.upsample_initial_channel <= 0 or self.segment_frames <= 0:
            raise ValueError("Channels and segment length must be positive.")
        for rate, kernel in zip(self.upsample_rates, self.upsample_kernel_sizes, strict=True):
            if rate < 1 or kernel < rate or (kernel - rate) % 2 != 0:
                raise ValueError(
                    "Upsample kernels must be at least the stride and differ by an even number."
                )

    @property
    def upsample_product(self) -> int:
        product = 1
        for rate in self.upsample_rates:
            product *= rate
        return product


def load_hifigan_mini_config(path: str | Path | None = None) -> HiFiGANMiniConfig:
    """Load ``configs/tts/hifigan_mini.yaml`` or an explicit path."""
    config_path = Path(path) if path is not None else _default_config_path()
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{config_path} must contain a mapping.")
    generator = loaded.get("generator", {})
    discriminator = loaded.get("discriminator", {})
    training = loaded.get("training", {})
    dilations = tuple(tuple(group) for group in generator.get("resblock_dilation_sizes", []))
    return HiFiGANMiniConfig(
        upsample_rates=tuple(generator.get("upsample_rates", (8, 8, 2, 2))),
        upsample_kernel_sizes=tuple(generator.get("upsample_kernel_sizes", (16, 16, 4, 4))),
        upsample_initial_channel=int(generator.get("upsample_initial_channel", 64)),
        resblock_kernel_sizes=tuple(generator.get("resblock_kernel_sizes", (3, 7, 11))),
        resblock_dilation_sizes=dilations or ((1, 3, 5), (1, 3, 5), (1, 3, 5)),
        periods=tuple(discriminator.get("periods", (2, 3, 5, 7, 11))),
        mpd_channels=tuple(discriminator.get("mpd_channels", (8, 32, 64, 64, 64))),
        msd_channels=tuple(discriminator.get("msd_channels", (16, 32, 64, 64))),
        learning_rate=float(training.get("learning_rate", 2e-4)),
        adam_beta1=float(training.get("adam_beta1", 0.8)),
        adam_beta2=float(training.get("adam_beta2", 0.99)),
        lambda_feature=float(training.get("lambda_feature", 2.0)),
        lambda_mel=float(training.get("lambda_mel", 45.0)),
        segment_frames=int(training.get("segment_frames", 8)),
    )


def conv_padding(kernel_size: int, dilation: int = 1) -> int:
    """Padding that keeps length for an odd kernel."""
    return (kernel_size * dilation - dilation) // 2


class ResBlock(nn.Module):
    """Dilated residual block used inside multi-receptive-field fusion."""

    def __init__(self, channels: int, kernel_size: int, dilations: tuple[int, ...]) -> None:
        super().__init__()
        self.activations = nn.LeakyReLU(LRELU_SLOPE)
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()
        for dilation in dilations:
            self.convs1.append(
                weight_norm(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        dilation=dilation,
                        padding=conv_padding(kernel_size, dilation),
                    )
                )
            )
            self.convs2.append(
                weight_norm(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        dilation=1,
                        padding=conv_padding(kernel_size, 1),
                    )
                )
            )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        for conv1, conv2 in zip(self.convs1, self.convs2, strict=True):
            residual = hidden
            hidden = conv2(self.activations(conv1(self.activations(residual))))
            hidden = hidden + residual
        return hidden


class MultiReceptiveFieldFusion(nn.Module):
    """Average residual blocks that look at different time scales."""

    def __init__(
        self,
        channels: int,
        kernel_sizes: tuple[int, ...],
        dilations: tuple[tuple[int, ...], ...],
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            ResBlock(channels, kernel, dilation)
            for kernel, dilation in zip(kernel_sizes, dilations, strict=True)
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        merged = self.blocks[0](hidden)
        for block in self.blocks[1:]:
            merged = merged + block(hidden)
        return merged / len(self.blocks)


class HiFiGANGenerator(nn.Module):
    """Mel-to-waveform generator."""

    def __init__(self, n_mels: int, hop_length: int, config: HiFiGANMiniConfig) -> None:
        super().__init__()
        if config.upsample_product != hop_length:
            raise ValueError(
                f"Upsample product {config.upsample_product} must equal hop length {hop_length}."
            )
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.activation = nn.LeakyReLU(LRELU_SLOPE)
        self.conv_pre = weight_norm(
            nn.Conv1d(n_mels, config.upsample_initial_channel, 7, padding=3)
        )
        self.upsamples = nn.ModuleList()
        self.blocks = nn.ModuleList()
        channels = config.upsample_initial_channel
        for rate, kernel in zip(config.upsample_rates, config.upsample_kernel_sizes, strict=True):
            next_channels = channels // 2
            if next_channels < 1:
                raise ValueError(
                    "upsample_initial_channel is too small for the number of upsamples."
                )
            self.upsamples.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        channels,
                        next_channels,
                        kernel,
                        stride=rate,
                        padding=(kernel - rate) // 2,
                    )
                )
            )
            self.blocks.append(
                MultiReceptiveFieldFusion(
                    next_channels,
                    config.resblock_kernel_sizes,
                    config.resblock_dilation_sizes,
                )
            )
            channels = next_channels
        self.conv_post = weight_norm(nn.Conv1d(channels, 1, 7, padding=3))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """Map ``(batch, n_mels, frames)`` to ``(batch, frames * hop)``."""
        if mel.ndim != 3 or mel.shape[1] != self.n_mels:
            raise ValueError(f"mel must have shape (batch, {self.n_mels}, frames).")
        hidden = self.conv_pre(mel)
        for upsample, block in zip(self.upsamples, self.blocks, strict=True):
            hidden = upsample(self.activation(hidden))
            hidden = block(hidden)
        return torch.tanh(self.conv_post(self.activation(hidden))).squeeze(1)


class PeriodDiscriminator(nn.Module):
    """2-D convolutional discriminator for one waveform period."""

    def __init__(self, period: int, channels: tuple[int, ...]) -> None:
        super().__init__()
        self.period = period
        self.activation = nn.LeakyReLU(LRELU_SLOPE)
        layers: list[nn.Module] = []
        in_channels = 1
        for index, out_channels in enumerate(channels):
            stride = 3 if index < len(channels) - 1 else 1
            layers.append(
                weight_norm(
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size=(5, 1),
                        stride=(stride, 1),
                        padding=(conv_padding(5, 1), 0),
                    )
                )
            )
            in_channels = out_channels
        self.layers = nn.ModuleList(layers)
        self.final = weight_norm(nn.Conv2d(in_channels, 1, kernel_size=(3, 1), padding=(1, 0)))

    def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        hidden = _reshape_period(audio, self.period)
        features: list[torch.Tensor] = []
        for layer in self.layers:
            hidden = self.activation(layer(hidden))
            features.append(hidden)
        score = self.final(hidden)
        return score, features


class MultiPeriodDiscriminator(nn.Module):
    """Period discriminators at several prime periods."""

    def __init__(self, periods: tuple[int, ...], channels: tuple[int, ...]) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList(
            PeriodDiscriminator(period, channels) for period in periods
        )

    def forward(self, audio: torch.Tensor) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        scores: list[torch.Tensor] = []
        features: list[list[torch.Tensor]] = []
        for discriminator in self.discriminators:
            score, feature_maps = discriminator(audio)
            scores.append(score)
            features.append(feature_maps)
        return scores, features


class ScaleDiscriminator(nn.Module):
    """1-D convolutional discriminator at one time scale."""

    def __init__(self, channels: tuple[int, ...]) -> None:
        super().__init__()
        self.activation = nn.LeakyReLU(LRELU_SLOPE)
        specs = (
            (1, channels[0], 15, 1, 1, 7),
            (channels[0], channels[1], 41, 4, 4, 20),
            (channels[1], channels[2], 41, 4, 4, 20),
            (channels[2], channels[3], 5, 1, 1, 2),
        )
        self.layers = nn.ModuleList(
            weight_norm(
                nn.Conv1d(
                    in_channels, out_channels, kernel, stride=stride, groups=groups, padding=padding
                )
            )
            for in_channels, out_channels, kernel, stride, groups, padding in specs
        )
        self.final = weight_norm(nn.Conv1d(channels[3], 1, 3, padding=1))

    def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        hidden = audio.unsqueeze(1) if audio.ndim == 2 else audio
        features: list[torch.Tensor] = []
        for layer in self.layers:
            hidden = self.activation(layer(hidden))
            features.append(hidden)
        return self.final(hidden), features


class MultiScaleDiscriminator(nn.Module):
    """Discriminators on the waveform and two average-pooled scales."""

    def __init__(self, channels: tuple[int, ...]) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError("msd_channels needs four widths.")
        self.discriminators = nn.ModuleList(ScaleDiscriminator(channels) for _ in range(3))
        self.pool = nn.AvgPool1d(kernel_size=4, stride=2, padding=2)

    def forward(self, audio: torch.Tensor) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        hidden = audio.unsqueeze(1) if audio.ndim == 2 else audio
        scores: list[torch.Tensor] = []
        features: list[list[torch.Tensor]] = []
        for index, discriminator in enumerate(self.discriminators):
            score, feature_maps = discriminator(hidden.squeeze(1))
            scores.append(score)
            features.append(feature_maps)
            if index < len(self.discriminators) - 1:
                hidden = self.pool(hidden)
        return scores, features


def _reshape_period(audio: torch.Tensor, period: int) -> torch.Tensor:
    hidden = audio.unsqueeze(1) if audio.ndim == 2 else audio
    batch, channels, time = hidden.shape
    if time % period != 0:
        pad = period - (time % period)
        if pad >= time:
            hidden = F.pad(hidden, (0, pad))
        else:
            hidden = F.pad(hidden, (0, pad), mode="reflect")
        time = hidden.shape[-1]
    return hidden.view(batch, channels, time // period, period)


def _default_config_path() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "tts" / "hifigan_mini.yaml"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Could not find configs/tts/hifigan_mini.yaml")
