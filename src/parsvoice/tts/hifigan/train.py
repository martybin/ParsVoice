"""One generator step and one discriminator step for HiFi-GAN.

Training uses a ground-truth waveform and the log-mel computed from an aligned
segment of that waveform. Predicted mel spectrograms are not the training
target in this phase. The segment length is ``frames * hop``, and the mel
keeps that many frames. Our centered STFT produces one extra frame, so the
extra frame is dropped from both the target and the generated mel.

The discriminator is updated on a detached fake waveform. The generator is
then updated with adversarial, feature-matching, and mel losses. The two
Adam optimizers do not share parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from parsvoice.audio.config import AudioConfig
from parsvoice.audio.mel import log_mel_spectrogram
from parsvoice.tts.hifigan.loss import (
    discriminator_loss,
    feature_matching_loss,
    generator_adversarial_loss,
    mel_reconstruction_loss,
)
from parsvoice.tts.hifigan.model import (
    HiFiGANGenerator,
    HiFiGANMiniConfig,
    MultiPeriodDiscriminator,
    MultiScaleDiscriminator,
)


@dataclass(frozen=True)
class GANStepResult:
    """Scalar losses from one discriminator update and one generator update."""

    discriminator: float
    generator: float
    adversarial: float
    feature_matching: float
    mel: float
    waveform_length: int


def aligned_mel_segment(
    waveform: torch.Tensor,
    audio_config: AudioConfig,
    n_frames: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a waveform segment and the log-mel frames aligned to it.

    The waveform length is ``n_frames * hop``. The returned mel is
    ``(n_mels, n_frames)``.
    """
    if waveform.ndim != 1:
        raise ValueError("aligned_mel_segment expects a mono waveform.")
    hop = audio_config.hop_length
    samples = n_frames * hop
    if waveform.numel() < samples:
        raise ValueError("Waveform is shorter than the requested segment.")
    max_start = (waveform.numel() - samples) // hop
    start_hop = int(torch.randint(0, max_start + 1, (), generator=generator).item())
    audio = waveform[start_hop * hop : start_hop * hop + samples].contiguous()
    mel = log_mel_spectrogram(audio, audio_config)
    if mel.shape[-1] < n_frames:
        raise RuntimeError(f"STFT produced {mel.shape[-1]} frames for {n_frames} requested.")
    return audio, mel[:, :n_frames]


def gan_training_step(
    generator: HiFiGANGenerator,
    multi_period: MultiPeriodDiscriminator,
    multi_scale: MultiScaleDiscriminator,
    mel: torch.Tensor,
    audio: torch.Tensor,
    generator_optimizer: torch.optim.Optimizer,
    discriminator_optimizer: torch.optim.Optimizer,
    config: HiFiGANMiniConfig,
    audio_config: AudioConfig,
) -> GANStepResult:
    """Update the discriminators, then the generator, on one aligned batch."""
    generator.train()
    multi_period.train()
    multi_scale.train()
    fake = generator(mel)
    fake, audio = _match_lengths(fake, audio)

    discriminator_optimizer.zero_grad(set_to_none=True)
    real_scores, _real_features = _discriminate(multi_period, multi_scale, audio)
    detached_scores, _detached_features = _discriminate(multi_period, multi_scale, fake.detach())
    disc_total = discriminator_loss(real_scores, detached_scores)
    disc_total.backward()
    discriminator_optimizer.step()

    generator_optimizer.zero_grad(set_to_none=True)
    fake_scores, fake_features = _discriminate(multi_period, multi_scale, fake)
    with torch.no_grad():
        _real_scores, real_features = _discriminate(multi_period, multi_scale, audio)
    adversarial = generator_adversarial_loss(fake_scores)
    matching = feature_matching_loss(real_features, fake_features)
    spectral = mel_reconstruction_loss(fake, mel, audio_config)
    gen_total = adversarial + config.lambda_feature * matching + config.lambda_mel * spectral
    gen_total.backward()
    generator_optimizer.step()
    return GANStepResult(
        discriminator=float(disc_total.detach().cpu()),
        generator=float(gen_total.detach().cpu()),
        adversarial=float(adversarial.detach().cpu()),
        feature_matching=float(matching.detach().cpu()),
        mel=float(spectral.detach().cpu()),
        waveform_length=int(fake.shape[-1]),
    )


def build_adam(module: nn.Module, config: HiFiGANMiniConfig) -> torch.optim.Adam:
    """Adam settings used by HiFi-GAN: betas ``(0.8, 0.99)``."""
    return torch.optim.Adam(
        module.parameters(), lr=config.learning_rate, betas=(config.adam_beta1, config.adam_beta2)
    )


def _discriminate(
    multi_period: MultiPeriodDiscriminator,
    multi_scale: MultiScaleDiscriminator,
    audio: torch.Tensor,
) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
    period_scores, period_features = multi_period(audio)
    scale_scores, scale_features = multi_scale(audio)
    return period_scores + scale_scores, period_features + scale_features


def _match_lengths(
    generated: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    length = min(generated.shape[-1], target.shape[-1])
    return generated[..., :length], target[..., :length]
