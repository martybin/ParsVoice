"""Short-time Fourier transform and its overlap-add inverse.

A centered STFT pads ``n_fft // 2`` samples on both sides with reflection,
cuts frames of length ``n_fft`` every ``hop_length`` samples, multiplies each
frame by the analysis window, and applies a real FFT. For an even ``n_fft``
the frame count of a length-T waveform is

    frames = 1 + T // hop_length.

The general count, including odd sizes and ``center: false``, is

    frames = 1 + (padded_length - n_fft) // hop_length.

The one-sided spectrum has ``n_fft // 2 + 1`` bins. ``normalized`` is false,
so the transform is not divided by ``sqrt(n_fft)``. The inverse real FFT and
overlap-add divide by the sum of squared windows, which is how a Hann window
that is not a perfect constant-overlap-add window can still reconstruct the
waveform. Pass the original length when an exact sample count is required:
without it, the inverse drops the incomplete final hop.

Shapes follow PyTorch: a waveform ``(time,)`` becomes ``(freq, frames)``, and
a batch ``(batch, time)`` becomes ``(batch, freq, frames)``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from parsvoice.audio.config import AudioConfig
from parsvoice.audio.windows import analysis_window


def stft_frame_count(num_samples: int, config: AudioConfig) -> int:
    """Return the number of STFT frames for a waveform of ``num_samples``."""
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    padded = _padded_length(num_samples, config)
    if padded < config.n_fft:
        raise ValueError("The waveform is shorter than one STFT frame.")
    return 1 + (padded - config.n_fft) // config.hop_length


def stft(waveform: torch.Tensor, config: AudioConfig) -> torch.Tensor:
    """Compute a complex one-sided STFT."""
    batched, squeeze = _as_batch(waveform)
    window = analysis_window(config, device=batched.device, dtype=batched.dtype)
    padded = _pad_waveform(batched, config)
    frames = padded.unfold(-1, config.n_fft, config.hop_length)
    windowed = frames * window.view(1, 1, -1)
    spectrum = torch.fft.rfft(windowed, n=config.n_fft, dim=-1)
    spectrum = spectrum.transpose(-1, -2)
    if squeeze:
        return spectrum[0]
    return spectrum


def istft(
    spectrogram: torch.Tensor,
    config: AudioConfig,
    *,
    length: int | None = None,
) -> torch.Tensor:
    """Invert a complex STFT with overlap-add and the squared-window envelope."""
    if spectrogram.ndim == 2:
        spectrum = spectrogram.unsqueeze(0)
        squeeze = True
    elif spectrogram.ndim == 3:
        spectrum = spectrogram
        squeeze = False
    else:
        raise ValueError("iSTFT expects shape (freq, frames) or (batch, freq, frames).")
    if not torch.is_complex(spectrum):
        raise ValueError("iSTFT expects a complex spectrogram.")
    n_freq = config.n_fft // 2 + 1
    if spectrum.shape[-2] != n_freq:
        raise ValueError(f"iSTFT expected {n_freq} frequency bins, got {spectrum.shape[-2]}.")
    if spectrum.shape[-1] == 0:
        raise ValueError("iSTFT expects at least one frame.")

    window = analysis_window(config, device=spectrum.device, dtype=spectrum.real.dtype)
    frames = torch.fft.irfft(spectrum.transpose(-1, -2), n=config.n_fft, dim=-1)
    frames = frames * window.view(1, 1, -1)
    batch, n_frames, n_fft = frames.shape
    hop = config.hop_length
    ola_length = n_fft + hop * (n_frames - 1)
    output = frames.new_zeros(batch, ola_length)
    weight = frames.new_zeros(batch, ola_length)
    window_sq = window.pow(2)
    for index in range(n_frames):
        start = index * hop
        output[:, start : start + n_fft] += frames[:, index]
        weight[:, start : start + n_fft] += window_sq
    output = output / weight.clamp_min(1e-8)

    pad = config.n_fft // 2 if config.center else 0
    start = pad
    end = output.shape[-1] - pad if length is None else start + length
    if length is not None and length < 0:
        raise ValueError("length cannot be negative.")
    if end > output.shape[-1]:
        output = F.pad(output, (0, end - output.shape[-1]))
    restored = output[:, start:end]
    if squeeze:
        return restored[0]
    return restored


def _as_batch(waveform: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if not torch.is_tensor(waveform):
        waveform = torch.as_tensor(waveform, dtype=torch.float32)
    if not torch.is_floating_point(waveform):
        raise ValueError("STFT expects a floating-point waveform.")
    if waveform.ndim == 1:
        batched = waveform.unsqueeze(0)
        squeeze = True
    elif waveform.ndim == 2:
        batched = waveform
        squeeze = False
    else:
        raise ValueError("STFT expects shape (time,) or (batch, time).")
    if batched.shape[-1] == 0:
        raise ValueError("STFT expects at least one sample.")
    if not torch.isfinite(batched).all():
        raise ValueError("STFT input contains a non-finite sample.")
    return batched.contiguous(), squeeze


def _padded_length(num_samples: int, config: AudioConfig) -> int:
    if not config.center:
        return num_samples
    pad = config.n_fft // 2
    if num_samples <= pad:
        raise ValueError(
            f"Reflect center padding needs more than {pad} samples; got {num_samples}."
        )
    return num_samples + 2 * pad


def _pad_waveform(batched: torch.Tensor, config: AudioConfig) -> torch.Tensor:
    if not config.center:
        if batched.shape[-1] < config.n_fft:
            raise ValueError("The waveform is shorter than one STFT frame.")
        return batched
    pad = config.n_fft // 2
    if batched.shape[-1] <= pad:
        raise ValueError(
            f"Reflect center padding needs more than {pad} samples; got {batched.shape[-1]}."
        )
    return F.pad(batched.unsqueeze(1), (pad, pad), mode=config.pad_mode).squeeze(1)
