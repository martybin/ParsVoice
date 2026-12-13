"""Griffin-Lim phase reconstruction.

Given only a magnitude spectrogram ``M``, Griffin-Lim looks for a waveform
whose STFT magnitude is close to ``M``. Iteration ``i`` is

    x_i = iSTFT(M * exp(j angle(STFT(x_{i-1}))))

The first phase is random and uniform on ``[0, 2 π)``. The algorithm does not
recover a unique waveform: a time shift can leave the magnitude almost
unchanged. It is a classical signal-processing vocoder, not the neural
vocoder planned for a later phase, and a low reconstruction error on a pure
tone is not evidence of natural speech.

``length`` should be the waveform length that produced ``M`` when that length
is known. The STFT frame count is then stable across iterations.
"""

from __future__ import annotations

import torch

from parsvoice.audio.config import AudioConfig
from parsvoice.audio.stft import istft, stft


def griffin_lim(
    magnitude: torch.Tensor,
    config: AudioConfig,
    *,
    n_iters: int = 32,
    length: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Estimate a waveform from a non-negative magnitude spectrogram."""
    if n_iters < 1:
        raise ValueError("n_iters must be at least 1.")
    if magnitude.ndim not in {2, 3}:
        raise ValueError("Magnitude must have shape (freq, frames) or (batch, freq, frames).")
    if not torch.is_floating_point(magnitude):
        raise ValueError("Magnitude must be a real floating-point tensor.")
    if torch.any(magnitude < 0):
        raise ValueError("Magnitude spectrogram values cannot be negative.")

    phase_generator = generator
    if phase_generator is None:
        phase_generator = torch.Generator(device=magnitude.device)
    unit = torch.rand(
        magnitude.shape,
        generator=phase_generator,
        device=magnitude.device,
        dtype=magnitude.dtype,
    )
    spectrum = magnitude.to(torch.complex64) * torch.exp(2j * torch.pi * unit)
    for _ in range(n_iters):
        waveform = istft(spectrum, config, length=length)
        estimate = stft(waveform, config)
        if estimate.shape != spectrum.shape:
            raise RuntimeError(
                "Griffin-Lim STFT shape changed from "
                f"{tuple(spectrum.shape)} to {tuple(estimate.shape)}. "
                "Pass the original waveform length."
            )
        phase = estimate / estimate.abs().clamp_min(config.log_eps)
        spectrum = magnitude.to(estimate.dtype) * phase
    return istft(spectrum, config, length=length)
