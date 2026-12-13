"""Hann analysis windows.

A periodic Hann window of length ``N`` is

    w[n] = 0.5 - 0.5 cos(2 π n / N),  n = 0, ..., N - 1.

The symmetric window uses ``N - 1`` in the denominator, so both endpoints are
exactly zero and the last sample repeats the first if the window is tiled.
STFT overlap-add uses the periodic form. Both project configs set
``periodic_window: true``.
"""

from __future__ import annotations

import torch

from parsvoice.audio.config import AudioConfig


def hann_window(
    length: int,
    *,
    periodic: bool = True,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return a one-dimensional Hann window of the requested length."""
    if length < 2:
        raise ValueError("Hann window length must be at least 2.")
    samples = torch.arange(length, device=device, dtype=dtype)
    denominator = length if periodic else length - 1
    return 0.5 - 0.5 * torch.cos(2 * torch.pi * samples / denominator)


def analysis_window(
    config: AudioConfig,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return the length-``n_fft`` window used by the STFT.

    When ``win_length`` is shorter than ``n_fft``, the Hann window is centered
    in a zero vector. Both shipped configs use equal lengths, so that pad is
    empty.
    """
    if config.window != "hann":
        raise ValueError("The implemented analysis window is 'hann'.")
    window = hann_window(
        config.win_length,
        periodic=config.periodic_window,
        device=device,
        dtype=dtype,
    )
    if config.win_length == config.n_fft:
        return window
    padded = window.new_zeros(config.n_fft)
    left = (config.n_fft - config.win_length) // 2
    padded[left : left + config.win_length] = window
    return padded
