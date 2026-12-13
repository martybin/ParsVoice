"""Mel filter banks and log-mel spectrograms.

Two frequency scales are implemented.

HTK:

    mel = 2595 log10(1 + f / 700)
    f = 700 (10^(mel / 2595) - 1)

Slaney, which is the project default and the usual Tacotron / librosa
setting:

    below 1000 Hz, mel = f / (200 / 3)
    at and above 1000 Hz, mel = 15 + ln(f / 1000) / ln(6.4) * 27

``hz_to_mel(1000)`` is therefore 15 on the Slaney scale. The filter bank
places ``n_mels`` triangles on that scale between ``f_min`` and ``f_max``.
Slaney area normalization multiplies filter ``i`` by ``2 / (right - left)``,
where ``left`` and ``right`` are its outer Hertz edges. HTK filters stay
unnormalized so the scale choice is visible in the matrix.

The spectrogram passed into the matrix is the power spectrum ``|STFT| ** power``
with ``power: 2``. The log feature is the natural logarithm

    log_mel = ln(max(mel, log_eps))

with ``log_eps: 1e-5``. This is not a decibel value. Decibels would be
``10 log10`` of power or ``20 log10`` of magnitude. Per-utterance mean and
variance normalization is intentionally not applied.

Shapes, before an optional batch dimension:

    STFT power: (n_fft // 2 + 1, frames)
    mel matrix: (n_mels, n_fft // 2 + 1)
    log-mel:    (n_mels, frames)
"""

from __future__ import annotations

import numpy as np
import torch

from parsvoice.audio.config import AudioConfig
from parsvoice.audio.stft import stft

_SLANEY_BREAK_HZ = 1000.0
_SLANEY_HERTZ_PER_MEL = 200.0 / 3.0
_SLANEY_LOG_STEP = float(np.log(6.4) / 27.0)


def hz_to_mel(frequency_hz: np.ndarray | float, scale: str) -> np.ndarray:
    """Convert Hertz to mel on the ``slaney`` or ``htk`` scale."""
    frequency, shape = _as_float64(frequency_hz)
    if scale == "htk":
        converted = 2595.0 * np.log10(1.0 + frequency / 700.0)
    elif scale == "slaney":
        converted = _hz_to_mel_slaney(frequency)
    else:
        raise ValueError("mel scale must be 'slaney' or 'htk'.")
    return converted.reshape(shape)


def mel_to_hz(mel: np.ndarray | float, scale: str) -> np.ndarray:
    """Convert mel back to Hertz on the ``slaney`` or ``htk`` scale."""
    values, shape = _as_float64(mel)
    if scale == "htk":
        converted = 700.0 * (np.power(10.0, values / 2595.0) - 1.0)
    elif scale == "slaney":
        converted = _mel_to_hz_slaney(values)
    else:
        raise ValueError("mel scale must be 'slaney' or 'htk'.")
    return converted.reshape(shape)


def mel_filterbank(config: AudioConfig) -> torch.Tensor:
    """Return the mel matrix with shape ``(n_mels, n_fft // 2 + 1)``."""
    n_freq = config.n_fft // 2 + 1
    fft_hz = np.arange(n_freq, dtype=np.float64) * config.sample_rate / config.n_fft
    mel_edges = np.linspace(
        float(hz_to_mel(config.f_min, config.mel_scale)),
        float(hz_to_mel(config.resolved_f_max(), config.mel_scale)),
        config.n_mels + 2,
    )
    hz_edges = mel_to_hz(mel_edges, config.mel_scale)
    weights = np.zeros((config.n_mels, n_freq), dtype=np.float64)
    for index in range(config.n_mels):
        left, center, right = (float(edge) for edge in hz_edges[index : index + 3])
        if center <= left or right <= center:
            raise ValueError("Mel band edges must be strictly increasing.")
        rising = (fft_hz - left) / (center - left)
        falling = (right - fft_hz) / (right - center)
        triangle = np.maximum(0.0, np.minimum(rising, falling))
        if config.mel_scale == "slaney":
            triangle *= 2.0 / (right - left)
        weights[index] = triangle
    return torch.from_numpy(weights.astype(np.float32))


def log_mel_spectrogram(waveform: torch.Tensor, config: AudioConfig) -> torch.Tensor:
    """Return the natural log of the mel power spectrogram.

    A waveform of shape ``(time,)`` produces ``(n_mels, frames)``. A batch of
    shape ``(batch, time)`` produces ``(batch, n_mels, frames)``.
    """
    spectrum = stft(waveform, config)
    squeeze = spectrum.ndim == 2
    if squeeze:
        spectrum = spectrum.unsqueeze(0)
    power = spectrum.abs().pow(config.power)
    filters = mel_filterbank(config).to(device=power.device, dtype=power.dtype)
    mel = torch.matmul(filters, power)
    log_mel = torch.log(mel.clamp_min(config.log_eps))
    if squeeze:
        return log_mel[0]
    return log_mel


def _hz_to_mel_slaney(frequency: np.ndarray) -> np.ndarray:
    linear = frequency / _SLANEY_HERTZ_PER_MEL
    high = frequency >= _SLANEY_BREAK_HZ
    converted = linear.copy()
    if np.any(high):
        break_mel = _SLANEY_BREAK_HZ / _SLANEY_HERTZ_PER_MEL
        converted[high] = break_mel + np.log(frequency[high] / _SLANEY_BREAK_HZ) / _SLANEY_LOG_STEP
    return converted


def _mel_to_hz_slaney(mel: np.ndarray) -> np.ndarray:
    break_mel = _SLANEY_BREAK_HZ / _SLANEY_HERTZ_PER_MEL
    frequency = mel * _SLANEY_HERTZ_PER_MEL
    high = mel >= break_mel
    if np.any(high):
        frequency = frequency.copy()
        frequency[high] = _SLANEY_BREAK_HZ * np.exp(_SLANEY_LOG_STEP * (mel[high] - break_mel))
    return frequency


def _as_float64(values: np.ndarray | float) -> tuple[np.ndarray, tuple[int, ...]]:
    array = np.asarray(values, dtype=np.float64)
    return np.atleast_1d(array), array.shape
