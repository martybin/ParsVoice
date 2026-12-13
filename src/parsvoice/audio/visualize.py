"""Save waveform and spectrogram figures.

Figures are written to disk with the Agg backend so a display is not
required. The spectrogram plots are diagnostic pictures. Their color scale is
not a calibrated loudness measurement.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from parsvoice.audio.config import AudioConfig
from parsvoice.audio.mel import log_mel_spectrogram
from parsvoice.audio.stft import stft


def _pyplot():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def save_waveform_figure(waveform: np.ndarray, sample_rate: int, path: str | Path) -> Path:
    """Save a time-domain plot of a mono waveform."""
    samples = np.asarray(waveform, dtype=np.float32)
    if samples.ndim != 1:
        raise ValueError("The waveform figure expects a mono vector.")
    time_axis = np.arange(samples.shape[0], dtype=np.float64) / sample_rate
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(8, 3))
    axis.plot(time_axis, samples, linewidth=0.8)
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Amplitude")
    axis.set_title(f"Waveform at {sample_rate} Hz")
    return _save(figure, path)


def save_magnitude_spectrogram_figure(
    waveform: torch.Tensor,
    config: AudioConfig,
    path: str | Path,
) -> Path:
    """Save a decibel plot of the STFT magnitude.

    The displayed value is ``20 log10(max(|STFT|, log_eps))``. That decibel
    conversion is for viewing. Model features use the natural log of the mel
    power spectrogram instead.
    """
    spectrum = stft(waveform, config)
    if spectrum.ndim != 2:
        raise ValueError("The spectrogram figure expects one unbatched waveform.")
    magnitude = spectrum.abs().clamp_min(config.log_eps)
    decibels = 20.0 * torch.log10(magnitude)
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(8, 3))
    image = axis.imshow(decibels.detach().cpu().numpy(), origin="lower", aspect="auto")
    axis.set_xlabel("Frame")
    axis.set_ylabel("FFT bin")
    axis.set_title(f"Magnitude spectrogram, {config.name}")
    figure.colorbar(image, ax=axis, label="dB")
    return _save(figure, path)


def save_log_mel_figure(
    waveform: torch.Tensor,
    config: AudioConfig,
    path: str | Path,
) -> Path:
    """Save the natural-log mel spectrogram used as a model feature."""
    features = log_mel_spectrogram(waveform, config)
    if features.ndim != 2:
        raise ValueError("The log-mel figure expects one unbatched waveform.")
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(8, 3))
    image = axis.imshow(features.detach().cpu().numpy(), origin="lower", aspect="auto")
    axis.set_xlabel("Frame")
    axis.set_ylabel("Mel bin")
    axis.set_title(f"Log-mel spectrogram, {config.name}")
    figure.colorbar(image, ax=axis, label="ln power")
    return _save(figure, path)


def _save(figure: object, path: str | Path) -> Path:
    plt = _pyplot()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(destination)
    plt.close(figure)
    return destination
