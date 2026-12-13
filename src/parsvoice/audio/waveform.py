"""Waveform input, output, quantization, normalization, and resampling.

Stored WAV files are mono 16-bit PCM. In memory, a waveform is a float32
NumPy vector whose full-scale range is approximately ``[-1, 1]``. Integer
samples convert with

    x_float = x_int16 / 32768.

The write path reverses that scaling and saturates at the int16 limits.
Peak normalization is a separate optional step and is not part of log-mel
extraction.

Resampling uses ``scipy.signal.resample_poly``. The rate ratio is reduced by
the greatest common divisor, and the polyphase filter low-passes the signal
near the lower of the two Nyquist rates. That is the operation that prevents
aliasing during a downward rate change. Sampling a tone that is already above
the original Nyquist rate is a different experiment and is covered by
``aliased_frequency``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile
from scipy.signal import resample_poly

PCM16_SCALE = 32768.0


def sample_tone(
    frequency_hz: float,
    sample_rate: int,
    num_samples: int,
    *,
    amplitude: float = 1.0,
    phase_radians: float = 0.0,
) -> np.ndarray:
    """Sample ``amplitude * cos(2 π f n / fs + phase)`` at integer times.

    The argument ``phase_radians`` is the phase at sample zero. This is the
    discrete-time waveform used by the frequency and reconstruction tests.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    times = np.arange(num_samples, dtype=np.float64)
    waveform = amplitude * np.cos(2 * np.pi * frequency_hz * times / sample_rate + phase_radians)
    return waveform.astype(np.float32)


def float_to_int16(audio: np.ndarray) -> np.ndarray:
    """Quantize a float waveform to signed 16-bit PCM."""
    array = np.asarray(audio, dtype=np.float64)
    scaled = np.round(np.clip(array, -1.0, 1.0) * PCM16_SCALE)
    quantized = np.clip(scaled, -32768, 32767)
    return quantized.astype(np.int16)


def int16_to_float(pcm: np.ndarray) -> np.ndarray:
    """Convert signed 16-bit PCM to float32 using the 32768 scale."""
    array = np.asarray(pcm)
    if array.dtype != np.int16:
        raise ValueError("int16_to_float expects dtype int16.")
    return array.astype(np.float32) / np.float32(PCM16_SCALE)


def peak_normalize(audio: np.ndarray, *, eps: float = 1e-8) -> np.ndarray:
    """Scale a waveform so its peak absolute value is 1.

    A near-silent input is returned unchanged. Log-mel extraction does not
    call this function.
    """
    array = np.asarray(audio, dtype=np.float32)
    if array.size == 0:
        return array.copy()
    peak = float(np.max(np.abs(array)))
    if peak < eps:
        return array.copy()
    return array / np.float32(peak)


def resample_audio(audio: np.ndarray, original_rate: int, target_rate: int) -> np.ndarray:
    """Resample a one-dimensional waveform with a polyphase low-pass filter."""
    if original_rate <= 0 or target_rate <= 0:
        raise ValueError("Sample rates must be positive.")
    array = np.asarray(audio, dtype=np.float32)
    if array.ndim != 1:
        raise ValueError("resample_audio expects a mono waveform.")
    if original_rate == target_rate:
        return array.copy()
    divisor = math.gcd(int(original_rate), int(target_rate))
    up = int(target_rate) // divisor
    down = int(original_rate) // divisor
    resampled = resample_poly(array, up, down)
    return np.asarray(resampled, dtype=np.float32)


def load_wav(path: str | Path, *, target_sample_rate: int | None = None) -> tuple[np.ndarray, int]:
    """Load a WAV file as mono float32.

    Multi-channel files are averaged across channels. When
    ``target_sample_rate`` is set, the result is resampled to that rate.
    """
    audio, sample_rate = soundfile.read(str(path), always_2d=True, dtype="float32")
    if audio.shape[0] == 0:
        raise ValueError(f"{path} contains no audio samples.")
    mono = np.mean(audio, axis=1).astype(np.float32)
    rate = int(sample_rate)
    if target_sample_rate is not None:
        mono = resample_audio(mono, rate, target_sample_rate)
        rate = int(target_sample_rate)
    return mono, rate


def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write a mono float waveform as 16-bit PCM WAV.

    SoundFile clips values outside ``[-1, 1]`` while encoding PCM_16. The file
    is playable by a standard WAV reader.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    array = np.asarray(audio, dtype=np.float32)
    if array.ndim != 1:
        raise ValueError("save_wav expects a mono waveform.")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(destination, array, sample_rate, subtype="PCM_16")
