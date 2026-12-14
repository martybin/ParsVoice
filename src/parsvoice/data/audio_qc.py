"""Audio validation, duration, clipping, silence, and resampling.

Duration in seconds is

    T = N / f_s

where ``N`` is the number of samples. RMS is

    rms = sqrt(mean(x^2))

Clipping fraction is the share of samples whose absolute value is at least
``clip_level``. Silence fraction is the share of short frames whose RMS is
below ``silence_rms``. A frame is ``frame_seconds`` long. These fractions are
measurements, not a decision that a file is useless; the caller supplies the
thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from parsvoice.audio.waveform import load_wav, resample_audio


@dataclass(frozen=True)
class AudioQuality:
    """Measurements for one audio file."""

    readable: bool
    sample_rate: int | None
    num_samples: int
    duration_seconds: float
    peak_absolute: float
    rms: float
    clipping_fraction: float
    silence_fraction: float
    reasons: tuple[str, ...]


def inspect_audio(
    path: str | Path,
    *,
    clip_level: float = 0.99,
    silence_rms: float = 0.01,
    frame_seconds: float = 0.02,
) -> AudioQuality:
    """Measure one WAV file. Unreadable files are reported, not raised."""
    try:
        waveform, sample_rate = load_wav(path)
    except (OSError, RuntimeError, ValueError) as exc:
        return _unreadable(str(exc))
    if waveform.size == 0 or sample_rate <= 0:
        return _unreadable("Audio file has no samples.")
    if not np.isfinite(waveform).all():
        return _unreadable("Audio contains a non-finite sample.")
    waveform64 = waveform.astype(np.float64)
    duration = float(waveform64.shape[0] / sample_rate)
    peak = float(np.max(np.abs(waveform64)))
    rms = float(np.sqrt(np.mean(np.square(waveform64))))
    clipping = float(np.mean(np.abs(waveform64) >= clip_level))
    silence = _silence_fraction(waveform64, sample_rate, silence_rms, frame_seconds)
    return AudioQuality(
        readable=True,
        sample_rate=sample_rate,
        num_samples=int(waveform64.shape[0]),
        duration_seconds=duration,
        peak_absolute=peak,
        rms=rms,
        clipping_fraction=clipping,
        silence_fraction=silence,
        reasons=(),
    )


def rejection_reasons(
    quality: AudioQuality,
    *,
    min_duration_seconds: float | None = None,
    max_duration_seconds: float | None = None,
    max_clipping_fraction: float | None = None,
    max_silence_fraction: float | None = None,
) -> tuple[str, ...]:
    """Return filter reasons. An empty tuple means the file passes."""
    if not quality.readable:
        return quality.reasons or ("unreadable",)
    reasons: list[str] = []
    if min_duration_seconds is not None and quality.duration_seconds < min_duration_seconds:
        reasons.append("too_short")
    if max_duration_seconds is not None and quality.duration_seconds > max_duration_seconds:
        reasons.append("too_long")
    if max_clipping_fraction is not None and quality.clipping_fraction > max_clipping_fraction:
        reasons.append("clipped")
    if max_silence_fraction is not None and quality.silence_fraction > max_silence_fraction:
        reasons.append("too_silent")
    return tuple(reasons)


def load_mono_float(
    path: str | Path, target_sample_rate: int | None = None
) -> tuple[np.ndarray, int]:
    """Load mono float audio and optionally resample it."""
    waveform, sample_rate = load_wav(path)
    if target_sample_rate is not None and sample_rate != target_sample_rate:
        waveform = resample_audio(waveform, sample_rate, target_sample_rate)
        sample_rate = target_sample_rate
    return waveform.astype(np.float32), sample_rate


def _silence_fraction(
    waveform: np.ndarray,
    sample_rate: int,
    silence_rms: float,
    frame_seconds: float,
) -> float:
    frame = max(1, int(round(frame_seconds * sample_rate)))
    silent = 0
    frames = 0
    for start in range(0, waveform.shape[0], frame):
        piece = waveform[start : start + frame]
        rms = float(np.sqrt(np.mean(np.square(piece))))
        frames += 1
        if rms < silence_rms:
            silent += 1
    if frames == 0:
        return 1.0
    return silent / frames


def _unreadable(message: str) -> AudioQuality:
    return AudioQuality(
        readable=False,
        sample_rate=None,
        num_samples=0,
        duration_seconds=0.0,
        peak_absolute=0.0,
        rms=0.0,
        clipping_fraction=0.0,
        silence_fraction=1.0,
        reasons=(f"unreadable: {message}",),
    )
