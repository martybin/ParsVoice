"""Tests for audio quality measurements and resampling."""

import numpy as np

from parsvoice.audio.waveform import sample_tone, save_wav
from parsvoice.data.audio_qc import inspect_audio, load_mono_float, rejection_reasons


def test_tone_duration_clipping_and_silence(tmp_path) -> None:
    path = tmp_path / "tone.wav"
    save_wav(path, sample_tone(440, 16000, 16000, amplitude=0.2), 16000)
    quality = inspect_audio(path)
    assert quality.readable
    assert quality.sample_rate == 16000
    assert abs(quality.duration_seconds - 1.0) < 1e-6
    assert quality.clipping_fraction == 0
    assert quality.silence_fraction < 0.05
    assert rejection_reasons(quality, min_duration_seconds=0.5, max_duration_seconds=2.0) == ()
    assert "too_short" in rejection_reasons(quality, min_duration_seconds=2.0)


def test_clipping_silence_and_unreadable_audio(tmp_path) -> None:
    clipped = tmp_path / "clipped.wav"
    save_wav(clipped, np.ones(16000, dtype=np.float32), 16000)
    clipped_quality = inspect_audio(clipped)
    assert clipped_quality.clipping_fraction > 0.99
    assert "clipped" in rejection_reasons(clipped_quality, max_clipping_fraction=0.01)

    silent = tmp_path / "silent.wav"
    save_wav(silent, np.zeros(16000, dtype=np.float32), 16000)
    silent_quality = inspect_audio(silent)
    assert silent_quality.silence_fraction == 1
    assert "too_silent" in rejection_reasons(silent_quality, max_silence_fraction=0.5)

    garbage = tmp_path / "notes.txt"
    garbage.write_text("not audio", encoding="utf-8")
    broken = inspect_audio(garbage)
    assert broken.readable is False
    assert broken.reasons[0].startswith("unreadable")


def test_resample_changes_the_sample_rate(tmp_path) -> None:
    path = tmp_path / "tone.wav"
    save_wav(path, sample_tone(440, 16000, 16000, amplitude=0.2), 16000)
    waveform, rate = load_mono_float(path, 8000)
    assert rate == 8000
    assert abs(waveform.shape[0] - 8000) <= 8
    assert np.isfinite(waveform).all()
