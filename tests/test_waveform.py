"""Tests for waveform IO, quantization, normalization, and resampling."""

import numpy as np
import soundfile

from parsvoice.audio.dft import dominant_frequency
from parsvoice.audio.waveform import (
    PCM16_SCALE,
    float_to_int16,
    int16_to_float,
    load_wav,
    peak_normalize,
    resample_audio,
    sample_tone,
    save_wav,
)


def test_quantization_roundtrip_stays_within_half_a_pcm_step() -> None:
    original = np.linspace(-1.0, (PCM16_SCALE - 1) / PCM16_SCALE, 1001, dtype=np.float64)
    restored = int16_to_float(float_to_int16(original))
    assert np.max(np.abs(restored - original)) <= 0.5 / PCM16_SCALE + 1e-8


def test_wav_roundtrip_preserves_rate_and_a_midscale_tone(tmp_path) -> None:
    sample_rate = 16000
    tone = sample_tone(440, sample_rate, sample_rate, amplitude=0.5)
    path = tmp_path / "tone.wav"
    save_wav(path, tone, sample_rate)
    info = soundfile.info(path)
    loaded, rate = load_wav(path)
    assert info.samplerate == sample_rate
    assert info.subtype == "PCM_16"
    assert rate == sample_rate
    assert loaded.shape == tone.shape
    assert np.max(np.abs(loaded - tone)) < 1e-4
    assert np.isfinite(loaded).all()


def test_stereo_wav_is_averaged_to_mono(tmp_path) -> None:
    sample_rate = 16000
    left = np.full(1000, 0.5, dtype=np.float32)
    right = np.full(1000, -0.5, dtype=np.float32)
    path = tmp_path / "stereo.wav"
    soundfile.write(path, np.stack([left, right], axis=1), sample_rate, subtype="PCM_16")
    loaded, rate = load_wav(path)
    assert rate == sample_rate
    assert loaded.shape == (1000,)
    assert np.max(np.abs(loaded)) < 1e-4


def test_peak_normalize_maps_the_largest_sample_to_one() -> None:
    audio = np.array([0.2, -0.4, 0.1], dtype=np.float32)
    normalized = peak_normalize(audio)
    assert np.isclose(np.max(np.abs(normalized)), 1.0)
    assert np.allclose(normalized, audio / 0.4)


def test_downsampling_keeps_an_in_band_tone_and_shortens_the_waveform() -> None:
    tone = sample_tone(440, 16000, 16000)
    resampled = resample_audio(tone, 16000, 8000)
    assert abs(resampled.shape[0] - 8000) <= 1
    detected = dominant_frequency(resampled, 8000)
    assert abs(detected - 440) <= 2


def test_downsampling_attenuates_energy_above_the_new_nyquist_rate() -> None:
    num_samples = 11025
    original = sample_tone(7000, 22050, num_samples)
    resampled = resample_audio(original, 22050, 8000)
    original_rms = float(np.sqrt(np.mean(np.square(original))))
    resampled_rms = float(np.sqrt(np.mean(np.square(resampled))))
    assert resampled_rms < 0.05 * original_rms
