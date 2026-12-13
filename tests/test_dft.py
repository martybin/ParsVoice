"""Tests for the educational DFT, frequency peaks, and aliasing."""

import numpy as np

from parsvoice.audio.dft import (
    aliased_frequency,
    discrete_fourier_transform,
    dominant_frequency,
    frequency_bins,
)
from parsvoice.audio.waveform import sample_tone


def test_naive_dft_matches_the_fft_on_a_complex_vector() -> None:
    generator = np.random.default_rng(0)
    samples = generator.normal(size=64) + 1j * generator.normal(size=64)
    transformed = discrete_fourier_transform(samples)
    assert np.allclose(transformed, np.fft.fft(samples), atol=1e-8)


def test_constant_signal_is_a_dc_impulse() -> None:
    transformed = discrete_fourier_transform(np.ones(16))
    assert np.isclose(transformed[0], 16)
    assert np.allclose(transformed[1:], 0, atol=1e-8)


def test_real_frequency_bins_follow_k_times_sample_rate_over_length() -> None:
    bins = frequency_bins(8, 16, real=True)
    assert np.allclose(bins, [0, 2, 4, 6, 8])


def test_integer_cycle_tone_is_detected_at_its_bin() -> None:
    tone = sample_tone(440, 16000, 16000)
    assert abs(dominant_frequency(tone, 16000) - 440) <= 1


def test_nyquist_tone_occupies_the_last_real_bin() -> None:
    tone = sample_tone(8000, 16000, 16000)
    assert abs(dominant_frequency(tone, 16000) - 8000) <= 1


def test_tone_above_nyquist_is_detected_at_the_folded_frequency() -> None:
    sample_rate = 16000
    tone = sample_tone(9000, sample_rate, sample_rate)
    folded = aliased_frequency(9000, sample_rate)
    assert folded == 7000
    assert abs(dominant_frequency(tone, sample_rate) - folded) <= 1
