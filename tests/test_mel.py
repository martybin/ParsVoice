"""Tests for mel scales, filter-bank shapes, and log-mel features."""

import math

import numpy as np
import torch

from parsvoice.audio.config import load_named_audio_config
from parsvoice.audio.mel import hz_to_mel, log_mel_spectrogram, mel_filterbank, mel_to_hz
from parsvoice.audio.stft import stft_frame_count
from parsvoice.audio.waveform import sample_tone


def test_slaney_and_htk_scales_hit_known_points_and_invert() -> None:
    assert np.isclose(hz_to_mel(0, "slaney"), 0)
    assert np.isclose(hz_to_mel(1000, "slaney"), 15)
    assert np.isclose(hz_to_mel(1000, "htk"), 2595 * math.log10(1 + 1000 / 700))
    for scale in ("slaney", "htk"):
        hertz = np.array([0, 125, 1000, 4000, 8000], dtype=np.float64)
        assert np.allclose(mel_to_hz(hz_to_mel(hertz, scale), scale), hertz, atol=1e-6)


def test_filterbank_and_log_mel_shapes_for_both_front_ends() -> None:
    expectations = {
        "stt": (16000, 201, 101),
        "tts": (22050, 513, 87),
    }
    for name, (num_samples, n_freq, frames) in expectations.items():
        config = load_named_audio_config(name)
        filters = mel_filterbank(config)
        assert filters.shape == (80, n_freq)
        assert torch.all(filters >= 0)
        assert torch.all(filters.sum(dim=1) > 0)
        assert int(torch.argmax(filters[0])) < int(torch.argmax(filters[-1]))
        waveform = torch.from_numpy(sample_tone(440, config.sample_rate, num_samples))
        features = log_mel_spectrogram(waveform, config)
        assert features.shape == (80, frames)
        assert stft_frame_count(num_samples, config) == frames
        assert torch.isfinite(features).all()


def test_silence_log_mel_sits_on_the_log_floor() -> None:
    config = load_named_audio_config("stt")
    silence = torch.zeros(config.sample_rate)
    features = log_mel_spectrogram(silence, config)
    assert torch.allclose(features, torch.full_like(features, math.log(config.log_eps)))


def test_a_low_tone_peaks_in_a_lower_mel_bin_than_a_high_tone() -> None:
    config = load_named_audio_config("stt")
    low = torch.from_numpy(sample_tone(200, config.sample_rate, config.sample_rate))
    high = torch.from_numpy(sample_tone(3000, config.sample_rate, config.sample_rate))
    low_bin = int(torch.argmax(log_mel_spectrogram(low, config).mean(dim=1)))
    high_bin = int(torch.argmax(log_mel_spectrogram(high, config).mean(dim=1)))
    assert low_bin < high_bin
