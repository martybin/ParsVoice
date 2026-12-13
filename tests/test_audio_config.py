"""Tests for the STT and TTS audio configurations."""

from dataclasses import replace

import pytest

from parsvoice.audio.config import load_named_audio_config


def test_stt_config_matches_the_phase_specification() -> None:
    config = load_named_audio_config("stt")
    assert config.sample_rate == 16000
    assert config.n_fft == 400
    assert config.win_length == 400
    assert config.hop_length == 160
    assert config.n_mels == 80
    assert config.channels == 1
    assert config.resolved_f_max() == 8000
    assert config.nyquist_hz() == 8000


def test_tts_config_matches_the_phase_specification() -> None:
    config = load_named_audio_config("tts")
    assert config.sample_rate == 22050
    assert config.n_fft == 1024
    assert config.win_length == 1024
    assert config.hop_length == 256
    assert config.n_mels == 80
    assert config.channels == 1
    assert config.f_min == 0
    assert config.f_max == 8000


def test_stt_and_tts_features_are_different_but_each_config_matches_itself() -> None:
    stt = load_named_audio_config("stt")
    tts = load_named_audio_config("tts")
    assert stt.same_features(stt)
    assert tts.same_features(tts)
    assert not stt.same_features(tts)


def test_tts_config_is_the_shared_acoustic_and_vocoder_front_end() -> None:
    acoustic = load_named_audio_config("tts")
    vocoder = load_named_audio_config("tts")
    assert acoustic.same_features(vocoder)
    assert acoustic.hop_length == 256


def test_config_rejects_a_mel_bound_above_nyquist() -> None:
    stt = load_named_audio_config("stt")
    with pytest.raises(ValueError, match="Nyquist"):
        replace(stt, f_max=9000)
