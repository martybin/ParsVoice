"""Tests for STFT frames, PyTorch agreement, and overlap-add reconstruction."""

from dataclasses import replace

import pytest
import torch

from parsvoice.audio.config import load_named_audio_config
from parsvoice.audio.stft import istft, stft, stft_frame_count
from parsvoice.audio.waveform import sample_tone
from parsvoice.audio.windows import analysis_window, hann_window


def test_periodic_hann_matches_its_formula_and_differs_from_the_symmetric_window() -> None:
    length = 400
    samples = torch.arange(length, dtype=torch.float32)
    formula = 0.5 - 0.5 * torch.cos(2 * torch.pi * samples / length)
    periodic = hann_window(length, periodic=True)
    symmetric = hann_window(length, periodic=False)
    assert torch.allclose(periodic, formula, atol=1e-6)
    assert not torch.allclose(periodic, symmetric)


def test_stft_frame_counts_for_one_second_of_each_config() -> None:
    stt = load_named_audio_config("stt")
    tts = load_named_audio_config("tts")
    assert stft_frame_count(16000, stt) == 1 + 16000 // stt.hop_length
    assert stft_frame_count(22050, tts) == 1 + 22050 // tts.hop_length
    assert stft_frame_count(16000, stt) == 101
    assert stft_frame_count(22050, tts) == 87


def test_stft_matches_torch_and_reconstructs_the_waveform() -> None:
    config = load_named_audio_config("stt")
    waveform = torch.from_numpy(sample_tone(440, config.sample_rate, config.sample_rate))
    window = analysis_window(config)
    actual = stft(waveform, config)
    reference = torch.stft(
        waveform,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.n_fft,
        window=window,
        center=True,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    assert actual.shape == (config.n_fft // 2 + 1, 101)
    assert torch.allclose(actual, reference, atol=1e-5)
    restored = istft(actual, config, length=waveform.numel())
    assert restored.shape == waveform.shape
    assert torch.max(torch.abs(restored - waveform)) < 1e-4


def test_tts_stft_roundtrip_on_one_second() -> None:
    config = load_named_audio_config("tts")
    waveform = torch.from_numpy(sample_tone(220, config.sample_rate, config.sample_rate))
    spectrum = stft(waveform, config)
    assert spectrum.shape == (config.n_fft // 2 + 1, 87)
    restored = istft(spectrum, config, length=waveform.numel())
    assert torch.max(torch.abs(restored - waveform)) < 1e-4


def test_batched_stft_roundtrip() -> None:
    config = load_named_audio_config("stt")
    waveform = torch.randn(2, 1600)
    spectrum = stft(waveform, config)
    assert spectrum.shape[0] == 2
    assert spectrum.shape[1] == config.n_fft // 2 + 1
    restored = istft(spectrum, config, length=1600)
    assert restored.shape == waveform.shape
    assert torch.max(torch.abs(restored - waveform)) < 1e-4


def test_uncentered_stft_matches_torch() -> None:
    config = replace(load_named_audio_config("stt"), center=False)
    waveform = torch.randn(2000)
    window = analysis_window(config)
    actual = stft(waveform, config)
    reference = torch.stft(
        waveform,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.n_fft,
        window=window,
        center=False,
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    assert torch.allclose(actual, reference, atol=1e-5)
    # PyTorch refuses overlap-add here: without center padding the periodic
    # Hann window hits zero between hops of 160. The shipped configs use
    # center=True, which is the path covered by the reconstruction tests.
    restored = istft(actual, config)
    assert restored.shape[-1] == waveform.numel()
    assert torch.isfinite(restored).all()


def test_reflect_padding_rejects_a_waveform_that_is_too_short() -> None:
    config = load_named_audio_config("stt")
    with pytest.raises(ValueError, match="Reflect center padding"):
        stft(torch.zeros(config.n_fft // 2), config)
