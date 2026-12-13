"""Tests that Griffin-Lim writes a playable tone from a magnitude spectrogram."""

import numpy as np
import torch

from parsvoice.audio.config import load_named_audio_config
from parsvoice.audio.dft import dominant_frequency
from parsvoice.audio.griffin_lim import griffin_lim
from parsvoice.audio.stft import stft
from parsvoice.audio.waveform import load_wav, sample_tone, save_wav


def test_griffin_lim_recovers_a_playable_sine(tmp_path) -> None:
    config = load_named_audio_config("tts")
    original = sample_tone(220, config.sample_rate, config.sample_rate, amplitude=0.5)
    waveform = torch.from_numpy(original)
    magnitude = stft(waveform, config).abs()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(0)
    restored = griffin_lim(
        magnitude,
        config,
        n_iters=32,
        length=original.shape[0],
        generator=generator,
    )
    assert restored.shape == waveform.shape
    assert torch.isfinite(restored).all()
    detected = dominant_frequency(restored.detach().cpu().numpy(), config.sample_rate)
    assert abs(detected - 220) <= 5

    path = tmp_path / "griffin_lim.wav"
    save_wav(path, restored.detach().cpu().numpy(), config.sample_rate)
    loaded, rate = load_wav(path)
    assert rate == config.sample_rate
    assert loaded.shape == original.shape
    assert np.isfinite(loaded).all()
    assert np.max(np.abs(loaded)) > 0.01
