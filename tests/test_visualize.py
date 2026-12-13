"""Tests that waveform and spectrogram figures are written as PNG files."""

import torch

from parsvoice.audio.config import load_named_audio_config
from parsvoice.audio.visualize import (
    save_log_mel_figure,
    save_magnitude_spectrogram_figure,
    save_waveform_figure,
)
from parsvoice.audio.waveform import sample_tone


def test_figures_are_nonempty_pngs(tmp_path) -> None:
    config = load_named_audio_config("stt")
    tone = sample_tone(440, config.sample_rate, config.sample_rate, amplitude=0.4)
    waveform = torch.from_numpy(tone)
    paths = [
        save_waveform_figure(tone, config.sample_rate, tmp_path / "wave.png"),
        save_magnitude_spectrogram_figure(waveform, config, tmp_path / "magnitude.png"),
        save_log_mel_figure(waveform, config, tmp_path / "logmel.png"),
    ]
    for path in paths:
        payload = path.read_bytes()
        assert payload.startswith(b"\x89PNG")
        assert len(payload) > 1000
