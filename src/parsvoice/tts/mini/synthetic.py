"""Controlled synthetic pairs for the Mini TTS overfit check.

Each item is a short Persian grapheme string and the log-mel of a sine at a
distinct frequency. These are not recordings. They exist so the training loop
can be shown to memorize a tiny paired set without downloading a speech corpus.
"""

from __future__ import annotations

import torch

from parsvoice.audio.config import AudioConfig, load_named_audio_config
from parsvoice.audio.mel import log_mel_spectrogram
from parsvoice.tokenizers.tts import build_tts_tokenizer, encode_utterance


def build_synthetic_pairs(
    count: int = 32,
    *,
    audio_config: AudioConfig | None = None,
    duration_seconds: float = 0.3,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Return ``count`` ``(token_ids, log_mel)`` pairs.

    ``log_mel`` has shape ``(frames, n_mels)``.
    """
    if count < 1:
        raise ValueError("count must be positive.")
    config = load_named_audio_config("tts") if audio_config is None else audio_config
    tokenizer = build_tts_tokenizer()
    num_samples = int(duration_seconds * config.sample_rate)
    time_axis = torch.arange(num_samples, dtype=torch.float32) / config.sample_rate
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for index in range(count):
        token_ids = torch.tensor(encode_utterance(tokenizer, f"نمونه{index:02d}"), dtype=torch.long)
        frequency = 160.0 + 12.0 * index
        waveform = 0.2 * torch.sin(2 * torch.pi * frequency * time_axis)
        waveform = waveform + 0.05 * torch.sin(2 * torch.pi * frequency * 2 * time_axis)
        log_mel = log_mel_spectrogram(waveform, config).transpose(0, 1).contiguous()
        pairs.append((token_ids, log_mel))
    return pairs
