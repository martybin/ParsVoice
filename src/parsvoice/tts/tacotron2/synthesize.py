"""Waveform export for a Tacotron 2 log-mel.

The inversion is the same approximate mel pseudo-inverse and Griffin-Lim path
used by Mini TTS. It is not the WaveNet vocoder from Shen et al. 2018.
"""

from __future__ import annotations

import torch

from parsvoice.audio.config import AudioConfig
from parsvoice.audio.griffin_lim import griffin_lim
from parsvoice.tts.mini.synthesize import log_mel_to_magnitude


def log_mel_to_waveform(
    log_mel: torch.Tensor,
    config: AudioConfig,
    *,
    griffin_iterations: int = 8,
) -> torch.Tensor:
    """Return a waveform from one log-mel of shape ``(frames, n_mels)``."""
    magnitude = log_mel_to_magnitude(log_mel, config)
    return griffin_lim(magnitude, config, n_iters=griffin_iterations)
