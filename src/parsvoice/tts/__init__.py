"""Text-to-speech models.

Phase 04 contains the educational Mini TTS encoder-decoder. Phase 05 adds a
compact Tacotron 2. HiFi-GAN is not in this package yet.
"""

from parsvoice.tts.mini.model import MiniTTS, MiniTTSConfig, load_mini_tts_config
from parsvoice.tts.tacotron2.model import (
    Tacotron2Mini,
    Tacotron2MiniConfig,
    load_tacotron2_mini_config,
)

__all__ = [
    "MiniTTS",
    "MiniTTSConfig",
    "Tacotron2Mini",
    "Tacotron2MiniConfig",
    "load_mini_tts_config",
    "load_tacotron2_mini_config",
]
