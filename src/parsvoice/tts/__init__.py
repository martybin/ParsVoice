"""Text-to-speech models.

Phase 04 contains Mini TTS, phase 05 a compact Tacotron 2, and phase 06 a
compact HiFi-GAN vocoder. None of them is a real-speech checkpoint.
"""

from parsvoice.tts.hifigan.model import (
    HiFiGANGenerator,
    HiFiGANMiniConfig,
    load_hifigan_mini_config,
)
from parsvoice.tts.mini.model import MiniTTS, MiniTTSConfig, load_mini_tts_config
from parsvoice.tts.tacotron2.model import (
    Tacotron2Mini,
    Tacotron2MiniConfig,
    load_tacotron2_mini_config,
)

__all__ = [
    "HiFiGANGenerator",
    "HiFiGANMiniConfig",
    "MiniTTS",
    "MiniTTSConfig",
    "Tacotron2Mini",
    "Tacotron2MiniConfig",
    "load_hifigan_mini_config",
    "load_mini_tts_config",
    "load_tacotron2_mini_config",
]
