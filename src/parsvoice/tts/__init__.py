"""Text-to-speech models.

Phase 04 contains the educational Mini TTS encoder-decoder. Later acoustic
models are added only when their phase starts.
"""

from parsvoice.tts.mini.model import MiniTTS, MiniTTSConfig, load_mini_tts_config

__all__ = ["MiniTTS", "MiniTTSConfig", "load_mini_tts_config"]
