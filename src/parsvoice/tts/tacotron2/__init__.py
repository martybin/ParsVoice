"""Compact Tacotron 2 acoustic model."""

from parsvoice.tts.tacotron2.model import (
    Tacotron2Mini,
    Tacotron2MiniConfig,
    load_tacotron2_mini_config,
)

__all__ = ["Tacotron2Mini", "Tacotron2MiniConfig", "load_tacotron2_mini_config"]
