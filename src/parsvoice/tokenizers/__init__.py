"""STT, TTS, and Brain tokenizers.

The three vocabularies are separate on purpose. See ``docs/text.md``.
"""

from parsvoice.tokenizers.brain import (
    TARGET_VOCAB_SIZE,
    BrainTokenizer,
    train_brain_tokenizer,
)
from parsvoice.tokenizers.stt import build_stt_tokenizer
from parsvoice.tokenizers.tts import build_tts_tokenizer

__all__ = [
    "TARGET_VOCAB_SIZE",
    "BrainTokenizer",
    "build_stt_tokenizer",
    "build_tts_tokenizer",
    "train_brain_tokenizer",
]
