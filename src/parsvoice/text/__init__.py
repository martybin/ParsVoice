"""Text normalization for ParsVoice."""

from parsvoice.text.normalize import NormalizedText, TextTask, normalize_text
from parsvoice.text.numbers import verbalize_english_integer, verbalize_persian_integer

__all__ = [
    "NormalizedText",
    "TextTask",
    "normalize_text",
    "verbalize_english_integer",
    "verbalize_persian_integer",
]
