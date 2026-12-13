"""Character inventory shared by the STT and TTS tokenizers.

The two tokenizers do not share special tokens. They do share this inventory
so a Persian letter or an embedded ASCII letter has a defined id in both.
Sharing the letters is not the same as sharing a model vocabulary.
"""

from __future__ import annotations

PERSIAN_LETTERS = "اآأإبپتثجچحخدذرزژسشصضطظعغفقکكگلمنوهةیيىئؤ"
LATIN_LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"
PUNCTUATION = " .,!?؟،؛:%٪«»'\"()-/…"
ZWNJ = "\u200c"
CHARACTER_ALPHABET = PERSIAN_LETTERS + ZWNJ + LATIN_LETTERS + DIGITS + PUNCTUATION


def assert_unique_code_points(alphabet: str) -> None:
    """Raise if ``alphabet`` repeats a code point."""
    if len(set(alphabet)) != len(alphabet):
        repeated = sorted({character for character in alphabet if alphabet.count(character) > 1})
        raise ValueError(f"Repeated code points: {repeated}")
