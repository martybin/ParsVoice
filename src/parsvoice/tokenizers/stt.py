"""Bilingual character tokenizer for CTC speech recognition.

CTC needs a blank symbol that is not a letter and not the batch pad. The
blank is reserved here and is never inserted by ``encode``. A later decoder
inserts and then removes blanks. Repeating a letter in the id sequence is
preserved by this tokenizer; CTC collapse is a separate algorithm.

The inventory is Persian letters, including the Arabic variants that
normalization usually rewrites, ASCII letters, digits, a space, ZWNJ, and
punctuation. Normalization and tokenization stay separate so a transcript can
be inspected before it is forced into the character inventory.
"""

from __future__ import annotations

from parsvoice.tokenizers.alphabet import CHARACTER_ALPHABET, assert_unique_code_points
from parsvoice.tokenizers.character import CharacterTokenizer

BLANK = "<blank>"
PAD = "<pad>"
UNK = "<unk>"


def build_stt_tokenizer() -> CharacterTokenizer:
    """Return the phase 02 STT character tokenizer."""
    assert_unique_code_points(CHARACTER_ALPHABET)
    return CharacterTokenizer(
        kind="stt-character",
        specials=(BLANK, PAD, UNK),
        alphabet=CHARACTER_ALPHABET,
    )
