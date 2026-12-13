"""Persian grapheme tokenizer for text-to-speech.

The acoustic model will consume a short sequence of graphemes, not CTC
frames and not subwords. ``PAD`` batches sequences, ``BOS`` and ``EOS`` bound
one utterance, and ``UNK`` stands for a code point outside the inventory.
Grapheme-to-phoneme conversion is intentionally not part of this tokenizer.
Persian spelling is mostly phonemic, but it is not a phonetic transcription:
the letter و can be a consonant or a vowel, and Arabic spellings still need
a lexicon. A later phase can add a phoneme inventory without changing this
grapheme path.

``encode`` does not add the boundary tokens. ``encode_utterance`` does, so a
training batch and a quick alphabet check stay distinct.
"""

from __future__ import annotations

from parsvoice.tokenizers.alphabet import CHARACTER_ALPHABET, assert_unique_code_points
from parsvoice.tokenizers.character import CharacterTokenizer

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"


def build_tts_tokenizer() -> CharacterTokenizer:
    """Return the phase 02 Persian grapheme tokenizer."""
    assert_unique_code_points(CHARACTER_ALPHABET)
    return CharacterTokenizer(
        kind="tts-grapheme",
        specials=(PAD, BOS, EOS, UNK),
        alphabet=CHARACTER_ALPHABET,
    )


def encode_utterance(tokenizer: CharacterTokenizer, text: str) -> list[int]:
    """Encode ``text`` with BOS before the graphemes and EOS after them."""
    if tokenizer.kind != "tts-grapheme":
        raise ValueError("encode_utterance expects the TTS grapheme tokenizer.")
    return [tokenizer.token_id(BOS), *tokenizer.encode(text), tokenizer.token_id(EOS)]
