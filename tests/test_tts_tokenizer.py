"""Tests for the Persian grapheme tokenizer."""

from parsvoice.tokenizers.tts import BOS, EOS, PAD, build_tts_tokenizer, encode_utterance


def test_utterance_boundaries_round_trip() -> None:
    tokenizer = build_tts_tokenizer()
    text = "سلام، خوبی؟"
    token_ids = encode_utterance(tokenizer, text)
    assert token_ids[0] == tokenizer.token_id(BOS)
    assert token_ids[-1] == tokenizer.token_id(EOS)
    assert tokenizer.token_id(PAD) not in token_ids
    assert tokenizer.decode(token_ids) == text


def test_special_ids_are_distinct() -> None:
    tokenizer = build_tts_tokenizer()
    ids = [tokenizer.token_id(token) for token in ("<pad>", "<bos>", "<eos>", "<unk>")]
    assert len(set(ids)) == 4


def test_save_and_load(tmp_path) -> None:
    tokenizer = build_tts_tokenizer()
    path = tmp_path / "tts.json"
    tokenizer.save(path)
    restored = type(tokenizer).load(path)
    assert restored.kind == "tts-grapheme"
    assert restored.encode("پارس‌ویس") == tokenizer.encode("پارس‌ویس")
