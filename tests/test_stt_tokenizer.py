"""Tests for the CTC character tokenizer."""

from parsvoice.tokenizers.stt import BLANK, PAD, build_stt_tokenizer


def test_blank_is_distinct_from_pad_and_is_not_encoded_from_text() -> None:
    tokenizer = build_stt_tokenizer()
    assert tokenizer.token_id(BLANK) != tokenizer.token_id(PAD)
    encoded = tokenizer.encode("سلام Hello")
    assert tokenizer.token_id(BLANK) not in encoded
    assert tokenizer.decode(encoded) == "سلام Hello"


def test_round_trip_save_and_unknown_character(tmp_path) -> None:
    tokenizer = build_stt_tokenizer()
    path = tmp_path / "stt.json"
    tokenizer.save(path)
    restored = type(tokenizer).load(path)
    assert restored.encode("می‌روم") == tokenizer.encode("می‌روم")
    assert restored.decode(restored.encode("می‌روم")) == "می‌روم"
    report = tokenizer.unknown_report("سلام☺")
    assert report.unknown_characters == ("☺",)
    assert report.unknown_count == 1
    assert "\ufffd" in tokenizer.decode(tokenizer.encode("سلام☺"))


def test_decode_drops_blank_without_collapsing_repeated_letters() -> None:
    tokenizer = build_stt_tokenizer()
    letter = tokenizer.encode("س")[0]
    blank = tokenizer.token_id(BLANK)
    assert tokenizer.decode([letter, letter, blank, letter]) == "سسس"
