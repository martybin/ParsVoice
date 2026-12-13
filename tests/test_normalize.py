"""Tests for Persian and English normalization policies."""

from parsvoice.text.normalize import TextTask, normalize_text


def _norm(text: str, task: TextTask = TextTask.TTS, **kwargs: object) -> str:
    return normalize_text(text, task, **kwargs).normalized  # type: ignore[arg-type]


def test_original_text_is_preserved_verbatim() -> None:
    source = "  كيف\u200c\u200c سَلام  "
    result = normalize_text(source, TextTask.TTS)
    assert result.original == source
    assert result.normalized != source


def test_unicode_yeh_kaf_diacritics_zwnj_and_whitespace() -> None:
    source = "e\u0301 كيف  سَلام می\u200c\u200cروم"
    normalized = _norm(source, preserve_diacritics=False)
    assert normalized.startswith("é ")
    assert "کیف سلام می‌روم" in normalized


def test_preserved_diacritics_keep_the_fatha() -> None:
    normalized = _norm("سَلام", preserve_diacritics=True)
    assert "سَلام" in normalized


def test_persian_and_arabic_digits_currency_date_time_and_percent() -> None:
    assert _norm("۱۲۳ تومان") == "صد و بیست و سه تومان"
    assert _norm("١٤٠٣/١/٢") == "دوم فروردین هزار و چهارصد و سه"
    assert _norm("14:30") == "ساعت چهارده و سی دقیقه"
    assert _norm("9:00") == "ساعت نه"
    assert _norm("24:00") == "24:00"
    assert _norm("۱۲٪") == "دوازده درصد"
    assert _norm("3.14") == "سه ممیز یک چهار"
    assert _norm("12,000") == "دوازده هزار"


def test_abbreviations_and_optional_colloquial_map() -> None:
    assert _norm("جلسه ه.ش. با Dr. Smith") == "جلسه هجری شمسی با Doctor Smith"
    assert _norm("چطوری؟") == "چطوری؟"
    assert _norm("چطوری؟", formalize_colloquial=True) == "چطور هستی؟"
    assert _norm("چطوریها", formalize_colloquial=True) == "چطوریها"


def test_english_contractions_case_and_numbers_follow_the_task() -> None:
    assert _norm("I'm 5.", TextTask.TTS) == "I am five."
    assert _norm("I'm 5.", TextTask.STT) == "i am five."
    assert _norm("I've 2 cats.", TextTask.BRAIN) == "I have 2 cats."
    assert _norm("Hello سلام ۱۲", TextTask.STT) == "hello سلام دوازده"
    assert _norm("Hello 12", TextTask.STT) == "hello twelve"


def test_mixed_punctuation_spacing() -> None:
    assert _norm("سلام،خوبی؟", TextTask.BRAIN) == "سلام، خوبی؟"
    assert _norm("سلام   دنیا", TextTask.BRAIN) == "سلام دنیا"
