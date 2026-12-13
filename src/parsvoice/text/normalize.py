"""Persian and English text normalization.

The original string is always kept. Normalization is a second string used by
a later model. Three tasks do not share one policy:

- STT and TTS read numbers, dates, times, currency, and percents aloud.
  STT also lowercases Latin letters so the character model sees one case.
- Brain keeps digits as digits. It still canonicalizes letters, digits, and
  whitespace so the subword tokenizer is stable.

Persian number reading is used when the text contains a Persian letter, and
also when the text has no letters at all. English reading is used only for a
Latin-only string. Clock times are a Persian speech convention and are spoken
in Persian whenever verbalization is on.

Colloquial rewriting is off unless requested. The map is a closed list, not a
grammar. Diacritics are removed unless preservation is requested. Tatweel is
always removed. ZWNJ is collapsed to one and stripped at the ends.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum

from parsvoice.text.numbers import (
    JALALI_MONTHS,
    persian_day_ordinal,
    verbalize_english_integer,
    verbalize_persian_integer,
)

_ARABIC_DIACRITICS = re.compile(r"[\u064b-\u065f\u0670]")
_INVISIBLES = "\u200b\u200d\ufeff\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
_DIGIT_TRANSLATION = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
    "01234567890123456789",
)
_LETTER_TRANSLATION = str.maketrans(
    {
        "\u064a": "\u06cc",  # Arabic yeh -> Persian yeh
        "\u0649": "\u06cc",  # alef maksura -> Persian yeh
        "\u0643": "\u06a9",  # Arabic kaf -> Persian kaf
        "\u0623": "\u0627",  # alef with hamza above -> alef
        "\u0625": "\u0627",  # alef with hamza below -> alef
        "\u0629": "\u0647",  # teh marbuta -> heh
        "\u0624": "\u0648",  # waw with hamza -> waw
        "\u2019": "'",
        "\u2018": "'",
    }
)
_PERSIAN_LETTER = re.compile(r"[\u0600-\u06ff]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")
_DATE = re.compile(r"(?<!\d)(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?!\d)")
_TIME = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
_PERCENT = re.compile(r"(?<!\w)(-?\d+(?:[.,]\d+)?)(\s*)([%٪])")
_CURRENCY = re.compile(r"(?<!\w)(-?\d+)(\s*)(تومان|ریال|دلار|یورو|پوند)\b")
_DECIMAL = re.compile(r"(?<![\w.])(-?\d+)[.](\d+)(?![\d:])")
_INTEGER = re.compile(r"(?<![\w:.])(-?\d+(?:[,،٬]\d+)*)(?![\d:])")
_WHITESPACE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,!?؟،؛:%٪])")
_MISSING_SPACE_AFTER_PUNCT = re.compile(r"([.,!?؟،؛])(?=[^\s\d])")

_ABBREVIATIONS = (
    ("ه.ش.", "هجری شمسی"),
    ("ه.ق.", "هجری قمری"),
    ("ق.م.", "قبل از میلاد"),
    ("Mrs.", "Missus"),
    ("Dr.", "Doctor"),
    ("Mr.", "Mister"),
    ("etc.", "et cetera"),
)
_CONTRACTIONS = (
    ("won't", "will not"),
    ("can't", "cannot"),
    ("shouldn't", "should not"),
    ("wouldn't", "would not"),
    ("couldn't", "could not"),
    ("mustn't", "must not"),
    ("doesn't", "does not"),
    ("didn't", "did not"),
    ("isn't", "is not"),
    ("aren't", "are not"),
    ("wasn't", "was not"),
    ("weren't", "were not"),
    ("hasn't", "has not"),
    ("haven't", "have not"),
    ("hadn't", "had not"),
    ("you're", "you are"),
    ("we're", "we are"),
    ("they're", "they are"),
    ("i've", "i have"),
    ("i'll", "i will"),
    ("i'd", "i would"),
    ("it's", "it is"),
    ("don't", "do not"),
    ("let's", "let us"),
    ("i'm", "i am"),
)
_COLLOQUIAL = {
    "می‌خوام": "می‌خواهم",
    "میخوام": "می‌خواهم",
    "نمی‌خوام": "نمی‌خواهم",
    "نمیخوام": "نمی‌خواهم",
    "چطوری": "چطور هستی",
    "مرسی": "متشکرم",
}


class TextTask(Enum):
    """Which model will consume the normalized string."""

    STT = "stt"
    TTS = "tts"
    BRAIN = "brain"


@dataclass(frozen=True)
class NormalizedText:
    """A source string and the normalized string derived from it."""

    original: str
    normalized: str
    task: TextTask


def normalize_text(
    text: str,
    task: TextTask,
    *,
    preserve_diacritics: bool = False,
    formalize_colloquial: bool = False,
) -> NormalizedText:
    """Normalize ``text`` for ``task`` and keep the original unchanged."""
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    cleaned = _canonicalize(text, preserve_diacritics=preserve_diacritics)
    cleaned = _expand_abbreviations(cleaned)
    cleaned = _expand_contractions(cleaned)
    if task is not TextTask.BRAIN:
        cleaned = _verbalize_quantities(cleaned)
    if formalize_colloquial:
        cleaned = _formalize(cleaned)
    if task is TextTask.STT:
        cleaned = _lowercase_latin(cleaned)
    cleaned = _tidy_spacing(cleaned)
    return NormalizedText(original=text, normalized=cleaned, task=task)


def _canonicalize(text: str, *, preserve_diacritics: bool) -> str:
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.translate(_LETTER_TRANSLATION)
    normalized = normalized.replace("\u0640", "")
    for invisible in _INVISIBLES:
        normalized = normalized.replace(invisible, "")
    if not preserve_diacritics:
        normalized = _ARABIC_DIACRITICS.sub("", normalized)
    normalized = _collapse_zwnj(normalized)
    normalized = normalized.translate(_DIGIT_TRANSLATION)
    normalized = normalized.replace("\u066b", ".").replace("\u2212", "-")
    return normalized


def _collapse_zwnj(text: str) -> str:
    collapsed = re.sub(r"\u200c{2,}", "\u200c", text)
    collapsed = re.sub(r"(?:(?<=\s)|^)\u200c+|\u200c+(?=\s|$)", "", collapsed)
    return collapsed


def _expand_abbreviations(text: str) -> str:
    expanded = text
    for source, target in _ABBREVIATIONS:
        pattern = re.compile(rf"(?<!\w){re.escape(source)}(?!\w)")
        expanded = pattern.sub(target, expanded)
    return expanded


def _expand_contractions(text: str) -> str:
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(source) for source, _ in _CONTRACTIONS) + r")\b",
        flags=re.IGNORECASE,
    )
    mapping = dict(_CONTRACTIONS)

    def replace(match: re.Match[str]) -> str:
        source = match.group(0)
        target = mapping[source.lower()]
        if source[:1].isupper():
            return target[:1].upper() + target[1:]
        return target

    return pattern.sub(replace, text)


def _verbalize_quantities(text: str) -> str:
    persian = _PERSIAN_LETTER.search(text) is not None or _LATIN_LETTER.search(text) is None
    text = _DATE.sub(_replace_date, text)
    text = _TIME.sub(_replace_time, text)
    text = _PERCENT.sub(lambda match: _replace_percent(match, persian=persian), text)
    text = _CURRENCY.sub(_replace_currency, text)
    text = _DECIMAL.sub(lambda match: _replace_decimal(match, persian=persian), text)
    text = _INTEGER.sub(lambda match: _replace_integer(match, persian=persian), text)
    return text


def _replace_date(match: re.Match[str]) -> str:
    year, month, day = (int(part) for part in match.groups())
    if not 1 <= month <= 12 or not 1 <= day <= 31:
        return match.group(0)
    try:
        year_words = verbalize_persian_integer(year)
    except ValueError:
        return match.group(0)
    return f"{persian_day_ordinal(day)} {JALALI_MONTHS[month - 1]} {year_words}"


def _replace_time(match: re.Match[str]) -> str:
    hour, minute = int(match.group(1)), int(match.group(2))
    if not 0 <= hour <= 23 or not 0 <= minute <= 59:
        return match.group(0)
    hour_words = verbalize_persian_integer(hour)
    if minute == 0:
        return f"ساعت {hour_words}"
    return f"ساعت {hour_words} و {verbalize_persian_integer(minute)} دقیقه"


def _replace_percent(match: re.Match[str], *, persian: bool) -> str:
    spoken = _speak_number_token(match.group(1), persian=persian)
    if spoken is None:
        return match.group(0)
    unit = "درصد" if persian else "percent"
    return f"{spoken} {unit}"


def _replace_currency(match: re.Match[str]) -> str:
    spoken = _speak_integer_token(match.group(1), persian=True)
    if spoken is None:
        return match.group(0)
    return f"{spoken} {match.group(3)}"


def _replace_decimal(match: re.Match[str], *, persian: bool) -> str:
    whole = _speak_integer_token(match.group(1), persian=persian)
    if whole is None:
        return match.group(0)
    fraction_digits = match.group(2)
    if persian:
        fraction = " ".join(verbalize_persian_integer(int(digit)) for digit in fraction_digits)
        return f"{whole} ممیز {fraction}"
    fraction = " ".join(verbalize_english_integer(int(digit)) for digit in fraction_digits)
    return f"{whole} point {fraction}"


def _replace_integer(match: re.Match[str], *, persian: bool) -> str:
    spoken = _speak_integer_token(match.group(1), persian=persian)
    if spoken is None:
        return match.group(0)
    return spoken


def _speak_number_token(token: str, *, persian: bool) -> str | None:
    if "." in token or "," in token:
        return _speak_decimal_parts(token, persian=persian)
    return _speak_integer_token(token, persian=persian)


def _speak_decimal_parts(token: str, *, persian: bool) -> str | None:
    pieces = token.split(".")
    if len(pieces) != 2:
        return None
    whole = _speak_integer_token(pieces[0], persian=persian)
    if whole is None or not pieces[1].isdigit():
        return None
    if persian:
        fraction = " ".join(verbalize_persian_integer(int(digit)) for digit in pieces[1])
        return f"{whole} ممیز {fraction}"
    fraction = " ".join(verbalize_english_integer(int(digit)) for digit in pieces[1])
    return f"{whole} point {fraction}"


def _speak_integer_token(token: str, *, persian: bool) -> str | None:
    if not _thousands_groups_are_valid(token):
        return None
    compact = token.replace(",", "").replace("،", "").replace("٬", "")
    if not re.fullmatch(r"-?\d+", compact):
        return None
    value = int(compact)
    try:
        if persian:
            return verbalize_persian_integer(value)
        return verbalize_english_integer(value)
    except ValueError:
        return None


def _thousands_groups_are_valid(token: str) -> bool:
    body = token[1:] if token.startswith("-") else token
    groups = re.split(r"[,،٬]", body)
    if len(groups) == 1:
        return True
    if not 1 <= len(groups[0]) <= 3:
        return False
    return all(len(group) == 3 and group.isdigit() for group in groups[1:])


def _formalize(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        word = match.group(1)
        punct = match.group(2)
        return _COLLOQUIAL.get(word, word) + punct

    words = sorted(_COLLOQUIAL, key=len, reverse=True)
    pattern = re.compile("(" + "|".join(re.escape(word) for word in words) + r")(?!\w)([؟?!.,،]*)")
    return pattern.sub(replace, text)


def _lowercase_latin(text: str) -> str:
    return "".join(
        character.lower() if "A" <= character <= "Z" else character for character in text
    )


def _tidy_spacing(text: str) -> str:
    spaced = _WHITESPACE.sub(" ", text).strip()
    spaced = _SPACE_BEFORE_PUNCT.sub(r"\1", spaced)
    spaced = _MISSING_SPACE_AFTER_PUNCT.sub(r"\1 ", spaced)
    return _WHITESPACE.sub(" ", spaced).strip()
