"""Verbalize integers for Persian and English text.

Persian groups of three digits use this scale, from the right:

    10^0 ones, 10^3 هزار, 10^6 میلیون, 10^9 میلیارد, 10^12 تریلیون

A group whose value is exactly one is spoken as the scale name alone, so
1000 is ``هزار`` and 1_000_000 is ``میلیون``. Larger groups keep the count:
2000 is ``دو هزار``. Groups are joined with `` و ``. The supported range is
``-(10**15 - 1)`` through ``10**15 - 1``. Zero is ``صفر``.

English groups use the short scale without the word "and": 101 is
``one hundred one`` and 2024 is ``two thousand twenty-four``. Hyphens join
tens and ones from 21 through 99.

Day-of-month ordinals are a closed table for 1 through 31. The first day is
``اول``. This is the date reading, not a general ordinal generator.
"""

from __future__ import annotations

_FA_ONES = ("", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه")
_FA_TEENS = (
    "ده",
    "یازده",
    "دوازده",
    "سیزده",
    "چهارده",
    "پانزده",
    "شانزده",
    "هفده",
    "هجده",
    "نوزده",
)
_FA_TENS = ("", "", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد", "نود")
_FA_HUNDREDS = (
    "",
    "صد",
    "دویست",
    "سیصد",
    "چهارصد",
    "پانصد",
    "ششصد",
    "هفتصد",
    "هشتصد",
    "نهصد",
)
_FA_SCALES = ("", "هزار", "میلیون", "میلیارد", "تریلیون")
_FA_LIMIT = 10**15

_EN_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_EN_TENS = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)
_EN_SCALES = ("", "thousand", "million", "billion", "trillion")

_FA_DAY_ORDINALS = (
    "اول",
    "دوم",
    "سوم",
    "چهارم",
    "پنجم",
    "ششم",
    "هفتم",
    "هشتم",
    "نهم",
    "دهم",
    "یازدهم",
    "دوازدهم",
    "سیزدهم",
    "چهاردهم",
    "پانزدهم",
    "شانزدهم",
    "هفدهم",
    "هجدهم",
    "نوزدهم",
    "بیستم",
    "بیست و یکم",
    "بیست و دوم",
    "بیست و سوم",
    "بیست و چهارم",
    "بیست و پنجم",
    "بیست و ششم",
    "بیست و هفتم",
    "بیست و هشتم",
    "بیست و نهم",
    "سی\u200cام",
    "سی و یکم",
)

JALALI_MONTHS = (
    "فروردین",
    "اردیبهشت",
    "خرداد",
    "تیر",
    "مرداد",
    "شهریور",
    "مهر",
    "آبان",
    "آذر",
    "دی",
    "بهمن",
    "اسفند",
)


def verbalize_persian_integer(value: int) -> str:
    """Return the Persian cardinal reading of ``value``."""
    if not -_FA_LIMIT < value < _FA_LIMIT:
        raise ValueError(f"Persian verbalization supports absolute values below {_FA_LIMIT}.")
    if value < 0:
        return "منفی " + verbalize_persian_integer(-value)
    if value == 0:
        return "صفر"
    parts: list[str] = []
    scale = 0
    remaining = value
    while remaining:
        chunk = remaining % 1000
        if chunk:
            parts.append(_persian_group(chunk, scale))
        remaining //= 1000
        scale += 1
    return " و ".join(reversed(parts))


def verbalize_english_integer(value: int) -> str:
    """Return the English cardinal reading of ``value``."""
    if not -_FA_LIMIT < value < _FA_LIMIT:
        raise ValueError(f"English verbalization supports absolute values below {_FA_LIMIT}.")
    if value < 0:
        return "negative " + verbalize_english_integer(-value)
    if value == 0:
        return "zero"
    parts: list[str] = []
    scale = 0
    remaining = value
    while remaining:
        chunk = remaining % 1000
        if chunk:
            words = _english_under_thousand(chunk)
            scale_name = _EN_SCALES[scale]
            parts.append(f"{words} {scale_name}".strip())
        remaining //= 1000
        scale += 1
    return " ".join(reversed(parts))


def persian_day_ordinal(day: int) -> str:
    """Return the spoken Jalali day-of-month for ``day`` in ``1..31``."""
    if not 1 <= day <= 31:
        raise ValueError("Day ordinals are defined for 1 through 31.")
    return _FA_DAY_ORDINALS[day - 1]


def _persian_group(chunk: int, scale: int) -> str:
    if scale == 0:
        return _persian_under_thousand(chunk)
    scale_name = _FA_SCALES[scale]
    if chunk == 1:
        return scale_name
    return f"{_persian_under_thousand(chunk)} {scale_name}"


def _persian_under_thousand(value: int) -> str:
    parts: list[str] = []
    hundreds, rest = divmod(value, 100)
    if hundreds:
        parts.append(_FA_HUNDREDS[hundreds])
    if rest >= 20:
        tens, ones = divmod(rest, 10)
        parts.append(_FA_TENS[tens])
        if ones:
            parts.append(_FA_ONES[ones])
    elif rest >= 10:
        parts.append(_FA_TEENS[rest - 10])
    elif rest:
        parts.append(_FA_ONES[rest])
    return " و ".join(parts)


def _english_under_thousand(value: int) -> str:
    hundreds, rest = divmod(value, 100)
    parts: list[str] = []
    if hundreds:
        parts.append(f"{_EN_ONES[hundreds]} hundred")
    if rest >= 20:
        tens, ones = divmod(rest, 10)
        tail = _EN_TENS[tens] if ones == 0 else f"{_EN_TENS[tens]}-{_EN_ONES[ones]}"
        parts.append(tail)
    elif rest:
        parts.append(_EN_ONES[rest])
    return " ".join(parts)
