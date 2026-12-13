"""Tests for Persian and English integer verbalization."""

import pytest

from parsvoice.text.numbers import (
    persian_day_ordinal,
    verbalize_english_integer,
    verbalize_persian_integer,
)


@pytest.mark.parametrize(
    ("value", "spoken"),
    [
        (0, "صفر"),
        (1, "یک"),
        (10, "ده"),
        (11, "یازده"),
        (21, "بیست و یک"),
        (100, "صد"),
        (101, "صد و یک"),
        (111, "صد و یازده"),
        (200, "دویست"),
        (1000, "هزار"),
        (1001, "هزار و یک"),
        (1403, "هزار و چهارصد و سه"),
        (2024, "دو هزار و بیست و چهار"),
        (1_000_000, "میلیون"),
        (1_002_003, "میلیون و دو هزار و سه"),
        (1_234_567, "میلیون و دویست و سی و چهار هزار و پانصد و شصت و هفت"),
        (-5, "منفی پنج"),
    ],
)
def test_persian_cardinals(value: int, spoken: str) -> None:
    assert verbalize_persian_integer(value) == spoken


@pytest.mark.parametrize(
    ("value", "spoken"),
    [
        (0, "zero"),
        (21, "twenty-one"),
        (100, "one hundred"),
        (101, "one hundred one"),
        (2024, "two thousand twenty-four"),
        (1_000_000, "one million"),
        (-5, "negative five"),
    ],
)
def test_english_cardinals(value: int, spoken: str) -> None:
    assert verbalize_english_integer(value) == spoken


def test_day_ordinals_used_by_dates() -> None:
    assert persian_day_ordinal(1) == "اول"
    assert persian_day_ordinal(2) == "دوم"
    assert persian_day_ordinal(3) == "سوم"
    assert persian_day_ordinal(23) == "بیست و سوم"
    assert persian_day_ordinal(30) == "سی\u200cام"
    assert persian_day_ordinal(31) == "سی و یکم"


def test_verbalization_rejects_values_outside_the_documented_range() -> None:
    with pytest.raises(ValueError):
        verbalize_persian_integer(10**15)
