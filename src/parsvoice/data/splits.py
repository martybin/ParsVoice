"""Deterministic dataset splits.

A split key is mapped with SHA-256:

    u = int(SHA-256(seed || key)[:8]) / 2^64

``u`` is in ``[0, 1)``. With ratios ``(train, validation, test)`` the cut
points are ``train`` and ``train + validation``. The same key and seed always
return the same split.

Speaker-aware and conversation-aware splits hash the speaker or the
conversation, not the utterance. Putting one utterance in train and another
from the same speaker in test would leak the speaker's voice. Pair leakage is
checked by comparing normalized text, speaker ids, conversation ids, and
translation pairs across splits.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence

SPLIT_NAMES = ("train", "validation", "test")


def split_unit(key: str, seed: int) -> float:
    """Map a key to a deterministic unit interval value."""
    digest = hashlib.sha256(f"{seed}\0{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def assign_split(
    key: str,
    *,
    seed: int,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
) -> str:
    """Assign ``train``, ``validation``, or ``test``."""
    _check_ratios(train_ratio, validation_ratio)
    unit = split_unit(key, seed)
    if unit < train_ratio:
        return "train"
    if unit < train_ratio + validation_ratio:
        return "validation"
    return "test"


def assign_from_unit(unit: float, train_ratio: float = 0.8, validation_ratio: float = 0.1) -> str:
    """Assign a split from a value already in ``[0, 1)``."""
    _check_ratios(train_ratio, validation_ratio)
    if not 0.0 <= unit < 1.0:
        raise ValueError("unit must be in [0, 1).")
    if unit < train_ratio:
        return "train"
    if unit < train_ratio + validation_ratio:
        return "validation"
    return "test"


def leakage_report(rows: Sequence[dict[str, object]]) -> tuple[str, ...]:
    """Report keys that appear in more than one split."""
    problems: list[str] = []
    problems.extend(_cross_split(rows, "speaker_id", "speaker"))
    problems.extend(_cross_split(rows, "conversation_id", "conversation"))
    problems.extend(_cross_split(rows, "normalized_text", "text"))
    problems.extend(_cross_split(rows, "pair_key", "translation pair"))
    return tuple(problems)


def overlapping_values(
    left: Iterable[str],
    right: Iterable[str],
) -> tuple[str, ...]:
    """Return sorted values present in both collections."""
    return tuple(sorted(set(left) & set(right)))


def _cross_split(rows: Sequence[dict[str, object]], field: str, label: str) -> list[str]:
    locations: dict[str, set[str]] = {}
    for row in rows:
        value = row.get(field)
        split = row.get("split")
        if not value or not split:
            continue
        locations.setdefault(str(value), set()).add(str(split))
    return [
        f"{label} {value} appears in {', '.join(sorted(splits))}"
        for value, splits in sorted(locations.items())
        if len(splits) > 1
    ]


def _check_ratios(train_ratio: float, validation_ratio: float) -> None:
    if train_ratio <= 0 or validation_ratio < 0:
        raise ValueError("Split ratios must be positive for train and non-negative for validation.")
    if train_ratio + validation_ratio >= 1:
        raise ValueError("Train and validation ratios must leave a test share.")
