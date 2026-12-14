"""Tests for duplicate detection, splits, and leakage."""

from parsvoice.data.duplicates import (
    character_shingles as shingles,
)
from parsvoice.data.duplicates import (
    estimated_jaccard,
    jaccard_similarity,
    kept_indices,
    minhash_signature,
)
from parsvoice.data.splits import (
    assign_from_unit,
    assign_split,
    leakage_report,
    overlapping_values,
)


def test_jaccard_and_minhash_agree_on_identical_and_disjoint_sets() -> None:
    left = shingles("abcdefghij")
    same = shingles("abcdefghij")
    other = shingles("zzzzzzzzzz")
    assert jaccard_similarity(left, same) == 1
    assert jaccard_similarity(left, other) == 0
    assert estimated_jaccard(minhash_signature(left), minhash_signature(same)) == 1
    assert estimated_jaccard(minhash_signature(left), minhash_signature(other)) == 0
    near = jaccard_similarity(left, shingles("abcdefghijk"))
    assert near > jaccard_similarity(left, other)


def test_duplicate_filter_keeps_the_first_copy() -> None:
    texts = ["abcdefghij", "abcdefghij", "abcdefghijk", "zzzzzzzzzz"]
    assert kept_indices(texts, threshold=0.85) == [0, 3]


def test_splits_are_deterministic_and_leakage_is_reported() -> None:
    assert assign_from_unit(0.1) == "train"
    assert assign_from_unit(0.85) == "validation"
    assert assign_from_unit(0.95) == "test"
    assert assign_split("speaker-a", seed=7) == assign_split("speaker-a", seed=7)
    rows = [
        {"split": "train", "speaker_id": "s1", "normalized_text": "سلام", "conversation_id": "c1"},
        {"split": "test", "speaker_id": "s1", "normalized_text": "درود", "conversation_id": "c2"},
    ]
    problems = leakage_report(rows)
    assert any(problem.startswith("speaker s1") for problem in problems)
    assert overlapping_values(["سلام", "درود"], ["درود", "خداحافظ"]) == ("درود",)
