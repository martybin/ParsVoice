"""Tests for the SentencePiece brain tokenizer on a fixture corpus.

The fixture is not an approved training corpus. Vocabulary sizes 4096, 8192,
and 16384 are expected to be rejected on it.
"""

import hashlib
from pathlib import Path

from parsvoice.tokenizers.brain import (
    CANDIDATE_VOCAB_SIZES,
    TARGET_VOCAB_SIZE,
    BrainTokenizer,
    fit_vocabulary_sizes,
    load_brain_plan,
    train_brain_tokenizer,
)

FIXTURE = """
سلام خوبی
سلام من پارس‌ویس هستم
من عاشق برنامه‌نویسی هستم
How are you doing
I love programming
حالت چطوره
today is good
برنامه‌نویسی خوب است
""".strip()


def _corpus(tmp_path: Path) -> Path:
    path = tmp_path / "fixture.txt"
    path.write_text((FIXTURE + "\n") * 20, encoding="utf-8")
    return path


def test_plan_records_the_unfitted_target_sizes() -> None:
    plan = load_brain_plan()
    assert plan["model_type"] == "bpe"
    assert plan["target_vocab_size"] == TARGET_VOCAB_SIZE == 8192
    assert tuple(plan["candidate_vocab_sizes"]) == CANDIDATE_VOCAB_SIZES


def test_fixture_model_round_trips_serializes_and_reports_unknowns(tmp_path) -> None:
    corpus = _corpus(tmp_path)
    tokenizer = train_brain_tokenizer(
        corpus,
        tmp_path / "model",
        vocab_size=80,
        hard_vocab_limit=False,
    )
    assert tokenizer.metadata["approved_training_corpus"] is False
    assert tokenizer.metadata["corpus_sha256"] == hashlib.sha256(corpus.read_bytes()).hexdigest()
    assert tokenizer.piece_to_id("<pad>") == 0
    assert tokenizer.unk_id == 1
    assert tokenizer.piece_to_id("<task_translate_en_fa>") != tokenizer.unk_id
    sample = "سلام خوبی"
    assert tokenizer.decode(tokenizer.encode(sample)) == sample
    task_ids = tokenizer.encode("<task_chat>")
    assert tokenizer.piece_to_id("<task_chat>") in task_ids
    report = tokenizer.unknown_report("☺")
    assert report.unknown_characters == ("☺",)
    assert report.unknown_count >= 1
    reloaded = BrainTokenizer.load(tmp_path / "model")
    assert reloaded.encode(sample) == tokenizer.encode(sample)


def test_candidate_sizes_are_rejected_on_the_fixture(tmp_path) -> None:
    rows = fit_vocabulary_sizes(_corpus(tmp_path), tmp_path / "study", CANDIDATE_VOCAB_SIZES)
    assert [row.requested_size for row in rows] == [4096, 8192, 16384]
    assert all(row.fitted is False for row in rows)
    assert all(row.actual_vocab_size is None for row in rows)
    assert all("Vocabulary size too high" in row.detail for row in rows)
