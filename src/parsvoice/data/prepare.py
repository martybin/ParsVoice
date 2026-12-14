"""Prepare examples into a split manifest.

The steps, in order, are license filtering, audio measurement, duration and
quality filters, text normalization, duplicate removal, and a deterministic
split. Rejected rows stay in the report so a filter decision can be audited.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from parsvoice.data.audio_qc import inspect_audio, load_mono_float, rejection_reasons
from parsvoice.data.duplicates import kept_indices
from parsvoice.data.records import ExampleRecord, allows_unrestricted_checkpoint
from parsvoice.data.splits import assign_split
from parsvoice.text.normalize import TextTask, normalize_text


@dataclass
class PreparationReport:
    """Kept rows, rejected rows, and ids removed as duplicates."""

    kept: list[dict[str, object]] = field(default_factory=list)
    rejected: list[dict[str, object]] = field(default_factory=list)
    duplicate_ids: list[str] = field(default_factory=list)


def prepare_examples(
    examples: list[ExampleRecord],
    *,
    text_task: TextTask,
    seed: int = 13,
    split_by: str = "example",
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    min_duration_seconds: float | None = None,
    max_duration_seconds: float | None = None,
    max_clipping_fraction: float | None = None,
    max_silence_fraction: float | None = None,
    near_duplicate_threshold: float = 0.9,
    unrestricted_only: bool = False,
    target_sample_rate: int | None = None,
) -> PreparationReport:
    """Filter, normalize, deduplicate, and split ``examples``."""
    if split_by not in {"example", "speaker", "conversation"}:
        raise ValueError("split_by must be example, speaker, or conversation.")
    report = PreparationReport()
    candidates: list[dict[str, object]] = []
    for example in examples:
        if unrestricted_only and not allows_unrestricted_checkpoint(example.license_tag):
            report.rejected.append(
                {"example_id": example.example_id, "reasons": ["restricted_license"]}
            )
            continue
        row, reasons = _measure(example, text_task=text_task, target_sample_rate=target_sample_rate)
        audio_reasons = ()
        if example.audio_path is not None:
            quality = inspect_audio(example.audio_path)
            audio_reasons = rejection_reasons(
                quality,
                min_duration_seconds=min_duration_seconds,
                max_duration_seconds=max_duration_seconds,
                max_clipping_fraction=max_clipping_fraction,
                max_silence_fraction=max_silence_fraction,
            )
            row["duration_seconds"] = quality.duration_seconds
            row["sample_rate"] = quality.sample_rate
            row["clipping_fraction"] = quality.clipping_fraction
            row["silence_fraction"] = quality.silence_fraction
        reasons = (*reasons, *audio_reasons)
        if reasons:
            report.rejected.append({"example_id": example.example_id, "reasons": list(reasons)})
            continue
        candidates.append(row)

    texts = [str(row["duplicate_key"]) for row in candidates]
    keep = set(kept_indices(texts, threshold=near_duplicate_threshold))
    survivors: list[dict[str, object]] = []
    for index, row in enumerate(candidates):
        if index not in keep:
            report.duplicate_ids.append(str(row["example_id"]))
            continue
        split_key = _split_key(row, split_by)
        row["split"] = assign_split(
            split_key,
            seed=seed,
            train_ratio=train_ratio,
            validation_ratio=validation_ratio,
        )
        survivors.append(row)
    report.kept = survivors
    return report


def _measure(
    example: ExampleRecord,
    *,
    text_task: TextTask,
    target_sample_rate: int | None,
) -> tuple[dict[str, object], tuple[str, ...]]:
    reasons: list[str] = []
    if example.kind == "translation":
        source = normalize_text(example.pair_source or "", TextTask.BRAIN).normalized
        target = normalize_text(example.pair_target or "", TextTask.BRAIN).normalized
        normalized = target
        duplicate_key = f"{source}\n{target}"
        pair_key = duplicate_key
    else:
        normalized_text = normalize_text(example.text, text_task)
        source = ""
        target = ""
        normalized = normalized_text.normalized
        duplicate_key = normalized
        pair_key = ""
    if example.audio_path is not None and target_sample_rate is not None:
        try:
            waveform, rate = load_mono_float(example.audio_path, target_sample_rate)
        except (OSError, RuntimeError, ValueError) as exc:
            reasons.append(f"resample_failed: {exc}")
        else:
            if rate != target_sample_rate or waveform.size == 0:
                reasons.append("resample_failed")
    row: dict[str, object] = {
        "example_id": example.example_id,
        "source_name": example.source_name,
        "license_tag": example.license_tag,
        "kind": example.kind,
        "text": example.text,
        "normalized_text": normalized,
        "audio_path": example.audio_path,
        "speaker_id": example.speaker_id,
        "conversation_id": example.conversation_id,
        "pair_source": source or example.pair_source,
        "pair_target": target or example.pair_target,
        "pair_key": pair_key,
        "duplicate_key": duplicate_key,
        "duration_seconds": None,
        "sample_rate": None,
        "clipping_fraction": None,
        "silence_fraction": None,
    }
    return row, tuple(reasons)


def _split_key(row: dict[str, object], split_by: str) -> str:
    if split_by == "speaker":
        speaker = row.get("speaker_id")
        if not speaker:
            raise ValueError(f"{row['example_id']} has no speaker_id for a speaker split.")
        return f"speaker:{speaker}"
    if split_by == "conversation":
        conversation = row.get("conversation_id")
        if not conversation:
            raise ValueError(
                f"{row['example_id']} has no conversation_id for a conversation split."
            )
        return f"conversation:{conversation}"
    return f"example:{row['example_id']}"
