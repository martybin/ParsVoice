"""Manifest files and dataset statistics.

A manifest is JSONL. Duration totals are sums of measured seconds. Character
counts are counts of Unicode code points in the normalized text. They are not
Brain-tokenizer piece counts.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from parsvoice.data.readers import read_jsonl, write_jsonl


def write_manifest(path: str | Path, rows: list[dict[str, object]]) -> None:
    """Write a manifest."""
    write_jsonl(path, rows)


def read_manifest(path: str | Path) -> tuple[list[dict[str, object]], tuple[object, ...]]:
    """Read a manifest and return rows plus any corrupt-line errors."""
    return read_jsonl(path)


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    """Summarize split counts, duration, licenses, and speakers."""
    split_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    speakers: set[str] = set()
    total_duration = 0.0
    character_count = 0
    for row in rows:
        split_counts[str(row.get("split", "unassigned"))] += 1
        license_counts[str(row.get("license_tag", "unknown"))] += 1
        speaker = row.get("speaker_id")
        if speaker:
            speakers.add(str(speaker))
        duration = row.get("duration_seconds")
        if isinstance(duration, (int, float)):
            total_duration += float(duration)
        text = row.get("normalized_text")
        if isinstance(text, str):
            character_count += len(text)
    count = len(rows)
    mean_duration = total_duration / count if count else 0.0
    return {
        "count": count,
        "total_duration_seconds": total_duration,
        "mean_duration_seconds": mean_duration,
        "character_count": character_count,
        "speaker_count": len(speakers),
        "split_counts": dict(sorted(split_counts.items())),
        "license_counts": dict(sorted(license_counts.items())),
    }
