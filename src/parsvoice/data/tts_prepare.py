"""Prepare a local Mana-TTS subset for acoustic-model and vocoder training.

Each kept clip is resampled to the TTS rate and written as a new WAV. The
manifest stores that processed path so later training does not resample on
every epoch. Rejected rows stay in a sidecar report.
"""

from __future__ import annotations

import json
from pathlib import Path

from parsvoice.audio.config import load_named_audio_config
from parsvoice.audio.waveform import save_wav
from parsvoice.data.audio_qc import load_mono_float
from parsvoice.data.mana import load_mana_examples
from parsvoice.data.manifests import summarize, write_manifest
from parsvoice.data.prepare import prepare_examples
from parsvoice.data.records import ExampleRecord
from parsvoice.text.normalize import TextTask


def prepare_tts_subset(
    *,
    subset: str,
    output_dir: str | Path,
    raw_root: str | Path | None = None,
    qualities: tuple[str, ...] = ("HIGH",),
    seed: int = 13,
    min_duration_seconds: float = 0.5,
    max_duration_seconds: float = 12.0,
    max_clipping_fraction: float = 0.01,
    max_silence_fraction: float = 0.6,
) -> dict[str, object]:
    """Filter, resample, split, and write one TTS manifest."""
    audio = load_named_audio_config("tts")
    examples = load_mana_examples(raw_root, subset=subset, qualities=qualities)
    report = prepare_examples(
        examples,
        text_task=TextTask.TTS,
        seed=seed,
        split_by="example",
        min_duration_seconds=min_duration_seconds,
        max_duration_seconds=max_duration_seconds,
        max_clipping_fraction=max_clipping_fraction,
        max_silence_fraction=max_silence_fraction,
        unrestricted_only=True,
        target_sample_rate=audio.sample_rate,
    )
    destination = Path(output_dir)
    wav_dir = destination / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    kept: list[dict[str, object]] = []
    for row in report.kept:
        source = row.get("audio_path")
        if not isinstance(source, str):
            raise ValueError(f"{row['example_id']} has no audio_path.")
        waveform, sample_rate = load_mono_float(source, audio.sample_rate)
        processed = wav_dir / f"{row['example_id']}.wav"
        save_wav(processed, waveform, sample_rate)
        updated = dict(row)
        updated["audio_path"] = str(processed)
        updated["sample_rate"] = sample_rate
        updated["duration_seconds"] = float(waveform.shape[0] / sample_rate)
        kept.append(updated)
    write_manifest(destination / "manifest.jsonl", kept)
    summary = summarize(kept)
    summary["subset"] = subset
    summary["qualities"] = list(qualities)
    summary["rejected"] = len(report.rejected)
    summary["duplicates"] = len(report.duplicate_ids)
    summary["sample_rate"] = audio.sample_rate
    (destination / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (destination / "rejected.json").write_text(
        json.dumps(
            {"rejected": report.rejected, "duplicate_ids": report.duplicate_ids},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return summary


def default_tts_output(subset: str) -> Path:
    """Return the processed directory for one prepared subset."""
    from parsvoice.data.mana import _repo_root

    return _repo_root() / "datasets" / "processed" / "tts" / subset


def examples_from_manifest(path: str | Path) -> list[ExampleRecord]:
    """Rebuild speech records from a prepared manifest. Used by tests."""
    from parsvoice.data.manifests import read_manifest

    rows, errors = read_manifest(path)
    if errors:
        raise ValueError(f"Manifest has corrupt lines: {errors}")
    records: list[ExampleRecord] = []
    for row in rows:
        records.append(
            ExampleRecord(
                example_id=str(row["example_id"]),
                source_name=str(row["source_name"]),
                license_tag=str(row["license_tag"]),
                kind="speech",
                text=str(row.get("normalized_text") or row.get("text") or ""),
                audio_path=str(row["audio_path"]),
                speaker_id=str(row["speaker_id"]) if row.get("speaker_id") else None,
            )
        )
    return records
