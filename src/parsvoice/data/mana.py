"""Load the local Mana-TTS files saved for the first TTS experiments.

The official parquet part may be absent when Hugging Face rate-limits the
download. This loader reads the GitHub sample and the datasets-server subset
that were measured in ``DATASETS.md``. It does not download anything.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from parsvoice.data.records import ExampleRecord

MANA_REVISION = "698f7f7bfe7a8fc665e9c4c0ca9eea7e0d49f64f"
MANA_SPEAKER_ID = "mana-single"
MANA_LICENSE = "cc0"
MANA_SOURCE = "mana-tts"


def default_raw_root() -> Path:
    """Return ``datasets/raw/mana-tts`` under the repository root."""
    return _repo_root() / "datasets" / "raw" / "mana-tts"


def load_mana_examples(
    raw_root: str | Path | None = None,
    *,
    subset: str = "high",
    qualities: tuple[str, ...] = ("HIGH",),
) -> list[ExampleRecord]:
    """Return speech records from one local Mana-TTS subset.

    ``subset`` is ``sample`` for the GitHub overfit sample, ``high`` for the
    datasets-server pool, or ``all-local`` for both. ``qualities`` keeps only
    the named match-quality labels.
    """
    if subset not in {"sample", "high", "all-local"}:
        raise ValueError("subset must be sample, high, or all-local.")
    root = Path(raw_root) if raw_root is not None else default_raw_root()
    records: list[ExampleRecord] = []
    if subset in {"sample", "all-local"}:
        records.extend(_load_github_sample(root / "github-sample", qualities))
    if subset in {"high", "all-local"}:
        records.extend(_load_server_subset(root / f"datasets-server-{MANA_REVISION}", qualities))
    if not records:
        raise FileNotFoundError(f"No Mana-TTS records were found under {root} for subset {subset}.")
    return records


def _load_github_sample(sample_root: Path, qualities: tuple[str, ...]) -> list[ExampleRecord]:
    metadata = sample_root / "metadata.csv"
    wav_root = sample_root / "wav"
    if not metadata.is_file():
        raise FileNotFoundError(f"Missing Mana-TTS sample metadata: {metadata}")
    records: list[ExampleRecord] = []
    with metadata.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            quality = str(row["match quality"])
            if quality not in qualities:
                continue
            file_name = str(row["file name"])
            audio_path = _find_wav(wav_root, file_name)
            records.append(
                _record(
                    example_id=f"mana-sample-{Path(file_name).stem}",
                    text=str(row["transcript"]),
                    audio_path=audio_path,
                )
            )
    return records


def _load_server_subset(subset_root: Path, qualities: tuple[str, ...]) -> list[ExampleRecord]:
    manifest = subset_root / "manifest.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing Mana-TTS subset manifest: {manifest}")
    records: list[ExampleRecord] = []
    with manifest.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            quality = str(row["match_quality"])
            if quality not in qualities:
                continue
            audio_path = subset_root / str(row["wav_path"])
            if not audio_path.is_file():
                raise FileNotFoundError(f"Missing Mana-TTS WAV: {audio_path}")
            records.append(
                _record(
                    example_id=f"mana-high-{int(row['row_idx']):05d}",
                    text=str(row["transcript"]),
                    audio_path=audio_path,
                )
            )
    return records


def _record(*, example_id: str, text: str, audio_path: Path) -> ExampleRecord:
    return ExampleRecord(
        example_id=example_id,
        source_name=MANA_SOURCE,
        license_tag=MANA_LICENSE,
        kind="speech",
        text=text,
        audio_path=str(audio_path),
        speaker_id=MANA_SPEAKER_ID,
    )


def _find_wav(wav_root: Path, file_name: str) -> Path:
    direct = wav_root / file_name
    if direct.is_file():
        return direct
    matches = list(wav_root.rglob(file_name))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"Could not find {file_name} under {wav_root}")


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "src" / "parsvoice").is_dir():
            return parent
    raise FileNotFoundError("Could not find the ParsVoice repository root.")
