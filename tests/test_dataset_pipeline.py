"""Integration tests for preparation, manifests, datasets, and batching."""

from dataclasses import replace

import numpy as np
import torch

from parsvoice.audio.config import load_named_audio_config
from parsvoice.audio.waveform import sample_tone, save_wav
from parsvoice.data.cache import MelFeatureCache
from parsvoice.data.collate import collate_speech, collate_tokens, length_batches
from parsvoice.data.datasets import SpeechManifestDataset, TextPairDataset
from parsvoice.data.manifests import read_manifest, summarize, write_manifest
from parsvoice.data.prepare import prepare_examples
from parsvoice.data.records import ExampleRecord, allows_unrestricted_checkpoint
from parsvoice.text.normalize import TextTask


def _tone(path, seconds: float, amplitude: float = 0.2) -> None:
    samples = int(seconds * 16000)
    save_wav(path, sample_tone(440, 16000, samples, amplitude=amplitude), 16000)


def test_prepare_filters_splits_and_writes_a_manifest(tmp_path) -> None:
    good_a = tmp_path / "a.wav"
    good_b = tmp_path / "b.wav"
    copy_a = tmp_path / "a-copy.wav"
    short = tmp_path / "short.wav"
    clipped = tmp_path / "clip.wav"
    _tone(good_a, 0.5)
    _tone(good_b, 0.5)
    _tone(copy_a, 0.5)
    _tone(short, 0.05)
    save_wav(clipped, np.ones(8000, dtype=np.float32), 16000)
    examples = [
        ExampleRecord(
            "a",
            "fixture",
            "cc0",
            "speech",
            text="سلام خوبی",
            audio_path=str(good_a),
            speaker_id="s1",
        ),
        ExampleRecord(
            "b",
            "fixture",
            "cc-by",
            "speech",
            text="درود بر تو",
            audio_path=str(good_b),
            speaker_id="s2",
        ),
        ExampleRecord(
            "a2",
            "fixture",
            "cc0",
            "speech",
            text="سلام خوبی",
            audio_path=str(copy_a),
            speaker_id="s1",
        ),
        ExampleRecord(
            "short",
            "fixture",
            "cc0",
            "speech",
            text="کوتاه",
            audio_path=str(short),
            speaker_id="s3",
        ),
        ExampleRecord(
            "clip",
            "fixture",
            "cc0",
            "speech",
            text="بریده",
            audio_path=str(clipped),
            speaker_id="s4",
        ),
        ExampleRecord(
            "secret",
            "talkfa",
            "cc-by-nc-sa",
            "speech",
            text="پژوهشی",
            audio_path=str(good_a),
            speaker_id="s9",
        ),
    ]
    report = prepare_examples(
        examples,
        text_task=TextTask.STT,
        seed=3,
        split_by="speaker",
        min_duration_seconds=0.2,
        max_duration_seconds=2.0,
        max_clipping_fraction=0.01,
        max_silence_fraction=0.9,
        near_duplicate_threshold=0.95,
        unrestricted_only=True,
    )
    kept_ids = {row["example_id"] for row in report.kept}
    assert kept_ids == {"a", "b"}
    assert "a2" in report.duplicate_ids
    rejected = {item["example_id"]: item["reasons"] for item in report.rejected}
    assert "restricted_license" in rejected["secret"]
    assert "too_short" in rejected["short"]
    assert "clipped" in rejected["clip"]
    by_speaker: dict[str, set[str]] = {}
    for row in report.kept:
        by_speaker.setdefault(str(row["speaker_id"]), set()).add(str(row["split"]))
    assert all(len(splits) == 1 for splits in by_speaker.values())
    manifest = tmp_path / "manifest.jsonl"
    write_manifest(manifest, report.kept)
    loaded, errors = read_manifest(manifest)
    assert errors == ()
    stats = summarize(loaded)
    assert stats["count"] == 2
    assert stats["speaker_count"] == 2
    assert float(stats["total_duration_seconds"]) == 1.0
    assert allows_unrestricted_checkpoint("cc-by-nc-sa") is False


def test_conversation_and_translation_preparation() -> None:
    conversations = [
        ExampleRecord(
            "c1-a",
            "authored",
            "project-authored",
            "conversation",
            text="سلام",
            conversation_id="c1",
        ),
        ExampleRecord(
            "c1-b",
            "authored",
            "project-authored",
            "conversation",
            text="خوبی",
            conversation_id="c1",
        ),
    ]
    prepared = prepare_examples(
        conversations, text_task=TextTask.BRAIN, split_by="conversation", seed=1
    )
    assert {row["split"] for row in prepared.kept} == {prepared.kept[0]["split"]}
    pairs = [
        ExampleRecord(
            "p1", "tatoeba", "cc-by-2.0", "translation", pair_source="Hello", pair_target="سلام"
        ),
        ExampleRecord(
            "p2", "tatoeba", "cc-by-2.0", "translation", pair_source="Hello", pair_target="سلام"
        ),
        ExampleRecord(
            "p3", "tatoeba", "cc-by-2.0", "translation", pair_source="Thanks", pair_target="ممنون"
        ),
    ]
    pair_report = prepare_examples(pairs, text_task=TextTask.BRAIN, split_by="example", seed=1)
    assert [row["example_id"] for row in pair_report.kept] == ["p1", "p3"]
    assert pair_report.duplicate_ids == ["p2"]


def test_dataset_collate_buckets_and_mel_cache(tmp_path) -> None:
    path = tmp_path / "tone.wav"
    _tone(path, 0.2)
    rows = [
        {
            "example_id": "a",
            "normalized_text": "سلام",
            "audio_path": str(path),
            "pair_source": "Hi",
            "pair_target": "سلام",
        }
    ]
    config = load_named_audio_config("stt")
    cache = MelFeatureCache(tmp_path / "cache")
    dataset = SpeechManifestDataset(
        rows,
        target_sample_rate=16000,
        audio_config=config,
        feature_cache=cache,
    )
    first = dataset[0]
    second = dataset[0]
    assert isinstance(first["waveform"], torch.Tensor)
    assert first["waveform"].shape[0] == 3200
    assert isinstance(first["mel"], torch.Tensor)
    assert first["mel"].shape[0] == 80
    assert torch.equal(first["mel"], second["mel"])
    changed = replace(config, hop_length=320)
    other, hit = cache.load_or_compute(first["waveform"].numpy(), 16000, changed)
    assert hit is False
    assert other.shape != first["mel"].shape
    collated = collate_speech(
        [
            first,
            {
                "example_id": "b",
                "normalized_text": "درود",
                "waveform": torch.zeros(10),
                "mel": torch.zeros(80, 2),
            },
        ]
    )
    assert collated["waveform"].shape == (2, 3200)
    assert collated["waveform_lengths"].tolist() == [3200, 10]
    assert collated["mel"].shape[0] == 2
    assert collated["mel"].shape[1] == 80
    pairs = TextPairDataset(
        rows, encode_source=lambda text: [ord(ch) for ch in text], encode_target=lambda text: [1, 2]
    )
    tokens = collate_tokens([pairs[0], {"source_ids": [9], "target_ids": [4, 5, 6]}], pad_id=0)
    assert tokens["source_ids"].shape == (2, 2)
    assert tokens["target_lengths"].tolist() == [2, 3]
    assert length_batches([10, 12, 500], batch_size=8, width=100) == [[0, 1], [2]]
