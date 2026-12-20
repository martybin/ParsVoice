"""Tests for Mana-TTS loading, preparation, short training, and synthesis."""

from pathlib import Path

import numpy as np
import torch

from parsvoice.audio.config import load_named_audio_config
from parsvoice.audio.waveform import sample_tone, save_wav
from parsvoice.cli import build_parser, main
from parsvoice.data.mana import load_mana_examples
from parsvoice.data.tts_prepare import prepare_tts_subset
from parsvoice.tokenizers.tts import PAD, build_tts_tokenizer
from parsvoice.tts.checkpoint import load_checkpoint, save_checkpoint
from parsvoice.tts.hifigan.engine import train_hifigan
from parsvoice.tts.hifigan.model import HiFiGANGenerator, load_hifigan_mini_config
from parsvoice.tts.infer import synthesize_to_wav
from parsvoice.tts.tacotron2.engine import train_tacotron2
from parsvoice.tts.tacotron2.model import Tacotron2Mini, load_tacotron2_mini_config


def _write_sample_tree(root: Path) -> None:
    sample = root / "github-sample"
    wav_dir = sample / "wav"
    wav_dir.mkdir(parents=True)
    rows = ["file name,transcript,duration,match quality,hypothesis,CER,search type,ASRs"]
    for index, text in enumerate(("سلام دنیا", "امروز هوا خوب است", "کتاب را باز کن"), start=1):
        name = f"utt{index}.wav"
        tone = sample_tone(180 + index, 22050, 22050, amplitude=0.2)
        save_wav(wav_dir / name, tone, 22050)
        rows.append(f"{name},{text},1.0,HIGH,{text},0.0,1,['fixture']")
    (sample / "metadata.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_cli_registers_tts_commands() -> None:
    parser = build_parser()
    assert parser.parse_args(["prepare-tts", "--subset", "sample"]).command == "prepare-tts"
    train = parser.parse_args(
        ["train-hifigan", "--manifest", "m.jsonl", "--output", "out", "--steps", "2"]
    )
    assert train.steps == 2
    synth = parser.parse_args(
        [
            "synthesize",
            "--text",
            "سلام",
            "--tacotron",
            "t.pt",
            "--vocoder",
            "griffin-lim",
            "--output",
            "a.wav",
        ]
    )
    assert synth.vocoder == "griffin-lim"


def test_load_and_prepare_a_fixture_sample(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _write_sample_tree(raw)
    records = load_mana_examples(raw, subset="sample")
    assert len(records) == 3
    assert records[0].license_tag == "cc0"
    summary = prepare_tts_subset(subset="sample", output_dir=tmp_path / "processed", raw_root=raw)
    assert summary["count"] == 3
    assert summary["sample_rate"] == 22050
    manifest = tmp_path / "processed" / "manifest.jsonl"
    assert manifest.is_file()
    wavs = list((tmp_path / "processed" / "wav").glob("*.wav"))
    assert len(wavs) == 3


def test_short_hifigan_and_tacotron_runs_write_checkpoints(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _write_sample_tree(raw)
    prepare_tts_subset(subset="sample", output_dir=tmp_path / "processed", raw_root=raw)
    manifest = tmp_path / "processed" / "manifest.jsonl"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hifi = train_hifigan(
        manifest,
        tmp_path / "hifi",
        steps=2,
        batch_size=1,
        segment_frames=8,
        split="all",
        log_every=1,
        save_every=2,
        device=device,
    )
    taco = train_tacotron2(
        manifest,
        tmp_path / "taco",
        steps=2,
        batch_size=1,
        split="all",
        cache_dir=tmp_path / "cache",
        log_every=1,
        save_every=2,
        device=device,
    )
    assert Path(hifi.checkpoint).is_file()
    assert Path(taco.checkpoint).is_file()
    assert np.isfinite(hifi.last_generator_loss)
    assert np.isfinite(taco.last_loss)


def test_griffin_lim_synthesis_writes_a_wav(tmp_path: Path) -> None:
    audio = load_named_audio_config("tts")
    tokenizer = build_tts_tokenizer()
    taco_config = load_tacotron2_mini_config()
    hifi_config = load_hifigan_mini_config()
    tacotron = Tacotron2Mini(
        tokenizer.vocab_size, tokenizer.token_id(PAD), audio.n_mels, taco_config
    )
    generator = HiFiGANGenerator(audio.n_mels, audio.hop_length, hifi_config)
    taco_path = tmp_path / "taco.pt"
    hifi_path = tmp_path / "hifi.pt"
    save_checkpoint(taco_path, step=0, modules={"tacotron2": tacotron})
    save_checkpoint(hifi_path, step=0, modules={"generator": generator})
    loaded = Tacotron2Mini(
        tokenizer.vocab_size, tokenizer.token_id(PAD), audio.n_mels, taco_config
    )
    load_checkpoint(taco_path, {"tacotron2": loaded})
    output = tmp_path / "out.wav"
    report = synthesize_to_wav(
        "سلام",
        output,
        tacotron_checkpoint=taco_path,
        vocoder="griffin-lim",
        device="cpu",
    )
    assert output.is_file()
    assert report["num_samples"] > 0
    assert report["vocoder"] == "griffin-lim"


def test_prepare_tts_command_help() -> None:
    try:
        main(["prepare-tts", "--help"])
    except SystemExit as exc:
        assert exc.code == 0
    else:
        raise AssertionError("argparse help should exit.")
