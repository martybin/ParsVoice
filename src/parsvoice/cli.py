"""Command-line entry points for ParsVoice.

Phase 00 exposes the environment diagnostic. Phase 07 adds TTS preparation,
training, and inference commands without replacing that entry point.
"""

from __future__ import annotations

import argparse
import json

import torch

from parsvoice.audio.config import load_named_audio_config
from parsvoice.data.tts_prepare import default_tts_output, prepare_tts_subset
from parsvoice.tokenizers.tts import PAD, build_tts_tokenizer
from parsvoice.tts.checkpoint import load_checkpoint
from parsvoice.tts.hifigan.engine import train_hifigan
from parsvoice.tts.infer import synthesize_to_wav
from parsvoice.tts.tacotron2.engine import evaluate_tacotron2, train_tacotron2
from parsvoice.tts.tacotron2.model import Tacotron2Mini, load_tacotron2_mini_config
from parsvoice.utils.environment import run_doctor


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="parsvoice",
        description="Persian-English conversational speech AI from scratch.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser(
        "doctor",
        help="Report Python, PyTorch, CUDA, memory, disk, and FFmpeg status.",
    )
    prepare = subparsers.add_parser(
        "prepare-tts",
        help="Prepare a local Mana-TTS subset for TTS training.",
    )
    prepare.add_argument("--subset", choices=("sample", "high"), default="high")
    prepare.add_argument("--output", default=None)
    train_hifi = subparsers.add_parser("train-hifigan", help="Train Mini HiFi-GAN on a manifest.")
    _add_train_arguments(train_hifi)
    train_hifi.add_argument("--segment-frames", type=int, default=32)
    train_taco = subparsers.add_parser(
        "train-tacotron2", help="Train Mini Tacotron 2 on a manifest."
    )
    _add_train_arguments(train_taco)
    train_taco.add_argument("--cache-dir", default="datasets/processed/tts/mel-cache")
    train_taco.add_argument("--bucket-width", type=int, default=40)
    evaluate = subparsers.add_parser(
        "evaluate-tacotron2",
        help="Measure teacher-forced Tacotron 2 loss on one split.",
    )
    evaluate.add_argument("--manifest", required=True)
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--split", default="validation")
    evaluate.add_argument("--cache-dir", default="datasets/processed/tts/mel-cache")
    synth = subparsers.add_parser("synthesize", help="Write a WAV from Persian text.")
    synth.add_argument("--text", required=True)
    synth.add_argument("--tacotron", required=True)
    synth.add_argument("--hifigan", default=None)
    synth.add_argument("--vocoder", choices=("hifigan", "griffin-lim"), default="hifigan")
    synth.add_argument("--output", required=True)
    synth.add_argument("--alignment", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run a ParsVoice command and return a process exit code."""
    args = build_parser().parse_args(argv)
    if args.command == "doctor":
        return run_doctor()
    if args.command == "prepare-tts":
        output = args.output or str(default_tts_output(args.subset))
        summary = prepare_tts_subset(subset=args.subset, output_dir=output)
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.command == "train-hifigan":
        result = train_hifigan(
            args.manifest,
            args.output,
            steps=args.steps,
            batch_size=args.batch_size,
            segment_frames=args.segment_frames,
            split=args.split,
            resume=args.resume,
            device=args.device,
        )
        print(json.dumps(result.__dict__, indent=2, sort_keys=True))
        return 0
    if args.command == "train-tacotron2":
        result = train_tacotron2(
            args.manifest,
            args.output,
            steps=args.steps,
            batch_size=args.batch_size,
            bucket_width=args.bucket_width,
            split=args.split,
            cache_dir=args.cache_dir,
            resume=args.resume,
            device=args.device,
        )
        print(json.dumps(result.__dict__, indent=2, sort_keys=True))
        return 0
    if args.command == "evaluate-tacotron2":
        audio = load_named_audio_config("tts")
        tokenizer = build_tts_tokenizer()
        config = load_tacotron2_mini_config()
        model = Tacotron2Mini(tokenizer.vocab_size, tokenizer.token_id(PAD), audio.n_mels, config)
        load_checkpoint(args.checkpoint, {"tacotron2": model})
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        loss = evaluate_tacotron2(
            model,
            args.manifest,
            split=args.split,
            cache_dir=args.cache_dir,
            device=device,
        )
        print(json.dumps({"split": args.split, "loss": loss}, indent=2))
        return 0
    if args.command == "synthesize":
        report = synthesize_to_wav(
            args.text,
            args.output,
            tacotron_checkpoint=args.tacotron,
            hifigan_checkpoint=args.hifigan,
            vocoder=args.vocoder,
            alignment_path=args.alignment,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    return 2


def _add_train_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--split", default="train")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--device", default=None)
