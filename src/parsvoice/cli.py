"""Command-line entry points for ParsVoice.

Phase 00 exposes only the environment diagnostic. Later phases add training
and inference commands without replacing this entry point.
"""

from __future__ import annotations

import argparse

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
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run a ParsVoice command and return a process exit code."""
    args = build_parser().parse_args(argv)
    if args.command == "doctor":
        return run_doctor()
    return 2
