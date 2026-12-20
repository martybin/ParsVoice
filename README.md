# ParsVoice

Persian-English conversational speech AI, implemented and trained from scratch with Python and PyTorch.

Version 0.0.1 contains the project skeleton, an environment diagnostic, the audio front end, the text normalizers and tokenizers, the dataset pipeline, an educational Mini TTS, a compact Tacotron 2, a compact HiFi-GAN, and local TTS training commands. A Mana-TTS subset is prepared on disk. No acoustic model or vocoder has been trained on real speech yet.

## Status

| Area | State |
| --- | --- |
| Package layout and `python -m parsvoice doctor` | Implemented in phase 00 |
| Waveforms, STFT, log-mel, Griffin-Lim | Implemented in phase 01 |
| Persian and English normalization, three tokenizers | Implemented in phase 02 |
| Dataset manifests, splits, and feature cache | Implemented in phase 03 |
| Educational Mini TTS | Implemented in phase 04, synthetic overfit only |
| Compact Tacotron 2 | Implemented in phase 05, not trained on speech |
| Compact HiFi-GAN | Implemented in phase 06, smoke-tested on synthetic audio |
| Persian TTS training commands | Implemented in phase 07, not trained yet |
| STT and Brain | Not started |
| Real-speech checkpoints | None |
| Datasets downloaded | Local Mana-TTS sample and HIGH subset |

Measured results belong in [PROGRESS.md](PROGRESS.md). Audio conventions belong in [docs/audio.md](docs/audio.md). Text conventions belong in [docs/text.md](docs/text.md). Dataset preparation belongs in [docs/datasets.md](docs/datasets.md). The Mini TTS notes are in [docs/mini-tts.md](docs/mini-tts.md). The Tacotron 2 differences are in [docs/tacotron2-mini.md](docs/tacotron2-mini.md). The HiFi-GAN notes are in [docs/hifigan-mini.md](docs/hifigan-mini.md). The local TTS training commands are in [docs/tts-training.md](docs/tts-training.md). Planned phases are listed in [ROADMAP.md](ROADMAP.md). Dataset sources and license limits are listed in [DATASETS.md](DATASETS.md).

## Target system

The finished V1 system is intended to run offline on a consumer NVIDIA GPU and to:

- recognize simple Persian and English speech with a model trained for this project
- generate short Persian replies and simple English-to-Persian translations with a small language model trained from random initialization
- synthesize Persian speech with models trained for this project

External pretrained models may later be used only as labeled baselines. They must not silently replace ParsVoice weights.

## Development environment

Phase 00 was set up for:

- Ubuntu Linux
- Python 3.14
- PyTorch 2.15 from the CUDA 13.2 wheel index
- an 8 GB NVIDIA laptop GPU

Do not replace the system NVIDIA driver, the system CUDA installation, or PyTorch environments that belong to other projects. This repository uses its own `.venv`.

Torch is pinned to the CUDA 13.2 index in `pyproject.toml`:

```text
https://download.pytorch.org/whl/cu132
```

Installing `torch` from the default PyPI index can select a different build. Use the commands below.

## Installation

```bash
uv venv --python 3.14 .venv
source .venv/bin/activate
uv sync --extra dev
python -m parsvoice doctor
python -m pytest
```

The console script `parsvoice doctor` calls the same diagnostic.

## License

The repository currently contains the MIT License. Apache-2.0 has been proposed and has not been adopted. Do not relicense the project without maintainer approval.

Dataset licenses are separate from the source-code license. See [DATASETS.md](DATASETS.md).
