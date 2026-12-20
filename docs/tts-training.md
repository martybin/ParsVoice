# Persian TTS training

Phase 07 trains Mini Tacotron 2 and Mini HiFi-GAN on a prepared Mana-TTS subset. The models start from random initialization. This document describes the commands. It does not claim that a finished run produces intelligible speech.

## Data

The local files live under `datasets/raw/mana-tts/`. They are not committed.

| Subset | Role |
| --- | --- |
| `sample` | GitHub overfit sample |
| `high` | Datasets-server `HIGH` clips, about 60 minutes |

Preparation keeps CC0 speech, normalizes text with the TTS policy, drops clips outside 0.5–12 seconds, resamples to 22.05 kHz, and writes `datasets/processed/tts/{subset}/manifest.jsonl`.

Mana-TTS is single-speaker, so the split key is the example id, not the speaker id.

## Training order

1. Prepare the sample and overfit both models on it.
2. Prepare the `HIGH` subset.
3. Train HiFi-GAN on ground-truth mel segments.
4. Train Tacotron 2 on text-mel pairs.
5. Synthesize held-out text and listen. Do not treat a falling loss as pronunciation quality.

HiFi-GAN sees ground-truth mels. Tacotron 2 predicts mels. The two runs stay independent until synthesis. Tacotron training includes guided attention so the alignment is encouraged to follow the text from left to right. Start a new output directory after that change; do not resume the earlier unguided sample checkpoints.

## Commands

From the repository root, with `.venv` active:

```bash
python -m parsvoice prepare-tts --subset sample
python -m parsvoice prepare-tts --subset high

python -m parsvoice train-hifigan \
  --manifest datasets/processed/tts/sample/manifest.jsonl \
  --output checkpoints/hifigan-sample \
  --steps 200 \
  --split all

python -m parsvoice train-tacotron2 \
  --manifest datasets/processed/tts/sample/manifest.jsonl \
  --output checkpoints/tacotron2-sample-guided \
  --steps 4000 \
  --split all

python -m parsvoice train-hifigan \
  --manifest datasets/processed/tts/high/manifest.jsonl \
  --output checkpoints/hifigan-high \
  --steps 2000

python -m parsvoice train-tacotron2 \
  --manifest datasets/processed/tts/high/manifest.jsonl \
  --output checkpoints/tacotron2-high \
  --steps 2000

python -m parsvoice evaluate-tacotron2 \
  --manifest datasets/processed/tts/high/manifest.jsonl \
  --checkpoint checkpoints/tacotron2-high/tacotron2_last.pt \
  --split validation

python -m parsvoice synthesize \
  --text "سلام، حالت چطور است؟" \
  --tacotron checkpoints/tacotron2-high/tacotron2_last.pt \
  --hifigan checkpoints/hifigan-high/hifigan_last.pt \
  --output outputs/tts/hello.wav \
  --alignment outputs/tts/hello-alignment.png
```

`--steps` is required. The numbers above are starting runs, not a measured recipe for natural speech. Resume with `--resume path/to/checkpoint.pt`.

Griffin-Lim remains available:

```bash
python -m parsvoice synthesize \
  --text "سلام، حالت چطور است؟" \
  --tacotron checkpoints/tacotron2-high/tacotron2_last.pt \
  --vocoder griffin-lim \
  --output outputs/tts/hello-griffin.wav
```

## Shapes

| Tensor | Shape |
| --- | --- |
| Token ids | `(batch, tokens)` |
| Tacotron mel | `(batch, frames, 80)` |
| HiFi-GAN mel | `(batch, 80, frames)` |
| Waveform segment | `(batch, frames * 256)` |

Tacotron generation stops at the gate or at 1200 frames. At hop 256 and 22.05 kHz, 1200 frames is about 13.9 seconds.

## What is not claimed

A checkpoint after these commands is trained only if the run actually finished. Listening tests, held-out intelligibility, and a comparison against Griffin-Lim still have to be measured after that run.
