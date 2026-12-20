# Progress

## Phase 00 — Project initialization

Status: implemented, tested, and approved when phase 01 was started.

No model has been trained. No dataset has been downloaded.

### Repository before this phase

The Git history contained one commit, `4b9f9b8` (`Initial commit`), on `main`, tracking `origin` at `git@github.com:martybin/ParsVoice.git`. The tracked files were `LICENSE` (MIT, copyright 2026 Marty) and a one-line `README.md`. That license file was left unchanged. Apache-2.0 remains a proposal.

### Environment that was already present

These values were read from the machine. The NVIDIA driver was not modified.

| Item | Measured value |
| --- | --- |
| OS | Ubuntu Linux, kernel `7.0.0-48-generic` |
| System Python | 3.14.4 at `/usr/bin/python3` |
| System PyTorch | Not installed |
| Project virtual environment at start | None |
| NVIDIA driver | 595.112.07 |
| `nvidia-smi` CUDA version | 13.2 |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU |
| `nvidia-smi` memory.total | 8151 MiB |
| Compute capability | 12.0 |
| `nvcc` | Not on `PATH` |
| FFmpeg | Not on `PATH` |
| Disk free before the project environment | `df -h` reported 75G available on `/` |
| RAM | `free -h` reported 30Gi total and about 17Gi available at the first inspection |

Other projects on this machine already contain PyTorch `2.15.0+cu132`. Those environments were not changed. A new environment was created at `.venv` with CPython 3.14.4.

### What was installed

`uv sync --extra dev` installed the project in editable mode and resolved Torch from `https://download.pytorch.org/whl/cu132`.

| Package | Installed version |
| --- | --- |
| parsvoice | 0.0.1, import path `src/parsvoice/__init__.py` |
| torch | 2.15.0+cu132 |
| torch CUDA | 13.2 |
| numpy | 2.5.5 |
| pytest | 9.2.0 |
| ruff | 0.17.7 |

`du -sh .venv` reported `5.3G`. Inside it, `torch` was `1.2G` and `nvidia` was `3.0G`. After installation, `df -h` reported 69G available and the doctor reported 68.53 GiB free of 273.95 GiB.

NumPy is a direct dependency because PyTorch 2.15 emits `Failed to initialize NumPy` on import when it is absent. That warning was observed once, before NumPy was installed, and did not appear in the final doctor run.

### Doctor result

Command:

```bash
.venv/bin/parsvoice doctor
```

```text
ParsVoice environment diagnostics
Python: 3.14.4 (/home/marty/Desktop/projects/ParsVoice/.venv/bin/python)
Virtual env: /home/marty/Desktop/projects/ParsVoice/.venv
PyTorch: 2.15.0+cu132
PyTorch CUDA: 13.2
CUDA available: yes
GPU: NVIDIA GeForce RTX 5070 Laptop GPU
GPU total memory: 7.53 GiB
Compute capability: 12.0
BF16 supported: yes
Float32 matmul: ok  shape=256x256  dtype=float32  elapsed=0.085 ms  peak_allocated=32.8 MiB  peak_reserved=34.0 MiB
BF16 matmul: ok  shape=256x256  dtype=bfloat16  elapsed=0.055 ms  peak_allocated=32.4 MiB  peak_reserved=34.0 MiB
RAM total: 30.19 GiB
RAM available: 13.41 GiB
Disk total: 273.95 GiB
Disk free: 68.53 GiB
FFmpeg: not found
NVIDIA driver: 595.112.07
nvidia-smi GPU: NVIDIA GeForce RTX 5070 Laptop GPU
nvidia-smi memory.total: 8151 MiB
Warnings:
- FFmpeg is not on PATH. Phase 00 does not install it. Later audio phases need it.
Status: ok
```

`python -m parsvoice doctor` also exited 0. In that process the float32 elapsed time was 0.074 ms and the BF16 elapsed time was 0.057 ms. RAM available was 13.32 GiB. Those figures move with the rest of the machine, so they are smoke-test observations, not a stable benchmark.

`nvidia-smi` still reported driver `595.112.07` after the doctor run.

The two memory totals are different counters. `nvidia-smi` reported 8151 MiB. PyTorch's `total_memory` is rendered as 7.53 GiB. Both are shown on purpose.

The three float32 matrices occupy `3 * 256 * 256 * 4 = 786,432` bytes. The reported 32.8 MiB peak is the process allocator high-water mark, including the CUDA context.

### Tests

```bash
.venv/bin/ruff check src tests
.venv/bin/python -m pytest
```

Ruff reported `All checks passed!`. The final pytest run reported `11 passed in 1.07s`.

### Files added for this phase

- `pyproject.toml`, `uv.lock`, `.python-version`, `.gitignore`
- `src/parsvoice/` with the package, CLI, and `utils/environment.py`
- `tests/test_package.py`, `tests/test_environment.py`
- `README.md`, `AGENTS.md`, `ROADMAP.md`, `DATASETS.md`, this file

Audio, text, model, dataset, and training packages were not created.

### Known limits

- FFmpeg is absent. Audio loading is not part of this phase.
- `nvcc` is absent. CUDA execution goes through the PyTorch wheel.
- The matmul elapsed times are one warmed kernel launch each.
- Float32 GEMM on this GPU may use TensorFloat-32. The probe checks finite values, not bitwise equality with a CPU reference.
- Dataset pages were read on 2026-12-13. No archive was downloaded, so upstream sizes were not verified locally.
- The code license is still MIT.

## Phase 01 — Digital audio processing

Status: implemented, tested, and approved when phase 02 was started.

No model has been trained. No dataset has been downloaded. The audio code was exercised on synthetic tones.

### Dependencies added

`uv add` installed these packages into `.venv`. A following import still reported `torch 2.15.0+cu132` and CUDA `13.2`.

| Package | Installed version |
| --- | --- |
| scipy | 1.18.1 |
| soundfile | 0.14.0 |
| matplotlib | 3.11.2 |
| pyyaml | 6.0.4 |

`libsndfile.so.1` was already on the system. FFmpeg is still absent. WAV read and write go through SoundFile.

### Tests

```bash
.venv/bin/ruff check src tests
.venv/bin/python -m pytest
```

Ruff reported `All checks passed!`. Pytest reported `41 passed in 1.90s`. That run includes the phase 00 tests.

### Measured reconstruction

A one-second cosine was analyzed and overlap-added with the shipped configs:

| Config | STFT shape | Max absolute error | RMS error |
| --- | --- | --- | --- |
| STT, 440 Hz | `(201, 101)` | `2.980232238769531e-07` | `8.041317300921946e-08` |
| TTS, 220 Hz | `(513, 87)` | `3.5762786865234375e-07` | `8.091954839528626e-08` |

Griffin-Lim, 32 iterations, TTS config, 220 Hz tone at amplitude 0.5, seed 0: the dominant-frequency helper returned `220.0` Hz. The peak absolute sample of the estimate was `0.5760387182235718`. The WAV written from that estimate reloaded at 22050 Hz.

A 7000 Hz tone of 11025 samples at 22050 Hz, resampled to 8000 Hz, produced 4000 samples. The RMS of the resampled signal divided by the RMS of the original was `0.004500862210988998`.

### Known limits

- Log-mel values are natural logs of power, not decibels, and they are not normalized per utterance.
- Griffin-Lim can match the frequency of a sine and still differ in phase and gain. It is not a speech vocoder and no listening claim is made beyond a playable WAV file.
- Uncentered STFT at the STT hop is not a reconstruction setting. PyTorch's inverse rejects that window envelope.
- FFmpeg is still absent, so formats other than WAV are not loaded.
- No real speech corpus has been passed through this front end.

## Phase 02 — Persian and English text processing

Status: implemented, tested, and approved when phase 03 was started.

No language model was trained. No dataset was downloaded. The Brain vocabulary targets were not fitted on an approved corpus.

### Dependency added

SentencePiece 0.2.3 was installed. A following import still reported `torch 2.15.0+cu132`.

### Tests

```bash
.venv/bin/ruff check src tests
.venv/bin/python -m pytest
```

Ruff on `src` and `tests` reported `All checks passed!`. The full pytest run reported `83 passed in 1.91s`.

### Vocabulary-size attempts on the fixture

`fit_vocabulary_sizes` was run on the unit-test fixture, not on Wikipedia or any approved corpus. SentencePiece rejected every planned size:

| Requested size | Fitted | Trainer message |
| --- | --- | --- |
| 4096 | no | `Vocabulary size too high (4096). Please set it to a value <= 235.` |
| 8192 | no | `Vocabulary size too high (8192). Please set it to a value <= 235.` |
| 16384 | no | `Vocabulary size too high (16384). Please set it to a value <= 235.` |

The limit 235 is the fixture's maximum piece count. It is not a measurement of Persian.

A separate fixture model with `vocab_size=80` and `hard_vocab_limit=False` did fit. Its metadata says `approved_training_corpus: false`. Round-trip, special-token, and unknown-character checks on that model passed inside the 83 tests.

### Known limits

- Jalali date reading does not validate the real calendar and does not convert Gregorian dates.
- `it's` is always expanded to `it is`.
- The colloquial map has six entries and is off unless requested.
- Grapheme-to-phoneme is not implemented.
- The 8192-piece Brain tokenizer does not exist yet.
- Character decoding does not apply CTC collapse.

## Phase 03 — Dataset engineering

Status: implemented, tested, and approved when phase 04 was started.

No upstream dataset was downloaded. No model was trained. The hour and token budgets in the project plan are still empty.

### Dependency added

PyArrow 26.0.1 was installed. A following import still reported `torch 2.15.0+cu132` and CUDA `13.2`.

### Tests

```bash
.venv/bin/ruff check src tests
.venv/bin/python -m pytest
```

Ruff reported `All checks passed!`. Pytest reported `95 passed in 2.57s`.

### Fixture measurement

The preparation test kept two synthetic 0.5 second tones. `summarize` reported `count` 2, `speaker_count` 2, and `total_duration_seconds` 1.0. A duplicate transcript was dropped. A 0.05 second file, a clipped file, and a `cc-by-nc-sa` row were rejected. A local HTTP server resumed a partial 24,000-byte payload and the SHA-256 matched. Those figures describe the fixture, not Mana-TTS or any other corpus.

### Known limits

- Pairwise near-duplicate search is quadratic and is not a large-corpus index.
- Character counts in the summary are not SentencePiece piece counts.
- The pipeline has not been run on a real speech corpus, so no corpus duration, speaker count, or corruption rate is known.
- Download approval is still required before fetching any source listed in `DATASETS.md`.

## Phase 04 — Mini TTS

Status: implemented, tested, and approved when phase 05 was started.

The model was not trained on real speech. The 32 pairs are synthetic sines with Persian grapheme labels.

### Measured overfit

Device: CUDA. Vocabulary size 128. Mel frames for a 0.3 s tone: 26. Mel bins: 80. Trainable parameters: 258,321.

| Quantity | Value |
| --- | --- |
| Optimizer steps | 80 |
| Batch size | 8 |
| Train loss, first step | 10.881721496582031 |
| Train loss, last step | 1.60770845413208 |
| Train-set loss before updates | 10.682796478271484 |
| Held-out synthetic loss after updates | 2.2015647888183594 |
| Training time | 1.9100194629999123 s |

The last training loss was about 0.148 of the first. The four held-out items are other sines from the same generator, so their lower loss is not a speech evaluation.

### Tests

```bash
.venv/bin/ruff check src tests
.venv/bin/python -m pytest -p no:warnings --tb=no
```

Ruff reported `All checks passed!`. Pytest reported `97 passed in 5.28s`.

### Known limits

- No Mana-TTS or other real recording was used.
- Griffin-Lim from a mel pseudo-inverse is not a neural vocoder.
- A falling loss on sine targets does not show intelligible Persian speech.
- Dropout is 0 in this configuration so the memorization check is easier.

## Phase 05 — Mini Tacotron 2

Status: implemented, tested, and approved when phase 06 was started.

The network was not trained on real speech. No corpus was downloaded.

### Measured model and smoke training

Device: CUDA. Trainable parameters of the configured compact model: 4,715,777. Encoder output dimension: 256. Synthetic mel shape for a 0.2 s tone: `(18, 80)`.

Four Adam steps, batch size 2, learning rate 0.001, took 0.8835754420001649 seconds. The losses were:

| Step | Loss |
| --- | --- |
| 1 | 218.98471069335938 |
| 2 | 217.63819885253906 |
| 3 | 214.32032775878906 |
| 4 | 211.03350830078125 |

This is a finite-loss check on sine targets. It is not a speech result.

### Tests

```bash
.venv/bin/ruff check src tests
.venv/bin/python -m pytest -p no:warnings --tb=no
```

Ruff reported `All checks passed!`. Pytest reported `101 passed in 5.63s`.

### Known limits

- Widths are smaller than Shen et al. 2018. The list is in `docs/tacotron2-mini.md`.
- The paper's WaveNet vocoder is not implemented.
- Prenet dropout remains active at inference, so two generations from the same tokens are not identical when prenet dropout is 0.5.
- No real-speech checkpoint exists.

## Phase 06 — Mini HiFi-GAN

Status: implemented, tested, and approved when phase 07 was started.

The vocoder was not trained on a speech corpus. The smoke step used a synthetic sine and its own log-mel.

### Measured model and one training step

Device: CUDA. Upsample product 256, equal to the TTS hop. An 8-frame segment had waveform length 2048 and mel shape `(80, 8)`.

| Module | Trainable parameters |
| --- | --- |
| Generator | 251,298 |
| Multi-period discriminator | 265,890 |
| Multi-scale discriminator | 142,518 |

The discriminators are training-only. One GAN step reported:

| Term | Value |
| --- | --- |
| Discriminator loss | 8.090246200561523 |
| Generator loss | 195.75608825683594 |
| Adversarial term | 8.031925201416016 |
| Feature matching | 2.473317861557007 |
| Mel reconstruction | 4.061722755432129 |
| Output length | 2048 |

Peak allocated GPU memory was 53,590,528 bytes. Peak reserved GPU memory was 54,525,952 bytes.

### Tests

```bash
.venv/bin/ruff check src tests
.venv/bin/python -m pytest -p no:warnings --tb=no
```

Ruff reported `All checks passed!`. Pytest reported `106 passed in 6.94s`.

### Known limits

- Channel counts are smaller than HiFi-GAN V1. See `docs/hifigan-mini.md`.
- One step on a sine does not show speech quality.
- The extra STFT frame from centered analysis is dropped so the segment stays aligned.
- Predicted Tacotron mel spectrograms were not used as vocoder input.

## Phase 07 — Persian TTS training

Status: code implemented and tested on 2026-12-20. The models were not trained on speech in this step. The maintainer will run the training commands.

### Prepared manifests

Commands:

```bash
.venv/bin/python -m parsvoice prepare-tts --subset sample
.venv/bin/python -m parsvoice prepare-tts --subset high
```

| Subset | Kept clips | Duration seconds | Train / validation / test | Rejected |
| --- | --- | --- | --- | --- |
| GitHub `HIGH` sample | 36 | 161.62099773242628 | 27 / 5 / 4 | 0 |
| Datasets-server `HIGH` | 778 | 3604.589841269842 | 635 / 63 / 80 | 0 |

Both manifests are 22.05 kHz, CC0, and single-speaker. Duplicate removal dropped 0 rows. These figures describe the prepared local files.

### Tests

```bash
.venv/bin/ruff check src tests
.venv/bin/python -m pytest -p no:warnings --tb=no
```

Ruff reported `All checks passed!`. Pytest reported `111 passed in 7.80s`.

The new tests prepare a three-clip fixture, run two HiFi-GAN steps and two Tacotron 2 steps, and write a Griffin-Lim WAV from untrained weights. That is a command check, not a speech result.

### Sample overfit observation

The maintainer trained the unguided sample Tacotron run through step 14200. Teacher-forced loss fell, but generation on the 36 training clips still hit the 1200-frame cap on 10 to 14 clips, and the alignment was not diagonal. Guided attention was then added. That change has been tested, not yet retrained.

### Guided-attention tests

```bash
.venv/bin/ruff check src tests
.venv/bin/python -m pytest -p no:warnings --tb=no
```

Ruff reported `All checks passed!`. Pytest reported `112 passed in 10.29s`.

### Known limits

- Official Mana-TTS parquet was not used. The prepared `HIGH` pool comes from the datasets-server subset.
- No real-speech checkpoint exists yet.
- A falling training loss will not be treated as pronunciation quality.
- Listening evaluation has not been run.
- The guided-attention sample run has not been started.
