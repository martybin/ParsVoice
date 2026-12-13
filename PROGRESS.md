# Progress

## Phase 00 — Project initialization

Status: implemented and tested on 2026-12-13. Waiting for approval before phase 01.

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
