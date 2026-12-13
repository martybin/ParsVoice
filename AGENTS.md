# Instructions for coding agents

These rules apply to every phase of ParsVoice. They override a request to skip ahead, invent results, or replace the local GPU stack.

## Project

ParsVoice is a small offline Persian-English speech system. The code is Python and PyTorch. Models that belong to ParsVoice are defined in this repository and trained from random initialization.

The goal is a measurable system, not parity with commercial speech or language products.

## Language

- Explain the work to the maintainer in Persian.
- Write source code, names, docstrings, commit messages, and repository documents in English.
- For each important algorithm, explain the problem, the mathematics, the mechanism, inputs and outputs, tensor shapes, complexity where it matters, why it was chosen, alternatives, and common mistakes.

## How to work

- Inspect the repository before editing it.
- Implement one phase at a time, in small testable steps.
- Do not create empty modules for later phases.
- At the end of a phase, update `ROADMAP.md` and `PROGRESS.md`, report actual commands and results, and stop.
- Do not start the next phase without explicit approval.
- Commit each coherent change separately as soon as it is made. Do not batch unrelated files into one commit.
- Do not push, publish a package, or upload weights unless the maintainer asks.

## From-scratch models

Allowed building blocks include `torch.nn`, `torch.nn.functional`, `torch.optim`, `torch.utils.data`, `torch.fft`, NumPy, SciPy, Librosa, and SoundFile. Standard libraries may handle tokenization utilities, dataset I/O, metrics, and visualization.

Do not use a pretrained language model as ParsVoice-Brain, pretrained Whisper weights as ParsVoice-STT, or a pretrained speech engine as ParsVoice-TTS. A pretrained model may appear only as a clearly labeled optional baseline, and it must not be loaded in place of a project checkpoint.

## Evidence

Never invent training results, dataset statistics, GPU memory, durations, metrics, audio, or benchmarks. Separate these states in writing:

- implemented
- tested
- trained
- evaluated on held-out data

A model that memorizes its training sentences has not been shown to generalize. Do not treat an uncalibrated score as certainty.

## This machine

- Development uses the project virtual environment at `.venv`.
- Do not uninstall or replace the NVIDIA driver, the system CUDA installation, or PyTorch in any other project.
- The phase 00 PyTorch build is the CUDA 13.2 wheel `2.15.0+cu132`. Do not replace it with a default PyPI CPU wheel.
- Do not download large datasets or start a long training job without approval.
- Add a dependency only when the current phase uses it.
- Do not commit `.venv`, datasets, checkpoints, caches, personal recordings, or secrets.

## License

`LICENSE` is MIT. Apache-2.0 was proposed and is not in force. Do not change the license without approval.

Dataset terms in `DATASETS.md` are independent of the code license. Non-commercial or ShareAlike data must not be trained into a checkpoint that is described as unrestricted.

## Phase report

After a development step, report:

1. Phase and step
2. Learning objectives
3. Theory in Persian
4. Architecture and data flow
5. Tensor shapes
6. Implementation plan
7. What was implemented
8. Code explanation in Persian
9. Test commands
10. Actual results
11. Limitations
12. Completion checklist
13. The Git commits created for that step, each limited to one coherent change
14. The next proposed step

Then wait.
