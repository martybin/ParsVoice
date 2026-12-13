# Roadmap

ParsVoice is built one phase at a time. A phase is not started until the previous phase has been reviewed and explicitly approved. Status values below describe the repository, not claimed model quality.

| Phase | Name | Status |
| --- | --- | --- |
| 00 | Project initialization | Implemented, awaiting approval |
| 01 | Digital audio processing | Not started |
| 02 | Persian and English text processing | Not started |
| 03 | Dataset engineering | Not started |
| 04 | Mini TTS | Not started |
| 05 | Mini Tacotron 2 | Not started |
| 06 | Mini HiFi-GAN vocoder | Not started |
| 07 | Persian TTS training | Not started |
| 08 | Mini speech-to-text | Not started |
| 09 | Mini Conformer | Not started |
| 10 | Bilingual STT training | Not started |
| 11 | ParsVoice-Brain architecture | Not started |
| 12 | Language-model pretraining | Not started |
| 13 | Conversation and translation training | Not started |
| 14 | Conversational memory and intent management | Not started |
| 15 | Full model integration | Not started |
| 16 | Real-time voice interaction | Not started |
| 17 | Optimization | Not started |
| 18 | CLI, API, and web playground | Not started |
| 19 | Evaluation and open-source release | Not started |
| 20 | Unified audio language model research | Future research, not required for V1 |

## Phase 00 scope

- Inspect the existing repository and machine.
- Create a project-local virtual environment.
- Install the CUDA 13.2 PyTorch wheel without changing the NVIDIA driver.
- Add the minimum importable package.
- Add `python -m parsvoice doctor`.
- Record dataset license findings without downloading data.

## Rules that apply to every later phase

- Implement only the approved phase.
- Keep model code in PyTorch and train project models from random initialization.
- Do not silently substitute Whisper, a pretrained language model, or a pretrained vocoder.
- Do not download large datasets or start long training runs without approval.
- Report measurements from the run that produced them.
- Distinguish code that exists from behavior that has been trained and evaluated.
