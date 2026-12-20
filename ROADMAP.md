# Roadmap

ParsVoice is built one phase at a time. A phase is not started until the previous phase has been reviewed and explicitly approved. Status values below describe the repository, not claimed model quality.

| Phase | Name | Status |
| --- | --- | --- |
| 00 | Project initialization | Approved |
| 01 | Digital audio processing | Approved |
| 02 | Persian and English text processing | Approved |
| 03 | Dataset engineering | Approved |
| 04 | Mini TTS | Approved |
| 05 | Mini Tacotron 2 | Approved |
| 06 | Mini HiFi-GAN vocoder | Approved |
| 07 | Persian TTS training | Implemented, not trained |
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

## Phase 01 scope

- Separate STT and TTS audio configurations.
- Load and save mono WAV, quantize 16-bit PCM, normalize peaks, and resample.
- Compare an educational DFT with the FFT, including aliasing and Nyquist tones.
- Implement a periodic Hann STFT and overlap-add inverse.
- Implement Slaney and HTK mel scales, with Slaney log-mel features as the project default.
- Reconstruct a magnitude spectrogram with Griffin-Lim and write a playable WAV.
- Save waveform and spectrogram figures.
- Document the window, padding, mel, logarithm, and normalization choices in `docs/audio.md`.

## Phase 02 scope

- Normalize Persian and English text while keeping the original string.
- Cover digits, numbers, currency, Jalali dates, clock times, abbreviations, contractions, and an optional colloquial map.
- Add a bilingual character tokenizer with a CTC blank that is not the pad token.
- Add a Persian grapheme tokenizer with PAD, BOS, EOS, and UNK.
- Add a SentencePiece BPE trainer with the Brain special tokens.
- Record 4096, 8192, and 16384 as planned vocabulary sizes without fitting them on an approved corpus.
- Document why the three tokenizers differ in `docs/text.md`.

## Phase 03 scope

- Add resumable downloads, JSONL and Parquet reads, and schema inspection.
- Validate audio, reject corrupt files, and filter duration, clipping, and silence.
- Resample audio and normalize text with the phase 01 and phase 02 code.
- Remove exact and near duplicates, including repeated translation pairs.
- Split deterministically by example, speaker, or conversation, and report leakage.
- Write manifests and summary counts.
- Serve speech and text pairs through PyTorch datasets with padded, bucketed batches.
- Cache log-mel features by audio configuration.
- Keep non-commercial and ShareAlike licenses out of an unrestricted manifest.
- Do not download the upstream corpora. Their budgets remain unfilled.

## Phase 04 scope

- Implement a small embedding, bidirectional LSTM encoder, Bahdanau attention, and GRU decoder.
- Train with teacher forcing, a masked mel L1 loss, and a stop-token loss.
- Generate mel frames autoregressively without ground-truth mels.
- Invert the log-mel approximately and run Griffin-Lim to write a WAV.
- Save an attention heatmap.
- Overfit 32 synthetic text-mel pairs and report the measured losses.
- Do not download real speech and do not claim pronunciation quality.

## Phase 05 scope

- Implement Tacotron 2 from scratch: embedding, convolutional encoder, bidirectional LSTM, location-sensitive attention, attention RNN, prenet, decoder RNN, mel and gate projections, and postnet.
- Use teacher forcing, a stop condition, and a maximum decoder step count.
- Optimize masked mel, postnet, and gate losses.
- Keep the widths configurable and smaller than the paper so they fit an 8 GB GPU.
- Save an attention image from a short training run.
- Document every difference from Shen et al. 2018.
- Do not download a speech corpus or start a long training job.

## Phase 06 scope

- Implement a HiFi-GAN generator whose upsample product equals the TTS hop of 256.
- Implement multi-period and multi-scale discriminators.
- Implement least-squares adversarial, feature-matching, and mel reconstruction losses.
- Train one step on a ground-truth mel taken from an aligned waveform segment.
- Export a generated WAV from that generator.
- Keep the run short and do not train on a downloaded speech corpus.

## Phase 07 scope

- Prepare the local Mana-TTS sample and `HIGH` subset at 22.05 kHz.
- Train Mini HiFi-GAN on ground-truth mel segments.
- Train Mini Tacotron 2 on text-mel pairs.
- Keep the two training runs independent until synthesis.
- Provide CLI commands so the maintainer can run the jobs locally.
- Do not claim intelligible speech before a finished run and a listening check.

## Rules that apply to every later phase

- Implement only the approved phase.
- Keep model code in PyTorch and train project models from random initialization.
- Do not silently substitute Whisper, a pretrained language model, or a pretrained vocoder.
- Do not download large datasets or start long training runs without approval.
- Report measurements from the run that produced them.
- Distinguish code that exists from behavior that has been trained and evaluated.
