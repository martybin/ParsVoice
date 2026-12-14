# Dataset pipeline

Phase 03 builds the tools that turn examples into a manifest. It does not download Mana-TTS, Neyshekar, LibriSpeech, Wikipedia, TalkFa, Tatoeba, or ParsiNLU. Those files are still waiting for an explicit download approval. The tests use synthetic WAV files and small tables.

## Steps

1. Download a file over HTTP. A partial local file is continued with a `Range` request. A matching SHA-256 skips the transfer.
2. Inspect fields and types across JSON objects.
3. Read JSONL and Parquet. A bad JSONL line is reported and the other lines are kept. A corrupt Parquet file becomes an error instead of a partial table.
4. Measure audio: sample rate, duration `N / f_s`, peak, and RMS `sqrt(mean(x^2))`.
5. Mark unreadable, empty, or non-finite audio as corrupt.
6. Drop files outside a duration window.
7. Measure clipping as the fraction of samples with absolute value at least 0.99, and silence as the fraction of 20 ms frames whose RMS is below 0.01.
8. Resample mono audio to a target rate with the phase 01 polyphase resampler.
9. Normalize text with the phase 02 task policy. The original string stays on the record.
10. Drop exact normalized duplicates and near duplicates. Near duplicates use character trigram Jaccard similarity. MinHash is available as a deterministic estimate of that score. Pairwise comparison is `O(N^2)` and is meant for the small subsets in this phase.
11. Assign `train`, `validation`, and `test` from `SHA-256(seed, key)` mapped into `[0, 1)`.
12. Hash the speaker id for speech splits so one speaker cannot land in two splits.
13. Hash the conversation id for conversation splits.
14. Deduplicate translation pairs on the normalized source and target. A repeated pair keeps the first row.
15. Summarize counts, duration, speakers, licenses, and character counts. Character counts are not Brain-tokenizer pieces.
16. Write and read a JSONL manifest.
17. Load speech rows and text pairs through `torch.utils.data.Dataset`.
18. Pad waveforms to `(batch, max_time)`, mel features to `(batch, n_mels, max_frames)`, and token ids to `(batch, max_tokens)`, and return the true lengths.
19. Bucket batches by `length // width` so a very short item is not padded to a very long one.
20. Cache log-mel arrays by the hash of the waveform and `AudioConfig.feature_key`. A different hop or mel setting misses the cache.

## Licenses

`allows_unrestricted_checkpoint` accepts only `cc0`, `cc-by`, `cc-by-2.0`, and `project-authored`. ShareAlike and non-commercial tags, including Wikipedia's CC BY-SA and TalkFa or ParsiNLU's CC BY-NC-SA, stay out of that manifest. Passing `unrestricted_only=True` drops them before the split.

## Leakage

`leakage_report` lists a speaker, conversation, normalized text, or translation pair that occurs in more than one split. `overlapping_values` compares two sources so the same sentence is not silently trained from one corpus and tested from another.

## What was measured

The fixture manifest kept two 0.5 s tones, one second in total, from two speakers. That is a pipeline test. It is not a speech corpus and it does not fill the 30–60 minute TTS budget or any other training budget.
