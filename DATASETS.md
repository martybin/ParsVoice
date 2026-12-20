# Datasets

Reviewed on 2026-12-13 from public dataset cards and project pages. This file is a development record, not legal advice. Re-read the upstream license at the pinned revision before any download or training run.

On 2026-12-20 the maintainer approved a small Mana-TTS download for the first TTS experiments. Other sources below are still not downloaded.

Phase 03 added a local preparation pipeline, documented in `docs/datasets.md`. That work did not download any source below and did not fill the staged hour or token budgets.

## Release policy

- The source repository is currently MIT. That license does not relicense datasets.
- A checkpoint intended for unrestricted redistribution must not be trained on non-commercial, ShareAlike, or uncertain-license data.
- Non-commercial corpora may be used only in experiments that are labeled separately and are not mixed into a release checkpoint.
- Pin the dataset revision, record checksums, and store attribution with every training run.
- Do not commit raw audio, processed features, or dumps to Git.

## Sources

### Persian TTS — Mana-TTS

| Field | Recorded value |
| --- | --- |
| Identifier | `MahtaFetrat/Mana-TTS` |
| Card | https://huggingface.co/datasets/MahtaFetrat/Mana-TTS |
| Code | https://github.com/MahtaFetrat/ManaTTS-Persian-Speech-Dataset |
| Data license | CC0-1.0, as stated on the dataset card and in the GitHub README |
| Code license | MIT for the processing pipeline, as stated in the GitHub LICENSE |
| Upstream description | Single-speaker Persian speech from Nasl-e-Mana magazine. The card says more than 114 hours at 44.1 kHz. The card metadata shown on 2026-12-13 estimated 64,322 rows and 35.9 GB. |
| Citation | Qharabagh, Dehghanian, and Rabiee, NAACL 2025, as given on the dataset card |
| Limits | The maintainers prohibit voice impersonation, identity theft, and fraud. The card viewer is not a full-corpus audit. Match quality includes `HIGH` and `MIDDLE`; training filters are still undecided. |

CC0 waives copyright in the dedicated work to the extent the law allows. It does not waive privacy, publicity, or other non-copyright restrictions.

#### Local Mana-TTS files measured on 2026-12-20

The pinned revision is `698f7f7bfe7a8fc665e9c4c0ca9eea7e0d49f64f`. The card license field on that revision is still `cc0-1.0`. Raw files live under `datasets/raw/mana-tts/` and are not committed.

The official parquet part `dataset_part_001.parquet` could not be saved. `huggingface.co` returned HTTP 429 for resolve requests from this machine. Two reachable sources were saved instead.

| Local source | Measured contents |
| --- | --- |
| GitHub `sample_data` | 50 WAV files, 44.1 kHz mono PCM_16, 238.066462585034 seconds. `data.zip` SHA-256 `1c3bedc0c65fd20d0d1c885293beba2d7ab5dcd4281e50d6e81698fa7f0a6c7b`. |
| Datasets-server rows at the pinned revision | 1,357 clips, 44.1 kHz mono PCM_16, 6,536.957641723369 seconds. The viewer reported `partial: true` and 3,306 rows. |

The datasets-server subset contains 778 `HIGH` clips totaling 3,604.5805442176893 seconds, 542 `MIDDLE` clips totaling 2,797.8774376417223 seconds, and 37 `REJECT` clips totaling 134.49965986394554 seconds. One `REJECT` row, `264-47.wav`, has upstream duration `0.0` while the saved WAV is 2.317981859410431 seconds. These figures describe the local subset, not the full corpus.

The first TTS training budget remains 30–60 minutes. The `HIGH` portion of this subset is the candidate training pool. No model has been trained on it yet.

### Persian STT — Neyshekar

| Field | Recorded value |
| --- | --- |
| Requested identifier | `shekar-ai/Neyshekar` |
| Project page | https://shekar.ai/projects/neyshekar |
| Also seen | `shekar-ai/neyshekar-v5-persian-asr-fa` |
| Declared license | CC0-1.0 on the project page, the v5 card, and a public licence summary of `shekar-ai/Neyshekar` |
| Upstream description | Crowdsourced native Persian read speech. The v5 card states 50,026 clips, 79.22 hours, 16 kHz, 16-bit mono. The project page describes v6.0, dated 2026-09-01, as a later snapshot with 62,279 clips. |
| Limits | The project forbids attempts to identify speakers. It warns that release v4 has misaligned audio and transcripts and should not be used. These snapshots were not downloaded, so the figures were not checked locally. Pin one revision before training. |

Paper listed by the public licence summary: Ahmad Amirivojdan, Farzad Nadiri, Abolfazl Alizadeh, and Shaghayegh Yaraghi, arXiv:2609.14542.

### English STT — LibriSpeech

| Field | Recorded value |
| --- | --- |
| Source | https://www.openslr.org/12/ |
| License | CC BY 4.0, as stated on OpenSLR |
| Upstream description | About 1,000 hours of 16 kHz read English speech from LibriVox audiobooks |
| Citation | Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur, "LibriSpeech: An ASR Corpus Based on Public Domain Audio Books", ICASSP 2015 |
| Limits | Attribution is required. This is read speech, not conversation. Several archives are many gigabytes. Download only an approved subset. |

### Optional STT evaluation — FLEURS

| Field | Recorded value |
| --- | --- |
| Identifier | `google/fleurs` |
| Card | https://huggingface.co/datasets/google/fleurs |
| License on the card | "Creative Commons license (CC-BY)". The retrieved card text does not state the version number. |
| Upstream description | Read-speech benchmark in 102 languages, including Persian in the Central Asia / Middle East / North Africa group. English is also included. Train supervision is described as around 10 hours per language. |
| Citation | Conneau et al., arXiv:2205.12446 |
| Limits | Evaluation-oriented read speech. The sentences come from FLORES, whose license must be confirmed before transcripts are redistributed. The Hugging Face config id for Persian was not pinned in this review. Not a substitute for a conversational test set. |

### Language-model text — Wikimedia dumps

| Field | Recorded value |
| --- | --- |
| Source | https://dumps.wikimedia.org/legal.html |
| Text license | CC BY-SA 4.0 and GFDL, with the exceptions described on that page |
| Wikidata structured data | CC0, and not the same thing as article text |
| Limits | ShareAlike applies to redistribution of the text. Do not place dump text under MIT or Apache-2.0. Attribution is required. Dumps can contain fair-use material and unnoticed copyright issues; Wikimedia says use is at the downloader's risk. Do not download images for this project. Persian Wikipedia is the primary candidate. English Wikipedia is optional and not approved. No dump was downloaded. |

### Conversation — project-authored examples

No conversation corpus has been written. When it is written, its license will follow the repository license after the maintainer decides whether the code remains MIT. Provenance for any external or synthetic sentence must be stored with the example.

### Conversation — TalkFa, research only

| Field | Recorded value |
| --- | --- |
| Identifier | `Kamyar-zeinalipour/TalkFa` |
| Code repository | https://github.com/KamyarZeinalipour/TalkFa |
| Code license | Apache-2.0, as stated in the GitHub README |
| Data license | CC BY-NC-SA 4.0, as stated in the GitHub README |
| Upstream description | Wiki-FaDial, DailyDialog-Fa, and PlayDial-Fa. The README says language models drafted the data and native speakers reviewed it. |
| Limits | Non-commercial and ShareAlike. Do not train a release checkpoint on it. The Hugging Face card's license field was empty in the page retrieved for this review; the GitHub README is the clearer statement and must be checked again before use. Upstream rights in DailyDialog-Fa were not audited. |

### Translation — Tatoeba

| Field | Recorded value |
| --- | --- |
| Terms | https://tatoeba.org/en/terms_of_use |
| Default text license | CC BY 2.0 FR, as stated in section 6.2 of the terms retrieved on 2026-12-13 |
| Limits | Individual sentences can carry more restrictive Creative Commons terms, including NoDerivatives and ShareAlike. A future loader must keep only sentences whose licenses are compatible with the intended release and must retain author attribution. Tatoeba audio is out of scope and can use different licenses. No pairs were downloaded. |

### Research-only NLU — ParsiNLU

| Field | Recorded value |
| --- | --- |
| Repository | https://github.com/persiannlp/parsinlu |
| License | CC BY-NC-SA 4.0, from the repository LICENSE file |
| Limits | Non-commercial, attribution, and ShareAlike. Suitable only for separately labeled research. Do not mix it into a release checkpoint. Individual tasks may derive from other datasets and need their own check before download. |

## Not yet reviewed

The project plan mentions additional Persian ASR corpora and bilingual text. No further source was accepted in phase 00. A dataset is not eligible for training until its revision, license, attribution requirement, and redistribution terms are written here.
