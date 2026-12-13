# Text conventions

Phase 02 normalizes Persian and English text and defines three tokenizers. It does not train a language model, a speech recognizer, or a speech synthesizer.

The original string is always retained on `NormalizedText.original`. Model code should read `normalized`.

## Character canonicalization

| Step | Rule |
| --- | --- |
| Unicode | NFC. A decomposed accent such as `e` + combining acute becomes `é`. |
| Yeh | Arabic yeh `ي` and alef maksura `ى` become Persian yeh `ی`. |
| Kaf | Arabic kaf `ك` becomes Persian kaf `ک`. |
| Other variants | `أ` and `إ` become `ا`. `ة` becomes `ه`. `ؤ` becomes `و`. `آ` and `ئ` stay, because they change the word. |
| Tatweel | `ـ` is removed. |
| Invisibles | Zero-width space, ZWJ, BOM, and bidi marks are removed. |
| ZWNJ | Runs collapse to one ZWNJ. ZWNJ at the ends or beside whitespace is removed. |
| Diacritics | Arabic harakat in `U+064B`–`U+065F` and the superscript alef are removed unless `preserve_diacritics` is set. |
| Digits | Persian `۰–۹` and Arabic `٠–٩` become ASCII digits before any later reading. |
| Apostrophes | `’` and `‘` become `'`. |
| Whitespace | Runs become one space, then the string is stripped. |

## What is spoken aloud

STT and TTS verbalize quantities. Brain does not.

| Form | Reading |
| --- | --- |
| Integer | Persian cardinals when the text contains a Persian letter, or when it contains no letters. English cardinals when the only letters are Latin. |
| Thousands separators | Commas in groups of three: `12,000` is twelve thousand. A broken group such as `12,00` is left as digits. |
| Decimal point | Digits after the point are read one by one: `3.14` is `سه ممیز یک چهار` or `three point one four`. |
| Percent | `12%` or `۱۲٪` becomes `دوازده درصد` or `twelve percent`. |
| Currency | `123 تومان` becomes `صد و بیست و سه تومان`. The units are `تومان`, `ریال`, `دلار`, `یورو`, and `پوند`. |
| Jalali date | `1403/1/2` becomes `دوم فروردین هزار و چهارصد و سه`. The month must be 1–12 and the day 1–31. This does not convert Gregorian dates. |
| Clock | `14:30` becomes `ساعت چهارده و سی دقیقه`. `9:00` becomes `ساعت نه`. An impossible clock such as `24:00` is left unchanged. |

Persian integers use groups of one thousand:

```text
هزار 10^3, میلیون 10^6, میلیارد 10^9, تریلیون 10^12
```

A group equal to one is just the scale name, so 1000 is `هزار`. The supported absolute value is below `10**15`. English uses the short scale without "and": 101 is `one hundred one`.

Numbers have to be separated from letters. `سلام12` is not verbalized.

## Abbreviations, contractions, and colloquial forms

Abbreviations expanded in every task:

| Source | Result |
| --- | --- |
| `ه.ش.` | `هجری شمسی` |
| `ه.ق.` | `هجری قمری` |
| `ق.م.` | `قبل از میلاد` |
| `Dr.` | `Doctor` |
| `Mr.` | `Mister` |
| `Mrs.` | `Missus` |
| `etc.` | `et cetera` |

English contractions use one fixed map. `I'm` becomes `I am`, `can't` becomes `cannot`, and `it's` becomes `it is`. The last one is ambiguous with "it has" and is not disambiguated.

STT lowercases Latin letters after the other steps. TTS and Brain keep Latin case.

`formalize_colloquial` is off by default. When it is on, only these whole tokens change: `می‌خوام`, `میخوام`, `نمی‌خوام`, `نمیخوام`, `چطوری`, and `مرسی`. A longer word such as `چطوریها` is not rewritten. This is not a colloquial grammar.

## Tokenizers

The three models do not share a vocabulary.

| Model | Units | Why |
| --- | --- | --- |
| STT | Characters, plus a CTC blank | CTC aligns frames to labels. The blank is not a letter and is not the pad used to batch sequences. Repeats are kept here; the CTC collapse rule comes later. |
| TTS | Persian-centered graphemes, plus BOS, EOS, PAD, and UNK | The synthesizer predicts one short symbol sequence. A phoneme inventory needs a lexicon because letters such as `و` are ambiguous. Grapheme-to-phoneme is deferred. |
| Brain | SentencePiece BPE | Open-vocabulary text needs merges, chat roles, and task markers. An 8k subword vocab is the wrong unit for CTC, and a character vocab wastes the language model. |

STT specials, in order: `<blank>`, `<pad>`, `<unk>`. Blank id is 0 and pad id is 1.

TTS specials, in order: `<pad>`, `<bos>`, `<eos>`, `<unk>`. `encode` does not add the boundaries. `encode_utterance` does.

Character ids are a rank-1 sequence whose length equals the number of code points. A TTS utterance has two extra boundary ids. Unknown code points decode as U+FFFD.

## Brain vocabulary

`configs/text/brain.yaml` sets the plan:

```yaml
model_type: bpe
target_vocab_size: 8192
candidate_vocab_sizes: [4096, 8192, 16384]
```

BPE merges the most frequent adjacent pair until the vocabulary reaches the requested size. Unigram is implemented as a trainer option and was not the fitted type. SentencePiece's own normalizer is set to `identity` so it does not rewrite Persian letters again. It still inserts a leading space marker and collapses repeated spaces.

No approved training corpus exists, so no 8192-piece model was fitted. On the unit-test fixture, SentencePiece rejected 4096, 8192, and 16384. The recorded limit for that fixture was 235 pieces. That number describes the fixture, not Persian. A fixture model may be trained below that limit for round-trip tests, and its metadata marks `approved_training_corpus: false`.
