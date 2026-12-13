"""Bilingual SentencePiece tokenizer for ParsVoice-Brain.

Byte-pair encoding starts from characters and repeatedly merges the most
frequent adjacent pair until the vocabulary reaches the requested size.
SentencePiece stores the merges and segments new text with them. Unigram is
the probabilistic alternative: it starts from a large inventory and deletes
pieces. Phase 02 fits BPE only.

The planned comparison sizes are 4096, 8192, and 16384, with 8192 as the
default target. Those sizes are properties of a future approved corpus.
``fit_vocabulary_sizes`` records whether a corpus can actually support a
requested size. It does not invent a score when SentencePiece rejects the
request.

Special tokens are single pieces. They mark padding, sequence bounds, the
chat roles, the conversation task, English-to-Persian translation, and
language identification. The normalizer inside SentencePiece is ``identity``
so it does not undo the project's Persian canonicalization. SentencePiece
still inserts a leading space marker and collapses repeated spaces.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import sentencepiece as spm
import yaml

from parsvoice.tokenizers.character import UnknownTokenReport

PAD = "<pad>"
UNK = "<unk>"
BOS = "<bos>"
EOS = "<eos>"
SYSTEM = "<system>"
USER = "<user>"
ASSISTANT = "<assistant>"
TASK_CHAT = "<task_chat>"
TASK_TRANSLATE_EN_FA = "<task_translate_en_fa>"
TASK_LANG_ID = "<task_lang_id>"

USER_DEFINED_TOKENS = (
    SYSTEM,
    USER,
    ASSISTANT,
    TASK_CHAT,
    TASK_TRANSLATE_EN_FA,
    TASK_LANG_ID,
)
TARGET_VOCAB_SIZE = 8192
CANDIDATE_VOCAB_SIZES = (4096, 8192, 16384)
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3


@dataclass(frozen=True)
class VocabularyFit:
    """One attempt to fit a SentencePiece vocabulary."""

    requested_size: int
    fitted: bool
    actual_vocab_size: int | None
    detail: str


class BrainTokenizer:
    """A SentencePiece model plus the ParsVoice special-token ids."""

    def __init__(self, processor: spm.SentencePieceProcessor, metadata: dict[str, object]) -> None:
        self.processor = processor
        self.metadata = metadata

    @property
    def vocab_size(self) -> int:
        return int(self.processor.vocab_size())

    @property
    def unk_id(self) -> int:
        return int(self.processor.unk_id())

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        return list(self.processor.encode(text, out_type=int))

    def decode(self, token_ids: list[int]) -> str:
        return str(self.processor.decode(list(token_ids)))

    def piece_to_id(self, piece: str) -> int:
        return int(self.processor.piece_to_id(piece))

    def unknown_report(self, text: str) -> UnknownTokenReport:
        """Count SentencePiece unknown pieces and the characters that cause them."""
        token_ids = self.encode(text)
        unknown_count = sum(token_id == self.unk_id for token_id in token_ids)
        unknown_characters = tuple(
            character
            for character in dict.fromkeys(text)
            if not character.isspace() and self.unk_id in self.encode(character)
        )
        ratio = unknown_count / len(token_ids) if token_ids else 0.0
        return UnknownTokenReport(
            token_count=len(token_ids),
            unknown_count=unknown_count,
            unknown_ratio=ratio,
            unknown_characters=unknown_characters,
        )

    def save(self, directory: str | Path) -> None:
        """Copy is unnecessary: training already wrote this directory."""
        destination = Path(directory)
        if not (destination / "sentencepiece.model").is_file():
            raise FileNotFoundError(f"{destination} does not contain sentencepiece.model.")
        (destination / "meta.json").write_text(
            json.dumps(self.metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: str | Path) -> BrainTokenizer:
        """Load a directory written by ``train_brain_tokenizer``."""
        folder = Path(directory)
        metadata = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        processor = spm.SentencePieceProcessor(model_file=str(folder / "sentencepiece.model"))
        return cls(processor, metadata)


def load_brain_plan(path: str | Path | None = None) -> dict[str, object]:
    """Load the planned Brain tokenizer settings.

    The YAML file records the target size. It is not evidence that a model of
    that size has been trained.
    """
    plan_path = Path(path) if path is not None else _default_plan_path()
    loaded = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{plan_path} must contain a YAML mapping.")
    return loaded


def _default_plan_path() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "text" / "brain.yaml"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Could not find configs/text/brain.yaml")


def train_brain_tokenizer(
    corpus_path: str | Path,
    output_dir: str | Path,
    *,
    vocab_size: int = TARGET_VOCAB_SIZE,
    model_type: str = "bpe",
    character_coverage: float = 1.0,
    hard_vocab_limit: bool = True,
) -> BrainTokenizer:
    """Fit a SentencePiece model on ``corpus_path`` and write it to ``output_dir``.

    The corpus file is the only training text. Its SHA-256 is stored in
    ``meta.json``. ``hard_vocab_limit`` makes SentencePiece reject a vocabulary
    larger than the corpus can support instead of silently shrinking it.
    """
    if model_type not in {"bpe", "unigram"}:
        raise ValueError("model_type must be 'bpe' or 'unigram'.")
    if vocab_size < 16:
        raise ValueError("vocab_size must leave room for the special tokens.")
    source = Path(corpus_path)
    corpus_bytes = source.read_bytes()
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "train.log").open("w", encoding="utf-8") as log:
        spm.SentencePieceTrainer.train(
            input=str(source),
            model_prefix=str(destination / "sentencepiece"),
            vocab_size=vocab_size,
            model_type=model_type,
            character_coverage=character_coverage,
            pad_id=PAD_ID,
            unk_id=UNK_ID,
            bos_id=BOS_ID,
            eos_id=EOS_ID,
            pad_piece=PAD,
            unk_piece=UNK,
            bos_piece=BOS,
            eos_piece=EOS,
            user_defined_symbols=list(USER_DEFINED_TOKENS),
            hard_vocab_limit=hard_vocab_limit,
            normalization_rule_name="identity",
            logstream=log,
        )
    processor = spm.SentencePieceProcessor(model_file=str(destination / "sentencepiece.model"))
    metadata: dict[str, object] = {
        "type": "brain-sentencepiece",
        "model_type": model_type,
        "requested_vocab_size": vocab_size,
        "actual_vocab_size": int(processor.vocab_size()),
        "character_coverage": character_coverage,
        "hard_vocab_limit": hard_vocab_limit,
        "corpus_sha256": hashlib.sha256(corpus_bytes).hexdigest(),
        "corpus_name": source.name,
        "special_ids": {
            "pad": PAD_ID,
            "unk": UNK_ID,
            "bos": BOS_ID,
            "eos": EOS_ID,
        },
        "user_defined_tokens": list(USER_DEFINED_TOKENS),
        "normalization": "identity",
        "approved_training_corpus": False,
    }
    tokenizer = BrainTokenizer(processor, metadata)
    tokenizer.save(destination)
    return tokenizer


def fit_vocabulary_sizes(
    corpus_path: str | Path,
    output_dir: str | Path,
    sizes: tuple[int, ...] = CANDIDATE_VOCAB_SIZES,
) -> tuple[VocabularyFit, ...]:
    """Try each vocabulary size and record the trainer's actual outcome.

    A rejected size is a result. The detail string is the trainer error, not
    a made-up unk rate.
    """
    rows: list[VocabularyFit] = []
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    for size in sizes:
        folder = root / f"vocab-{size}"
        try:
            tokenizer = train_brain_tokenizer(
                corpus_path,
                folder,
                vocab_size=size,
                hard_vocab_limit=True,
            )
        except RuntimeError as exc:
            rows.append(
                VocabularyFit(
                    requested_size=size,
                    fitted=False,
                    actual_vocab_size=None,
                    detail=str(exc),
                )
            )
            continue
        rows.append(
            VocabularyFit(
                requested_size=size,
                fitted=True,
                actual_vocab_size=tokenizer.vocab_size,
                detail="fitted",
            )
        )
    return tuple(rows)
