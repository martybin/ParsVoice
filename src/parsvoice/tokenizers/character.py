"""Shared character tokenizer used by the STT and TTS policies.

Each token is one Unicode code point, except the special tokens, which are
reserved ids and are not produced by scanning the text. Decoding drops the
control tokens and renders an unknown id as U+FFFD so a missing character is
visible. This decoder does not collapse CTC repeats. That alignment rule
belongs to the speech decoder.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

UNKNOWN_CHARACTER = "\ufffd"


@dataclass(frozen=True)
class UnknownTokenReport:
    """How often a text needed the unknown token."""

    token_count: int
    unknown_count: int
    unknown_ratio: float
    unknown_characters: tuple[str, ...]


class CharacterTokenizer:
    """Map between text and a fixed character vocabulary."""

    def __init__(self, *, kind: str, specials: tuple[str, ...], alphabet: str) -> None:
        if not kind:
            raise ValueError("kind must be set.")
        if len(set(specials)) != len(specials):
            raise ValueError("Special tokens must be unique.")
        characters = list(alphabet)
        if len(set(characters)) != len(characters):
            raise ValueError("The character alphabet contains a duplicate.")
        if any(len(character) != 1 for character in characters):
            raise ValueError("Alphabet entries must be single code points.")
        self.kind = kind
        self.specials = specials
        self.tokens = list(specials) + characters
        self.token_to_id = {token: index for index, token in enumerate(self.tokens)}
        self.special_ids = {self.token_to_id[token] for token in specials}

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def token_id(self, token: str) -> int:
        try:
            return self.token_to_id[token]
        except KeyError as exc:
            raise KeyError(f"Unknown special token {token!r}.") from exc

    def encode(self, text: str) -> list[int]:
        """Encode one code point at a time. Unknown points use the unk id."""
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        unk = self.token_id("<unk>")
        return [self.token_to_id.get(character, unk) for character in text]

    def decode(self, token_ids: list[int]) -> str:
        """Decode ids, dropping control tokens and showing unk as U+FFFD."""
        unk = self.token_id("<unk>")
        pieces: list[str] = []
        for token_id in token_ids:
            if token_id < 0 or token_id >= len(self.tokens):
                raise ValueError(f"Token id {token_id} is outside the vocabulary.")
            if token_id in self.special_ids and token_id != unk:
                continue
            if token_id == unk:
                pieces.append(UNKNOWN_CHARACTER)
                continue
            pieces.append(self.tokens[token_id])
        return "".join(pieces)

    def unknown_report(self, text: str) -> UnknownTokenReport:
        """Count unknown code points in ``text``."""
        unk = self.token_id("<unk>")
        token_ids = self.encode(text)
        unknown_characters = tuple(
            character for character in text if self.encode(character) == [unk]
        )
        unknown_count = sum(token_id == unk for token_id in token_ids)
        ratio = unknown_count / len(token_ids) if token_ids else 0.0
        return UnknownTokenReport(
            token_count=len(token_ids),
            unknown_count=unknown_count,
            unknown_ratio=ratio,
            unknown_characters=unknown_characters,
        )

    def save(self, path: str | Path) -> None:
        """Write the vocabulary as JSON."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": self.kind,
            "specials": list(self.specials),
            "alphabet": "".join(self.tokens[len(self.specials) :]),
        }
        destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> CharacterTokenizer:
        """Load a vocabulary written by ``save``."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            kind=str(payload["type"]),
            specials=tuple(payload["specials"]),
            alphabet=str(payload["alphabet"]),
        )
