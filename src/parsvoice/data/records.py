"""Record types for dataset preparation.

A license tag is required on every example. Tags that are non-commercial,
ShareAlike, or unknown are kept out of a manifest marked for an unrestricted
checkpoint. The tag is a project label, not a legal opinion.
"""

from __future__ import annotations

from dataclasses import dataclass

UNRESTRICTED_LICENSE_TAGS = frozenset({"cc0", "cc-by", "cc-by-2.0", "project-authored"})


def allows_unrestricted_checkpoint(license_tag: str) -> bool:
    """Return whether a tag may enter an unrestricted release manifest."""
    return license_tag in UNRESTRICTED_LICENSE_TAGS


@dataclass(frozen=True)
class ExampleRecord:
    """One speech, text, conversation, or translation example.

    ``kind`` is ``speech``, ``text``, ``conversation``, or ``translation``.
    Translation examples use ``pair_source`` and ``pair_target``. Speech and
    conversation examples use ``text`` and, when audio exists, ``audio_path``.
    """

    example_id: str
    source_name: str
    license_tag: str
    kind: str
    text: str = ""
    audio_path: str | None = None
    speaker_id: str | None = None
    conversation_id: str | None = None
    pair_source: str | None = None
    pair_target: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"speech", "text", "conversation", "translation"}:
            raise ValueError("kind must be speech, text, conversation, or translation.")
        if not self.example_id:
            raise ValueError("example_id is required.")
        if not self.license_tag:
            raise ValueError("license_tag is required.")
        if self.kind == "translation" and (not self.pair_source or not self.pair_target):
            raise ValueError("Translation examples need pair_source and pair_target.")
