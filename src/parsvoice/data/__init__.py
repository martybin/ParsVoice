"""Dataset preparation for ParsVoice.

Import preparation, manifests, and datasets from here. The numeric audio
features still come from ``parsvoice.audio``, and text normalization comes
from ``parsvoice.text``.
"""

from parsvoice.data.manifests import read_manifest, summarize, write_manifest
from parsvoice.data.prepare import prepare_examples
from parsvoice.data.records import ExampleRecord, allows_unrestricted_checkpoint

__all__ = [
    "ExampleRecord",
    "allows_unrestricted_checkpoint",
    "prepare_examples",
    "read_manifest",
    "summarize",
    "write_manifest",
]
