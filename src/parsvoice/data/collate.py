"""Dynamic padding and length bucketing.

A batch is padded to the longest item in that batch, not to a global maximum.
The length tensor records the unpadded size so a loss can ignore the pad.
Bucketing sorts by length and only batches items whose lengths fall in the
same width band, which keeps the padding fraction

    1 - sum(lengths) / (batch_count * max_length)

smaller than a batch that mixes very short and very long sequences.
"""

from __future__ import annotations

import torch


def pad_1d(
    sequences: list[torch.Tensor], pad_value: float | int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad rank-1 tensors to shape ``(batch, max_length)``."""
    if not sequences:
        raise ValueError("Cannot pad an empty batch.")
    if any(sequence.ndim != 1 for sequence in sequences):
        raise ValueError("pad_1d expects rank-1 tensors.")
    lengths = torch.tensor([sequence.shape[0] for sequence in sequences], dtype=torch.long)
    width = int(lengths.max().item())
    batched = torch.full((len(sequences), width), pad_value, dtype=sequences[0].dtype)
    for index, sequence in enumerate(sequences):
        batched[index, : sequence.shape[0]] = sequence
    return batched, lengths


def pad_mel(
    features: list[torch.Tensor], pad_value: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad log-mel tensors shaped ``(n_mels, frames)`` on the frame axis."""
    if not features:
        raise ValueError("Cannot pad an empty mel batch.")
    if any(feature.ndim != 2 for feature in features):
        raise ValueError("pad_mel expects rank-2 tensors.")
    mel_bins = features[0].shape[0]
    if any(feature.shape[0] != mel_bins for feature in features):
        raise ValueError("Mel batches must share the mel dimension.")
    lengths = torch.tensor([feature.shape[1] for feature in features], dtype=torch.long)
    width = int(lengths.max().item())
    batched = features[0].new_full((len(features), mel_bins, width), pad_value)
    for index, feature in enumerate(features):
        batched[index, :, : feature.shape[1]] = feature
    return batched, lengths


def collate_speech(batch: list[dict[str, object]], *, pad_value: float = 0.0) -> dict[str, object]:
    """Collate speech examples that contain a ``waveform`` tensor."""
    waveforms = [item["waveform"] for item in batch]
    if any(not isinstance(item, torch.Tensor) for item in waveforms):
        raise TypeError("waveform must be a tensor.")
    padded, lengths = pad_1d(
        [item for item in waveforms if isinstance(item, torch.Tensor)], pad_value
    )
    collated: dict[str, object] = {
        "example_id": [str(item["example_id"]) for item in batch],
        "normalized_text": [str(item["normalized_text"]) for item in batch],
        "waveform": padded,
        "waveform_lengths": lengths,
    }
    if "mel" in batch[0]:
        mels = [item["mel"] for item in batch]
        if any(not isinstance(item, torch.Tensor) for item in mels):
            raise TypeError("mel must be a tensor.")
        mel, mel_lengths = pad_mel(
            [item for item in mels if isinstance(item, torch.Tensor)],
            pad_value,
        )
        collated["mel"] = mel
        collated["mel_lengths"] = mel_lengths
    return collated


def collate_tokens(
    batch: list[dict[str, list[int]]],
    *,
    pad_id: int,
) -> dict[str, torch.Tensor]:
    """Pad source and target id lists."""
    source, source_lengths = pad_1d(
        [torch.tensor(item["source_ids"], dtype=torch.long) for item in batch],
        pad_id,
    )
    target, target_lengths = pad_1d(
        [torch.tensor(item["target_ids"], dtype=torch.long) for item in batch],
        pad_id,
    )
    return {
        "source_ids": source,
        "source_lengths": source_lengths,
        "target_ids": target,
        "target_lengths": target_lengths,
    }


def length_batches(lengths: list[int], *, batch_size: int, width: int) -> list[list[int]]:
    """Group indices into batches of similar length.

    Items are sorted by length. A new band starts when ``length // width``
    changes. Each band is then cut into batches of ``batch_size``.
    """
    if batch_size < 1 or width < 1:
        raise ValueError("batch_size and width must be positive.")
    order = sorted(range(len(lengths)), key=lambda index: (lengths[index], index))
    batches: list[list[int]] = []
    band: list[int] = []
    band_id: int | None = None

    def flush() -> None:
        for start in range(0, len(band), batch_size):
            batches.append(band[start : start + batch_size])

    for index in order:
        current = lengths[index] // width
        if band_id is None:
            band_id = current
        if current != band_id:
            flush()
            band = [index]
            band_id = current
        else:
            band.append(index)
    if band:
        flush()
    return batches
