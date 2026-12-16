"""Short teacher-forced training loop for Mini Tacotron 2.

Each step runs the masked mel, postnet, and gate loss, clips gradients, and
updates Adam. The alignment from the step can be written as an image. A few
steps are a numerical check, not a speech-training run.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from parsvoice.tts.mini.train import collate_tts_batch
from parsvoice.tts.tacotron2.loss import tacotron2_loss
from parsvoice.tts.tacotron2.model import Tacotron2Mini


@dataclass(frozen=True)
class TrainStepRecord:
    """Losses from one short training run."""

    losses: tuple[float, ...]
    seconds: float
    parameter_count: int


def train_steps(
    model: Tacotron2Mini,
    examples: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    steps: int,
    batch_size: int,
    learning_rate: float,
    gate_weight: float,
    grad_clip: float,
    alignment_path: str | Path | None = None,
) -> TrainStepRecord:
    """Run ``steps`` teacher-forced updates and optionally save alignment."""
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive.")
    if not examples:
        raise ValueError("Training needs at least one example.")
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses: list[float] = []
    last_alignment: torch.Tensor | None = None
    started = time.perf_counter()
    for step in range(steps):
        batch_examples = [
            examples[(step * batch_size + offset) % len(examples)] for offset in range(batch_size)
        ]
        tokens, token_lengths, mels, mel_lengths = collate_tts_batch(
            batch_examples,
            pad_id=model.pad_id,
            n_mels=model.n_mels,
        )
        tokens = tokens.to(device)
        token_lengths = token_lengths.to(device)
        mels = mels.to(device)
        mel_lengths = mel_lengths.to(device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        mel_before, mel_after, gate_logits, alignment = model(
            tokens, token_lengths, mels, mel_lengths
        )
        loss, _mel, _post, _gate = tacotron2_loss(
            mel_before,
            mel_after,
            mels,
            gate_logits,
            mel_lengths,
            gate_weight=gate_weight,
        )
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        last_alignment = alignment.detach().cpu()
    if alignment_path is not None and last_alignment is not None:
        save_alignment_figure(last_alignment[0], alignment_path)
    return TrainStepRecord(
        losses=tuple(losses),
        seconds=time.perf_counter() - started,
        parameter_count=sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    )


def save_alignment_figure(alignment: torch.Tensor, path: str | Path) -> Path:
    """Save one attention matrix. Rows are decoder frames and columns are tokens."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6, 4))
    image = axis.imshow(alignment.detach().cpu().numpy(), origin="lower", aspect="auto")
    axis.set_xlabel("Encoder step")
    axis.set_ylabel("Decoder step")
    axis.set_title("Tacotron 2 alignment")
    figure.colorbar(image, ax=axis)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(destination)
    plt.close(figure)
    return destination
