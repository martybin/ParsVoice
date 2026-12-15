"""Teacher-forced training and validation for Mini TTS.

One optimizer step is: mask-aware forward, backward, finite-gradient check by
the caller, gradient clipping, and Adam. Validation uses ``eval`` mode and
does not update weights. Overfitting a few dozen paired examples is a
memorization check, not evidence that the model speaks Persian.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from torch import nn

from parsvoice.tts.mini.loss import mini_tts_loss
from parsvoice.tts.mini.model import MiniTTS


@dataclass(frozen=True)
class OverfitResult:
    """Losses measured on one controlled overfitting run."""

    train_loss_first: float
    train_loss_last: float
    validation_loss: float
    steps: int
    seconds: float
    parameter_count: int


def collate_tts_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    pad_id: int,
    n_mels: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad token and mel sequences."""
    if not batch:
        raise ValueError("Cannot collate an empty batch.")
    token_lengths = torch.tensor([item[0].numel() for item in batch], dtype=torch.long)
    mel_lengths = torch.tensor([item[1].shape[0] for item in batch], dtype=torch.long)
    tokens = torch.full((len(batch), int(token_lengths.max())), pad_id, dtype=torch.long)
    mels = torch.zeros(len(batch), int(mel_lengths.max()), n_mels)
    for index, (token_ids, mel) in enumerate(batch):
        tokens[index, : token_ids.numel()] = token_ids
        mels[index, : mel.shape[0]] = mel
    return tokens, token_lengths, mels, mel_lengths


def training_step(
    model: MiniTTS,
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    *,
    stop_weight: float,
    grad_clip: float,
) -> float:
    """Run one teacher-forced update and return the scalar loss."""
    model.train()
    tokens, token_lengths, mels, mel_lengths = batch
    optimizer.zero_grad(set_to_none=True)
    predicted, stop_logits, _alignment = model(tokens, token_lengths, mels, mel_lengths)
    loss, _mel_loss, _stop_loss = mini_tts_loss(
        predicted,
        mels,
        stop_logits,
        mel_lengths,
        stop_weight=stop_weight,
    )
    loss.backward()
    if grad_clip > 0:
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.detach().cpu())


def validation_loss(
    model: MiniTTS,
    examples: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    batch_size: int,
    stop_weight: float,
) -> float:
    """Mean teacher-forced loss without updating parameters."""
    if not examples:
        raise ValueError("Validation needs at least one example.")
    model.eval()
    total = 0.0
    seen = 0
    with torch.inference_mode():
        for start in range(0, len(examples), batch_size):
            batch_examples = examples[start : start + batch_size]
            batch = collate_tts_batch(batch_examples, pad_id=model.pad_id, n_mels=model.n_mels)
            batch = tuple(item.to(next(model.parameters()).device) for item in batch)
            predicted, stop_logits, _alignment = model(*batch)
            loss, _mel_loss, _stop_loss = mini_tts_loss(
                predicted,
                batch[2],
                stop_logits,
                batch[3],
                stop_weight=stop_weight,
            )
            count = len(batch_examples)
            total += float(loss.detach().cpu()) * count
            seen += count
    return total / seen


def overfit_tiny_dataset(
    model: MiniTTS,
    train_examples: list[tuple[torch.Tensor, torch.Tensor]],
    validation_examples: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    steps: int,
    batch_size: int,
    learning_rate: float,
    stop_weight: float,
    grad_clip: float,
) -> OverfitResult:
    """Memorize a tiny paired set and then measure validation loss."""
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive.")
    if not train_examples:
        raise ValueError("Training needs at least one example.")
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses: list[float] = []
    started = time.perf_counter()
    for step in range(steps):
        start = (step * batch_size) % len(train_examples)
        batch_examples = [
            train_examples[(start + offset) % len(train_examples)] for offset in range(batch_size)
        ]
        batch = collate_tts_batch(batch_examples, pad_id=model.pad_id, n_mels=model.n_mels)
        batch = tuple(item.to(device) for item in batch)
        losses.append(
            training_step(
                model,
                batch,
                optimizer,
                stop_weight=stop_weight,
                grad_clip=grad_clip,
            )
        )
    held_out = validation_examples or train_examples
    held_out_loss = validation_loss(
        model,
        held_out,
        batch_size=batch_size,
        stop_weight=stop_weight,
    )
    return OverfitResult(
        train_loss_first=losses[0],
        train_loss_last=losses[-1],
        validation_loss=held_out_loss,
        steps=steps,
        seconds=time.perf_counter() - started,
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
    )
