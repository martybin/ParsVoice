"""Masked mel, postnet, and gate losses for Tacotron 2.

The paper minimizes squared error before and after the postnet, plus a stop
gate. Valid frames are those with index ``< mel_lengths``. Padding does not
enter the averages:

    L_mel = sum(mask * (y_hat - y)^2) / sum(mask)
    L_post = sum(mask * (y_post - y)^2) / sum(mask)
    L_gate = sum(mask * BCEWithLogits(g, target)) / sum(mask)
    L = L_mel + L_post + gate_weight * L_gate

The gate target is 1 on the last valid frame and 0 earlier.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def tacotron2_loss(
    mel_before: torch.Tensor,
    mel_after: torch.Tensor,
    target_mels: torch.Tensor,
    gate_logits: torch.Tensor,
    mel_lengths: torch.Tensor,
    *,
    gate_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(total, mel_loss, postnet_loss, gate_loss)``."""
    if mel_before.shape != target_mels.shape or mel_after.shape != target_mels.shape:
        raise ValueError("Mel tensors must share a shape.")
    if gate_logits.shape[:2] != mel_before.shape[:2]:
        raise ValueError("Gate logits must have shape (batch, frames).")
    mask = _mel_mask(mel_lengths, mel_before.shape[1], mel_before.device)
    mel_loss = _masked_mse(mel_before, target_mels, mask)
    postnet_loss = _masked_mse(mel_after, target_mels, mask)
    gate_target = torch.zeros_like(gate_logits)
    last = (mel_lengths - 1).clamp_min(0)
    batch_index = torch.arange(mel_before.shape[0], device=mel_before.device)
    gate_target[batch_index, last] = 1.0
    gate_error = F.binary_cross_entropy_with_logits(gate_logits, gate_target, reduction="none")
    gate_loss = (gate_error * mask).sum() / mask.sum().clamp_min(1)
    return mel_loss + postnet_loss + gate_weight * gate_loss, mel_loss, postnet_loss, gate_loss


def _masked_mse(predicted: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    error = (predicted - target).pow(2) * mask.unsqueeze(-1)
    denominator = (mask.sum() * predicted.shape[-1]).clamp_min(1)
    return error.sum() / denominator


def _mel_mask(lengths: torch.Tensor, frames: int, device: torch.device) -> torch.Tensor:
    positions = torch.arange(frames, device=device).unsqueeze(0)
    return positions < lengths.unsqueeze(1)
