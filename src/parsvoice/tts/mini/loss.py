"""Masked mel reconstruction and stop-token loss.

Valid mel frames are those with index ``< mel_lengths``. The mel term is the
mean absolute error on that mask:

    L_mel = sum(mask * |y_hat - y|) / sum(mask)

The stop target is 1 on the last valid frame and 0 on earlier valid frames.
Padding frames are not part of either average. The total is

    L = L_mel + stop_weight * BCEWithLogits(stop, target)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def mini_tts_loss(
    predicted_mels: torch.Tensor,
    target_mels: torch.Tensor,
    stop_logits: torch.Tensor,
    mel_lengths: torch.Tensor,
    *,
    stop_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(total, mel_loss, stop_loss)``."""
    if predicted_mels.shape != target_mels.shape:
        raise ValueError("Predicted and target mels must share a shape.")
    if stop_logits.shape[:2] != predicted_mels.shape[:2]:
        raise ValueError("Stop logits must have shape (batch, frames).")
    mask = _mel_mask(mel_lengths, predicted_mels.shape[1], predicted_mels.device)
    mel_denom = (mask.sum() * predicted_mels.shape[-1]).clamp_min(1)
    mel_error = (predicted_mels - target_mels).abs() * mask.unsqueeze(-1)
    mel_loss = mel_error.sum() / mel_denom
    stop_target = torch.zeros_like(stop_logits)
    last = (mel_lengths - 1).clamp_min(0)
    batch_index = torch.arange(predicted_mels.shape[0], device=predicted_mels.device)
    stop_target[batch_index, last] = 1.0
    stop_error = F.binary_cross_entropy_with_logits(stop_logits, stop_target, reduction="none")
    stop_loss = (stop_error * mask).sum() / mask.sum().clamp_min(1)
    return mel_loss + stop_weight * stop_loss, mel_loss, stop_loss


def _mel_mask(lengths: torch.Tensor, frames: int, device: torch.device) -> torch.Tensor:
    positions = torch.arange(frames, device=device).unsqueeze(0)
    return positions < lengths.unsqueeze(1)
