"""Masked mel, postnet, and gate losses for Tacotron 2.

The paper minimizes squared error before and after the postnet, plus a stop
gate. Valid frames are those with index ``< mel_lengths``. Padding does not
enter the averages:

    L_mel = sum(mask * (y_hat - y)^2) / sum(mask)
    L_post = sum(mask * (y_post - y)^2) / sum(mask)
    L_gate = sum(mask * BCEWithLogits(g, target)) / sum(mask)
    L = L_mel + L_post + gate_weight * L_gate

The gate target is 1 on the last valid frame and 0 earlier.

Guided attention, when enabled, penalizes alignment mass away from the
diagonal of each utterance:

    W_tn = 1 - exp( -(t/T - n/N)^2 / (2 sigma^2) )
    L_guided = mean(A_tn * W_tn)

``T`` and ``N`` are the true mel and token lengths. Padded cells are ignored.
This term is a training aid. Shen et al. 2018 do not use it.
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
    alignment: torch.Tensor | None = None,
    token_lengths: torch.Tensor | None = None,
    guided_weight: float = 0.0,
    guided_sigma: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(total, mel_loss, postnet_loss, gate_loss)``.

    When ``guided_weight`` is positive, ``alignment`` and ``token_lengths``
    are required and the guided term is added to the total.
    """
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
    total = mel_loss + postnet_loss + gate_weight * gate_loss
    if guided_weight > 0:
        if alignment is None or token_lengths is None:
            raise ValueError("Guided attention needs alignment and token_lengths.")
        total = total + guided_weight * guided_attention_loss(
            alignment,
            mel_lengths,
            token_lengths,
            sigma=guided_sigma,
        )
    return total, mel_loss, postnet_loss, gate_loss


def guided_attention_loss(
    alignment: torch.Tensor,
    mel_lengths: torch.Tensor,
    token_lengths: torch.Tensor,
    *,
    sigma: float = 0.2,
) -> torch.Tensor:
    """Penalize attention that sits far from the length-normalized diagonal."""
    if alignment.ndim != 3:
        raise ValueError("alignment must have shape (batch, frames, tokens).")
    if sigma <= 0:
        raise ValueError("guided attention sigma must be positive.")
    batch, frames, tokens = alignment.shape
    frame_index = torch.arange(frames, device=alignment.device, dtype=alignment.dtype)
    token_index = torch.arange(tokens, device=alignment.device, dtype=alignment.dtype)
    losses: list[torch.Tensor] = []
    for index in range(batch):
        mel_len = int(mel_lengths[index].item())
        token_len = int(token_lengths[index].item())
        if mel_len < 1 or token_len < 1:
            raise ValueError("Guided attention needs positive lengths.")
        guide_t = frame_index[:mel_len] / mel_len
        guide_n = token_index[:token_len] / token_len
        delta = guide_t.unsqueeze(1) - guide_n.unsqueeze(0)
        weights = 1.0 - torch.exp(-(delta.square()) / (2.0 * sigma * sigma))
        attended = alignment[index, :mel_len, :token_len]
        losses.append((attended * weights).mean())
    return torch.stack(losses).mean()


def _masked_mse(predicted: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    error = (predicted - target).pow(2) * mask.unsqueeze(-1)
    denominator = (mask.sum() * predicted.shape[-1]).clamp_min(1)
    return error.sum() / denominator


def _mel_mask(lengths: torch.Tensor, frames: int, device: torch.device) -> torch.Tensor:
    positions = torch.arange(frames, device=device).unsqueeze(0)
    return positions < lengths.unsqueeze(1)
