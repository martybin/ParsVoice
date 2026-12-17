"""Least-squares GAN, feature-matching, and mel losses.

The discriminator wants real scores near 1 and generated scores near 0:

    L_D = E[(D(x) - 1)^2] + E[D(G(s))^2]

The generator wants the discriminator to score its audio near 1:

    L_adv = E[(D(G(s)) - 1)^2]

Feature matching compares hidden discriminator maps of real and generated
audio with an L1 distance. Mel reconstruction compares the log-mel of the
generated waveform with the ground-truth conditioning mel. The generator
objective is

    L_G = L_adv + lambda_feature * L_fm + lambda_mel * L_mel
"""

from __future__ import annotations

import torch

from parsvoice.audio.config import AudioConfig
from parsvoice.audio.mel import log_mel_spectrogram


def discriminator_loss(
    real_scores: list[torch.Tensor],
    fake_scores: list[torch.Tensor],
) -> torch.Tensor:
    """Least-squares loss for one discriminator update."""
    if len(real_scores) != len(fake_scores):
        raise ValueError("Real and generated score lists must match.")
    total = real_scores[0].new_zeros(())
    for real, fake in zip(real_scores, fake_scores, strict=True):
        total = total + torch.mean((real - 1.0) ** 2) + torch.mean(fake**2)
    return total


def generator_adversarial_loss(fake_scores: list[torch.Tensor]) -> torch.Tensor:
    """Least-squares loss that pushes generated scores toward 1."""
    total = fake_scores[0].new_zeros(())
    for fake in fake_scores:
        total = total + torch.mean((fake - 1.0) ** 2)
    return total


def feature_matching_loss(
    real_features: list[list[torch.Tensor]],
    fake_features: list[list[torch.Tensor]],
) -> torch.Tensor:
    """L1 distance between discriminator feature maps."""
    if len(real_features) != len(fake_features):
        raise ValueError("Feature lists must come from the same discriminators.")
    total = real_features[0][0].new_zeros(())
    for real_maps, fake_maps in zip(real_features, fake_features, strict=True):
        for real_map, fake_map in zip(real_maps, fake_maps, strict=True):
            total = total + torch.mean(torch.abs(real_map - fake_map))
    return total


def mel_reconstruction_loss(
    generated_audio: torch.Tensor,
    target_mel: torch.Tensor,
    audio_config: AudioConfig,
) -> torch.Tensor:
    """L1 distance between the generated log-mel and the conditioning mel."""
    predicted = log_mel_spectrogram(generated_audio, audio_config)
    frames = target_mel.shape[-1]
    if predicted.shape[-1] < frames:
        raise ValueError("Generated audio produced fewer mel frames than the target.")
    return torch.mean(torch.abs(predicted[..., :frames] - target_mel))
