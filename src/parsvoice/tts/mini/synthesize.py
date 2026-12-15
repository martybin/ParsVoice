"""Turn a predicted log-mel into a waveform and save an alignment figure.

The mel filter bank is not invertible. A least-squares pseudo-inverse maps the
mel power back to a linear-frequency power estimate:

    P_linear ≈ M^+ exp(log_mel)

Magnitude is the square root because the project features use power 2.
Griffin-Lim then estimates a waveform from that magnitude. The result is
playable audio, not a claim of intelligible speech.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from parsvoice.audio.config import AudioConfig
from parsvoice.audio.griffin_lim import griffin_lim
from parsvoice.audio.mel import mel_filterbank
from parsvoice.audio.waveform import save_wav
from parsvoice.tts.mini.model import MiniTTS


def log_mel_to_magnitude(log_mel: torch.Tensor, config: AudioConfig) -> torch.Tensor:
    """Approximate a linear magnitude spectrogram from a log-mel.

    ``log_mel`` is ``(frames, n_mels)`` or ``(n_mels, frames)``. The return
    value is ``(n_freq, frames)``.
    """
    if log_mel.shape[-1] == config.n_mels:
        features = log_mel.transpose(0, 1)
    elif log_mel.shape[0] == config.n_mels:
        features = log_mel
    else:
        raise ValueError(f"Expected {config.n_mels} mel bins.")
    filters = mel_filterbank(config).to(device=features.device, dtype=torch.float32)
    pseudo_inverse = torch.linalg.pinv(filters)
    power = features.detach().float().clamp(-20.0, 20.0).exp()
    linear_power = pseudo_inverse @ power
    return linear_power.clamp_min(0).sqrt()


def synthesize_tokens(
    model: MiniTTS,
    token_ids: torch.Tensor,
    config: AudioConfig,
    *,
    max_steps: int | None = None,
    griffin_lim_iterations: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a waveform from token ids without reading a target mel.

    Returns ``(waveform, log_mel, alignment)``.
    """
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        log_mel, _stops, alignment = model.generate(
            token_ids.to(next(model.parameters()).device), max_steps=max_steps
        )
    if griffin_lim_iterations is None:
        iterations = model.config.griffin_lim_iterations
    else:
        iterations = griffin_lim_iterations
    magnitude = log_mel_to_magnitude(log_mel, config)
    waveform = griffin_lim(
        magnitude,
        config,
        n_iters=int(iterations),
        length=None,
    )
    if was_training:
        model.train()
    return waveform.detach().cpu(), log_mel.detach().cpu(), alignment.detach().cpu()


def save_alignment_figure(alignment: torch.Tensor, path: str | Path) -> Path:
    """Save an attention heatmap. Rows are mel frames and columns are tokens."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    image = alignment.detach().cpu().numpy()
    figure, axis = plt.subplots(figsize=(6, 4))
    plotted = axis.imshow(image, origin="lower", aspect="auto")
    axis.set_xlabel("Token")
    axis.set_ylabel("Mel frame")
    axis.set_title("Mini TTS attention")
    figure.colorbar(plotted, ax=axis)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(destination)
    plt.close(figure)
    return destination


def save_waveform(waveform: torch.Tensor, sample_rate: int, path: str | Path) -> Path:
    """Write a generated waveform as 16-bit PCM WAV."""
    array = waveform.detach().cpu().numpy().astype(np.float32)
    peak = float(np.max(np.abs(array))) if array.size else 0.0
    if peak > 1:
        array = array / peak
    destination = Path(path)
    save_wav(destination, array, sample_rate)
    return destination
