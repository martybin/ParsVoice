"""Save and load project TTS checkpoints.

A checkpoint stores the step, model weights, and optimizer state. It does not
store dataset audio. Discriminator weights are training-only and are omitted
from an inference load unless the caller asks for them.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


def save_checkpoint(
    path: str | Path,
    *,
    step: int,
    modules: dict[str, nn.Module],
    optimizers: dict[str, torch.optim.Optimizer] | None = None,
    extra: dict[str, object] | None = None,
) -> Path:
    """Write one checkpoint file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "step": step,
        "modules": {name: module.state_dict() for name, module in modules.items()},
    }
    if optimizers is not None:
        payload["optimizers"] = {
            name: optimizer.state_dict() for name, optimizer in optimizers.items()
        }
    if extra is not None:
        payload["extra"] = extra
    torch.save(payload, destination)
    return destination


def load_checkpoint(
    path: str | Path,
    modules: dict[str, nn.Module],
    optimizers: dict[str, torch.optim.Optimizer] | None = None,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, object]:
    """Load weights into ``modules`` and optionally restore optimizers."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or "modules" not in payload:
        raise ValueError(f"{path} is not a ParsVoice TTS checkpoint.")
    stored = payload["modules"]
    if not isinstance(stored, dict):
        raise ValueError("Checkpoint modules must be a mapping.")
    for name, module in modules.items():
        if name not in stored:
            raise KeyError(f"Checkpoint is missing module {name}.")
        module.load_state_dict(stored[name])
    if optimizers is not None:
        stored_opt = payload.get("optimizers", {})
        if not isinstance(stored_opt, dict):
            raise ValueError("Checkpoint optimizers must be a mapping.")
        for name, optimizer in optimizers.items():
            if name in stored_opt:
                optimizer.load_state_dict(stored_opt[name])
    return payload
