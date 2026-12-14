"""Config-aware cache for log-mel features.

The cache key is the SHA-256 of the waveform bytes, the sample rate, and
``AudioConfig.feature_key``. Changing the hop, mel count, or sample rate
misses the old file instead of reusing a feature with a different meaning.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from parsvoice.audio.config import AudioConfig
from parsvoice.audio.mel import log_mel_spectrogram


class MelFeatureCache:
    """Store one ``.npy`` log-mel array per waveform and feature configuration."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def path_for(self, waveform: np.ndarray, sample_rate: int, config: AudioConfig) -> Path:
        payload = json.dumps(
            {"sample_rate": sample_rate, "feature_key": list(config.feature_key())},
            ensure_ascii=True,
            sort_keys=True,
        ).encode("utf-8")
        digest = hashlib.sha256(payload + np.ascontiguousarray(waveform).tobytes()).hexdigest()
        return self.root / config.name / digest[:2] / f"{digest}.npy"

    def load_or_compute(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        config: AudioConfig,
    ) -> tuple[np.ndarray, bool]:
        """Return ``(log_mel, cache_hit)``."""
        path = self.path_for(waveform, sample_rate, config)
        if path.is_file():
            return np.load(path), True
        features = log_mel_spectrogram(torch.from_numpy(np.ascontiguousarray(waveform)), config)
        array = features.detach().cpu().numpy().astype(np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array)
        return array, False
