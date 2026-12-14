"""PyTorch datasets over prepared manifest rows.

Speech items load mono audio, resample when a target rate is set, and can
attach a cached log-mel. Text-pair items encode the two sides with caller
supplied functions so this module does not choose an STT, TTS, or Brain
vocabulary on its own.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from parsvoice.audio.config import AudioConfig
from parsvoice.data.audio_qc import load_mono_float
from parsvoice.data.cache import MelFeatureCache


class SpeechManifestDataset(Dataset[dict[str, object]]):
    """Load waveform examples from manifest rows."""

    def __init__(
        self,
        rows: Sequence[dict[str, object]],
        *,
        target_sample_rate: int | None = None,
        audio_config: AudioConfig | None = None,
        feature_cache: MelFeatureCache | None = None,
    ) -> None:
        self.rows = list(rows)
        self.target_sample_rate = target_sample_rate
        self.audio_config = audio_config
        self.feature_cache = feature_cache

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows[index]
        audio_path = row.get("audio_path")
        if not isinstance(audio_path, str):
            raise ValueError(f"{row.get('example_id')} has no audio_path.")
        waveform, sample_rate = load_mono_float(audio_path, self.target_sample_rate)
        item: dict[str, object] = {
            "example_id": str(row["example_id"]),
            "normalized_text": str(row.get("normalized_text", "")),
            "waveform": torch.from_numpy(waveform),
            "sample_rate": sample_rate,
            "num_samples": int(waveform.shape[0]),
        }
        if self.audio_config is not None:
            item["mel"] = torch.from_numpy(self._mel(waveform, sample_rate))
        return item

    def _mel(self, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
        config = self.audio_config
        if config is None:
            raise RuntimeError("Mel was requested without an audio config.")
        if self.feature_cache is None:
            from parsvoice.audio.mel import log_mel_spectrogram

            features = log_mel_spectrogram(torch.from_numpy(waveform), config)
            return features.detach().cpu().numpy().astype(np.float32)
        array, _hit = self.feature_cache.load_or_compute(waveform, sample_rate, config)
        return array


class TextPairDataset(Dataset[dict[str, list[int]]]):
    """Encode translation or conversation pairs."""

    def __init__(
        self,
        rows: Sequence[dict[str, object]],
        encode_source: Callable[[str], list[int]],
        encode_target: Callable[[str], list[int]],
    ) -> None:
        self.rows = list(rows)
        self.encode_source = encode_source
        self.encode_target = encode_target

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        row = self.rows[index]
        source = str(row.get("pair_source", ""))
        target = str(row.get("pair_target") or row.get("normalized_text") or "")
        return {
            "source_ids": self.encode_source(source),
            "target_ids": self.encode_target(target),
        }
