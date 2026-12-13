"""Load the STT and TTS audio configurations.

The two YAML files are the source of truth for sample rate, STFT size, and
mel bounds. Signal-processing code reads those values instead of hard-coding
a second copy. See ``docs/audio.md`` for the meaning of each field.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

_INT_FIELDS = (
    "sample_rate",
    "n_fft",
    "win_length",
    "hop_length",
    "n_mels",
    "channels",
)
_REQUIRED_FIELDS = (
    *_INT_FIELDS,
    "f_min",
    "f_max",
    "window",
    "periodic_window",
    "center",
    "pad_mode",
    "power",
    "mel_scale",
    "log_eps",
)


@dataclass(frozen=True)
class AudioConfig:
    """One front-end configuration.

    ``f_max`` is ``None`` when the mel bank should stop at the Nyquist rate.
    """

    name: str
    sample_rate: int
    n_fft: int
    win_length: int
    hop_length: int
    n_mels: int
    channels: int
    f_min: float
    f_max: float | None
    window: str
    periodic_window: bool
    center: bool
    pad_mode: str
    power: float
    mel_scale: str
    log_eps: float

    def __post_init__(self) -> None:
        _validate(self)

    def nyquist_hz(self) -> float:
        """Return the highest frequency this sample rate can represent."""
        return self.sample_rate / 2

    def resolved_f_max(self) -> float:
        """Return the mel upper bound, using Nyquist when ``f_max`` is unset."""
        if self.f_max is None:
            return self.nyquist_hz()
        return self.f_max

    def feature_key(self) -> tuple[object, ...]:
        """Return the values that change a log-mel tensor's meaning."""
        return (
            self.sample_rate,
            self.n_fft,
            self.win_length,
            self.hop_length,
            self.n_mels,
            self.f_min,
            self.resolved_f_max(),
            self.window,
            self.periodic_window,
            self.center,
            self.pad_mode,
            self.power,
            self.mel_scale,
            self.log_eps,
        )

    def same_features(self, other: AudioConfig) -> bool:
        """Report whether two configs describe the same mel features."""
        return self.feature_key() == other.feature_key()


def load_audio_config(path: str | Path) -> AudioConfig:
    """Load one audio YAML file."""
    config_path = Path(path)
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{config_path} must contain a YAML mapping.")
    missing = [field for field in _REQUIRED_FIELDS if field not in loaded]
    if missing:
        raise ValueError(f"{config_path} is missing fields: {', '.join(missing)}")
    return AudioConfig(
        name=config_path.stem,
        sample_rate=_as_int(loaded["sample_rate"], "sample_rate"),
        n_fft=_as_int(loaded["n_fft"], "n_fft"),
        win_length=_as_int(loaded["win_length"], "win_length"),
        hop_length=_as_int(loaded["hop_length"], "hop_length"),
        n_mels=_as_int(loaded["n_mels"], "n_mels"),
        channels=_as_int(loaded["channels"], "channels"),
        f_min=float(loaded["f_min"]),
        f_max=None if loaded["f_max"] is None else float(loaded["f_max"]),
        window=str(loaded["window"]),
        periodic_window=bool(loaded["periodic_window"]),
        center=bool(loaded["center"]),
        pad_mode=str(loaded["pad_mode"]),
        power=float(loaded["power"]),
        mel_scale=str(loaded["mel_scale"]),
        log_eps=float(loaded["log_eps"]),
    )


def audio_config_path(name: str) -> Path:
    """Find ``configs/audio/{name}.yaml`` by walking up from this file."""
    filename = f"{name}.yaml"
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "audio" / filename
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Could not find configs/audio/{filename}")


def load_named_audio_config(name: str) -> AudioConfig:
    """Load the repository ``stt`` or ``tts`` configuration."""
    if name not in {"stt", "tts"}:
        raise ValueError("Known audio configs are 'stt' and 'tts'.")
    return load_audio_config(audio_config_path(name))


def _as_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer.")
    return value


def _validate(config: AudioConfig) -> None:
    positive = {
        "sample_rate": config.sample_rate,
        "n_fft": config.n_fft,
        "win_length": config.win_length,
        "hop_length": config.hop_length,
        "n_mels": config.n_mels,
    }
    for field, value in positive.items():
        if value <= 0:
            raise ValueError(f"{field} must be positive.")
    if config.channels != 1:
        raise ValueError("Phase 01 audio configs are mono, so channels must be 1.")
    if config.win_length > config.n_fft:
        raise ValueError("win_length cannot exceed n_fft.")
    if config.hop_length > config.n_fft:
        raise ValueError("hop_length cannot exceed n_fft.")
    if config.window != "hann":
        raise ValueError("The implemented analysis window is 'hann'.")
    if config.pad_mode != "reflect":
        raise ValueError("The implemented center padding mode is 'reflect'.")
    if config.mel_scale not in {"slaney", "htk"}:
        raise ValueError("mel_scale must be 'slaney' or 'htk'.")
    if config.power <= 0:
        raise ValueError("power must be positive.")
    if config.log_eps <= 0:
        raise ValueError("log_eps must be positive.")
    if config.f_min < 0:
        raise ValueError("f_min cannot be negative.")
    nyquist = config.nyquist_hz()
    upper = config.resolved_f_max()
    if config.f_min >= upper:
        raise ValueError("f_min must be below f_max.")
    if upper > nyquist:
        raise ValueError("f_max cannot exceed the Nyquist rate.")
