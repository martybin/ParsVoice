"""Train Mini HiFi-GAN on ground-truth mel segments from prepared speech.

Each step draws a waveform, cuts an aligned segment, and updates the
discriminators and generator. Predicted Tacotron mels are not the training
input. Checkpoints store the generator and both discriminators so a run can
resume.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from parsvoice.audio.config import AudioConfig, load_named_audio_config
from parsvoice.audio.waveform import load_wav
from parsvoice.data.manifests import read_manifest
from parsvoice.tts.checkpoint import load_checkpoint, save_checkpoint
from parsvoice.tts.hifigan.model import (
    HiFiGANGenerator,
    MultiPeriodDiscriminator,
    MultiScaleDiscriminator,
    load_hifigan_mini_config,
)
from parsvoice.tts.hifigan.train import aligned_mel_segment, build_adam, gan_training_step


@dataclass(frozen=True)
class HiFiGANTrainResult:
    """Measured values from one HiFi-GAN training run."""

    steps: int
    seconds: float
    last_generator_loss: float
    last_discriminator_loss: float
    last_mel_loss: float
    checkpoint: str
    peak_allocated_bytes: int | None


class WaveformDataset(Dataset[torch.Tensor]):
    """Load prepared mono waveforms for vocoder training."""

    def __init__(self, rows: list[dict[str, object]], sample_rate: int, min_samples: int) -> None:
        self.sample_rate = sample_rate
        self.waveforms: list[torch.Tensor] = []
        for row in rows:
            path = row.get("audio_path")
            if not isinstance(path, str):
                raise ValueError(f"{row.get('example_id')} has no audio_path.")
            audio, rate = load_wav(path, target_sample_rate=sample_rate)
            if rate != sample_rate:
                raise ValueError(f"{path} did not load at {sample_rate} Hz.")
            if audio.shape[0] >= min_samples:
                self.waveforms.append(torch.from_numpy(audio))
        if not self.waveforms:
            raise ValueError("No waveform is long enough for the HiFi-GAN segment.")

    def __len__(self) -> int:
        return len(self.waveforms)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.waveforms[index]


def train_hifigan(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    steps: int,
    batch_size: int = 8,
    segment_frames: int = 32,
    split: str = "train",
    resume: str | Path | None = None,
    log_every: int = 50,
    save_every: int = 500,
    device: str | None = None,
    seed: int = 13,
) -> HiFiGANTrainResult:
    """Train HiFi-GAN for ``steps`` updates and write checkpoints."""
    if steps < 1 or batch_size < 1 or segment_frames < 1:
        raise ValueError("steps, batch_size, and segment_frames must be positive.")
    torch.manual_seed(seed)
    audio = load_named_audio_config("tts")
    config = load_hifigan_mini_config()
    target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rows = _split_rows(manifest_path, split)
    dataset = WaveformDataset(rows, audio.sample_rate, segment_frames * audio.hop_length)
    generator = HiFiGANGenerator(audio.n_mels, audio.hop_length, config).to(target)
    multi_period = MultiPeriodDiscriminator(config.periods, config.mpd_channels).to(target)
    multi_scale = MultiScaleDiscriminator(config.msd_channels).to(target)
    generator_optimizer = build_adam(generator, config)
    discriminator_optimizer = torch.optim.Adam(
        list(multi_period.parameters()) + list(multi_scale.parameters()),
        lr=config.learning_rate,
        betas=(config.adam_beta1, config.adam_beta2),
    )
    start_step = 0
    if resume is not None:
        payload = load_checkpoint(
            resume,
            {
                "generator": generator,
                "multi_period": multi_period,
                "multi_scale": multi_scale,
            },
            {
                "generator": generator_optimizer,
                "discriminator": discriminator_optimizer,
            },
            map_location=target,
        )
        start_step = int(payload["step"])
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    log_path = destination / "train.log"
    if target.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    last = None
    rng = torch.Generator()
    rng.manual_seed(seed)
    for step in range(start_step + 1, start_step + steps + 1):
        mel, wave = _make_batch(dataset, batch_size, segment_frames, audio, rng, target)
        last = gan_training_step(
            generator,
            multi_period,
            multi_scale,
            mel,
            wave,
            generator_optimizer,
            discriminator_optimizer,
            config,
            audio,
        )
        if step % log_every == 0 or step == start_step + 1 or step == start_step + steps:
            _append_log(
                log_path,
                {
                    "step": step,
                    "discriminator": last.discriminator,
                    "generator": last.generator,
                    "mel": last.mel,
                    "feature_matching": last.feature_matching,
                    "adversarial": last.adversarial,
                },
            )
        if step % save_every == 0 or step == start_step + steps:
            save_checkpoint(
                destination / f"hifigan_step_{step}.pt",
                step=step,
                modules={
                    "generator": generator,
                    "multi_period": multi_period,
                    "multi_scale": multi_scale,
                },
                optimizers={
                    "generator": generator_optimizer,
                    "discriminator": discriminator_optimizer,
                },
            )
    if last is None:
        raise RuntimeError("HiFi-GAN training produced no steps.")
    final_path = destination / "hifigan_last.pt"
    save_checkpoint(
        final_path,
        step=start_step + steps,
        modules={
            "generator": generator,
            "multi_period": multi_period,
            "multi_scale": multi_scale,
        },
        optimizers={
            "generator": generator_optimizer,
            "discriminator": discriminator_optimizer,
        },
    )
    peak = int(torch.cuda.max_memory_allocated()) if target.type == "cuda" else None
    return HiFiGANTrainResult(
        steps=steps,
        seconds=time.perf_counter() - started,
        last_generator_loss=last.generator,
        last_discriminator_loss=last.discriminator,
        last_mel_loss=last.mel,
        checkpoint=str(final_path),
        peak_allocated_bytes=peak,
    )


def _split_rows(manifest_path: str | Path, split: str) -> list[dict[str, object]]:
    rows, errors = read_manifest(manifest_path)
    if errors:
        raise ValueError(f"Manifest has corrupt lines: {errors}")
    if split == "all":
        chosen = rows
    else:
        chosen = [row for row in rows if str(row.get("split", "train")) == split]
    if not chosen:
        raise ValueError(f"No rows with split={split} in {manifest_path}")
    return chosen


def _make_batch(
    dataset: WaveformDataset,
    batch_size: int,
    segment_frames: int,
    audio: AudioConfig,
    rng: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    mels: list[torch.Tensor] = []
    waves: list[torch.Tensor] = []
    for _ in range(batch_size):
        index = int(torch.randint(0, len(dataset), (1,), generator=rng).item())
        waveform = dataset[index]
        wave, mel = aligned_mel_segment(waveform, audio, segment_frames, generator=rng)
        mels.append(mel)
        waves.append(wave)
    return torch.stack(mels, dim=0).to(device), torch.stack(waves, dim=0).to(device)


def _append_log(path: Path, row: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    print(
        f"hifigan step={row['step']} generator={row['generator']:.4f} "
        f"discriminator={row['discriminator']:.4f} mel={row['mel']:.4f}",
        flush=True,
    )
