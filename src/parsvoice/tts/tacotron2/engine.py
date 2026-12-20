"""Train Mini Tacotron 2 on prepared text-mel pairs.

Teacher forcing uses the ground-truth previous frame. Mel tensors from the
dataset are ``(n_mels, frames)`` and are transposed to ``(frames, n_mels)``
before the model sees them. Length bucketing keeps a short clip from being
padded to a much longer one.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from parsvoice.audio.config import load_named_audio_config
from parsvoice.data.cache import MelFeatureCache
from parsvoice.data.collate import length_batches
from parsvoice.data.datasets import SpeechManifestDataset
from parsvoice.data.manifests import read_manifest
from parsvoice.tokenizers.tts import PAD, build_tts_tokenizer, encode_utterance
from parsvoice.tts.checkpoint import load_checkpoint, save_checkpoint
from parsvoice.tts.tacotron2.loss import tacotron2_loss
from parsvoice.tts.tacotron2.model import Tacotron2Mini, load_tacotron2_mini_config
from parsvoice.tts.tacotron2.train import save_alignment_figure


@dataclass(frozen=True)
class TacotronTrainResult:
    """Measured values from one Tacotron 2 training run."""

    steps: int
    seconds: float
    last_loss: float
    checkpoint: str
    peak_allocated_bytes: int | None


class TacotronSpeechDataset(Dataset[dict[str, torch.Tensor]]):
    """Encode prepared speech rows as token ids and log-mel frames."""

    def __init__(
        self,
        rows: list[dict[str, object]],
        cache_dir: str | Path | None = None,
    ) -> None:
        self.tokenizer = build_tts_tokenizer()
        self.audio = load_named_audio_config("tts")
        cache = MelFeatureCache(cache_dir) if cache_dir is not None else None
        self.speech = SpeechManifestDataset(
            rows,
            target_sample_rate=self.audio.sample_rate,
            audio_config=self.audio,
            feature_cache=cache,
        )
        self.rows = rows

    def __len__(self) -> int:
        return len(self.speech)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.speech[index]
        text = str(item["normalized_text"])
        tokens = torch.tensor(encode_utterance(self.tokenizer, text), dtype=torch.long)
        mel = item["mel"]
        if not isinstance(mel, torch.Tensor):
            raise TypeError("mel must be a tensor.")
        if mel.ndim != 2 or mel.shape[0] != self.audio.n_mels:
            raise ValueError(f"Expected mel shape ({self.audio.n_mels}, frames).")
        return {"tokens": tokens, "mel": mel.transpose(0, 1).contiguous()}

    def mel_lengths(self) -> list[int]:
        lengths: list[int] = []
        for index in range(len(self)):
            lengths.append(int(self[index]["mel"].shape[0]))
        return lengths


def collate_tacotron(
    batch: list[dict[str, torch.Tensor]], pad_id: int
) -> dict[str, torch.Tensor]:
    """Pad tokens and mels. Mels stay ``(batch, frames, n_mels)``."""
    token_lengths = torch.tensor([item["tokens"].numel() for item in batch], dtype=torch.long)
    mel_lengths = torch.tensor([item["mel"].shape[0] for item in batch], dtype=torch.long)
    tokens = torch.full((len(batch), int(token_lengths.max())), pad_id, dtype=torch.long)
    n_mels = batch[0]["mel"].shape[1]
    mels = torch.zeros(len(batch), int(mel_lengths.max()), n_mels)
    for index, item in enumerate(batch):
        tokens[index, : item["tokens"].numel()] = item["tokens"]
        mels[index, : item["mel"].shape[0]] = item["mel"]
    return {
        "tokens": tokens,
        "token_lengths": token_lengths,
        "mels": mels,
        "mel_lengths": mel_lengths,
    }


def train_tacotron2(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    steps: int,
    batch_size: int = 8,
    bucket_width: int = 40,
    split: str = "train",
    cache_dir: str | Path | None = None,
    resume: str | Path | None = None,
    log_every: int = 20,
    save_every: int = 200,
    device: str | None = None,
    seed: int = 13,
) -> TacotronTrainResult:
    """Train Tacotron 2 for ``steps`` updates and write checkpoints."""
    if steps < 1 or batch_size < 1 or bucket_width < 1:
        raise ValueError("steps, batch_size, and bucket_width must be positive.")
    torch.manual_seed(seed)
    config = load_tacotron2_mini_config()
    tokenizer = build_tts_tokenizer()
    audio = load_named_audio_config("tts")
    target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rows = _split_rows(manifest_path, split)
    dataset = TacotronSpeechDataset(rows, cache_dir=cache_dir)
    model = Tacotron2Mini(tokenizer.vocab_size, tokenizer.token_id(PAD), audio.n_mels, config).to(
        target
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    start_step = 0
    if resume is not None:
        payload = load_checkpoint(
            resume,
            {"tacotron2": model},
            {"tacotron2": optimizer},
            map_location=target,
        )
        start_step = int(payload["step"])
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    batches = length_batches(dataset.mel_lengths(), batch_size=batch_size, width=bucket_width)
    if not batches:
        raise ValueError("Tacotron training needs at least one batch.")
    if target.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    last_loss = 0.0
    last_alignment: torch.Tensor | None = None
    pad_id = tokenizer.token_id(PAD)
    for step in range(start_step + 1, start_step + steps + 1):
        indexes = batches[(step - 1) % len(batches)]
        batch = collate_tacotron([dataset[index] for index in indexes], pad_id)
        tokens = batch["tokens"].to(target)
        token_lengths = batch["token_lengths"].to(target)
        mels = batch["mels"].to(target)
        mel_lengths = batch["mel_lengths"].to(target)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        mel_before, mel_after, gate_logits, alignment = model(
            tokens, token_lengths, mels, mel_lengths
        )
        loss, _mel, _post, _gate = tacotron2_loss(
            mel_before,
            mel_after,
            mels,
            gate_logits,
            mel_lengths,
            gate_weight=config.gate_loss_weight,
            alignment=alignment,
            token_lengths=token_lengths,
            guided_weight=config.guided_attention_weight,
            guided_sigma=config.guided_attention_sigma,
        )
        loss.backward()
        if config.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        last_loss = float(loss.detach().cpu())
        last_alignment = alignment.detach().cpu()
        if step % log_every == 0 or step == start_step + 1 or step == start_step + steps:
            _append_log(destination / "train.log", {"step": step, "loss": last_loss})
        if step % save_every == 0 or step == start_step + steps:
            save_checkpoint(
                destination / f"tacotron2_step_{step}.pt",
                step=step,
                modules={"tacotron2": model},
                optimizers={"tacotron2": optimizer},
            )
    final_path = destination / "tacotron2_last.pt"
    save_checkpoint(
        final_path,
        step=start_step + steps,
        modules={"tacotron2": model},
        optimizers={"tacotron2": optimizer},
    )
    if last_alignment is not None:
        save_alignment_figure(last_alignment[0], destination / "alignment.png")
    peak = int(torch.cuda.max_memory_allocated()) if target.type == "cuda" else None
    return TacotronTrainResult(
        steps=steps,
        seconds=time.perf_counter() - started,
        last_loss=last_loss,
        checkpoint=str(final_path),
        peak_allocated_bytes=peak,
    )


def evaluate_tacotron2(
    model: Tacotron2Mini,
    manifest_path: str | Path,
    *,
    split: str = "validation",
    cache_dir: str | Path | None = None,
    device: str | None = None,
) -> float:
    """Return the mean teacher-forced loss on one split."""
    config = load_tacotron2_mini_config()
    tokenizer = build_tts_tokenizer()
    target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rows = _split_rows(manifest_path, split)
    dataset = TacotronSpeechDataset(rows, cache_dir=cache_dir)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=lambda batch: collate_tacotron(batch, tokenizer.token_id(PAD)),
    )
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            tokens = batch["tokens"].to(target)
            token_lengths = batch["token_lengths"].to(target)
            mels = batch["mels"].to(target)
            mel_lengths = batch["mel_lengths"].to(target)
            mel_before, mel_after, gate_logits, _alignment = model(
                tokens, token_lengths, mels, mel_lengths
            )
            loss, *_ = tacotron2_loss(
                mel_before,
                mel_after,
                mels,
                gate_logits,
                mel_lengths,
                gate_weight=config.gate_loss_weight,
                alignment=_alignment,
                token_lengths=token_lengths,
                guided_weight=config.guided_attention_weight,
                guided_sigma=config.guided_attention_sigma,
            )
            total += float(loss.detach().cpu())
            count += 1
    if count == 0:
        raise ValueError("Validation split is empty.")
    return total / count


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


def _append_log(path: Path, row: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    print(f"tacotron2 step={row['step']} loss={row['loss']:.4f}", flush=True)
