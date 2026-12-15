"""Educational encoder-decoder TTS.

Persian token ids go through an embedding and a bidirectional LSTM. Each
decoder step runs Bahdanau attention over the encoder states, updates a GRU,
and predicts one mel frame plus a stop logit.

Teacher forcing feeds the previous ground-truth frame. Autoregressive
generation feeds the frame predicted at the previous step, so inference does
not read the target mel. Padded token positions are masked before the softmax,
and padded mel frames are ignored by the loss.

The hidden sizes are intentionally small. This is not the later Tacotron 2
model and it does not include a neural vocoder.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from torch import nn


@dataclass(frozen=True)
class MiniTTSConfig:
    """Widths for the educational Mini TTS model."""

    embedding_dim: int = 64
    encoder_hidden: int = 64
    decoder_hidden: int = 128
    attention_dim: int = 64
    dropout: float = 0.0
    stop_loss_weight: float = 1.0
    learning_rate: float = 1e-3
    grad_clip: float = 1.0
    max_inference_steps: int = 40
    stop_threshold: float = 0.5
    griffin_lim_iterations: int = 16

    @property
    def encoder_output_dim(self) -> int:
        return self.encoder_hidden * 2


def load_mini_tts_config(path: str | Path | None = None) -> MiniTTSConfig:
    """Load ``configs/tts/mini.yaml`` or an explicit path."""
    config_path = Path(path) if path is not None else _default_config_path()
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{config_path} must contain a mapping.")
    model = loaded.get("model", {})
    training = loaded.get("training", {})
    inference = loaded.get("inference", {})
    return MiniTTSConfig(
        embedding_dim=int(model.get("embedding_dim", 64)),
        encoder_hidden=int(model.get("encoder_hidden", 64)),
        decoder_hidden=int(model.get("decoder_hidden", 128)),
        attention_dim=int(model.get("attention_dim", 64)),
        dropout=float(model.get("dropout", 0.0)),
        stop_loss_weight=float(training.get("stop_loss_weight", 1.0)),
        learning_rate=float(training.get("learning_rate", 1e-3)),
        grad_clip=float(training.get("grad_clip", 1.0)),
        max_inference_steps=int(inference.get("max_steps", 40)),
        stop_threshold=float(inference.get("stop_threshold", 0.5)),
        griffin_lim_iterations=int(inference.get("griffin_lim_iterations", 16)),
    )


class BahdanauAttention(nn.Module):
    """Additive attention from a decoder state onto encoder states.

    The score of encoder step ``i`` is

        e_i = v tanh(W_q q + W_k h_i)

    Masked positions are set to a large negative number before the softmax.
    The context vector is the weighted sum of encoder states.
    """

    def __init__(self, encoder_dim: int, decoder_dim: int, attention_dim: int) -> None:
        super().__init__()
        self.query = nn.Linear(decoder_dim, attention_dim, bias=False)
        self.key = nn.Linear(encoder_dim, attention_dim, bias=False)
        self.energy = nn.Linear(attention_dim, 1, bias=False)

    def forward(
        self,
        decoder_state: torch.Tensor,
        encoder_outputs: torch.Tensor,
        encoder_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query = self.query(decoder_state).unsqueeze(1)
        keys = self.key(encoder_outputs)
        scores = self.energy(torch.tanh(query + keys)).squeeze(-1)
        scores = scores.masked_fill(~encoder_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights


class MiniTTS(nn.Module):
    """Token encoder, attention, and autoregressive mel decoder."""

    def __init__(self, vocab_size: int, pad_id: int, n_mels: int, config: MiniTTSConfig) -> None:
        super().__init__()
        if vocab_size < 2:
            raise ValueError("vocab_size must include at least pad and one token.")
        self.pad_id = pad_id
        self.n_mels = n_mels
        self.config = config
        self.embedding = nn.Embedding(vocab_size, config.embedding_dim, padding_idx=pad_id)
        self.encoder = nn.LSTM(
            config.embedding_dim,
            config.encoder_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.encoder_dropout = nn.Dropout(config.dropout)
        encoder_dim = config.encoder_output_dim
        self.attention = BahdanauAttention(encoder_dim, config.decoder_hidden, config.attention_dim)
        self.decoder = nn.GRUCell(n_mels + encoder_dim, config.decoder_hidden)
        self.state_projection = nn.Linear(encoder_dim, config.decoder_hidden)
        self.mel_projection = nn.Linear(config.decoder_hidden + encoder_dim, n_mels)
        self.stop_projection = nn.Linear(config.decoder_hidden + encoder_dim, 1)

    def encode(
        self,
        tokens: torch.Tensor,
        token_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return encoder states ``(batch, text, 2 * hidden)`` and a valid-token mask."""
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape (batch, text).")
        embedded = self.encoder_dropout(self.embedding(tokens))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            token_lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        encoded, _state = self.encoder(packed)
        encoded, _ = nn.utils.rnn.pad_packed_sequence(encoded, batch_first=True)
        mask = _length_mask(token_lengths, encoded.shape[1], encoded.device)
        return encoded, mask

    def initial_state(
        self, encoder_outputs: torch.Tensor, encoder_mask: torch.Tensor
    ) -> torch.Tensor:
        """Initialize the GRU from the masked mean of the encoder."""
        weights = encoder_mask.unsqueeze(-1).to(encoder_outputs.dtype)
        pooled = (encoder_outputs * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return torch.tanh(self.state_projection(pooled))

    def decode_step(
        self,
        previous_mel: torch.Tensor,
        state: torch.Tensor,
        encoder_outputs: torch.Tensor,
        encoder_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict one mel frame from the previous frame and the encoder."""
        context, alignment = self.attention(state, encoder_outputs, encoder_mask)
        state = self.decoder(torch.cat([previous_mel, context], dim=-1), state)
        features = torch.cat([state, context], dim=-1)
        mel = self.mel_projection(features)
        stop = self.stop_projection(features).squeeze(-1)
        return mel, stop, state, alignment

    def forward(
        self,
        tokens: torch.Tensor,
        token_lengths: torch.Tensor,
        mels: torch.Tensor,
        mel_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Teacher-forced decoding.

        ``mels`` is ``(batch, mel_frames, n_mels)``. The frame fed into step
        ``t`` is the ground-truth frame ``t - 1``, or zeros at the first step.
        """
        if mels.ndim != 3 or mels.shape[-1] != self.n_mels:
            raise ValueError(f"mels must have shape (batch, frames, {self.n_mels}).")
        encoded, mask = self.encode(tokens, token_lengths)
        state = self.initial_state(encoded, mask)
        batch, frames, _mel = mels.shape
        previous = mels.new_zeros(batch, self.n_mels)
        predicted_frames: list[torch.Tensor] = []
        stop_logits: list[torch.Tensor] = []
        alignments: list[torch.Tensor] = []
        for frame_index in range(frames):
            mel, stop, state, alignment = self.decode_step(previous, state, encoded, mask)
            predicted_frames.append(mel)
            stop_logits.append(stop)
            alignments.append(alignment)
            previous = mels[:, frame_index]
        return (
            torch.stack(predicted_frames, dim=1),
            torch.stack(stop_logits, dim=1),
            torch.stack(alignments, dim=1),
        )

    def generate(
        self,
        tokens: torch.Tensor,
        *,
        max_steps: int | None = None,
        stop_threshold: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Autoregressive decoding from token ids alone.

        ``tokens`` is ``(text,)`` or ``(1, text)``. Returns log-mel
        ``(frames, n_mels)``, stop probabilities ``(frames,)``, and alignment
        ``(frames, text)``.
        """
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(0)
        if tokens.shape[0] != 1:
            raise ValueError("generate decodes one utterance at a time.")
        steps = self.config.max_inference_steps if max_steps is None else max_steps
        threshold = self.config.stop_threshold if stop_threshold is None else stop_threshold
        lengths = torch.tensor([tokens.shape[1]], device=tokens.device)
        encoded, mask = self.encode(tokens, lengths)
        state = self.initial_state(encoded, mask)
        previous = encoded.new_zeros(1, self.n_mels)
        frames: list[torch.Tensor] = []
        stops: list[torch.Tensor] = []
        alignments: list[torch.Tensor] = []
        for _step in range(steps):
            mel, stop, state, alignment = self.decode_step(previous, state, encoded, mask)
            frames.append(mel.squeeze(0))
            probability = torch.sigmoid(stop).squeeze(0)
            stops.append(probability)
            alignments.append(alignment.squeeze(0))
            if bool(probability.item() > threshold) and len(frames) > 1:
                break
            previous = mel
        return torch.stack(frames, dim=0), torch.stack(stops, dim=0), torch.stack(alignments, dim=0)


def _length_mask(lengths: torch.Tensor, width: int, device: torch.device) -> torch.Tensor:
    positions = torch.arange(width, device=device).unsqueeze(0)
    return positions < lengths.unsqueeze(1)


def _default_config_path() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "tts" / "mini.yaml"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Could not find configs/tts/mini.yaml")


def count_parameters(module: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def finite_gradients(module: nn.Module) -> bool:
    """Return whether every existing gradient is finite."""
    gradients = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
    if not gradients:
        return False
    return all(bool(torch.isfinite(gradient).all().item()) for gradient in gradients)
