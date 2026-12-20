"""Mini Tacotron 2, implemented from Shen et al. 2018.

The data flow follows the paper:

    token ids
      -> embedding
      -> convolutional encoder
      -> bidirectional LSTM
      -> location-sensitive attention
      -> attention RNN, prenet, and decoder RNN
      -> mel projection and gate
      -> convolutional postnet residual

Teacher forcing feeds the previous ground-truth mel frame. ``generate`` feeds
the decoder's own pre-postnet frame and never reads the target mel. The
postnet is a non-causal convolution, so it runs once on the finished frame
sequence rather than inside the autoregressive loop.

The prenet dropout stays active in ``eval`` mode. That is the paper's
information bottleneck. Encoder dropout follows the usual train/eval switch.

Differences from the 512/1024-unit system are listed in ``docs/tacotron2-mini.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch import nn


@dataclass(frozen=True)
class Tacotron2MiniConfig:
    """Configurable widths for the compact Tacotron 2."""

    embedding_dim: int = 256
    encoder_conv_channels: int = 256
    encoder_conv_layers: int = 3
    encoder_kernel_size: int = 5
    encoder_dropout: float = 0.5
    encoder_lstm_hidden: int = 128
    attention_dim: int = 128
    attention_rnn_dim: int = 256
    location_filters: int = 32
    location_kernel_size: int = 31
    prenet_dim: int = 128
    prenet_layers: int = 2
    prenet_dropout: float = 0.5
    decoder_dim: int = 256
    decoder_layers: int = 2
    postnet_channels: int = 256
    postnet_layers: int = 5
    postnet_kernel_size: int = 5
    learning_rate: float = 1e-3
    gate_loss_weight: float = 1.0
    guided_attention_weight: float = 1.0
    guided_attention_sigma: float = 0.2
    grad_clip: float = 1.0
    max_decoder_steps: int = 1200
    gate_threshold: float = 0.5

    def __post_init__(self) -> None:
        if self.encoder_conv_layers < 1 or self.postnet_layers < 1 or self.decoder_layers < 1:
            raise ValueError("Encoder, decoder, and postnet need at least one layer.")
        if self.encoder_kernel_size % 2 == 0 or self.postnet_kernel_size % 2 == 0:
            raise ValueError("Convolution kernels must be odd so length is preserved.")
        if self.location_kernel_size % 2 == 0:
            raise ValueError("The location kernel must be odd.")
        if self.prenet_layers < 1:
            raise ValueError("The prenet needs at least one layer.")
        if self.guided_attention_weight < 0 or self.guided_attention_sigma <= 0:
            raise ValueError("Guided attention weight must be >= 0 and sigma must be positive.")

    @property
    def encoder_dim(self) -> int:
        return self.encoder_lstm_hidden * 2


def load_tacotron2_mini_config(path: str | Path | None = None) -> Tacotron2MiniConfig:
    """Load ``configs/tts/tacotron2_mini.yaml`` or an explicit path."""
    config_path = Path(path) if path is not None else _default_config_path()
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{config_path} must contain a mapping.")
    model = loaded.get("model", {})
    training = loaded.get("training", {})
    inference = loaded.get("inference", {})
    return Tacotron2MiniConfig(
        embedding_dim=int(model.get("embedding_dim", 256)),
        encoder_conv_channels=int(model.get("encoder_conv_channels", 256)),
        encoder_conv_layers=int(model.get("encoder_conv_layers", 3)),
        encoder_kernel_size=int(model.get("encoder_kernel_size", 5)),
        encoder_dropout=float(model.get("encoder_dropout", 0.5)),
        encoder_lstm_hidden=int(model.get("encoder_lstm_hidden", 128)),
        attention_dim=int(model.get("attention_dim", 128)),
        attention_rnn_dim=int(model.get("attention_rnn_dim", 256)),
        location_filters=int(model.get("location_filters", 32)),
        location_kernel_size=int(model.get("location_kernel_size", 31)),
        prenet_dim=int(model.get("prenet_dim", 128)),
        prenet_layers=int(model.get("prenet_layers", 2)),
        prenet_dropout=float(model.get("prenet_dropout", 0.5)),
        decoder_dim=int(model.get("decoder_dim", 256)),
        decoder_layers=int(model.get("decoder_layers", 2)),
        postnet_channels=int(model.get("postnet_channels", 256)),
        postnet_layers=int(model.get("postnet_layers", 5)),
        postnet_kernel_size=int(model.get("postnet_kernel_size", 5)),
        learning_rate=float(training.get("learning_rate", 1e-3)),
        gate_loss_weight=float(training.get("gate_loss_weight", 1.0)),
        guided_attention_weight=float(training.get("guided_attention_weight", 1.0)),
        guided_attention_sigma=float(training.get("guided_attention_sigma", 0.2)),
        grad_clip=float(training.get("grad_clip", 1.0)),
        max_decoder_steps=int(inference.get("max_decoder_steps", 1200)),
        gate_threshold=float(inference.get("gate_threshold", 0.5)),
    )


class Prenet(nn.Module):
    """Bottleneck applied to the previous mel frame.

    Dropout is forced on, including when the parent module is in ``eval``
    mode. The paper uses this so the decoder cannot rely on a single previous
    frame.
    """

    def __init__(self, input_dim: int, hidden_dim: int, layers: int, dropout: float) -> None:
        super().__init__()
        sizes = [input_dim] + [hidden_dim] * layers
        self.layers = nn.ModuleList(
            nn.Linear(sizes[index], sizes[index + 1]) for index in range(layers)
        )
        self.dropout = dropout

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        hidden = frames
        for layer in self.layers:
            hidden = F.relu(layer(hidden))
            hidden = F.dropout(hidden, p=self.dropout, training=True)
        return hidden


class Encoder(nn.Module):
    """Embedding, same-length convolutions, and a bidirectional LSTM."""

    def __init__(self, vocab_size: int, pad_id: int, config: Tacotron2MiniConfig) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, config.embedding_dim, padding_idx=pad_id)
        blocks: list[nn.Module] = []
        in_channels = config.embedding_dim
        padding = config.encoder_kernel_size // 2
        for _ in range(config.encoder_conv_layers):
            blocks.append(
                nn.Sequential(
                    nn.Conv1d(
                        in_channels,
                        config.encoder_conv_channels,
                        config.encoder_kernel_size,
                        padding=padding,
                    ),
                    nn.BatchNorm1d(config.encoder_conv_channels),
                    nn.ReLU(),
                    nn.Dropout(config.encoder_dropout),
                )
            )
            in_channels = config.encoder_conv_channels
        self.convolutions = nn.ModuleList(blocks)
        self.lstm = nn.LSTM(
            config.encoder_conv_channels,
            config.encoder_lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

    def forward(
        self,
        tokens: torch.Tensor,
        token_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape (batch, text).")
        hidden = self.embedding(tokens).transpose(1, 2)
        for convolution in self.convolutions:
            hidden = convolution(hidden)
        hidden = hidden.transpose(1, 2)
        mask = length_mask(token_lengths, hidden.shape[1], hidden.device)
        hidden = hidden * mask.unsqueeze(-1).to(hidden.dtype)
        packed = nn.utils.rnn.pack_padded_sequence(
            hidden,
            token_lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        encoded, _state = self.lstm(packed)
        encoded, _lengths = nn.utils.rnn.pad_packed_sequence(
            encoded,
            batch_first=True,
            total_length=tokens.shape[1],
        )
        encoded = encoded * mask.unsqueeze(-1).to(encoded.dtype)
        return encoded, mask


class LocationSensitiveAttention(nn.Module):
    """Additive attention with a convolution over cumulative alignments.

    The energy at decoder step ``t`` and encoder step ``i`` is

        e_{t,i} = v tanh(W_h h_i + W_s s_t + W_f f_{t,i})

    ``f`` is a convolution of the sum of attention weights from steps before
    ``t``. Positions outside the token length are masked.
    """

    def __init__(self, encoder_dim: int, query_dim: int, config: Tacotron2MiniConfig) -> None:
        super().__init__()
        self.memory = nn.Linear(encoder_dim, config.attention_dim, bias=False)
        self.query = nn.Linear(query_dim, config.attention_dim, bias=False)
        padding = config.location_kernel_size // 2
        self.location_conv = nn.Conv1d(
            1,
            config.location_filters,
            kernel_size=config.location_kernel_size,
            padding=padding,
            bias=False,
        )
        self.location_proj = nn.Linear(config.location_filters, config.attention_dim, bias=False)
        self.energy = nn.Linear(config.attention_dim, 1, bias=False)

    def project_memory(self, encoder_outputs: torch.Tensor) -> torch.Tensor:
        return self.memory(encoder_outputs)

    def forward(
        self,
        query: torch.Tensor,
        processed_memory: torch.Tensor,
        encoder_outputs: torch.Tensor,
        cumulative: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        location = self.location_conv(cumulative.unsqueeze(1)).transpose(1, 2)
        location = self.location_proj(location)
        scores = self.energy(
            torch.tanh(processed_memory + self.query(query).unsqueeze(1) + location)
        ).squeeze(-1)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights


class Postnet(nn.Module):
    """Non-causal residual network over a finished mel sequence."""

    def __init__(self, n_mels: int, channels: int, layers: int, kernel: int) -> None:
        super().__init__()
        padding = kernel // 2
        blocks: list[nn.Module] = []
        in_channels = n_mels
        for _ in range(layers - 1):
            blocks.append(
                nn.Sequential(
                    nn.Conv1d(in_channels, channels, kernel, padding=padding),
                    nn.BatchNorm1d(channels),
                    nn.Tanh(),
                )
            )
            in_channels = channels
        blocks.append(nn.Conv1d(in_channels, n_mels, kernel, padding=padding))
        self.layers = nn.ModuleList(blocks)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """``mel`` is ``(batch, frames, n_mels)``. The result is a residual."""
        hidden = mel.transpose(1, 2)
        for layer in self.layers:
            hidden = layer(hidden)
        return hidden.transpose(1, 2)


class Tacotron2Mini(nn.Module):
    """Compact Tacotron 2 acoustic model."""

    def __init__(
        self, vocab_size: int, pad_id: int, n_mels: int, config: Tacotron2MiniConfig
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.n_mels = n_mels
        self.config = config
        self.encoder = Encoder(vocab_size, pad_id, config)
        self.prenet = Prenet(n_mels, config.prenet_dim, config.prenet_layers, config.prenet_dropout)
        encoder_dim = config.encoder_dim
        self.attention_rnn = nn.LSTMCell(config.prenet_dim + encoder_dim, config.attention_rnn_dim)
        self.attention = LocationSensitiveAttention(encoder_dim, config.attention_rnn_dim, config)
        self.decoder_rnns = nn.ModuleList(
            [
                nn.LSTMCell(
                    config.attention_rnn_dim + encoder_dim if index == 0 else config.decoder_dim,
                    config.decoder_dim,
                )
                for index in range(config.decoder_layers)
            ]
        )
        self.mel_projection = nn.Linear(config.decoder_dim + encoder_dim, n_mels)
        self.gate_projection = nn.Linear(config.decoder_dim + encoder_dim, 1)
        self.postnet = Postnet(
            n_mels,
            config.postnet_channels,
            config.postnet_layers,
            config.postnet_kernel_size,
        )

    def forward(
        self,
        tokens: torch.Tensor,
        token_lengths: torch.Tensor,
        mels: torch.Tensor,
        mel_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Teacher-forced decoding.

        Returns mel-before-postnet, mel-after-postnet, gate logits, and
        alignment. Mel tensors are ``(batch, frames, n_mels)``.
        """
        if mels.ndim != 3 or mels.shape[-1] != self.n_mels:
            raise ValueError(f"mels must have shape (batch, frames, {self.n_mels}).")
        encoded, mask = self.encoder(tokens, token_lengths)
        memory = self.attention.project_memory(encoded)
        state = _initial_state(encoded, self.config)
        previous = mels.new_zeros(mels.shape[0], self.n_mels)
        predicted: list[torch.Tensor] = []
        gates: list[torch.Tensor] = []
        alignments: list[torch.Tensor] = []
        for frame_index in range(mels.shape[1]):
            mel, gate, state, alignment = self._step(previous, state, encoded, memory, mask)
            predicted.append(mel)
            gates.append(gate)
            alignments.append(alignment)
            previous = mels[:, frame_index]
        mel_before = torch.stack(predicted, dim=1)
        mel_after = mel_before + self.postnet(mel_before)
        return mel_before, mel_after, torch.stack(gates, dim=1), torch.stack(alignments, dim=1)

    def generate(
        self,
        tokens: torch.Tensor,
        *,
        max_steps: int | None = None,
        gate_threshold: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Autoregressive decoding of one utterance, without target mels.

        Returns postnet mel ``(frames, n_mels)``, pre-postnet mel, gate
        probabilities, and alignment ``(frames, text)``.
        """
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(0)
        if tokens.shape[0] != 1:
            raise ValueError("generate decodes one utterance at a time.")
        steps = self.config.max_decoder_steps if max_steps is None else max_steps
        threshold = self.config.gate_threshold if gate_threshold is None else gate_threshold
        if steps < 1:
            raise ValueError("max_steps must be positive.")
        was_training = self.training
        self.eval()
        lengths = torch.tensor([tokens.shape[1]], device=tokens.device)
        encoded, mask = self.encoder(tokens, lengths)
        memory = self.attention.project_memory(encoded)
        state = _initial_state(encoded, self.config)
        previous = encoded.new_zeros(1, self.n_mels)
        mels: list[torch.Tensor] = []
        gates: list[torch.Tensor] = []
        alignments: list[torch.Tensor] = []
        for _step in range(steps):
            mel, gate, state, alignment = self._step(previous, state, encoded, memory, mask)
            mels.append(mel.squeeze(0))
            probability = torch.sigmoid(gate).squeeze(0)
            gates.append(probability)
            alignments.append(alignment.squeeze(0))
            if bool(probability.detach().item() > threshold) and len(mels) > 1:
                break
            previous = mel
        mel_before = torch.stack(mels, dim=0)
        mel_after = mel_before + self.postnet(mel_before.unsqueeze(0)).squeeze(0)
        if was_training:
            self.train()
        return (
            mel_after,
            mel_before,
            torch.stack(gates, dim=0),
            torch.stack(alignments, dim=0),
        )

    def _step(
        self,
        previous_mel: torch.Tensor,
        state: dict[str, torch.Tensor],
        encoded: torch.Tensor,
        memory: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        prenet_out = self.prenet(previous_mel)
        attention_input = torch.cat([prenet_out, state["context"]], dim=-1)
        attention_hidden, attention_cell = self.attention_rnn(
            attention_input,
            (state["attention_hidden"], state["attention_cell"]),
        )
        context, alignment = self.attention(
            attention_hidden,
            memory,
            encoded,
            state["cumulative"],
            mask,
        )
        decoder_input = torch.cat([attention_hidden, context], dim=-1)
        hidden_states: list[torch.Tensor] = []
        cell_states: list[torch.Tensor] = []
        layer_input = decoder_input
        for index, cell in enumerate(self.decoder_rnns):
            hidden, cell_state = cell(
                layer_input, (state["decoder_hidden"][index], state["decoder_cell"][index])
            )
            hidden_states.append(hidden)
            cell_states.append(cell_state)
            layer_input = hidden
        features = torch.cat([hidden_states[-1], context], dim=-1)
        mel = self.mel_projection(features)
        gate = self.gate_projection(features).squeeze(-1)
        new_state = {
            "context": context,
            "attention_hidden": attention_hidden,
            "attention_cell": attention_cell,
            "decoder_hidden": hidden_states,
            "decoder_cell": cell_states,
            "cumulative": state["cumulative"] + alignment,
        }
        return mel, gate, new_state, alignment


def length_mask(lengths: torch.Tensor, width: int, device: torch.device) -> torch.Tensor:
    """True for positions ``0 .. length-1``."""
    positions = torch.arange(width, device=device).unsqueeze(0)
    return positions < lengths.unsqueeze(1)


def _initial_state(encoded: torch.Tensor, config: Tacotron2MiniConfig) -> dict[str, torch.Tensor]:
    batch = encoded.shape[0]
    return {
        "context": encoded.new_zeros(batch, config.encoder_dim),
        "attention_hidden": encoded.new_zeros(batch, config.attention_rnn_dim),
        "attention_cell": encoded.new_zeros(batch, config.attention_rnn_dim),
        "decoder_hidden": [
            encoded.new_zeros(batch, config.decoder_dim) for _ in range(config.decoder_layers)
        ],
        "decoder_cell": [
            encoded.new_zeros(batch, config.decoder_dim) for _ in range(config.decoder_layers)
        ],
        "cumulative": encoded.new_zeros(batch, encoded.shape[1]),
    }


def count_parameters(module: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def finite_gradients(module: nn.Module) -> bool:
    """Return whether every existing gradient is finite."""
    gradients = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
    if not gradients:
        return False
    return all(bool(torch.isfinite(gradient).all().item()) for gradient in gradients)


def _default_config_path() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "tts" / "tacotron2_mini.yaml"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Could not find configs/tts/tacotron2_mini.yaml")
