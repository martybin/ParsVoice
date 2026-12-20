"""Tests for the compact Tacotron 2 acoustic model."""

from dataclasses import replace

import torch

from parsvoice.audio.config import load_named_audio_config
from parsvoice.audio.waveform import load_wav, save_wav
from parsvoice.tokenizers.tts import PAD, build_tts_tokenizer
from parsvoice.tts.mini.synthetic import build_synthetic_pairs
from parsvoice.tts.tacotron2.loss import guided_attention_loss, tacotron2_loss
from parsvoice.tts.tacotron2.model import (
    Prenet,
    Tacotron2Mini,
    Tacotron2MiniConfig,
    finite_gradients,
    load_tacotron2_mini_config,
)
from parsvoice.tts.tacotron2.synthesize import log_mel_to_waveform
from parsvoice.tts.tacotron2.train import train_steps


def _small_config(**overrides: object) -> Tacotron2MiniConfig:
    config = Tacotron2MiniConfig(
        embedding_dim=32,
        encoder_conv_channels=32,
        encoder_conv_layers=3,
        encoder_kernel_size=5,
        encoder_dropout=0.0,
        encoder_lstm_hidden=16,
        attention_dim=16,
        attention_rnn_dim=32,
        location_filters=4,
        location_kernel_size=7,
        prenet_dim=16,
        prenet_layers=2,
        prenet_dropout=0.0,
        decoder_dim=32,
        decoder_layers=2,
        postnet_channels=16,
        postnet_layers=5,
        postnet_kernel_size=5,
    )
    return replace(config, **overrides) if overrides else config


def _model(config: Tacotron2MiniConfig, device: torch.device) -> Tacotron2Mini:
    tokenizer = build_tts_tokenizer()
    audio = load_named_audio_config("tts")
    return Tacotron2Mini(tokenizer.vocab_size, tokenizer.token_id(PAD), audio.n_mels, config).to(
        device
    )


def test_yaml_keeps_the_paper_structure_at_a_smaller_width() -> None:
    config = load_tacotron2_mini_config()
    assert config.encoder_conv_layers == 3
    assert config.encoder_kernel_size == 5
    assert config.location_filters == 32
    assert config.location_kernel_size == 31
    assert config.prenet_layers == 2
    assert config.prenet_dropout == 0.5
    assert config.decoder_layers == 2
    assert config.postnet_layers == 5
    assert config.encoder_conv_channels < 512
    assert config.attention_rnn_dim < 1024
    assert config.decoder_dim < 1024
    assert config.max_decoder_steps == 1200
    assert config.guided_attention_weight == 1.0
    assert config.guided_attention_sigma == 0.2


def test_prenet_dropout_stays_on_during_eval() -> None:
    prenet = Prenet(8, 16, 2, 0.5)
    prenet.eval()
    frames = torch.ones(4, 8)
    assert not torch.equal(prenet(frames), prenet(frames))


def test_forward_backward_masks_and_stop_rules() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _model(_small_config(), device)
    tokens = torch.tensor([[7, 8, 9, 4, 0, 0], [3, 5, 6, 8, 9, 2]], device=device)
    token_lengths = torch.tensor([4, 6], device=device)
    target = torch.randn(2, 5, model.n_mels, device=device)
    mel_lengths = torch.tensor([3, 5], device=device)
    before, after, gates, alignment = model(tokens, token_lengths, target, mel_lengths)
    assert before.shape == (2, 5, model.n_mels)
    assert after.shape == before.shape
    assert not torch.allclose(before, after)
    assert gates.shape == (2, 5)
    assert alignment.shape == (2, 5, 6)
    assert torch.allclose(alignment.sum(dim=-1), torch.ones(2, 5, device=device), atol=1e-4)
    assert float(alignment[0, :, 4:].abs().sum().detach()) < 1e-3
    changed = target.clone()
    changed[:, 4] = 50
    padded_lengths = torch.tensor([3, 4], device=device)
    _total, mel_loss, post_loss, gate_loss = tacotron2_loss(
        target,
        target,
        changed,
        gates.detach(),
        padded_lengths,
    )
    assert float(mel_loss.detach()) < 1e-6
    assert float(post_loss.detach()) < 1e-6
    total, _mel, _post, _gate = tacotron2_loss(before, after, target, gates, mel_lengths)
    total.backward()
    assert torch.isfinite(_total) and torch.isfinite(gate_loss)
    assert finite_gradients(model)
    stopped = model.generate(tokens[1], max_steps=6, gate_threshold=-1.0)
    assert stopped[0].shape[0] == 2
    full = model.generate(tokens[1], max_steps=4, gate_threshold=2.0)
    assert full[0].shape == (4, model.n_mels)
    assert full[3].shape[0] == 4


def test_short_training_saves_alignment_and_a_waveform(tmp_path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    pairs = build_synthetic_pairs(4, duration_seconds=0.2)
    model = _model(_small_config(), device)
    record = train_steps(
        model,
        pairs,
        steps=4,
        batch_size=2,
        learning_rate=1e-3,
        gate_weight=1.0,
        grad_clip=1.0,
        alignment_path=tmp_path / "alignment.png",
    )
    assert len(record.losses) == 4
    assert all(loss == loss for loss in record.losses)
    assert (tmp_path / "alignment.png").read_bytes().startswith(b"\x89PNG")
    generated = model.generate(
        pairs[0][0].to(device),
        max_steps=pairs[0][1].shape[0],
        gate_threshold=2.0,
    )[0]
    waveform = log_mel_to_waveform(generated, load_named_audio_config("tts"), griffin_iterations=4)
    path = tmp_path / "tacotron.wav"
    save_wav(path, waveform.detach().cpu().numpy(), 22050)
    loaded, rate = load_wav(path)
    assert rate == 22050
    assert loaded.shape[0] > 50
    assert float(abs(loaded).max()) > 0


def test_guided_attention_prefers_a_diagonal_alignment() -> None:
    mel_lengths = torch.tensor([4])
    token_lengths = torch.tensor([4])
    diagonal = torch.eye(4).unsqueeze(0)
    reverse = torch.flip(diagonal, dims=[-1])
    diagonal_loss = guided_attention_loss(diagonal, mel_lengths, token_lengths)
    reverse_loss = guided_attention_loss(reverse, mel_lengths, token_lengths)
    assert float(diagonal_loss) < float(reverse_loss)
    padded = torch.zeros(1, 6, 6)
    padded[0, :4, :4] = torch.eye(4)
    padded_loss = guided_attention_loss(padded, mel_lengths, token_lengths)
    assert torch.allclose(diagonal_loss, padded_loss)
