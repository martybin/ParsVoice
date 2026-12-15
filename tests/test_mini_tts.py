"""Tests for the educational Mini TTS model."""

import torch

from parsvoice.audio.config import load_named_audio_config
from parsvoice.audio.waveform import load_wav
from parsvoice.tokenizers.tts import PAD, build_tts_tokenizer
from parsvoice.tts.mini.loss import mini_tts_loss
from parsvoice.tts.mini.model import MiniTTS, finite_gradients, load_mini_tts_config
from parsvoice.tts.mini.synthesize import save_alignment_figure, save_waveform, synthesize_tokens
from parsvoice.tts.mini.synthetic import build_synthetic_pairs
from parsvoice.tts.mini.train import overfit_tiny_dataset, validation_loss


def _model(device: torch.device) -> MiniTTS:
    tokenizer = build_tts_tokenizer()
    audio = load_named_audio_config("tts")
    model = MiniTTS(
        tokenizer.vocab_size,
        tokenizer.token_id(PAD),
        audio.n_mels,
        load_mini_tts_config(),
    )
    return model.to(device)


def test_forward_backward_shapes_mask_and_finite_gradients() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _model(device)
    tokens = torch.tensor([[7, 8, 9, 4, 0, 0], [3, 5, 6, 8, 9, 2]], device=device)
    token_lengths = torch.tensor([4, 6], device=device)
    mels = torch.randn(2, 5, model.n_mels, device=device)
    mel_lengths = torch.tensor([3, 5], device=device)
    predicted, stop_logits, alignment = model(tokens, token_lengths, mels, mel_lengths)
    assert predicted.shape == (2, 5, model.n_mels)
    assert stop_logits.shape == (2, 5)
    assert alignment.shape == (2, 5, 6)
    assert torch.allclose(alignment.sum(dim=-1), torch.ones(2, 5, device=device), atol=1e-4)
    assert float(alignment[0, :, 4:].abs().sum().detach()) < 1e-3
    loss, mel_loss, stop_loss = mini_tts_loss(
        predicted,
        mels,
        stop_logits,
        mel_lengths,
        stop_weight=model.config.stop_loss_weight,
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(mel_loss)
    assert torch.isfinite(stop_loss)
    assert finite_gradients(model)


def test_tiny_overfit_and_autoregressive_waveform(tmp_path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    pairs = build_synthetic_pairs(32)
    train_pairs = pairs[:28]
    validation_pairs = pairs[28:]
    model = _model(device)
    before = validation_loss(
        model,
        train_pairs,
        batch_size=8,
        stop_weight=model.config.stop_loss_weight,
    )
    result = overfit_tiny_dataset(
        model,
        train_pairs,
        validation_pairs,
        steps=80,
        batch_size=8,
        learning_rate=model.config.learning_rate,
        stop_weight=model.config.stop_loss_weight,
        grad_clip=model.config.grad_clip,
    )
    assert result.train_loss_last < result.train_loss_first * 0.5
    assert result.train_loss_last < before
    token_ids, target = pairs[0]
    waveform, log_mel, alignment = synthesize_tokens(
        model,
        token_ids,
        load_named_audio_config("tts"),
        max_steps=target.shape[0],
        griffin_lim_iterations=8,
    )
    assert log_mel.shape[-1] == model.n_mels
    assert alignment.shape[0] == log_mel.shape[0]
    assert torch.isfinite(waveform).all()
    path = save_waveform(waveform, 22050, tmp_path / "mini.wav")
    loaded, rate = load_wav(path)
    assert rate == 22050
    assert loaded.shape[0] > 100
    assert abs(float(loaded.max())) > 1e-4
    figure = save_alignment_figure(alignment, tmp_path / "attention.png")
    assert figure.read_bytes().startswith(b"\x89PNG")
