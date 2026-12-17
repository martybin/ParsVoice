"""Tests for the compact HiFi-GAN vocoder."""

from dataclasses import replace

import torch

from parsvoice.audio.config import load_named_audio_config
from parsvoice.audio.waveform import load_wav, sample_tone, save_wav
from parsvoice.tts.hifigan.model import (
    HiFiGANGenerator,
    HiFiGANMiniConfig,
    MultiPeriodDiscriminator,
    MultiScaleDiscriminator,
    load_hifigan_mini_config,
)
from parsvoice.tts.hifigan.train import aligned_mel_segment, build_adam, gan_training_step


def _small_config() -> HiFiGANMiniConfig:
    return HiFiGANMiniConfig(
        upsample_rates=(8, 8, 2, 2),
        upsample_kernel_sizes=(16, 16, 4, 4),
        upsample_initial_channel=16,
        resblock_kernel_sizes=(3, 7),
        resblock_dilation_sizes=((1, 3), (1, 3)),
        periods=(2, 3, 5),
        mpd_channels=(4, 8, 8),
        msd_channels=(8, 8, 8, 8),
        segment_frames=4,
        lambda_mel=1.0,
        lambda_feature=1.0,
    )


def test_configured_upsampling_matches_the_tts_hop() -> None:
    audio = load_named_audio_config("tts")
    config = load_hifigan_mini_config()
    assert config.upsample_product == audio.hop_length == 256
    assert config.upsample_initial_channel < 512
    assert config.periods == (2, 3, 5, 7, 11)
    assert config.lambda_mel == 45.0
    assert config.lambda_feature == 2.0


def test_generator_length_matches_mel_frames_times_hop() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = _small_config()
    hop = config.upsample_product
    frames = 4
    generator = HiFiGANGenerator(n_mels=80, hop_length=hop, config=config).to(device)
    mel = torch.randn(2, 80, frames, device=device)
    audio = generator(mel)
    assert audio.shape == (2, frames * hop)
    assert torch.isfinite(audio).all()
    assert float(audio.abs().max()) <= 1.0


def test_segment_mel_frames_stay_aligned_with_audio() -> None:
    audio_config = load_named_audio_config("tts")
    waveform = torch.from_numpy(
        sample_tone(220, audio_config.sample_rate, audio_config.sample_rate)
    )
    segment, mel = aligned_mel_segment(waveform, audio_config, n_frames=8)
    assert segment.shape == (8 * audio_config.hop_length,)
    assert mel.shape == (audio_config.n_mels, 8)


def test_gan_step_is_finite_and_exports_audio(tmp_path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    config = _small_config()
    audio_config = load_named_audio_config("tts")
    generator = HiFiGANGenerator(audio_config.n_mels, config.upsample_product, config).to(device)
    multi_period = MultiPeriodDiscriminator(config.periods, config.mpd_channels).to(device)
    multi_scale = MultiScaleDiscriminator(config.msd_channels).to(device)
    waveform = torch.from_numpy(
        sample_tone(180, audio_config.sample_rate, audio_config.sample_rate // 2)
    )
    segment, mel = aligned_mel_segment(waveform, audio_config, config.segment_frames)
    batch_audio = segment.unsqueeze(0).to(device)
    batch_mel = mel.unsqueeze(0).to(device)
    result = gan_training_step(
        generator,
        multi_period,
        multi_scale,
        batch_mel,
        batch_audio,
        build_adam(generator, config),
        build_adam(nn_parameters(multi_period, multi_scale), config),
        config,
        audio_config,
    )
    assert result.waveform_length == config.segment_frames * audio_config.hop_length
    for value in (
        result.discriminator,
        result.generator,
        result.adversarial,
        result.feature_matching,
        result.mel,
    ):
        assert value == value
    generated = generator(batch_mel).detach().cpu().squeeze(0)
    path = tmp_path / "hifigan.wav"
    save_wav(path, generated.numpy(), audio_config.sample_rate)
    loaded, rate = load_wav(path)
    assert rate == audio_config.sample_rate
    assert loaded.shape[0] == generated.shape[0]
    assert abs(float(loaded.max())) > 0 or abs(float(loaded.min())) > 0


def nn_parameters(*modules: torch.nn.Module) -> torch.nn.Module:
    """Bundle discriminator parameters into one module for a single Adam."""
    bundle = torch.nn.Module()
    bundle.parts = torch.nn.ModuleList(modules)
    return bundle


def test_rejected_upsample_product() -> None:
    config = replace(_small_config(), upsample_rates=(2, 2), upsample_kernel_sizes=(4, 4))
    try:
        HiFiGANGenerator(80, hop_length=256, config=config)
    except ValueError as exc:
        assert "256" in str(exc)
    else:
        raise AssertionError("Mismatched hop should be rejected.")
