"""Compact HiFi-GAN vocoder."""

from parsvoice.tts.hifigan.model import (
    HiFiGANGenerator,
    HiFiGANMiniConfig,
    MultiPeriodDiscriminator,
    MultiScaleDiscriminator,
    load_hifigan_mini_config,
)

__all__ = [
    "HiFiGANGenerator",
    "HiFiGANMiniConfig",
    "MultiPeriodDiscriminator",
    "MultiScaleDiscriminator",
    "load_hifigan_mini_config",
]
