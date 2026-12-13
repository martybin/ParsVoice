"""Digital audio front end for ParsVoice.

Import the STT or TTS configuration and pass waveforms through the STFT,
log-mel, and Griffin-Lim functions. The numeric conventions live in
``docs/audio.md``.
"""

from parsvoice.audio.config import AudioConfig, load_audio_config, load_named_audio_config
from parsvoice.audio.dft import aliased_frequency, discrete_fourier_transform, dominant_frequency
from parsvoice.audio.griffin_lim import griffin_lim
from parsvoice.audio.mel import hz_to_mel, log_mel_spectrogram, mel_filterbank, mel_to_hz
from parsvoice.audio.stft import istft, stft, stft_frame_count
from parsvoice.audio.waveform import load_wav, peak_normalize, resample_audio, sample_tone, save_wav

__all__ = [
    "AudioConfig",
    "aliased_frequency",
    "discrete_fourier_transform",
    "dominant_frequency",
    "griffin_lim",
    "hz_to_mel",
    "istft",
    "load_audio_config",
    "load_named_audio_config",
    "load_wav",
    "log_mel_spectrogram",
    "mel_filterbank",
    "mel_to_hz",
    "peak_normalize",
    "resample_audio",
    "sample_tone",
    "save_wav",
    "stft",
    "stft_frame_count",
]
