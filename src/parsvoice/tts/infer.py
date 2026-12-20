"""Standalone Persian TTS inference.

Text is normalized with the TTS policy, encoded as graphemes, decoded by
Tacotron 2 into a log-mel, and turned into a waveform by HiFi-GAN or by the
Griffin-Lim baseline. Untrained weights can run, but they do not imply
intelligible speech.
"""

from __future__ import annotations

from pathlib import Path

import torch

from parsvoice.audio.config import load_named_audio_config
from parsvoice.audio.waveform import save_wav
from parsvoice.text.normalize import TextTask, normalize_text
from parsvoice.tokenizers.tts import PAD, build_tts_tokenizer, encode_utterance
from parsvoice.tts.checkpoint import load_checkpoint
from parsvoice.tts.hifigan.model import HiFiGANGenerator, load_hifigan_mini_config
from parsvoice.tts.tacotron2.model import Tacotron2Mini, load_tacotron2_mini_config
from parsvoice.tts.tacotron2.synthesize import log_mel_to_waveform
from parsvoice.tts.tacotron2.train import save_alignment_figure


def synthesize_to_wav(
    text: str,
    output_path: str | Path,
    *,
    tacotron_checkpoint: str | Path,
    hifigan_checkpoint: str | Path | None = None,
    vocoder: str = "hifigan",
    alignment_path: str | Path | None = None,
    device: str | None = None,
) -> dict[str, object]:
    """Write one WAV and return timing and shape measurements."""
    if vocoder not in {"hifigan", "griffin-lim"}:
        raise ValueError("vocoder must be hifigan or griffin-lim.")
    if vocoder == "hifigan" and hifigan_checkpoint is None:
        raise ValueError("HiFi-GAN synthesis needs a generator checkpoint.")
    audio = load_named_audio_config("tts")
    taco_config = load_tacotron2_mini_config()
    tokenizer = build_tts_tokenizer()
    target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tacotron = Tacotron2Mini(
        tokenizer.vocab_size, tokenizer.token_id(PAD), audio.n_mels, taco_config
    ).to(target)
    load_checkpoint(tacotron_checkpoint, {"tacotron2": tacotron}, map_location=target)
    normalized = normalize_text(text, TextTask.TTS).normalized
    tokens = torch.tensor(encode_utterance(tokenizer, normalized), dtype=torch.long, device=target)
    tacotron.eval()
    started = torch.cuda.Event(enable_timing=True) if target.type == "cuda" else None
    ended = torch.cuda.Event(enable_timing=True) if target.type == "cuda" else None
    if started is not None:
        started.record()
    with torch.no_grad():
        mel, _before, _gates, alignment = tacotron.generate(tokens)
        if vocoder == "hifigan":
            hifi_config = load_hifigan_mini_config()
            generator = HiFiGANGenerator(audio.n_mels, audio.hop_length, hifi_config).to(target)
            if hifigan_checkpoint is None:
                raise ValueError("HiFi-GAN synthesis needs a generator checkpoint.")
            load_checkpoint(
                hifigan_checkpoint,
                {"generator": generator},
                map_location=target,
            )
            generator.eval()
            waveform = generator(mel.transpose(0, 1).unsqueeze(0)).squeeze(0)
        else:
            waveform = log_mel_to_waveform(mel, audio)
    if ended is not None and started is not None:
        ended.record()
        torch.cuda.synchronize()
        elapsed = float(started.elapsed_time(ended) / 1000.0)
    else:
        elapsed = None
    wave = waveform.detach().cpu()
    save_wav(output_path, wave.numpy(), audio.sample_rate)
    if alignment_path is not None:
        save_alignment_figure(alignment.detach().cpu(), alignment_path)
    duration = float(wave.numel() / audio.sample_rate)
    return {
        "text": text,
        "normalized_text": normalized,
        "output_path": str(output_path),
        "vocoder": vocoder,
        "sample_rate": audio.sample_rate,
        "num_samples": int(wave.numel()),
        "duration_seconds": duration,
        "mel_frames": int(mel.shape[0]),
        "elapsed_seconds": elapsed,
        "real_time_factor": (elapsed / duration) if elapsed and duration > 0 else None,
    }
