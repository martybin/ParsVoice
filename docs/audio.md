# Audio conventions

Phase 01 defines how ParsVoice turns a waveform into features and how a magnitude spectrogram can be turned back into a waveform. No acoustic model or neural vocoder is trained here.

## Files

| Path | Role |
| --- | --- |
| `configs/audio/stt.yaml` | Speech-recognition front end |
| `configs/audio/tts.yaml` | Shared acoustic-model and vocoder front end |
| `src/parsvoice/audio/` | Loading, DFT, STFT, mel filters, Griffin-Lim, figures |

The TTS file is the feature contract for both the future acoustic model and the future vocoder. Its hop length is 256 samples. A later upsampling vocoder has to multiply back to that same hop. The STT file is a separate 16 kHz front end and is not interchangeable with the TTS features.

## Waveform

| Choice | Value |
| --- | --- |
| Channels | 1. Multi-channel WAV input is averaged to mono. |
| In-memory dtype | `float32` |
| Full scale | About `[-1, 1]` |
| File format | WAV, PCM signed 16-bit |
| Integer scale | `float = int16 / 32768` |
| Peak normalization | Available as `peak_normalize`. Not applied inside log-mel extraction. |

`save_wav` asks SoundFile to encode PCM_16. Values outside `[-1, 1]` are clipped by that encoder. FFmpeg is not required for these WAV files. `libsndfile` is.

## Sampling

A continuous cosine `cos(2 π f t + φ)` sampled at `fs` becomes

```text
x[n] = cos(2 π f n / fs + φ)
```

The Nyquist rate is `fs / 2`. A frequency above that rate is indistinguishable from a lower frequency. The helper `aliased_frequency` folds any Hertz value into `[0, fs / 2]`.

Resampling uses `scipy.signal.resample_poly`. The ratio of the two rates is reduced by their greatest common divisor, and the polyphase filter low-passes near the destination Nyquist rate. That is why a 7 kHz tone at 22050 Hz is strongly attenuated when the destination rate is 8000 Hz. It is a different operation from sampling a tone that was already above the original Nyquist rate.

## DFT

The educational transform is the unnormalized matrix product

```text
X[k] = sum_n x[n] exp(-j 2 π k n / N)
```

It is O(N^2). `numpy.fft.fft` is the O(N log N) reference and uses the same normalization, so the two results are comparable without a `1/N` factor. Frequency detection for real waveforms uses `numpy.fft.rfft` and reports `k fs / N` for the largest magnitude bin. The bin spacing is the resolution. This peak picker is not a pitch tracker.

## Window and STFT

Both configs use a periodic Hann window:

```text
w[n] = 0.5 - 0.5 cos(2 π n / N),  n = 0, ..., N - 1
```

The symmetric Hann window replaces `N` with `N - 1`. It is implemented and tested, and it is not the project default. The periodic window is the one used for overlap-add.

STFT settings that are explicit in code:

| Setting | Value |
| --- | --- |
| Center | `true`. Reflect-pad `n_fft // 2` on both sides. |
| Pad mode | `reflect` |
| FFT | One-sided real FFT, `n_fft // 2 + 1` bins |
| Normalized | `false`. No division by `sqrt(n_fft)`. |
| Window placement | If `win_length < n_fft`, the window is centered in zeros. Both shipped configs use equal lengths. |

For an even `n_fft` and `center: true`, a length-T waveform has

```text
frames = 1 + T // hop_length
```

Reflect padding requires more than `n_fft // 2` samples. A shorter waveform raises `ValueError`.

The inverse STFT overlap-adds the windowed inverse FFTs and divides by the sum of squared windows. Pass the original `length` when the caller needs every input sample back. Without that length, the inverse keeps only complete hops and can be shorter than the input.

`center: false` is accepted by the forward transform. PyTorch's own inverse rejects the shipped Hann window at hop 160 in that mode because the window envelope hits zero. Reconstruction tests use `center: true`.

Shapes follow PyTorch:

| Input | STFT |
| --- | --- |
| `(time,)` | `(n_fft // 2 + 1, frames)` complex |
| `(batch, time)` | `(batch, n_fft // 2 + 1, frames)` complex |

## Mel and logarithm

The default scale is Slaney:

```text
mel = f / (200 / 3)                         for f < 1000 Hz
mel = 15 + ln(f / 1000) / ln(6.4) * 27      for f >= 1000 Hz
```

So `hz_to_mel(1000)` is 15. HTK is also implemented:

```text
mel = 2595 log10(1 + f / 700)
```

The filter bank builds `n_mels` triangles between `f_min` and `f_max`. A null `f_max` means the Nyquist rate. Slaney filters are area-normalized by `2 / (right - left)`. HTK filters are left unnormalized.

STT uses `f_max: null`, which is 8000 Hz at 16 kHz. TTS sets `f_max: 8000` even though 22050 Hz audio has a Nyquist rate of 11025 Hz. Energy above 8000 Hz is outside the TTS mel bank.

The feature is

```text
power = |STFT| ** 2
mel = mel_matrix @ power
log_mel = ln(max(mel, 1e-5))
```

`ln` is the natural logarithm, not decibels. A display-only magnitude plot uses `20 log10`. No per-utterance mean or variance normalization is applied. Silence therefore sits on `ln(1e-5)`.

Shapes for one second, checked by the tests:

| Config | Log-mel shape |
| --- | --- |
| STT, 16000 samples | `(80, 101)` |
| TTS, 22050 samples | `(80, 87)` |

The mel matrix shapes are `(80, 201)` for STT and `(80, 513)` for TTS.

## Griffin-Lim

Griffin-Lim replaces the phase of a magnitude spectrogram and repeats inverse STFT and STFT. The first phase is random. The result is a waveform estimate, not a unique inverse, and not a neural vocoder. A pure tone can come back at the right frequency while still differing in phase and local gain. That does not demonstrate natural speech.

## Configurations

STT:

```yaml
sample_rate: 16000
n_fft: 400
win_length: 400
hop_length: 160
n_mels: 80
channels: 1
```

TTS:

```yaml
sample_rate: 22050
n_fft: 1024
win_length: 1024
hop_length: 256
n_mels: 80
f_min: 0
f_max: 8000
channels: 1
```

`AudioConfig.same_features` compares the fields that change the meaning of a log-mel tensor. The STT and TTS configs do not match.
