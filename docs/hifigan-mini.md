# Mini HiFi-GAN

Phase 06 follows Kong, Kim, and Bae, "HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis" (arXiv:2010.05646). The vocoder is trained from random initialization. This phase does not train it on a speech corpus.

## Generator

A mel spectrogram of shape `(batch, n_mels, frames)` passes through a kernel-7 convolution, then a stack of transposed convolutions. For stride `s` and kernel `k`, the padding `(k - s) / 2` makes the output length `s` times the input length. The configured strides are `8, 8, 2, 2`. Their product is 256, which is the TTS mel hop. Eight mel frames therefore become `8 * 256 = 2048` audio samples.

After each upsample, multi-receptive-field fusion averages residual blocks with kernels 3, 7, and 11 and dilations 1, 3, and 5. A final kernel-7 convolution and `tanh` emit one waveform channel in `[-1, 1]`.

## Discriminators

The multi-period discriminator uses periods 2, 3, 5, 7, and 11. Each branch pads the waveform to a multiple of its period, reshapes it to `(batch, 1, time / period, period)`, and applies 2-D convolutions along time.

The multi-scale discriminator runs 1-D convolutions on the waveform, on one average-pooled copy, and on a second pooled copy.

## Losses

Least-squares GAN losses replace the original log loss:

```text
L_D = mean((D(x) - 1)^2) + mean(D(G(s))^2)
L_adv = mean((D(G(s)) - 1)^2)
```

Feature matching is the L1 distance between hidden discriminator maps of real and generated audio. Mel loss is the L1 distance between the log-mel of the generated waveform and the conditioning mel. The generator objective is

```text
L_G = L_adv + 2 * L_fm + 45 * L_mel
```

The discriminator optimizer steps on a detached fake waveform. The generator optimizer then steps on the adversarial, feature-matching, and mel terms. Adam uses learning rate `2e-4` and betas `(0.8, 0.99)`.

## Alignment

A training segment contains `n_frames * hop` samples, with the start index on a hop boundary. Our centered STFT of that segment has one more frame than `n_frames`, because the frame count is `1 + T / hop`. The extra frame is dropped so the generator target and the waveform have the same duration. Both sides use ground-truth audio. Predicted Tacotron mels are not the training input in this phase.

## Differences from the paper

| Piece | Paper V1 | This configuration |
| --- | --- | --- |
| Initial upsample channels | 512 | 64 |
| Upsample strides | 8, 8, 2, 2 | 8, 8, 2, 2 |
| Residual kernels and dilations | 3, 7, 11 and 1, 3, 5 | same |
| MPD periods | 2, 3, 5, 7, 11 | same |
| MPD channel widths | 32, 128, 512, 1024, 1024 | 8, 32, 64, 64, 64 |
| MSD widths | 16, 64, 256, 1024, 1024, 1024 | 16, 32, 64, 64 |
| Segment | often 8192 samples | 8 frames, 2048 samples |
| Training data | recorded speech | not run on a corpus |

A counted build had 251,298 generator parameters, 265,890 multi-period parameters, and 142,518 multi-scale parameters. The discriminators are training-only. One CUDA step on an 8-frame sine segment used 53,590,528 bytes of allocated GPU memory and 54,525,952 bytes reserved.
