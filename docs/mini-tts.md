# Mini TTS

Phase 04 is an educational encoder-decoder. It is not Tacotron 2 and it has not been trained on real speech.

```text
token ids -> embedding -> BiLSTM encoder -> Bahdanau attention -> GRU decoder
          -> mel projection and stop logit -> log-mel -> approximate magnitude
          -> Griffin-Lim -> waveform
```

## Dimensions

The shipped widths in `configs/tts/mini.yaml` are:

| Piece | Size |
| --- | --- |
| Embedding | 64 |
| LSTM hidden per direction | 64, so the encoder output is 128 |
| GRU hidden | 128 |
| Attention | 64 |
| Mel bins | 80, from the TTS audio config |

A counted build on the TTS grapheme vocabulary had 258,321 trainable parameters and vocabulary size 128. That is far below the later 10–20 million parameter target.

## Teacher forcing and generation

During training, decoder step `t` receives ground-truth frame `t - 1`. The first step receives a zero frame. During `generate`, step `t` receives the mel predicted at step `t - 1`. Generation stops when the stop probability exceeds 0.5, or at `max_steps`.

Token positions at or past `token_lengths` are excluded from the attention softmax. Mel positions at or past `mel_lengths` are excluded from the loss.

## Loss

`L = L_mel + stop_weight * L_stop` with `stop_weight` 1.

`L_mel` is the mean absolute error on valid frames. The stop target is 1 only on the last valid frame. Both averages use the mask as the denominator.

## Audio

Predicted log-mel values are clamped to `[-20, 20]`, exponentiated to power, and mapped through the pseudo-inverse of the mel filter bank. Griffin-Lim turns that magnitude into a waveform. The filter bank is not invertible, so this path is a playable approximation.

## What the overfit run was

Thirty-two items pair strings `نمونه00` … `نمونه31` with log-mels of two-harmonic sines. They are not Mana-TTS recordings. No speech corpus was downloaded. Memorizing these tones does not show that the model can pronounce Persian.
