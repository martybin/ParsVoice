# Mini Tacotron 2

Phase 05 follows Shen et al., "Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions" (arXiv:1712.05884). The network is trained from random initialization. It is not the paper's WaveNet vocoder, and it has not been trained on real speech.

## Data flow

```text
token ids
  -> embedding
  -> 3 convolutions, batch norm, ReLU
  -> bidirectional LSTM
  -> prenet(previous mel)
  -> attention LSTM
  -> location-sensitive attention
  -> decoder LSTMs
  -> mel projection and stop gate
  -> postnet residual added to the whole mel sequence
```

Teacher forcing feeds ground-truth frame `t - 1`. Generation feeds the pre-postnet prediction and stops when the gate probability exceeds 0.5, or at `max_decoder_steps` (1200 in the config). The postnet sees the finished sequence because its convolutions are not causal.

Location-sensitive attention convolves the cumulative sum of earlier alignment weights. The score is

```text
e_i = v tanh(W_h h_i + W_s s_t + W_f f_i)
```

`f` is that location feature. Encoder positions past the token length are masked.

The loss is masked mean squared error before the postnet, the same error after the postnet, and masked binary cross-entropy on the gate. The gate target is 1 only on the last valid frame. Training also adds a guided-attention penalty so alignment mass away from the diagonal is costly:

```text
W_tn = 1 - exp( -(t/T - n/N)^2 / (2 sigma^2) )
L_guided = mean(A_tn * W_tn)
```

The configured weight is 1.0 and `sigma` is 0.2.

The prenet applies dropout even in evaluation. Encoder dropout follows the normal train/eval switch.

## Differences from the paper

| Piece | Paper | This configuration |
| --- | --- | --- |
| Embedding | 512 | 256 |
| Encoder convolution channels | 512, 3 layers, kernel 5 | 256, 3 layers, kernel 5 |
| Encoder dropout | 0.5 | 0.5 |
| Bidirectional LSTM | 256 units each direction | 128 units each direction |
| Attention RNN | LSTM 1024 | LSTM 256 |
| Location convolution | 32 filters, kernel 31 | 32 filters, kernel 31 |
| Prenet | 2 x 256, dropout 0.5 always | 2 x 128, dropout 0.5 always |
| Decoder RNN | 2 LSTM layers of 1024 | 2 LSTM layers of 256 |
| Postnet | 5 layers, 512 channels, kernel 5 | 5 layers, 256 channels, kernel 5 |
| Reduction factor | 1 | 1 |
| Vocoder | modified WaveNet | not included |
| Text | English characters in the paper's setup | this repository's grapheme tokenizer |

The paper does not use zoneout. Zoneout belonged to Tacotron 1 and is not implemented here. Guided attention is a training aid added after the first sample run failed to produce a diagonal alignment. It is not part of Shen et al. 2018.

A counted build of this configuration had 4,715,777 trainable parameters. That is a compact model for an 8 GB GPU, not the full paper system.

## Measured smoke training

Four Adam steps on four synthetic sine log-mels, batch size 2, on CUDA, took 0.8835754420001649 seconds. The losses were:

```text
218.98471069335938
217.63819885253906
214.32032775878906
211.03350830078125
```

Those items are not speech. The decrease does not show pronunciation quality.
