"""Educational discrete Fourier transform and frequency helpers.

The DFT of a length-N sequence is

    X[k] = sum_{n=0}^{N-1} x[n] exp(-j 2 π k n / N),  k = 0, ..., N - 1.

This implementation multiplies by the full twiddle matrix, which is O(N^2).
``numpy.fft.fft`` computes the same unnormalized transform in O(N log N) and
is the reference used by the tests. Neither transform divides by N.

A real cosine at frequency ``f`` sampled at ``fs`` for an integer number of
cycles has its energy in DFT bin ``k = f N / fs``. The corresponding
frequency is ``k fs / N``. Frequencies outside ``[0, fs / 2]`` fold back into
that interval when the continuous wave is sampled; that folded value is what
a later magnitude peak can detect.
"""

from __future__ import annotations

import numpy as np


def discrete_fourier_transform(samples: np.ndarray) -> np.ndarray:
    """Compute the unnormalized one-dimensional DFT."""
    values = np.asarray(samples, dtype=np.complex128)
    if values.ndim != 1:
        raise ValueError("The educational DFT takes a one-dimensional sequence.")
    length = values.shape[0]
    if length == 0:
        raise ValueError("The educational DFT needs at least one sample.")
    index = np.arange(length, dtype=np.float64)
    twiddle = np.exp(-2j * np.pi * np.outer(index, index) / length)
    return twiddle @ values


def frequency_bins(num_samples: int, sample_rate: float, *, real: bool = False) -> np.ndarray:
    """Return Hertz values for DFT bins ``0 .. N-1`` or the real half-spectrum.

    Real bins use ``k fs / N`` for ``k = 0 .. N // 2``. The full-spectrum bins
    follow NumPy's layout: zero, positive frequencies, then negative
    frequencies.
    """
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    if real:
        bins = np.arange(num_samples // 2 + 1, dtype=np.float64)
        return bins * sample_rate / num_samples
    return np.fft.fftfreq(num_samples, d=1.0 / sample_rate)


def dominant_frequency(samples: np.ndarray, sample_rate: float) -> float:
    """Return the frequency of the largest real-FFT magnitude bin.

    The resolution is one bin, ``sample_rate / N``. This is a peak picker, not
    a pitch tracker.
    """
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 1 or values.shape[0] == 0:
        raise ValueError("dominant_frequency expects a non-empty one-dimensional waveform.")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    spectrum = np.fft.rfft(values)
    bin_index = int(np.argmax(np.abs(spectrum)))
    return bin_index * float(sample_rate) / values.shape[0]


def aliased_frequency(frequency_hz: float, sample_rate: float) -> float:
    """Fold ``frequency_hz`` into ``[0, sample_rate / 2]`` after ideal sampling.

    A continuous tone at ``f`` and a tone at ``f + m fs`` produce the same
    samples. The representative kept here is the one inside the Nyquist
    interval.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    nyquist = sample_rate / 2
    folded = (frequency_hz + nyquist) % sample_rate - nyquist
    return abs(float(folded))
