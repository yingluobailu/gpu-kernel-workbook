"""NumPy contracts for centered frames, complex spectra and normalized overlap-add."""

import numpy as np


def windowed_frames(signal, window, frames, hop):
    width = window.size
    padded = np.pad(signal, (width // 2, frames * hop + width))
    output = np.empty((frames, width), dtype=np.float32)
    for f in range(frames):
        output[f] = padded[f * hop:f * hop + width] * window
    return output


def frame_case(rng, samples, frames, width, hop):
    signal = rng.integers(-16, 17, samples).astype(np.float32) / 4
    window = rng.integers(-4, 5, width).astype(np.float32) / 4
    return (signal, window), (windowed_frames(signal, window, frames, hop),)


def spectrum(real, imag, direction):
    values = real.astype(np.float64) + 1j * imag
    transform = np.fft.fft if direction == -1 else np.fft.ifft
    output = transform(values, axis=1)
    return output.real.astype(np.float32), output.imag.astype(np.float32)


def fft_case(rng, rows, width, direction):
    real, imag = rng.integers(-8, 9, (2, rows, width)).astype(np.float32) / 4
    if rows:
        real[0], imag[0] = 0, 0
        real[0, 1 % width] = 1  # A shifted impulse exposes bit-order and sign errors.
    if rows > 1 and width >= 4:
        real[1] = np.resize([1, 0, -1, 0], width)
        imag[1] = np.resize([0, 1, 0, -1], width)
    return (real, imag), spectrum(real, imag, direction)


def overlap_add(values, window, samples, hop):
    """CPU scatter oracle. The GPU answers gather all contributors at each sample."""
    frames, width = values.shape
    signal = np.zeros(samples, dtype=np.float64)
    energy = np.zeros_like(signal)
    win = window.astype(np.float64)
    for f in range(frames):
        start = f * hop - width // 2
        lo, hi = max(0, start), min(samples, start + width)
        if lo < hi:
            part = slice(lo - start, hi - start)
            signal[lo:hi] += values[f, part] * win[part]
            energy[lo:hi] += win[part] ** 2
    np.divide(signal, energy, out=signal, where=energy != 0)
    return signal.astype(np.float32), energy.astype(np.float32)


def overlap_case(rng, samples, frames, width, hop):
    values = rng.integers(-12, 13, (frames, width)).astype(np.float32) / 4
    window = rng.integers(-4, 5, width).astype(np.float32) / 4
    window[::4] = 0
    return (values, window), overlap_add(values, window, samples, hop)
