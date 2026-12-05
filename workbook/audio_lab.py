"""Remove a known 1 kHz tone with workbook exercises 29–31 and verify reconstruction."""

import argparse
from pathlib import Path
import wave

import numpy as np

from workbook.audio import overlap_add, spectrum, windowed_frames
from workbook.cuda import Device
from workbook.judge import CudaKernel, TritonKernel, run_case
from workbook.problems import Case, PROBLEMS


def demo(device, backend):
    rate, samples, width, hop = 8192, 4096, 128, 32
    frames = 1 + samples // hop
    t = np.arange(samples) / rate
    clean = np.sin(2 * np.pi * 512 * t)
    signal = (clean + 0.5 * np.cos(2 * np.pi * 1024 * t)).astype(np.float32)
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(width) / width)).astype(np.float32)
    dims = samples, frames, width, hop
    kernels = {}

    def stage(key, dims, inputs, expected):
        if device is None:
            return expected
        p = PROBLEMS[key]
        if key not in kernels:
            compiler, filename = ((CudaKernel, "cuda.cu") if backend == "cuda" else (TritonKernel, "triton_answer.py"))
            kernels[key] = compiler(device, p, p.path / filename)
        actual = run_case(device, kernels[key], p, Case(dims, inputs, expected))
        for output, reference in zip(actual, expected):
            np.testing.assert_allclose(output, reference, atol=5e-5, rtol=2e-5)
        return actual

    values, = stage("29", dims, (signal, window), (windowed_frames(signal, window, frames, hop),))
    empty_imag = np.zeros_like(values)
    real, imag = stage("30", (frames, width, -1), (values, empty_imag), spectrum(values, empty_imag, -1))
    for filtered in (False, True):
        if filtered:
            # Periodic Hann spreads a bin-centered sinusoid over three bins on each side.
            freq = np.abs(np.fft.fftfreq(width, d=1 / rate))
            stop = np.abs(freq - 1024) <= rate / width
            real[:, stop] = 0
            imag[:, stop] = 0
        time_r, time_i = stage("30", (frames, width, 1), (real, imag), spectrum(real, imag, 1))
        np.testing.assert_allclose(time_i, 0, atol=1e-5)
        output, energy = stage("31", dims, (time_r, window), overlap_add(time_r, window, samples, hop))
        if not np.all(energy > 0):
            raise AssertionError("The demo must cover every sample")
        if filtered:
            # Padded edge frames have a truncated tone and a wider spectrum.
            interior = slice(width, -width)
            np.testing.assert_allclose(output[interior], clean[interior], atol=1e-5)
            before = np.sqrt(np.mean((signal[interior] - clean[interior]) ** 2))
            after = np.sqrt(np.mean((output[interior] - clean[interior]) ** 2))
            print(f"{backend}: interior RMS error vs clean tone {before:.6g} -> {after:.6g}")
        else:
            np.testing.assert_allclose(output, signal, atol=1e-5)
            print(f"{backend}: {samples} reconstructed samples, max error {np.max(np.abs(output - signal)):.3g}")
    return rate, signal, output


def write_comparison(path, rate, original, filtered):
    """Write input, a quarter second of silence, then output with one shared gain."""
    track = np.concatenate((original, np.zeros(rate // 4), filtered))
    gain = 30000 / max(1, np.max(np.abs(track)))
    pcm = np.rint(track * gain).astype("<i2")
    with path.open("xb") as file, wave.open(file, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(pcm.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("both", "cuda", "triton", "cpu"), default="both")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--wav", type=Path, help="save a before/after WAV to a new file")
    args = parser.parse_args()
    if args.backend == "cpu":
        result = demo(None, "cpu")
    else:
        with Device(args.device) as device:
            for backend in (("cuda", "triton") if args.backend == "both" else (args.backend,)):
                result = demo(device, backend)
    if args.wav:
        try:
            write_comparison(args.wav, *result)
        except OSError as error:
            parser.exit(2, f"Could not write {args.wav}: {error}\n")
        print(f"Wrote {args.wav} (input, silence, filtered)")


if __name__ == "__main__":
    main()
