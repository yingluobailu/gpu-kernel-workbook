import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import wave

import numpy as np

from workbook.audio import overlap_add, spectrum, windowed_frames
from workbook.audio_lab import demo, write_comparison
from workbook.judge import compare
from workbook.problems import Case, PROBLEMS


class AudioTests(unittest.TestCase):
    def test_notch_removes_one_tone_and_preserves_the_other(self):
        with redirect_stdout(StringIO()):
            rate, original, filtered = demo(None, "cpu")
        # An integer number of periods in the middle excludes the padded edge frames.
        part = slice(512, 3584)
        t = np.arange(original.size)[part] / rate
        for frequency, before, after in ((512, 1., 1.), (1024, .5, 0.)):
            basis = np.exp(-2j * np.pi * frequency * t)
            for clip, target in ((original, before), (filtered, after)):
                amplitude = 2 * abs(np.mean(clip[part] * basis))
                self.assertAlmostEqual(amplitude, target, places=5)

    def test_listening_example_uses_shared_gain_and_keeps_existing_file(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "sample.wav"
            args = (path, 8, np.array([2., -2.]), np.array([1., -1.]))
            write_comparison(*args)
            with wave.open(str(path), "rb") as wav:
                self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getsampwidth()), (8, 1, 2))
                np.testing.assert_array_equal(np.frombuffer(wav.readframes(6), dtype="<i2"),
                                              [30000, -30000, 0, 0, 15000, -15000])
            with self.assertRaises(FileExistsError):
                write_comparison(*args)

    def test_even_window_and_frame_beyond_last_sample(self):
        frames = windowed_frames(np.array([2, 3, 5]), np.array([1, 2, 3, 4]), 4, 2)
        np.testing.assert_array_equal(frames, [[0, 0, 6, 12], [2, 6, 15, 0], [5, 0, 0, 0], [0, 0, 0, 0]])

    def test_fft_sign_order_and_inverse_scale(self):
        re = np.array([[0, 1, 0, 0], [1, 0, -1, 0]])
        im = np.array([[0, 0, 0, 0], [0, 1, 0, -1]])
        fr, fi = spectrum(re, im, -1)
        np.testing.assert_array_equal(fr, [[1, 0, -1, 0], [0, 4, 0, 0]])
        np.testing.assert_array_equal(fi, [[0, -1, 0, 1], [0, 0, 0, 0]])
        inv_r, inv_i = spectrum(fr, fi, 1)
        np.testing.assert_array_equal(inv_r, re)
        np.testing.assert_array_equal(inv_i, im)

    def test_sparse_window_and_gaps(self):
        out, energy = overlap_add(np.array([[99, 4, 7], [3, 6, 8]]), np.array([1, 2, 0]), 5, 2)
        np.testing.assert_array_equal(out, [2, 3, 3, 0, 0])
        np.testing.assert_array_equal(energy, [4, 1, 4, 0, 0])
        bad = out.copy()
        bad[-1] = 1e-8
        with self.assertRaises(AssertionError):
            compare(PROBLEMS["31"], Case((5, 2, 3, 2), (), (out, energy)), (bad, energy))

    def test_audio_round_trip_checks_coverage(self):
        signal = np.arange(-10, 9, dtype=np.float32)
        window = np.arange(1, 9, dtype=np.float32) / 8
        values = windowed_frames(signal, window, 7, 3)
        re, im = spectrum(values, np.zeros_like(values), -1)
        time, _ = spectrum(re, im, 1)
        actual, energy = overlap_add(time, window, len(signal), 3)
        self.assertTrue(np.all(energy > 0))
        np.testing.assert_allclose(actual, signal, atol=1e-6)
