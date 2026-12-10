#!/usr/bin/env python3
"""Unit tests for the span-reading probe.

The alignment step is the one that decides whether a difference is read as
codec noise or as an offset, so it is tested against known shifts.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from granary_read_probe import best_lag, compare, exact_shift, feature_sigma  # noqa: E402

FS = 16000


def speechlike(n, seed=0):
    """A broadband signal with speech-like amplitude modulation."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    env = 0.3 + 0.7 * np.abs(np.sin(2 * np.pi * 3.1 * t))
    return (rng.standard_normal(n) * env * 0.2).astype(np.float32)


class TestBestLag(unittest.TestCase):
    def test_finds_a_known_shift(self):
        x = speechlike(6 * FS, 1)
        for shift in (-1234, -160, -1, 0, 1, 37, 160, 1500):
            # b is a delayed by `shift`: b[i] == a[i - shift]
            b = np.roll(x, shift)
            lag, ncc = best_lag(x, b)
            self.assertEqual(lag, shift, f"shift {shift}")
            self.assertGreater(ncc, 0.99)

    def test_reports_no_lag_for_silence(self):
        z = np.zeros(4 * FS, dtype=np.float32)
        self.assertEqual(best_lag(z, z), (0, 0.0))

    def test_short_input_does_not_raise(self):
        x = speechlike(500, 2)
        self.assertEqual(best_lag(x, x), (0, 0.0))


class TestCompare(unittest.TestCase):
    def test_alignment_removes_a_pure_offset(self):
        x = speechlike(6 * FS, 3)
        b = np.roll(x, 400)
        aligned, raw, lag, _ = compare(x, b)
        self.assertEqual(lag, 400)
        self.assertLess(aligned, raw / 5)
        self.assertLess(aligned, 0.02)

    def test_identical_signals_are_identical(self):
        x = speechlike(4 * FS, 4)
        aligned, raw, lag, ncc = compare(x, x)
        self.assertEqual(lag, 0)
        self.assertAlmostEqual(aligned, 0.0, places=6)
        self.assertAlmostEqual(raw, 0.0, places=6)
        self.assertGreater(ncc, 0.999)

    def test_noise_added_survives_alignment_as_a_real_difference(self):
        x = speechlike(6 * FS, 5)
        rng = np.random.default_rng(9)
        b = (x + 0.02 * rng.standard_normal(len(x))).astype(np.float32)
        aligned, _, lag, _ = compare(x, b)
        self.assertEqual(lag, 0)
        self.assertGreater(aligned, 0.01)


class TestFeatureSigma(unittest.TestCase):
    def test_zero_for_identical_and_positive_otherwise(self):
        x = speechlike(3 * FS, 6)
        self.assertAlmostEqual(feature_sigma(x, x), 0.0, places=6)
        self.assertGreater(feature_sigma(x, speechlike(3 * FS, 7)), 0.0)

    def test_none_when_there_is_no_frame(self):
        self.assertIsNone(feature_sigma(np.zeros(10, dtype=np.float32),
                                        np.zeros(10, dtype=np.float32)))


class TestExactShift(unittest.TestCase):
    def test_recovers_the_displacement_of_a_slice(self):
        full = speechlike(100_000, 8)
        self.assertEqual(exact_shift(full[5000:9000], full, 5000, 100), 0)
        self.assertEqual(exact_shift(full[5050:9050], full, 5000, 100), 50)
        self.assertEqual(exact_shift(full[4900:8900], full, 5000, 100), -100)

    def test_returns_none_when_nothing_matches(self):
        full = speechlike(50_000, 10)
        other = speechlike(4000, 11)
        self.assertIsNone(exact_shift(other, full, 10_000, 64))


if __name__ == "__main__":
    unittest.main()
