#!/usr/bin/env python3
"""Unit tests for the agreement and retention statistics.

These are the numbers the exploration reports, so each is checked against a
hand-computed value rather than against another run of the same code.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from granary_filter import (  # noqa: E402
    cells,
    cluster_bootstrap_kappa,
    kappa_2x2,
    retention,
)


def labelling(a, b, c, d):
    """``a`` keep+hq, ``b`` keep only, ``c`` hq only, ``d`` neither."""
    keep = np.array([True] * (a + b) + [False] * (c + d))
    hq = np.array([True] * a + [False] * b + [True] * c + [False] * d)
    return keep, hq


class TestKappa(unittest.TestCase):
    def test_worked_example(self):
        # a=20 b=5 c=10 d=15: po = 35/50 = 0.7, pe = (25*30 + 25*20)/2500 = 0.5
        keep, hq = labelling(20, 5, 10, 15)
        self.assertAlmostEqual(kappa_2x2(keep, hq), 0.4, places=12)

    def test_perfect_agreement_is_one(self):
        keep, hq = labelling(30, 0, 0, 70)
        self.assertAlmostEqual(kappa_2x2(keep, hq), 1.0, places=12)

    def test_chance_agreement_is_zero(self):
        # keep is half the items and hq is half, independent of each other
        keep, hq = labelling(25, 25, 25, 25)
        self.assertAlmostEqual(kappa_2x2(keep, hq), 0.0, places=12)

    def test_complete_disagreement_is_minus_one(self):
        keep, hq = labelling(0, 50, 50, 0)
        self.assertAlmostEqual(kappa_2x2(keep, hq), -1.0, places=12)

    def test_a_constant_labelling_has_no_kappa(self):
        keep = np.ones(10, dtype=bool)
        hq = np.ones(10, dtype=bool)
        self.assertTrue(np.isnan(kappa_2x2(keep, hq)))

    def test_matches_sklearn_where_it_is_available(self):
        try:
            from sklearn.metrics import cohen_kappa_score
        except ImportError:
            self.skipTest("scikit-learn not installed")
        rng = np.random.default_rng(7)
        for _ in range(20):
            keep = rng.random(500) < 0.4
            hq = np.where(rng.random(500) < 0.8, keep, ~keep)
            self.assertAlmostEqual(kappa_2x2(keep, hq),
                                   cohen_kappa_score(keep, hq), places=10)


class TestCells(unittest.TestCase):
    def test_counts_and_hours_split_four_ways(self):
        keep, hq = labelling(2, 3, 4, 1)
        dur = np.array([3600.0] * 10)
        c = cells(keep, hq, dur)
        self.assertEqual(c["keep_hq"]["records"], 2)
        self.assertEqual(c["keep_not_hq"]["records"], 3)
        self.assertEqual(c["drop_hq"]["records"], 4)
        self.assertEqual(c["drop_not_hq"]["records"], 1)
        self.assertAlmostEqual(sum(v["hours"] for v in c.values()), 10.0)
        self.assertAlmostEqual(c["drop_hq"]["hours"], 4.0)


class TestRetention(unittest.TestCase):
    def test_a_quantile_removes_that_share_of_equal_length_records(self):
        conf = np.arange(1000, dtype=float)
        dur = np.full(1000, 30.0)
        rows = {r["quantile"]: r for r in retention(conf, dur, [0.10, 0.30])}
        self.assertAlmostEqual(rows[0.10]["records_removed_pct"], 10.0, places=6)
        self.assertAlmostEqual(rows[0.10]["hours_removed_pct"], 10.0, places=6)
        # with one segment per unit and equal durations there is nothing to amplify
        self.assertAlmostEqual(rows[0.10]["amplification_hours"], 1.0, places=6)
        self.assertAlmostEqual(rows[0.30]["amplification_hours"], 1.0, places=6)

    def test_amplification_shows_when_the_low_scorers_are_long(self):
        conf = np.arange(100, dtype=float)
        dur = np.where(conf < 10, 300.0, 30.0)  # the worst tenth is 10x as long
        row = retention(conf, dur, [0.10])[0]
        self.assertAlmostEqual(row["records_removed_pct"], 10.0, places=6)
        # 10 x 300 s of 10 x 300 + 90 x 30 s = 3000 / 5700
        self.assertAlmostEqual(row["hours_removed_pct"], 100 * 3000 / 5700, places=6)
        self.assertGreater(row["amplification_hours"], 5.0)

    def test_quantile_zero_keeps_everything(self):
        conf = np.arange(50, dtype=float)
        row = retention(conf, np.full(50, 30.0), [0.0])[0]
        self.assertEqual(row["records_kept"], 50)
        self.assertAlmostEqual(row["hours_kept_pct"], 100.0, places=9)


class TestClusterBootstrap(unittest.TestCase):
    def test_interval_brackets_the_point_estimate(self):
        rng = np.random.default_rng(3)
        events = np.repeat(np.arange(200), 20)
        keep = rng.random(4000) < 0.5
        hq = np.where(rng.random(4000) < 0.75, keep, ~keep)
        point = kappa_2x2(keep, hq)
        boot = cluster_bootstrap_kappa(keep, hq, events, 200, 200, 11)
        self.assertLess(np.percentile(boot, 2.5), point)
        self.assertGreater(np.percentile(boot, 97.5), point)

    def test_it_resamples_whole_events(self):
        # every event is internally constant, so any resample of events still
        # gives perfect agreement and a degenerate interval at 1.0
        events = np.repeat(np.arange(40), 10)
        keep = np.repeat(np.arange(40) % 2 == 0, 10)
        hq = keep.copy()
        boot = cluster_bootstrap_kappa(keep, hq, events, 40, 100, 5)
        self.assertTrue(all(np.isclose(b, 1.0) or np.isnan(b) for b in boot))


if __name__ == "__main__":
    unittest.main()
