"""Exact small instances, information cutoffs and archive replay checks."""
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dispatch import blend, dispatch, fleet, replay
from policy import choose, compare, exp3, intervals, threshold_mixture


class DispatchTests(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(503)
        for seed in range(20):
            windows = fleet(6, seed)
            c = rng.integers(0, 100, (2, 24))
            toll = seed % 4
            sorted_cost = [np.sort(c[:, w]) for w in windows]
            for cap in (0, 1, 3, 6):
                schedule, moved = dispatch(c, windows, cap, toll)
                self.assertTrue((schedule <= windows[:, None]).all())
                np.testing.assert_array_equal(schedule.sum((1, 2)), 6)
                self.assertEqual(moved, np.abs(schedule[:, 0].sum(1)-3).sum())
                self.assertLessEqual(moved, cap)
                optimum = min(sum(p[0, :3+k].sum() + p[1, :3-k].sum() + toll*abs(k)
                                  for p, k in zip(sorted_cost, allocation))
                              for allocation in itertools.product(range(-2, 3), repeat=3)
                              if sum(map(abs, allocation)) <= cap)
                self.assertEqual((schedule*c).sum()+toll*moved, optimum)

    def test_tie_break(self):
        w = fleet(1000)
        c = np.zeros((2, 24))
        self.assertEqual(dispatch(c, w, 300)[1], 0)
        c[0] = 10
        a, m = dispatch(c, w, 301)
        self.assertEqual(m, 301)
        self.assertTrue((a.sum(2) <= 5).all())

    def test_delayed_calibration(self):
        rng = np.random.default_rng(1)
        y, a, b = rng.normal(size=(3, 200, 2, 24))
        p, _ = blend(y, a, b)
        r = intervals(y, p)
        y[-2:] = 1e6
        np.testing.assert_equal(p, blend(y, a, b)[0])
        np.testing.assert_equal(r, intervals(y, p))
        self.assertTrue(np.isfinite(r[-1]).all())

    def test_feedback(self):
        days = pd.date_range("2024-01-01", periods=6)
        x = np.ones((6, 1))
        reward = -np.ones((6, 2))
        arms = choose(x, reward, days)
        self.assertEqual(arms[:3].tolist(), [0, 0, 1])
        reward[np.arange(6), 1-arms] = 1000
        np.testing.assert_equal(choose(x, reward, days), arms)

    def test_calendar_parity(self):
        days = pd.date_range("2024-01-01", periods=12)
        cost = np.tile([10., 90.], (12, 1))
        high = np.zeros(12, dtype=int)
        before = exp3(cost, high, days)
        cost[::2] = 300
        after = exp3(cost, high, days)
        np.testing.assert_array_equal(before[1::2], after[1::2])

    def test_delayed_thresholds(self):
        days = pd.date_range("2024-01-01", periods=20)
        x = np.ones(20)
        gain = -np.ones(20)
        p = threshold_mixture(x, gain, days)
        self.assertEqual(p[0], p[1])
        self.assertLess(p[2], p[0])
        gain[12:] *= -3
        q = threshold_mixture(x, gain, days)
        np.testing.assert_equal(p[:14], q[:14])
        self.assertGreater(q[14], p[14])

    def test_replay(self):
        result = compare(replay())
        self.assertTrue((result.oracle <= result[["persist", "arx", "trees", "blend", "local"]].min(axis=1)+1e-9).all())
        self.assertTrue((result.path_joint >= result.hour_joint).all())
        self.assertTrue((result.blend_moved <= 30).all())
        self.assertTrue((result.index.to_series().diff().dropna() >= pd.Timedelta(days=1)).all())
