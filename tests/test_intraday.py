"""Exhaustive residual dispatch and information-set checks."""
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dispatch import dispatch, fleet
from intraday import combine, completion, execute, issue


class IntradayTests(unittest.TestCase):
    def test_residual_optimum(self):
        rng = np.random.default_rng(345)
        for seed in range(36):
            windows = fleet(6, seed)
            cap, toll = seed % 6, seed % 3
            plan, _ = dispatch(rng.integers(0, 30, (2, 24)), windows, cap, toll)
            t = seed*7 % 24
            done = plan[:, :, :t].sum(axis=2)
            curve = rng.integers(-10, 50, (2, 24)).astype(float)
            need, now = completion(curve[None], windows, done[None], t, cap, toll)
            future = windows & (np.arange(24) >= t)
            prices = [np.sort(curve[:, w]) for w in future]
            candidates = {}
            for u in product(range(-2, 3), repeat=len(windows)):
                required = 3 + np.outer(u, [1, -1]) - done
                moves = sum(map(abs, u))
                if (moves > cap or (required < 0).any()
                        or (required > future.sum(axis=1)[:, None]).any()):
                    continue
                candidates[u] = toll*moves + sum(
                    p[0, :a].sum()+p[1, :b].sum() for p, (a, b) in zip(prices, required))
            selected = tuple(done[:, 0]+need[0, :, 0]-3)
            self.assertEqual(candidates[selected], min(candidates.values()))
            for i, w in enumerate(future):
                for z, amount in enumerate(need[0, i]):
                    order = np.argsort(np.where(w, curve[z], np.inf), kind="stable")
                    self.assertEqual(now[0, i, z], t in order[:amount])

    def test_daily_replay(self):
        rng = np.random.default_rng(123)
        days = rng.integers(0, 200, (12, 2, 24)).astype(float)
        missing = np.full((*days.shape, 12), np.nan)
        windows = fleet(18)
        scheduled, moved = execute(days, missing, windows, 8, 1.)
        for x, jobs, moves in zip(days, scheduled, moved):
            ref, count = dispatch(x, windows, 8, 1.)
            self.assertEqual(moves, count)
            self.assertEqual((x*ref).sum(), (x*jobs).sum())

    def test_completed_jobs_and_deadlines(self):
        rng = np.random.default_rng(36)
        daily = rng.normal(size=(4, 2, 24))
        updates = rng.normal(size=(*daily.shape, 12))
        windows = fleet(60)
        for fixed in (None, np.zeros((len(daily), len(windows)), dtype=int)):
            jobs, moves = execute(daily, updates, windows, 15, .02, fixed)
            self.assertTrue((jobs <= windows[None, :, None, :]).all())
            self.assertTrue((moves <= 15).all())
            np.testing.assert_array_equal(jobs.sum(axis=(2, 3)), 6)
            if fixed is not None:
                np.testing.assert_array_equal(jobs.sum(axis=3), 3)
                np.testing.assert_array_equal(moves, 0)

    def test_no_lookahead(self):
        rng = np.random.default_rng(867)
        daily = rng.normal(size=(140, 2, 24))
        y = daily + rng.normal(size=daily.shape)
        short = y[..., None] + rng.normal(size=(*y.shape, 12))
        blend = combine(y, daily, short)
        y[-2:] += 100.
        np.testing.assert_array_equal(combine(y, daily, short)[-1], blend[-1])
        for delay in (0, 1):
            for t in range(24):
                cutoff = t-delay
                later = np.arange(24)[:, None]-np.arange(12) > cutoff
                modified = np.where(later, 900., blend)
                np.testing.assert_equal(issue(daily, blend, t, delay),
                                        issue(daily, modified, t, delay))
                fresh = issue(daily, blend, t, delay)
                np.testing.assert_equal(fresh[:, :, t], blend[:, :, t, delay])


if __name__ == "__main__":
    unittest.main()
