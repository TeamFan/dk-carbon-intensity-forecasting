import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from flexibility import minimum_peak, rank, schedule


class TestFleet(unittest.TestCase):
    def test_with_reassignment(self):
        # First augmentation can occupy the only slot available to site 2.
        limits = np.array([[1., 1.], [1., 0.]])
        plan = schedule([1., 2.], np.ones(2), limits, 1.)
        np.testing.assert_allclose(plan, [[0, 1], [1, 0]])

    def test_minimum_peak_all_cuts(self):
        rng = np.random.default_rng(24)
        for _ in range(40):
            u = rng.uniform(size=(5, 6))*(rng.random((5, 6)) > .4)
            e = rng.uniform(size=5)*u.sum(1)
            peak, critical = minimum_peak(e, u)
            subsets = [np.array(a) for a in itertools.product([False, True], repeat=6) if any(a)]
            lower = max((e.sum()-rank(e, u, ~s))/s.sum() for s in subsets)
            self.assertAlmostEqual(peak, lower)
            self.assertAlmostEqual(peak*critical.sum(), e.sum()-rank(e, u, ~critical))
            x = schedule(rng.normal(size=6), e, u, peak)
            self.assertAlmostEqual(x.sum(0).max(), peak)
            with self.assertRaises(ValueError):
                schedule(np.ones(6), e, u, peak-1e-4)

    def test_exhaustive_binary_schedules(self):
        rng = np.random.default_rng(166)
        for _ in range(90):
            u = rng.integers(0, 2, (3, 4))
            e = np.minimum(u.sum(1), rng.integers(1, 3, 3))
            cap = rng.integers(0, 4, 4)
            costs = rng.integers(-2, 4, 4)
            choices = [list(itertools.combinations(np.flatnonzero(a), b)) for a, b in zip(u, e)]
            loads = [np.bincount(sum(c, ()), minlength=4) for c in itertools.product(*choices)]
            feasible = [v @ costs for v in loads if (v <= cap).all()]
            if feasible:
                x = schedule(costs, e, u, cap)
                self.assertAlmostEqual(x.sum(0) @ costs, min(feasible))
            else:
                with self.assertRaises(ValueError):
                    schedule(costs, e, u, cap)


if __name__ == "__main__":
    unittest.main()
