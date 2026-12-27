"""Forecast origin and delivery calendar checks."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import _delivery_day_available, screen
from models import aci_scores, aci_widen
from run_forecast import choose_lambda


class InformationTests(unittest.TestCase):
    def test_screen_prefix(self):
        d = pd.DataFrame({"co2": [0, 0, 0, 0, 220, 220, 220], "co2_prog": 0})
        self.assertEqual(screen(d).flag.iloc[4], 1)
        for n in range(1, len(d)):
            pd.testing.assert_frame_equal(screen(d.iloc[:n]), screen(d).iloc[:n])

    def test_copenhagen_publication_after_clock_changes(self):
        for day in ["2025-03-30", "2025-10-26"]:
            times = pd.date_range(day, periods=26, freq="h", tz="Europe/Copenhagen")
            target = np.flatnonzero(times.day != times[0].day)[0]
            before = np.flatnonzero(times.hour == 11)[0]
            actual = _delivery_day_available(times, [before, before + 1], [target, target])
            np.testing.assert_array_equal(actual, [False, True])

    def test_empty_prediction_set(self):
        # A negative score from a wide interval can exhaust a narrower one.
        y = np.zeros(2)
        lo, hi = aci_widen(np.array([-3., -1.]), np.array([3., 1.]),
                           y, np.arange(2), 1, 0.1, min_scores=1)
        self.assertGreater(lo[1], hi[1])
        frame = pd.DataFrame({"y": y, "aci_lo80": lo, "aci_hi80": hi,
                              "aci_lo90": lo, "aci_hi90": hi})
        scores = aci_scores(frame)
        for level in (80, 90):
            self.assertEqual(scores[f"cov{level}"], 0.5)
            self.assertEqual(scores[f"width{level}"], 3.0)
            self.assertEqual(scores[f"empty{level}"], 1)

    def test_validation_has_no_test_labels(self):
        idx = pd.date_range("2023-12-20", periods=24 * 13, freq="h")
        y = np.arange(len(idx), dtype=float)
        def build(h):
            return idx, np.ones((len(y), 1)), y, np.arange(len(y)), h
        reference = choose_lambda(build, [12], "ST")
        y[idx + pd.Timedelta(hours=12) >= pd.Timestamp("2024-01-01")] += 10000
        self.assertEqual(choose_lambda(build, [12], "ST"), reference)
