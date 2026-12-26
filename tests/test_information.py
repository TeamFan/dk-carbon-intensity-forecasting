"""Forecast origin and delivery calendar checks."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import _delivery_day_available, screen
from run_forecast import choose_lambda


class InformationTests(unittest.TestCase):
    def test_screen_prefix(self):
        d = pd.DataFrame({"co2": [0, 0, 0, 0, 220, 220, 220], "co2_prog": 0})
        self.assertEqual(screen(d).flag.iloc[4], 1)
        for n in range(1, len(d)):
            pd.testing.assert_frame_equal(screen(d.iloc[:n]), screen(d).iloc[:n])

    def test_copenhagen_noon_after_clock_changes(self):
        for day in ["2025-03-30", "2025-10-26"]:
            times = pd.date_range(day, periods=26, freq="h", tz="Europe/Copenhagen")
            target = np.flatnonzero(times.day != times[0].day)[0]
            before = np.flatnonzero(times.hour == 10)[0]
            actual = _delivery_day_available(times, [before, before + 1], [target, target])
            np.testing.assert_array_equal(actual, [False, True])

    def test_validation_has_no_test_labels(self):
        idx = pd.date_range("2023-12-20", periods=24 * 13, freq="h")
        y = np.arange(len(idx), dtype=float)
        def build(h):
            return idx, np.ones((len(y), 1)), y, np.arange(len(y)), h
        reference = choose_lambda(build, [12], "ST")
        y[idx + pd.Timedelta(hours=12) >= pd.Timestamp("2024-01-01")] += 10000
        self.assertEqual(choose_lambda(build, [12], "ST"), reference)
