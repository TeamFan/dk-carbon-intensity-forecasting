import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from market import backtest, features, load_prices, ridge


class MarketTest(unittest.TestCase):
    def test_no_delivery_day_inputs(self):
        prices = load_prices().loc[:"2024-04-03"]
        before = backtest(prices)
        delivery = pd.Timestamp("2024-03-31")
        local = prices.index.tz_convert("Europe/Copenhagen").tz_localize(None)
        prices.loc[local.normalize() >= delivery, "DK1"] += 500.
        after = backtest(prices)
        self.assertEqual(before.attrs, after.attrs)
        use = before.delivery <= delivery
        for k in before.columns:
            if not k.startswith("actual"):
                pd.testing.assert_series_equal(before.loc[use, k], after.loc[use, k])

    def test_local_hours(self):
        dates, x, y, prior, _, _ = features(load_prices())
        for d, h in [("2024-03-31", 23), ("2024-10-27", 25)]:
            self.assertEqual((dates == d).sum(), h)
            self.assertTrue(np.isfinite(x[dates == d]).all())
        ids = np.flatnonzero(dates == "2024-10-27")[2:4]
        np.testing.assert_allclose(prior[dates == "2024-10-28"][2], y[ids].mean(0))

    def test_rolling_ridge(self):
        rng = np.random.default_rng(13)
        x = rng.normal(size=(128, 10))
        x[:, 0] *= 30
        y = rng.normal(size=(128, 3))
        z = (x-x.mean(0))/x.std(0)
        w = np.linalg.solve(z.T@z + 12.8*np.eye(10), z.T@(y-y.mean(0)))
        x = np.column_stack([np.ones(len(x)), x])
        coeff = ridge(x.T@x, x.T@y, len(x), [.1])[0]
        np.testing.assert_allclose(x@coeff, y.mean(0)+z@w, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
