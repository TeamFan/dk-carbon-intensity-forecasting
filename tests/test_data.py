"""Local market input preparation across the October 2025 contract change."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data


class SourceFiles(unittest.TestCase):
    def test_zone_join_across_change(self):
        def fixture(dataset, start, end, areas, **kwargs):
            self.assertEqual(areas, data.AREAS + data.NEIGHBOURS)
            if dataset == "Elspotprices":
                self.assertEqual(end, data.SWITCH)
                return pd.DataFrame([(z, "2025-09-30T21:00:00", 10 + i)
                                     for i, z in enumerate(areas)],
                                    columns=["PriceArea", "HourUTC", "SpotPriceEUR"])
            self.assertEqual(start, data.SWITCH)
            return pd.DataFrame([(z, f"2025-09-30T22:{m:02d}:00", i + j)
                                 for i, z in enumerate(areas)
                                 for j, m in enumerate((0, 15, 30, 45))],
                                columns=["PriceArea", "TimeUTC", "DayAheadPriceEUR"])

        with TemporaryDirectory() as directory, patch.object(data, "RAW", Path(directory)), \
                patch.object(data, "fetch", side_effect=fixture) as source:
            for _ in range(2):
                data.download(data.START, data.END, prices_only=True)
            self.assertEqual(source.call_count, 2)
            prices = data.price_table(data.START, data.END)
            idx = pd.date_range("2025-09-30 21:00", periods=3, freq="h", name="hour_utc")
            signals = pd.DataFrame({"co2": [22, 30, 20]}, index=idx)
            dk = data.attach_prices("DK2", signals, prices)
            self.assertEqual(list(dk), ["co2", "price_da", "price_DE", "price_NO2",
                                        "price_SE3", "price_SE4"])
            self.assertEqual(dk.price_da.iloc[:2].tolist(), [11., 2.5])
            self.assertEqual(dk.price_DE.iloc[:2].tolist(), [12., 3.5])
            self.assertTrue(pd.isna(dk.price_da.iloc[-1]))
            pd.testing.assert_series_equal(dk.co2, signals.co2)

    def test_archived_signals(self):
        for area in data.AREAS:
            signals = pd.read_csv(data.SIGNALS / f"{area}.csv.gz", parse_dates=[0], index_col=0)
            self.assertEqual(list(signals), ["co2", "co2_prog", "wind_da", "solar_da"])
            hours = pd.date_range(data.START, data.END, freq="h", inclusive="left")
            self.assertTrue(signals.index.equals(hours))
            self.assertTrue(signals.iloc[-2:].isna().all().all())

    def test_missing_local_prices(self):
        with TemporaryDirectory() as directory, patch.object(data, "PROC", Path(directory)):
            with self.assertRaisesRegex(FileNotFoundError, "prices-only"):
                data.read_hourly("DK1")


if __name__ == "__main__":
    unittest.main()
