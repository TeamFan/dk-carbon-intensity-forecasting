"""Download Energinet (Energi Data Service) data and build the hourly modelling table.

Sources (all public, no key):
  CO2Emis        5-min realised CO2 intensity of consumed electricity [g/kWh]
  CO2EmisProg    5-min schedule-based CO2 prognosis (released ~15:00 local for the
                 next day, then updated intraday; the archive keeps the last update)
  Forecasts_Hour hourly wind/solar forecasts; only the day-ahead column is used
  Elspotprices   hourly day-ahead price (until 2025-09-30)
  DayAheadPrices 15-min day-ahead price (from 2025-10-01), averaged to hours

Observation timestamps are UTC interval starts. The service interprets
request bounds in Danish local time. Prices stay in the local cache.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

API = "https://api.energidataservice.dk/dataset/"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
SIGNALS = ROOT / "data" / "signals"
START, END = "2023-01-01T00:00", "2026-10-01T00:00"
SWITCH = "2025-10-01T00:00"
AREAS = ("DK1", "DK2")
NEIGHBOURS = ("DE", "NO2", "SE3", "SE4")   # interconnected bidding zones


def fetch(dataset: str, start: str, end: str, areas=AREAS,
          columns: str | None = None, *, use_curl: bool = False) -> pd.DataFrame:
    params = {"start": start, "end": end, "limit": 0,
              "filter": json.dumps({"PriceArea": list(areas)})}
    if columns:
        params["columns"] = columns
    url = API + dataset + "?" + urllib.parse.urlencode(params)
    if use_curl:
        request = subprocess.run([
            "curl", "--disable", "--silent", "--show-error", "--max-time", "300",
            "--write-out", "\n%{http_code}", url,
        ], check=True, stdout=subprocess.PIPE)
        body, status = request.stdout.rsplit(b"\n", 1)
        if status != b"200":
            detail = body[:240].decode("utf-8", errors="replace")
            raise RuntimeError(f"{dataset} HTTP {status.decode()}: {detail}")
        payload = json.loads(body)
    else:
        try:
            with urllib.request.urlopen(url, timeout=300) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                after = exc.headers.get("Retry-After")
                delay = f" in {after} seconds" if after and after.isdigit() else " later"
                raise RuntimeError(f"Rate limit for {dataset}. Retry{delay}.") from exc
            raise
    records = payload["records"]
    if not records or len(records) != payload.get("total", len(records)):
        raise ValueError(f"Empty or partial response from {dataset} for {start} to {end}")
    return pd.DataFrame.from_records(records)


def raw_path(name: str, start: str, end: str) -> Path:
    """Separate shorter data requests from the full study period."""
    if (start, end) == (START, END):
        return RAW / f"{name}.csv.gz"
    period = "_".join(pd.Timestamp(d).strftime("%Y%m%dT%H%M") for d in (start, end))
    return RAW / f"{name}_{period}.csv.gz"


def download(start: str, end: str, *, prices_only: bool = False,
             use_curl: bool = False) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    specs = {
        "DayAheadPrices": "TimeUTC,PriceArea,DayAheadPriceEUR",
        "Elspotprices": "HourUTC,PriceArea,SpotPriceEUR",
    }
    if not prices_only:
        specs.update({
            "CO2Emis": "Minutes5UTC,PriceArea,CO2Emission",
            "CO2EmisProg": "Minutes5UTC,PriceArea,CO2Emission",
            "Forecasts_Hour": "HourUTC,PriceArea,ForecastType,ForecastDayAhead",
        })
    for dataset, columns in specs.items():
        is_price = dataset in ("Elspotprices", "DayAheadPrices")
        a = max(start, SWITCH) if dataset == "DayAheadPrices" else start
        b = min(end, SWITCH) if dataset == "Elspotprices" else end
        if a >= b:
            continue
        areas = AREAS + NEIGHBOURS if is_price else AREAS
        name = dataset + "_zones" if is_price else dataset
        out = raw_path(name, start, end)
        if out.exists():
            print("exists", out.name)
            continue
        frame = fetch(dataset, a, b, areas=areas, columns=columns, use_curl=use_curl)
        print(dataset, a, b, len(frame), flush=True)
        temporary = out.with_suffix(".part")
        frame.to_csv(temporary, index=False, compression="gzip")
        temporary.replace(out)


def _hourly_mean(df: pd.DataFrame, tcol: str, vcol: str) -> pd.DataFrame:
    d = df.copy()
    d["hour"] = pd.to_datetime(d[tcol]).dt.floor("h")
    g = d.groupby(["PriceArea", "hour"])[vcol]
    out = g.mean().to_frame(vcol)
    out["n"] = g.count()
    return out


def signals(area: str, start: str, end: str) -> pd.DataFrame:
    idx = pd.date_range(start, end, freq="h", inclusive="left", name="hour")
    co2 = pd.read_csv(raw_path("CO2Emis", start, end))
    prog = pd.read_csv(raw_path("CO2EmisProg", start, end))
    fh = pd.read_csv(raw_path("Forecasts_Hour", start, end))
    c = _hourly_mean(co2, "Minutes5UTC", "CO2Emission").loc[area]
    # an hour needs at least 9 of its 12 five-minute values
    y = c["CO2Emission"].where(c["n"] >= 9).reindex(idx)
    p = _hourly_mean(prog, "Minutes5UTC", "CO2Emission").loc[area]["CO2Emission"].reindex(idx)

    fh = fh[fh.PriceArea == area].copy()
    fh["hour"] = pd.to_datetime(fh["HourUTC"])
    w = fh.pivot_table(index="hour", columns="ForecastType", values="ForecastDayAhead", aggfunc="mean")
    w = w.reindex(idx)
    wind = w[["Offshore Wind", "Onshore Wind"]].sum(axis=1, min_count=2)
    solar = w["Solar"]

    return pd.DataFrame({"co2": y, "co2_prog": p, "wind_da": wind,
                         "solar_da": solar}).rename_axis("hour_utc")


def price_table(start: str, end: str) -> pd.DataFrame:
    """Combine hourly delivery prices with hourly means of quarter-hour prices."""
    frames = []
    for dataset, time_col, value_col in (
        ("Elspotprices", "HourUTC", "SpotPriceEUR"),
        ("DayAheadPrices", "TimeUTC", "DayAheadPriceEUR"),
    ):
        if dataset == "Elspotprices" and start >= SWITCH:
            continue
        if dataset == "DayAheadPrices" and end <= SWITCH:
            continue
        frame = pd.read_csv(raw_path(dataset + "_zones", start, end))
        prices = _hourly_mean(frame, time_col, value_col)
        frames.append(prices[value_col].unstack("PriceArea"))
    hourly = pd.concat(frames).groupby(level=0).mean()
    return hourly[list(AREAS + NEIGHBOURS)].rename_axis("hour_utc")


def attach_prices(area: str, data: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Retain the signal grid, including hours with missing observations."""
    columns = {area: "price_da", **{z: f"price_{z}" for z in NEIGHBOURS}}
    return data.join(prices[list(columns)].rename(columns=columns), validate="one_to_one")


def read_hourly(area: str) -> pd.DataFrame:
    path = PROC / f"hourly_{area}.csv.gz"
    if not path.is_file():
        raise FileNotFoundError(
            f"No local hourly table for {area}. Run python src/data.py --prices-only "
            "from the repository root to join market data to the archived signals."
        )
    return pd.read_csv(path, index_col=0, parse_dates=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=START)
    ap.add_argument("--end", default=END)
    ap.add_argument("--curl", action="store_true",
                    help="use the system curl client for HTTPS requests")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--prices-only", action="store_true",
                    help="use the archived hourly carbon and renewable series")
    a = ap.parse_args()
    if a.prices_only and (a.start, a.end) != (START, END):
        ap.error("--prices-only uses the archived study dates")
    a.start, a.end = (pd.Timestamp(d).strftime("%Y-%m-%dT%H:%M") for d in (a.start, a.end))
    if a.start >= a.end:
        ap.error("the end must follow the start")
    if not a.skip_download:
        download(a.start, a.end, prices_only=a.prices_only, use_curl=a.curl)
    PROC.mkdir(parents=True, exist_ok=True)
    prices = price_table(a.start, a.end)
    for area in AREAS:
        if a.prices_only:
            data = pd.read_csv(SIGNALS / f"{area}.csv.gz", index_col=0, parse_dates=True)
        else:
            data = signals(area, a.start, a.end)
        df = attach_prices(area, data, prices)
        df.round(3).to_csv(PROC / f"hourly_{area}.csv.gz", compression="gzip")
        print(area, df.shape, df.isna().sum().to_dict())


if __name__ == "__main__":
    main()
