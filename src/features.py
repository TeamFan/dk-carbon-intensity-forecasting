"""Cleaning and information-set-consistent design matrices."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

TRAIN_END = pd.Timestamp("2023-07-01")   # burn-in for the adaptive models
VALID_END = pd.Timestamp("2024-01-01")   # hyper-parameters chosen on 2023H2
TEST_END = pd.Timestamp("2026-10-01")
DA_ISSUE_HOUR = 15                       # forecast issued after hour 15:00-16:00 UTC of D-1


def load(area: str) -> pd.DataFrame:
    d = pd.read_csv(PROC / f"hourly_{area}.csv.gz", index_col=0, parse_dates=True)
    d = d.asfreq("h")
    # Energinet notes that realised values contain uncorrected measurement errors.
    # Flag physically impossible values and isolated spikes that the operator's own
    # schedule-based estimate does not share (typical at DST transitions).
    return screen(d)


def screen(d: pd.DataFrame) -> pd.DataFrame:
    """Filter observations with information through the end of each hour."""
    d = d.copy()
    med = d["co2"].rolling(5, min_periods=3).median()
    spike = ((d["co2"] - med).abs() > 100) & ((d["co2"] - d["co2_prog"]).abs() > 100)
    bad = (d["co2"] < 0) | spike
    d["flag"] = bad.astype(int)
    d.loc[bad, "co2"] = np.nan
    return d


NEIGHBOURS = {"DK1": ("DE", "NO2", "SE3"), "DK2": ("DE", "SE4")}


def spread_features(d: pd.DataFrame, area: str) -> np.ndarray:
    """Day-ahead price spreads to interconnected zones (known after the auction).

    A near-zero spread means the zones are coupled in the auction, i.e. the
    marginal supply is shared with that neighbour."""
    cols = []
    for z in NEIGHBOURS[area]:
        sp = (d["price_da"] - d[f"price_{z}"]).to_numpy()
        cols += [np.tanh(sp / 10.0), (np.abs(sp) < 0.5).astype(float)]
    return np.column_stack(cols)


def _scales(d: pd.DataFrame) -> dict:
    tr = d.loc[d.index < TRAIN_END]
    return {c: (tr[c].mean(), tr[c].std()) for c in ["co2", "wind_da", "solar_da", "price_da"]}


def _z(x, s):
    return (x - s[0]) / s[1]


def _delivery_day_available(idx: pd.DatetimeIndex, origin_pos: np.ndarray, target_pos: np.ndarray) -> np.ndarray:
    """True when target hour's local CET/CEST Nord Pool delivery day has cleared by origin end (t+1h).

    Nord Pool / SDAC day-ahead auctions clear at 12:00 Europe/Copenhagen on local day D_loc - 1.
    An interval starting at UTC timestamp `t` finishes at `t + 1h`, so day-ahead prices/forecasts
    for target hour `T` are published whenever `local(t + 1h) >= (local_date(T) - 1 day) 12:00`.
    """
    utc = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    loc = utc.tz_convert("Europe/Copenhagen")
    issue_loc = (utc[origin_pos] + pd.Timedelta(hours=1)).tz_convert("Europe/Copenhagen")
    tgt_day = loc[target_pos].tz_localize(None).normalize()
    # Local date D_loc clears at 12:00 local time on D_loc - 1 day (DST-safe via date arithmetic)
    clear_loc = (tgt_day - pd.Timedelta(days=1)) + pd.Timedelta(hours=12)
    return np.asarray(issue_loc.tz_localize(None) >= clear_loc, dtype=bool)


def design_short_term(d: pd.DataFrame, h: int, area: str) -> tuple:
    """Origins t (hourly), target t+h. Returns origin times, X, y_target, y_origin."""
    s = _scales(d)
    y = d["co2"].to_numpy()
    n = len(d)
    t = np.arange(n - h)
    T = t + h
    # Fall back to T-24 (already-cleared prior delivery day) when T's local delivery day has not cleared yet
    avail = _delivery_day_available(d.index, t, T)
    T_da = np.where(avail, T, np.clip(T - 24, 0, None))
    hod = d.index.hour.to_numpy()[T]
    diurnal = T - 24 * int(np.ceil(h / 24))       # most recent same-hour value observed at t
    wz = _z(d["wind_da"].to_numpy(), s["wind_da"])
    sz = _z(d["solar_da"].to_numpy(), s["solar_da"])
    pz = _z(d["price_da"].to_numpy(), s["price_da"])
    yz = _z(y, s["co2"])
    sp = spread_features(d, area)
    lagd = np.where(diurnal >= 0, yz[np.clip(diurnal, 0, None)], np.nan)
    X = np.column_stack([
        np.ones(len(t)),
        yz[t], yz[np.clip(t - 1, 0, None)], lagd,
        wz[T_da], sz[T_da], pz[T_da],
        wz[T_da] - wz[t], pz[T_da] - pz[t],
        np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24),
        np.sin(4 * np.pi * hod / 24), np.cos(4 * np.pi * hod / 24),
        sp[T_da],
    ])
    X[: max(1, 24 - h + 1)] = np.nan
    return d.index[t], X, y[T], y[t], (s["co2"])


def day_ahead_origins(d: pd.DataFrame) -> np.ndarray:
    """Positions of the issue hour (15:00 UTC) of every day D-1 with a full day D after it."""
    pos = np.where(d.index.hour == DA_ISSUE_HOUR)[0]
    return pos[pos + 9 + 23 < len(d)]


def design_day_ahead(d: pd.DataFrame, target_hour: int, area: str) -> tuple:
    """Origin = issue hour on D-1; target = hour `target_hour` (UTC) of day D."""
    s = _scales(d)
    y = d["co2"].to_numpy()
    o = day_ahead_origins(d)
    h = 24 - DA_ISSUE_HOUR + target_hour        # 9 ... 32
    T = o + h
    avail = _delivery_day_available(d.index, o, T)
    T_da = np.where(avail, T, np.clip(T - 24, 0, None))
    k = int(np.ceil(h / 24))
    diurnal = T - 24 * k
    yz = _z(y, s["co2"])
    wz = _z(d["wind_da"].to_numpy(), s["wind_da"])
    sz = _z(d["solar_da"].to_numpy(), s["solar_da"])
    pz = _z(d["price_da"].to_numpy(), s["price_da"])
    sp = spread_features(d, area)
    # Daily means computed strictly over the local CET/CEST delivery day cleared at D-1 12:00 local
    utc = d.index.tz_localize("UTC") if d.index.tz is None else d.index.tz_convert("UTC")
    loc_day = utc.tz_convert("Europe/Copenhagen").normalize()
    pday = pd.Series(pz, index=d.index).groupby(loc_day).transform("mean").to_numpy()
    wday = pd.Series(wz, index=d.index).groupby(loc_day).transform("mean").to_numpy()
    # Reference day-mean for origin o is the cleared local day (o + 9h is 00:00 UTC = 01:00/02:00 local on D)
    T_day = o + (24 - DA_ISSUE_HOUR)
    last24 = pd.Series(yz).rolling(24, min_periods=18).mean().to_numpy()
    X = np.column_stack([
        np.ones(len(o)),
        yz[o], last24[o], np.where(diurnal >= 0, yz[np.clip(diurnal, 0, None)], np.nan),
        wz[T_da], sz[T_da], pz[T_da], pday[T_day], wday[T_day],
        pz[T_da] - pday[T_day],
        sp[T_da],
    ])
    X[:2] = np.nan
    return d.index[o], o, h, X, y[T], (s["co2"])
