"""Two-zone placement with discrete work, local deadlines and a fleet transfer cap."""
from pathlib import Path

import numpy as np
import pandas as pd

from features import VALID_END, TEST_END

RESULTS = Path(__file__).resolve().parents[1] / "results"


def panel():
    """Intersect complete UTC days without compressing the calendar."""
    series = []
    for area in ("DK1", "DK2"):
        df = pd.read_csv(RESULTS / "forecasts" / f"da_{area}.csv.gz",
                         parse_dates=["origin", "target"])
        if not ((df.target == df.origin + pd.to_timedelta(df.h, unit="h")) &
                (df.target.dt.hour == df.target_hour) & (df.h == 9 + df.target_hour)).all():
            raise ValueError("inconsistent delivery clock")
        df = df.set_index("target", verify_integrity=True).sort_index()
        series.append(df[["y", "rls", "gbm", "diurnal"]])
    start = max(d.index.min() for d in series).ceil("D")
    hours = pd.date_range(start, TEST_END, freq="h", inclusive="left")
    data = np.stack([d.reindex(hours).values.reshape(-1, 24, 4) for d in series], axis=1)
    return hours[::24], data.transpose(3, 0, 1, 2)


def blend(y, arx, trees):
    """Least-squares blend by zone, using 90 calendar days through D-2."""
    out = np.full_like(arx, np.nan)
    weights = np.full(y.shape[:2], np.nan)
    complete = np.isfinite(np.stack([y, arx, trees])).all(axis=(0, 2, 3))
    for i in range(91, len(y)):
        past = np.arange(i - 91, i - 1)
        past = past[complete[past]]
        if len(past) < 60:
            continue
        x = arx[past] - trees[past]
        z = y[past] - trees[past]
        den = (x*x).sum(axis=(0, 2))
        w = np.divide((x*z).sum(axis=(0, 2)), den, out=np.full_like(den, .5), where=den > 0)
        weights[i] = np.clip(w, 0, 1)
        out[i] = trees[i] + weights[i, :, None] * (arx[i] - trees[i])
    return out, weights


def fleet(n, seed=42):
    """Each row is a DK1/DK2 pair with a shared release and deadline."""
    if n < 2 or n % 2:
        raise ValueError("pairing requires a positive even site count")
    u = np.random.default_rng(seed).random((n // 2, 2))
    length = 6 + (7*u[:, 0]).astype(int)
    start = ((25-length)*u[:, 1]).astype(int)
    return (np.arange(24) >= start[:, None]) & (np.arange(24) < (start+length)[:, None])


def dispatch(c, windows, budget, toll=0.):
    """Return executable unit slots by pair and zone, and the transfer count.

    Each site starts with three unit jobs. Up to two can move to its partner.
    The receiving site pays the incremental slot cost plus a fixed toll in
    kg per MWh transferred. Stable ordering preserves prefixes on ties.
    """
    c = np.asarray(c, float)
    if c.shape != (2, 24) or not np.isfinite(c).all():
        raise ValueError("expected two finite daily curves")
    if budget < 0 or int(budget) != budget or toll < 0 or not np.isfinite(toll):
        raise ValueError("invalid transfer cap or toll")
    if windows.ndim != 2 or windows.shape[1] != 24 or np.any(windows.sum(1) < 5):
        raise ValueError("each pair needs at least five available hours")
    cost = np.where(windows[:, None, :], c, np.inf)
    order = cost.argsort(axis=2, kind="stable")
    price = np.take_along_axis(cost, order[:, :, :5], axis=2)
    # For each possible donor, match its dearest occupied slots to the
    # partner's cheapest unused slots, in decreasing order of net benefit.
    gain = price[:, :, 2:0:-1] - price[:, ::-1, 3:5] - toll
    flat = gain.ravel()
    take = np.argsort(-flat, kind="stable")[:int(budget)]
    moved = np.zeros_like(flat, dtype=int)
    moved[take] = flat[take] > 0
    sent = moved.reshape(gain.shape).sum(2)
    load = 3 - sent + sent[:, ::-1]
    slots = np.zeros_like(cost, dtype=bool)
    np.put_along_axis(slots, order, np.arange(24) < load[:, :, None], axis=2)
    return slots, int(sent.sum())


def block_interval(x, block=7, draws=2000):
    """Paired circular moving-block interval for the mean on observed days."""
    rng = np.random.default_rng(2026)
    x = np.asarray(x)
    start = rng.integers(len(x), size=(draws, (len(x)+block-1)//block))
    idx = ((start[:, :, None]+np.arange(block)) % len(x)).reshape(draws, -1)
    return np.quantile(np.nanmean(x[idx[:, :len(x)]], axis=1), [.025, .975])


def replay(n=100, toll=5.):
    days, (y, arx, trees, persistence) = panel()
    mix, weights = blend(y, arx, trees)
    windows = fleet(n)
    cap = 3*n // 10
    rows = []
    for i in np.flatnonzero(days >= VALID_END + pd.Timedelta(days=1)):
        curves = dict(local=mix[i], persist=persistence[i], arx=arx[i],
                      trees=trees[i], blend=mix[i], oracle=y[i])
        if not np.isfinite(list(curves.values())).all():
            continue
        row = dict(day=days[i], w1=weights[i, 0], w2=weights[i, 1])
        for name, curve in curves.items():
            slots, moved = dispatch(curve, windows, 0 if name == "local" else cap, toll)
            row[name] = ((slots * y[i]).sum() + toll*moved)/(3*n)
            row[name+"_moved"] = moved
            row[name+"_mae"] = np.abs(curve - y[i]).mean()
            row[name+"_spread"] = np.abs(np.diff(curve-y[i], axis=0)).mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("day")
