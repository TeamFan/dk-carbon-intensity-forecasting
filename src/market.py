"""Pre-auction hourly prices and the probability of a DK1/DK2 price split."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TEST = pd.Timestamp("2024-01-01")
VALID = pd.Timestamp("2023-07-01")
GRID = (0.001, 0.01, 0.1, 1.0)


def load_prices():
    data = ROOT / "data" / "processed"
    zones = {z: pd.read_csv(data / f"hourly_{z}.csv.gz", index_col=0,
                             parse_dates=True).price_da for z in ("DK1", "DK2")}
    return pd.DataFrame(zones).dropna().tz_localize("UTC")


def features(prices):
    """At 09 UTC on D-1 all D-1 prices are known, even for the evening."""
    clock = prices.index.tz_convert("Europe/Copenhagen").tz_localize(None)
    date = clock.normalize()
    hour = clock.hour.to_numpy()
    y = prices.copy()
    y["split"] = ((y.DK1-y.DK2).abs().round(6) >= .5).astype(float)
    # Collapse duplicate clock hours for lag lookup only, retaining every
    # actual delivery interval for estimation and scoring.
    lags = y.groupby([date, hour]).mean().unstack().sort_index().asfreq("D")
    for key in y:
        lags[key] = lags[key].interpolate(axis=1, limit_area="inside")
    past_day = lags.shift().reindex(date)
    x = [np.eye(24)[hour], np.eye(7)[date.weekday.to_numpy()]]
    angle = 2*np.pi*(date.dayofyear.to_numpy()-1)/365.25
    x += [np.sin(angle), np.cos(angle)]
    past = {}
    for lag in (1, 2, 7, 14):
        lagged = lags.shift(lag).reindex(date)
        past[lag] = np.column_stack([lagged[key].to_numpy()[np.arange(len(y)), hour]
                                     for key in y])
        prev = past[lag]
        x += [prev, np.arcsinh(prev[:, :2]/50), np.abs(prev[:, 0]-prev[:, 1])]
    for key in y:
        block = past_day[key].to_numpy()
        x += [block.mean(axis=1), block.std(axis=1)]
    weekend = date.weekday.to_numpy() >= 5
    for key in ("DK1", "DK2"):
        block = past_day[key].to_numpy()
        # Intraday profiles often change at the weekend.
        x += [block.min(1), block.max(1), weekend*block.mean(1)]
    x.append((weekend[:, None]*np.eye(24)[hour])[:, :23])
    for window in (7, 28):
        hist = lags.shift().rolling(window).mean().reindex(date)
        recent = np.column_stack([hist[k].to_numpy()[np.arange(len(y)), hour] for k in y])
        x.append(recent)
    return date, np.column_stack(x), y.values, past[1], past[7], recent


def ridge(gram, rhs, n, penalties):
    """Standardisation inside the rolling sample, intercept unpenalised."""
    mean_x = gram[0, 1:]/n
    mean_y = rhs[0]/n
    cov = gram[1:, 1:]/n - np.outer(mean_x, mean_x)
    cross = rhs[1:]/n - np.outer(mean_x, mean_y)
    var = np.maximum(np.diag(cov), 1e-9)
    coefs = []
    for penalty in penalties:
        slope = np.linalg.solve(cov + penalty*np.diag(var), cross)
        coefs.append(np.vstack([mean_y-mean_x@slope, slope]))
    return np.asarray(coefs)


def backtest(prices):
    date, x, y, lag1, lag7, recent = features(prices)
    x = np.column_stack([np.ones(len(x)), x])
    first = np.isfinite(x).all(1)
    if not first[date >= VALID].all():
        raise ValueError("incomplete market history")
    ix = np.flatnonzero(first)
    design, dates = x[ix], date[ix]
    # Price models on the natural and inverse hyperbolic sine scales.
    target = np.column_stack([y[ix], np.arcsinh(y[ix, :2]/50)])
    gram, rhs = np.zeros((x.shape[1], x.shape[1])), np.zeros((x.shape[1], 5))
    start = end = 0
    chosen = None
    loss = np.zeros((len(GRID), 5))
    test, prequential = [], []
    for day in dates[dates >= VALID].unique():
        left, right, stop = dates.searchsorted([day-pd.Timedelta(days=365), day,
                                               day+pd.Timedelta(days=1)])
        for a, b, sign in [(start, left, -1.), (end, right, 1.)]:
            block = design[a:b]
            gram += sign*(block.T @ block)
            rhs += sign*(block.T @ target[a:b])
        start, end = left, right
        if day >= TEST and chosen is None:
            scale = np.where(loss.min(0)[3:] < loss.min(0)[:2], [3, 4], [0, 1])
            cols = [*scale, 2]
            chosen = loss.argmin(0)[cols]
        use = list(range(len(GRID))) if chosen is None else sorted(set(chosen))
        fits = ridge(gram, rhs, right-left, [GRID[k] for k in use])
        pred = design[right:stop] @ fits
        pred[:, :, 2] = pred[:, :, 2].clip(0, 1)
        pred[:, :, 3:] = 50*np.sinh(pred[:, :, 3:])
        if chosen is None:
            err = pred - target[right:stop, [0, 1, 2, 0, 1]]
            loss[:, 3:] += np.abs(err[:, :, 3:]).sum(1)
            loss[:, :2] += np.abs(err[:, :, :2]).sum(1)
            loss[:, 2] += (err[:, :, 2]**2).sum(1)
        else:
            test.append(np.column_stack([pred[use.index(k), :, j] for j, k in zip(cols, chosen)]))
            prequential.append(dates[right:stop])
    select = date >= TEST
    columns = {}
    for name, values in [("actual", y[select]), ("daily", lag1[select]),
                         ("weekly", lag7[select]), ("month", recent[select]),
                         ("ridge", np.vstack(test))]:
        for k, col in enumerate(("DK1", "DK2", "split")):
            columns[name+"_"+col] = values[:, k]
    frame = pd.DataFrame(columns, index=prices.index[select])
    frame["delivery"] = date[select]
    if not np.array_equal(np.concatenate(prequential), date[select]):
        raise ValueError("missing market forecasts")
    frame.attrs["scale"] = ["raw" if j < 2 else "asinh" for j in cols[:2]]
    frame.attrs["penalties"] = np.array(GRID)[chosen].tolist()
    return frame


def daily_losses(frame):
    out = {}
    for name in ["daily", "weekly", "month", "ridge"]:
        for key in ["DK1", "DK2", "split"]:
            err = frame[name+"_"+key]-frame["actual_"+key]
            out[name+"_"+key] = err**2 if key == "split" else err.abs()
    out["hours"] = np.ones(len(frame), dtype=int)
    return pd.DataFrame(out).groupby(frame.delivery).sum()


def interval(daily, key, baseline, block=7, draws=2000):
    """Calendar block bootstrap of the paired loss reduction per delivery hour."""
    x = (daily[baseline+"_"+key]-daily["ridge_"+key]).to_numpy()
    rng = np.random.default_rng(2026)
    start = rng.integers(len(x), size=(draws, (len(x)+block-1)//block))
    j = ((start[:, :, None]+np.arange(block)) % len(x)).reshape(draws, -1)[:, :len(x)]
    ratio = x[j].sum(1)/daily.hours.to_numpy()[j].sum(1)
    return np.quantile(ratio, [.025, .975])


if __name__ == "__main__":
    forecasts = backtest(load_prices())
    daily = daily_losses(forecasts)
    print(len(forecasts), len(daily), forecasts.attrs, forecasts.actual_split.mean())
    print(daily.sum()/daily.hours.sum())
    for key in ("DK1", "DK2", "split"):
        print(key, interval(daily, key, "month" if key == "split" else "daily"))
    daily.to_csv(ROOT / "results" / "market.csv", float_format="%.9f")
