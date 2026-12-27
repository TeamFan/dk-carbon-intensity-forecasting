"""Hourly dispatch with irrevocable executions and a daily transfer allowance."""
import json
from time import perf_counter_ns

import numpy as np
import pandas as pd

from dispatch import RESULTS, blend, block_interval, dispatch, fleet, panel
from features import VALID_END, design_short_term, load
from models import run_direct_rls

def hourly(days, area):
    """Direct forecasts indexed by delivery day, UTC hour and lead (1 to 12)."""
    d = load(area)
    meta = RESULTS / "forecasts" / f"meta_{area}.json"
    decay = json.loads(meta.read_text())["lambda_ST"]
    grid = pd.date_range(days[0], periods=24*len(days), freq="h")
    columns = []
    for h in range(1, 13):
        idx, x, target, _, _ = design_short_term(d, h, area)
        a = run_direct_rls(x, target, np.arange(len(idx)), h, decay, 1e-2)
        pred = pd.Series(a, index=idx + pd.Timedelta(hours=h))
        columns.append(pred.reindex(grid).to_numpy().reshape(-1, 24))
    return np.stack(columns, axis=-1)

def combine(y, daily, short):
    """Fit separate zone and lead weights on days D-91 through D-2."""
    delta = short - daily[..., None]
    residual = (y-daily)[..., None]
    valid_day = np.isfinite(y+daily).all(axis=(1, 2))
    available = np.isfinite(delta) & valid_day[:, None, None, None]
    step = np.where(available, delta, 0.)
    xy = (step * np.where(available, residual, 0.)).sum(axis=2)
    xx = (step * step).sum(axis=2)
    w = np.zeros_like(xx)
    for i in range(91, len(y)):
        past = slice(i-91, i-1)
        if valid_day[past].sum() >= 60:
            den = xx[past].sum(axis=0)
            np.divide(xy[past].sum(axis=0), den, out=w[i], where=den > 0)
    return daily[..., None] + w.clip(0, 1)[:, :, None, :] * np.where(np.isfinite(delta), delta, 0.)

def issue(daily, short, t, delay=0):
    """Use only forecasts available at the start of UTC hour t."""
    if not (0 <= delay <= short.shape[-1] and 0 <= t < 24):
        raise ValueError("invalid information cutoff")
    h = np.arange(t, min(24, t+short.shape[-1]-delay))
    forecast = daily.copy()
    available = short[:, :, h, h-t+delay]
    forecast[:, :, h] = np.where(np.isfinite(available), available, daily[:, :, h])
    return forecast

def completion(cost, windows, done, t, budget, toll, fixed=None):
    """Optimal remaining job counts and first actions for a batch of days.

    done[d,i,z] is the number already executed in pair i, zone z. The
    signed transfer is the final DK1 count minus three. A fixed decision
    specifies this signed transfer for each day and pair.
    """
    if (toll < 0 or not np.isfinite(toll) or int(budget) != budget or budget < 0
            or not np.isfinite(cost[:, :, t:]).all()):
        raise ValueError("invalid transfer terms or forecast")
    remaining = windows & (np.arange(24) >= t)
    room = remaining.sum(axis=1)
    left, right = done.transpose(2, 0, 1)
    lo = np.maximum(-2, np.maximum(left-3, 3-right-room))
    hi = np.minimum(2, np.minimum(left+room-3, 3-right))
    u = np.clip(0, lo, hi) if fixed is None else fixed
    spare = budget - np.abs(u).sum(axis=1)
    if (not np.issubdtype(u.dtype, np.integer) or (u < lo).any()
            or (u > hi).any() or (spare < 0).any()):
        raise ValueError("past jobs admit no feasible completion")

    price = np.where(remaining[None, :, None, :], cost[:, None, :, :], np.inf)
    slots = np.sort(price, axis=-1)[..., :5]
    need = np.stack([3+u, 3-u], axis=-1) - done
    if fixed is None and budget:
        # The first abs(u) moves are compulsory. Extra moves take the
        # donor's dearest remaining slot and the receiver's cheapest free one.
        step = np.arange(1, 3)
        give = need[..., None] - step
        take = need[..., ::-1, None] + step - 1
        allowed = ((give >= 0) & (take < room[None, :, None, None]) &
                   (step + np.abs(u)[..., None, None] <= 2))
        out = np.take_along_axis(slots, give.clip(0, 4), axis=-1)
        into = np.take_along_axis(slots[:, :, ::-1], take.clip(0, 4), axis=-1)
        gain = np.full(give.shape, -np.inf)
        np.subtract(out, into, where=allowed, out=gain)
        flat = (gain-toll).reshape(len(cost), -1)
        rank = np.argsort(-flat, axis=1, kind="stable")
        selected = np.zeros_like(flat, dtype=bool)
        np.put_along_axis(selected, rank, np.arange(flat.shape[1]) < spare[:, None], axis=1)
        sent = (selected & (flat > 0)).reshape(gain.shape).sum(axis=-1)
        need = need - sent + sent[..., ::-1]

    # The current hour precedes every other slot of equal cost.
    threshold = np.take_along_axis(slots, np.maximum(need-1, 0)[..., None], axis=-1)[..., 0]
    now = remaining[None, :, t, None] & (need > 0) & (cost[:, None, :, t] <= threshold)
    return need, now

def execute(daily, short, windows, budget, toll, fixed=None, delay=0):
    """Replan the unfinished slots, commit the current hour and advance."""
    done = np.zeros((len(daily), len(windows), 2), dtype=int)
    used = np.zeros((*done.shape, 24), dtype=bool)
    for t in range(24):
        cost = issue(daily, short, t, delay)
        _, action = completion(cost, windows, done, t, budget, toll, fixed)
        done += action
        used[..., t] = action
    if (done.sum(axis=2) != 6).any() or (done < 1).any():
        raise ValueError("unfinished work or invalid terminal assignment")
    moves = np.abs(done[:, :, 0]-3).sum(axis=1)
    if (moves > budget).any():
        raise ValueError("transfer allowance exceeded")
    return used, moves

def timing(daily, updated, toll):
    """Time one hourly completion at a time on the last 22 matched days."""
    for n in (100, 500, 1000):
        windows = fleet(n)
        elapsed = []
        for i in range(len(daily)-22, len(daily)):
            done = np.zeros((1, len(windows), 2), dtype=int)
            for t in range(24):
                cost = issue(daily[i:i+1], updated[i:i+1], t)
                before = perf_counter_ns()
                _, action = completion(cost, windows, done, t, 3*n//10, toll)
                elapsed.append((perf_counter_ns()-before)/1e6)
                done += action
            if not (done.sum(axis=2) == 6).all():
                raise ValueError("incomplete timed dispatch")
        print(n, "sites, hourly median/p95 ms", np.percentile(elapsed[28:], [50, 95]))

def compare(short, n=100, toll=5., benchmark=False):
    days, (y, arx, trees, previous) = panel()
    daily, _ = blend(y, arx, trees)
    combined = combine(y, daily, short)
    ok = ((days >= VALID_END + pd.Timedelta(days=1)) &
          np.isfinite(y+daily+previous).all(axis=(1, 2)))
    outcomes, base = y[ok], daily[ok]
    updated = combined[ok]
    if benchmark:
        timing(base, updated, toll)
    windows, budget = fleet(n), 3*n//10
    fixed = np.stack([dispatch(c, windows, budget, toll)[0][:, 0].sum(axis=1)-3 for c in base])
    result = pd.DataFrame(index=days[ok]).rename_axis("day")
    for name, forecast, cap, committed, delay in [
        ("local", updated, 0, None, 0),
        ("fixed", updated, budget, fixed, 0),
        ("joint", updated, budget, None, 0),
        ("delayed", updated, budget, None, 1),
        ("direct", short[ok], budget, None, 0),
    ]:
        slots, moves = execute(base, forecast, windows, cap, toll, committed, delay)
        result[name] = ((slots*outcomes[:, None]).sum(axis=(1, 2, 3)) + toll*moves)/(3*n)
        if name not in ("local", "fixed"):
            result[name+"_moved"] = moves
    return result

if __name__ == "__main__":
    days, _ = panel()
    forecasts = np.stack([hourly(days, area) for area in ("DK1", "DK2")], axis=1)
    rows = compare(forecasts, benchmark=True)
    original = pd.read_csv(RESULTS / "dispatch.csv", index_col=0, parse_dates=True)
    if not rows.index.equals(original.index):
        raise ValueError("the intraday and day-ahead samples differ")
    within_day = np.arange(24)[:, None] >= np.arange(12)
    updates = np.isfinite(forecasts[days.isin(rows.index)][:, :, within_day])
    print("available short-term updates", updates.sum(), "of", updates.size)
    gain = original.blend-rows.joint
    print("joint savings by year", gain.groupby(gain.index.year).mean())
    print("median, mean gain on better days, mean excess on costlier days",
          gain.median(), gain[gain > 0].mean(), -gain[gain < 0].mean())
    print("joint, 28-day interval", block_interval(gain.asfreq("D"), block=28))
    print("share of gap closed", gain.mean()/(original.blend-original.oracle).mean())
    print(rows.mean())
    for k in ("local", "fixed", "joint", "delayed", "direct"):
        gain = original["local" if k == "local" else "blend"]-rows[k]
        print(k, gain.mean(), block_interval(gain.asfreq("D")), int((gain < 0).sum()))
    for k in ("fixed", "delayed", "direct"):
        gain = rows[k]-rows["joint"]
        print(k, "minus joint", gain.mean(), block_interval(gain.asfreq("D")))
    rows.to_csv(RESULTS / "intraday.csv", float_format="%.9f")
