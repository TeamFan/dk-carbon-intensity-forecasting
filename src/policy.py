"""Delayed policy choice and hourly DK1-minus-DK2 spread intervals."""
from time import perf_counter_ns

import numpy as np
import pandas as pd

from dispatch import RESULTS, block_interval, dispatch, fleet, panel, replay, blend

def choose(context, rewards, days, full=False):
    """Disjoint ridge scores with delayed feedback and an exploration bonus."""
    n, p = context.shape
    actions = np.zeros(n, dtype=int)
    gram = np.stack([np.eye(p), np.eye(p)])
    rhs = np.zeros((2, p))
    j = 0
    for i, x in enumerate(context):
        while j < i and days[j] <= days[i] - pd.Timedelta(days=2):
            for a in (range(2) if full else [actions[j]]):
                gram[a] += np.outer(context[j], context[j])
                rhs[a] += context[j]*rewards[j, a]
            j += 1
        v = np.linalg.solve(gram, np.broadcast_to(x, (2, p))[..., None])[..., 0]
        score = (v*rhs).sum(1) + .25*np.sqrt(np.maximum(v @ x, 0))
        actions[i] = score.argmax()
    return actions

def intervals(y, forecast):
    """Prequential absolute spread errors. No outcome from D-1 or D enters a radius."""
    err = np.diff(y-forecast, axis=1)[:, 0, :]
    radii = np.full((len(y), 2, 24), np.nan)
    for i in range(91, len(y)):
        past = np.abs(err[i-91:i-1])
        past = past[np.isfinite(past).all(1)]
        if len(past) < 60:
            continue
        k = int(np.ceil(.9*(len(past)+1)))-1
        radii[i, 0] = np.sort(past, axis=0)[k]
        radii[i, 1] = np.sort(past.max(1))[k]
    return radii

def exp3(cost, high, days, runs=500, seed=13):
    """Two contexts and independent calendar parities for one-day feedback delay."""
    horizon = (days[-1] - days[0]).days + 1
    gamma = min(.05, 2/np.sqrt(horizon))
    eta = np.sqrt(4*(1-gamma)*np.log(2)/horizon)
    logw = np.zeros((2, 2, runs, 2))
    rng = np.random.default_rng(seed)
    sample = np.arange(runs)
    observed = np.empty((len(days), runs))
    for i, day in enumerate(days):
        # Update a private state. It cannot be consulted again before D+2.
        w = logw[day.toordinal() % 2, int(high[i])]
        q = np.exp(w - w.max(axis=1, keepdims=True))
        q /= q.sum(axis=1, keepdims=True)
        p = (1-gamma)*q + gamma/2
        a = (rng.random(runs) >= p[:, 0]).astype(int)
        observed[i] = cost[i, a]
        loss = np.clip(observed[i]/300, 0, 1)
        w[sample, a] -= eta*loss/p[sample, a]
    return observed

def compare(df):
    days, (y, arx, trees, _) = panel()
    mix, _ = blend(y, arx, trees)
    idx = days.get_indexer(df.index)
    if (idx < 0).any():
        raise ValueError("unknown delivery date")
    radius = intervals(y, mix)[idx]
    if not np.isfinite(radius).all():
        raise ValueError("insufficient calibration history")
    error = np.abs(np.diff(y[idx]-mix[idx], axis=1))
    for j, label in enumerate(["hour", "path"]):
        hit = error[:, 0] <= radius[:, j]
        df[label+"_coverage"] = hit.mean(1)
        df[label+"_joint"] = hit.all(1).astype(int)
        df[label+"_width"] = 2*radius[:, j].mean(1)
    windows = fleet(100)
    predicted = np.empty((len(df), 2))
    for i, c in enumerate(mix[idx]):
        for a, limit in enumerate([0, 30]):
            slots, moves = dispatch(c, windows, limit, 5.)
            predicted[i, a] = ((slots*c).sum()+5*moves)/300
    x = np.column_stack([np.ones(len(df)), (predicted[:, 0]-predicted[:, 1])/10,
                         np.abs(arx[idx]-trees[idx]).mean((1, 2))/20,
                         radius[:, 0].mean(1)/50])
    df["forecast_gain"] = predicted[:, 0]-predicted[:, 1]
    cost = df[["local", "blend"]].values
    reward = (predicted[:, :1]-cost)/50
    for label, full in [("bandit", False), ("full", True)]:
        arm = choose(x, reward, df.index, full)
        df[label+"_arm"] = arm
        df[label] = cost[np.arange(len(arm)), arm]
    df["high"] = (x[:, 1] >= .5).astype(int)
    samples = exp3(cost, df.high.values, df.index)
    df["exp3_mean"] = samples.mean(1)
    df.attrs["run_sd"] = samples.mean(0).std(ddof=1)
    return df

def threshold_mixture(predicted, gain, days, bound=20.):
    """Delayed full-information weights over transfer thresholds.

    Forecasts and gains are before and after delivery, respectively.
    Return probabilities, so expected policy costs need no sampling.
    """
    thresholds = np.r_[-np.inf, np.arange(0., 11.), np.inf]
    horizon = (days[-1]-days[0]).days + 1
    eta = np.sqrt(16*np.log(len(thresholds))/horizon)/bound
    scores = np.zeros((2, len(thresholds)))
    prob = np.zeros(len(days))
    for i, day in enumerate(days):
        state = scores[day.toordinal() % 2]
        act = predicted[i] > thresholds
        prob[i] = np.average(act, weights=np.exp(state-state.max()))
        # Same parity is not consulted until both outcomes are observable.
        state += eta*act*np.clip(gain[i], -bound, bound)
    return prob

def activation(frame):
    """Fixed overhead per enabled day, in kg per MWh of total fleet energy."""
    x = frame.forecast_gain.to_numpy()
    rows = []
    for fee in np.arange(0., 7.):
        gain = (frame.local-frame.blend-fee).to_numpy()
        if np.max(np.abs(gain)) > 20.:
            raise ValueError("a comparator loss is clipped")
        p = threshold_mixture(x, gain, frame.index)
        net = p*gain
        naive = (x > fee)*gain
        improvement = pd.Series(net-naive, index=frame.index).asfreq("D")
        lo, hi = block_interval(improvement)
        rows.append(dict(overhead=fee, always=gain.mean(), forecast=naive.mean(),
                         mixture=net.mean(), enabled=p.mean(), hindsight=np.maximum(0, gain).mean(),
                         lower=lo, upper=hi))
    return pd.DataFrame(rows)

def timing():
    """Measure only the in-memory dispatch kernel on fixed forecast curves."""
    _, (_, arx, _, _) = panel()
    curves = arx[np.isfinite(arx).all((1, 2))][-520:]
    for n in (100, 500, 1000):
        windows = fleet(n)
        times = []
        for curve in curves:
            start = perf_counter_ns()
            dispatch(curve, windows, 3*n//10, 5.)
            times.append((perf_counter_ns()-start)/1e6)
        print(n, "sites, median/p95 ms", np.percentile(times[20:], [50, 95]))

if __name__ == "__main__":
    for area in ("DK1", "DK2"):
        single = pd.read_csv(RESULTS / f"schedule_{area}.csv", index_col="day", parse_dates=True)
        extra = (1000*(single["cvar_b0.5"]-single.scen_mean)).asfreq("D")
        print(area, "mean-CVaR minus scenario mean, kg/day", extra.mean(), block_interval(extra))
    result = compare(replay())
    result.to_csv(RESULTS / "dispatch.csv", float_format="%.8f")
    sensitivity = activation(result)
    sensitivity.to_csv(RESULTS / "activation.csv", index=False, float_format="%.8f")
    print(sensitivity)
    print(result.mean().round(4))
    print("EXP3 standard deviation across runs", result.attrs["run_sd"])
    print(result.groupby("high")[["local", "blend", "exp3_mean"]].mean())
    for name in ("local", "arx", "trees", "bandit", "full"):
        delta = (result[name]-result.blend).asfreq("D")
        print(name, delta.mean(), block_interval(delta), block_interval(delta, 28))
    for toll in (0., 15., 30.):
        alt = replay(toll=toll)
        print("toll", toll, (alt.local-alt.blend).mean(), alt.blend_moved.mean())
    timing()
