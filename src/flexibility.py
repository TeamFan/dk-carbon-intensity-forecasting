"""Exact fleet schedules with a shared hourly power limit and movable energy."""
from collections import deque
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-10


def capacities(fleet, hours=24):
    h = np.arange(hours)
    allowed = (fleet["a"][:, None] <= h) & (h < fleet["b"][:, None])
    return allowed * fleet["P"][:, None]


def rank(energy, bounds, subset):
    """Maximum energy in a subset of hours before applying the shared cap."""
    return np.minimum(energy, bounds[:, subset].sum(axis=1)).sum()


class Flow:
    """Maintain the residual graph as hourly arcs are opened in price order."""

    def __init__(self, energy, bounds):
        n, h = bounds.shape
        if (energy.shape != (n,) or (energy < 0).any() or (bounds < 0).any()
                or not np.isfinite(bounds).all() or not np.isfinite(energy).all()
                or (energy > bounds.sum(axis=1)+EPS).any()):
            raise ValueError("invalid or infeasible site data")
        self.n = n
        self.source, self.sink = n+h, n+h+1
        self.adj = [[] for _ in range(n+h+2)]
        self.slots = []
        self.total = 0.
        for i, e in enumerate(energy):
            self._edge(self.source, i, float(e))
        for i, t in zip(*np.nonzero(bounds)):
            back = self._edge(int(i), n+int(t), float(bounds[i, t]))
            self.slots.append((i, t, back))

    def _edge(self, a, b, cap):
        # Edges carry the index of the reverse arc.
        back = [a, 0., len(self.adj[a])]
        self.adj[a].append([b, cap, len(self.adj[b])])
        self.adj[b].append(back)
        return back

    def _levels(self):
        level = [-1]*len(self.adj)
        level[self.source] = 0
        queue = deque([self.source])
        while queue:
            a = queue.popleft()
            for b, cap, _ in self.adj[a]:
                if cap > EPS and level[b] == -1:
                    level[b] = level[a]+1
                    queue.append(b)
        return level

    def _send(self, a, limit, level, ptr):
        if a == self.sink:
            return limit
        while ptr[a] < len(self.adj[a]):
            arc = self.adj[a][ptr[a]]
            b, cap, rev = arc
            if cap > EPS and level[b] == level[a]+1:
                value = self._send(b, min(limit, cap), level, ptr)
                if value > EPS:
                    arc[1] -= value
                    self.adj[b][rev][1] += value
                    return value
            ptr[a] += 1
        return 0.

    def augment(self):
        while True:
            level = self._levels()
            if level[self.sink] == -1:
                return np.asarray(level[self.n:self.source]) >= 0
            ptr = [0]*len(self.adj)
            while (delta := self._send(self.source, np.inf, level, ptr)) > EPS:
                self.total += delta

    def open_hour(self, hour, cap):
        self._edge(self.n+int(hour), self.sink, float(cap))

    def allocation(self):
        x = np.zeros((self.n, self.source-self.n))
        for i, t, arc in self.slots:
            x[i, t] = arc[1]
        return x


def minimum_peak(energy, bounds):
    """A feasible constant cap and a set of hours attaining its cut bound."""
    critical = np.ones(bounds.shape[1], bool)
    while True:
        cap = (energy.sum()-rank(energy, bounds, ~critical))/critical.sum()
        flow = Flow(energy, bounds)
        for t in range(bounds.shape[1]):
            flow.open_hour(t, cap)
        cut = flow.augment()
        if energy.sum()-flow.total <= 1e-8:
            return cap, critical
        if not cut.any() or energy.sum()-rank(energy, bounds, ~cut) <= cap*cut.sum()+EPS:
            raise ArithmeticError("inconclusive peak certificate")
        critical = cut


def schedule(cost, energy, bounds, cap):
    """Cheapest disaggregated plan. The cap can vary by hour."""
    cost = np.asarray(cost, float)
    cap = np.broadcast_to(cap, cost.shape)
    if (cost.shape != (bounds.shape[1],) or not np.isfinite(cost).all()
            or not np.isfinite(cap).all() or (cap < 0).any()):
        raise ValueError("invalid cost or shared limit")
    flow = Flow(energy, bounds)
    for t in np.argsort(cost, kind="stable"):
        flow.open_hour(t, cap[t])
        flow.augment()
        if flow.total >= energy.sum()-EPS:
            break
    if flow.total < energy.sum()-1e-8:
        raise ValueError("shared limit is infeasible")
    x = flow.allocation()
    if (np.abs(x.sum(1)-energy).max() > 1e-8 or (x > bounds+EPS).any()
            or (x < -EPS).any() or (x.sum(0) > cap+1e-8).any()):
        raise ArithmeticError("infeasible flow")
    return x


def replay(area):
    res = ROOT / "results"
    f = json.loads((res / "scheduling_summary.json").read_text())[area]["fleet"]
    f = {k: np.asarray(v) for k, v in f.items()}
    bounds, energy = capacities(f), f["E"]
    peak, cut = minimum_peak(energy, bounds)
    fc = pd.read_csv(res / "forecasts" / f"da_{area}.csv.gz", parse_dates=["target"])
    fc = fc.set_index("target", verify_integrity=True)
    old = pd.read_csv(res / f"fleet_{area}.csv", parse_dates=["day"])
    rows = []
    for entry in old.itertuples():
        hours = pd.date_range(entry.day, periods=24, freq="h")
        c, y = fc.loc[hours, ["rls", "y"]].values.T
        if not np.isfinite(y).all():
            raise ValueError("missing verification data")
        row = dict(area=area, day=entry.day)
        for key, limit in [("free", bounds.sum(0)), ("peak", peak), ("slack", 1.2*peak)]:
            x = schedule(c, energy, bounds, limit)
            profile = x.sum(axis=0)
            row[key+"_planned"] = c @ profile
            row[key+"_realised"] = y @ profile
            row[key+"_peak"] = profile.max()
        rows.append(row)
    out = pd.DataFrame(rows)
    # The LP and replay use the same three-decimal forecast archive.
    np.testing.assert_allclose(out.free_planned, old.planned_exact, atol=.001, rtol=0)
    # The LP can select a different minimiser when hourly forecasts tie.
    differs = np.abs(out.free_realised-old.realised_exact) > 1e-5
    for day in old.day[differs]:
        if fc.loc[pd.date_range(day, periods=24, freq="h"), "rls"].is_unique:
            raise AssertionError(f"realised cost mismatch without ties on {day}")
    print("Different allocations at equal forecast cost:", differs.sum())
    print(area, len(out), "MW", peak, "binding hours", np.flatnonzero(cut))
    print(out.mean(numeric_only=True))
    return out


if __name__ == "__main__":
    frame = pd.concat([replay(area) for area in ("DK1", "DK2")], ignore_index=True)
    frame.to_csv(ROOT / "results" / "flexibility.csv", float_format="%.6f", index=False)
