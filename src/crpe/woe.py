"""Weight-of-Evidence (WoE) binning with monotonic bad rates.

Each variable is cut into a handful of bins. Every bin gets a WoE value:

    WoE = ln( share of all goods in the bin / share of all bads in the bin )

Positive WoE = safer than average, negative = riskier. Bins are merged until the
bad rate moves in one direction only (e.g. higher FICO -> always lower risk), which
is what credit-risk validators expect: a model nobody can explain is not approved.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MISSING = "Missing"
OTHER = "Other"


@dataclass
class VarBinning:
    name: str
    kind: str                                  # "numeric" | "categorical"
    edges: list[float] = field(default_factory=list)        # numeric: inner cut points
    groups: dict[str, str] = field(default_factory=dict)    # categorical: value -> bin label
    table: pd.DataFrame = field(default_factory=pd.DataFrame)
    iv: float = 0.0
    direction: int = 0                         # +1 risk rises with value, -1 falls

    # ------------------------------------------------------------------ apply
    def assign(self, x: pd.Series) -> pd.Series:
        if self.kind == "numeric":
            idx = np.searchsorted(np.asarray(self.edges), x.to_numpy(dtype=float), side="right")
            labels = pd.Series([self._num_label(i) for i in idx], index=x.index)
            labels[x.isna()] = MISSING
            return labels
        mapped = x.astype("object").map(self.groups)
        mapped[x.isna()] = MISSING
        return mapped.fillna(OTHER)

    def _num_label(self, i: int) -> str:
        lo = "-inf" if i == 0 else _fmt(self.edges[i - 1])
        hi = "inf" if i == len(self.edges) else _fmt(self.edges[i])
        return f"[{lo}, {hi})"

    def woe_map(self) -> dict[str, float]:
        return dict(zip(self.table["bin"], self.table["woe"]))

    def transform(self, x: pd.Series) -> pd.Series:
        m = self.woe_map()
        return self.assign(x).map(m).fillna(0.0).astype(float)


def _fmt(v: float) -> str:
    return f"{v:.4g}"


def _woe_table(labels: pd.Series, y: pd.Series, order: list[str]) -> tuple[pd.DataFrame, float]:
    df = pd.DataFrame({"bin": labels.to_numpy(), "y": y.to_numpy()})
    g = df.groupby("bin", observed=True)["y"].agg(["count", "sum"]).rename(columns={"sum": "bads"})
    g = g.reindex([o for o in order if o in g.index])
    g["goods"] = g["count"] - g["bads"]
    tot_g, tot_b = g["goods"].sum(), g["bads"].sum()
    dist_g = (g["goods"] + 0.5) / (tot_g + 0.5 * len(g))
    dist_b = (g["bads"] + 0.5) / (tot_b + 0.5 * len(g))
    g["share"] = g["count"] / g["count"].sum()
    g["bad_rate"] = g["bads"] / g["count"]
    g["woe"] = np.log(dist_g / dist_b)
    g["iv"] = (dist_g - dist_b) * g["woe"]
    g = g.reset_index()
    return g[["bin", "count", "share", "bads", "bad_rate", "woe", "iv"]], float(g["iv"].sum())


def _fit_numeric(name: str, x: pd.Series, y: pd.Series, max_prebins: int, min_share: float) -> VarBinning:
    mask = x.notna()
    xv, yv = x[mask].to_numpy(dtype=float), y[mask].to_numpy()
    qs = np.unique(np.nanquantile(xv, np.linspace(0, 1, max_prebins + 1)[1:-1]))
    edges = list(qs)

    def stats(edges):
        idx = np.searchsorted(np.asarray(edges), xv, side="right")
        k = len(edges) + 1
        cnt = np.bincount(idx, minlength=k).astype(float)
        bad = np.bincount(idx, weights=yv, minlength=k)
        return cnt, bad

    cnt, bad = stats(edges)
    # drop empty pre-bins
    while len(edges) and (cnt == 0).any():
        i = int(np.argmax(cnt == 0))
        edges.pop(min(i, len(edges) - 1))
        cnt, bad = stats(edges)

    rate = bad / np.maximum(cnt, 1)
    direction = 1 if np.corrcoef(np.arange(len(rate)), rate)[0, 1] >= 0 else -1

    # 1) merge adjacent bins until bad rate is monotonic in `direction`
    while len(edges):
        cnt, bad = stats(edges)
        rate = bad / np.maximum(cnt, 1)
        diffs = np.diff(rate) * direction
        bad_idx = np.where(diffs < 0)[0]
        if not len(bad_idx):
            break
        edges.pop(int(bad_idx[0]))
    # 2) merge bins that are too small with their closest neighbour
    n_total = len(x)
    while len(edges):
        cnt, bad = stats(edges)
        share = cnt / n_total
        if share.min() >= min_share:
            break
        i = int(np.argmin(share))
        rate = bad / np.maximum(cnt, 1)
        if i == 0:
            edges.pop(0)
        elif i == len(cnt) - 1:
            edges.pop(-1)
        else:
            left, right = abs(rate[i] - rate[i - 1]), abs(rate[i] - rate[i + 1])
            edges.pop(i - 1 if left <= right else i)

    vb = VarBinning(name=name, kind="numeric", edges=[float(e) for e in edges], direction=direction)
    labels = vb.assign(x)
    order = [vb._num_label(i) for i in range(len(edges) + 1)] + [MISSING]
    vb.table, vb.iv = _woe_table(labels, y, order)
    return vb


def _fit_categorical(name: str, x: pd.Series, y: pd.Series, min_share: float) -> VarBinning:
    share = x.value_counts(normalize=True, dropna=True)
    keep = share[share >= min_share / 2].index
    groups = {str(v): (str(v) if v in keep else OTHER) for v in share.index}
    vb = VarBinning(name=name, kind="categorical", groups=groups)
    labels = vb.assign(x.astype("object").where(x.isna(), x.astype(str)))
    order = list(dict.fromkeys(groups.values())) + [MISSING]
    vb.table, vb.iv = _woe_table(labels, y, order)
    vb.table = vb.table.sort_values("bad_rate").reset_index(drop=True)
    return vb


class WoEBinner:
    def __init__(self, max_prebins: int = 20, min_bin_share: float = 0.05):
        self.max_prebins = max_prebins
        self.min_bin_share = min_bin_share
        self.bins: dict[str, VarBinning] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series, numeric: list[str], categorical: list[str]) -> "WoEBinner":
        for c in numeric:
            self.bins[c] = _fit_numeric(c, X[c], y, self.max_prebins, self.min_bin_share)
        for c in categorical:
            self.bins[c] = _fit_categorical(c, X[c], y, self.min_bin_share)
        return self

    def transform(self, X: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
        cols = cols or list(self.bins)
        out = {}
        for c in cols:
            x = X[c]
            if self.bins[c].kind == "categorical":
                x = x.astype("object").where(x.isna(), x.astype(str))
            out[c] = self.bins[c].transform(x)
        return pd.DataFrame(out, index=X.index)

    def iv_table(self) -> pd.DataFrame:
        return (pd.DataFrame({"feature": list(self.bins), "iv": [b.iv for b in self.bins.values()]})
                .sort_values("iv", ascending=False).reset_index(drop=True))
