"""Loss Given Default (LGD), Exposure at Default (EAD) and behaviour assumptions,
all estimated from what actually happened to past loans."""
from __future__ import annotations

import numpy as np
import pandas as pd


def realised_lgd(df: pd.DataFrame) -> pd.DataFrame:
    """For every defaulted loan: how much was still owed (EAD) and how much of it was lost (LGD)."""
    d = df[df["is_defaulted"]].copy()
    d["ead"] = (d["funded_amnt"] - d["total_rec_prncp"]).clip(lower=0)
    d = d[d["ead"] > 0]
    net_recovery = (d["recoveries"] - d["collection_recovery_fee"]).clip(lower=0)
    d["lgd"] = (1 - net_recovery / d["ead"]).clip(0, 1)
    d["ead_share"] = d["ead"] / d["funded_amnt"]
    return d


def lgd_table(defaults: pd.DataFrame, band_col: str = "risk_band") -> pd.DataFrame:
    """Segment-level LGD and EAD share by loan length and risk band (exposure-weighted)."""
    g = defaults.groupby(["term_months", band_col], observed=True)
    out = g.apply(lambda x: pd.Series({
        "defaults": len(x),
        "lgd": float(np.average(x["lgd"], weights=x["ead"])),
        "ead_share": float(x["ead_share"].mean()),
    }), include_groups=False).reset_index()
    return out


def lifetime_pd_multiplier(df: pd.DataFrame, window: int) -> dict[int, float]:
    """The model predicts default within `window` months. For longer loans we scale up
    to lifetime default using fully matured past loans: P(ever default) / P(default in window)."""
    out = {}
    for term, g in df.groupby("term_months"):
        matured = g[g["issue_date"] <= g["last_pymnt_date"].max() - pd.DateOffset(months=int(term) + 3)]
        if len(matured) < 1000 or matured["bad"].mean() == 0:
            out[int(term)] = 1.0
            continue
        out[int(term)] = float(matured["is_defaulted"].mean() / matured["bad"].mean())
    return out


def prepayment_rate(df: pd.DataFrame) -> dict[int, float]:
    """Monthly probability that a performing borrower repays early (constant-hazard estimate)."""
    out = {}
    snapshot = df["last_pymnt_date"].max()
    for term, g in df[~df["is_defaulted"]].groupby("term_months"):
        paid = g["loan_status"].str.contains("Fully Paid")
        months = ((g["last_pymnt_date"].dt.year - g["issue_date"].dt.year) * 12
                  + (g["last_pymnt_date"].dt.month - g["issue_date"].dt.month)).fillna(0)
        observed = ((snapshot.year - g["issue_date"].dt.year) * 12 + (snapshot.month - g["issue_date"].dt.month))
        exposure = np.where(paid, months, np.minimum(observed, term)).clip(1, term)
        early = paid & (months < term - 2)
        out[int(term)] = float(early.sum() / exposure.sum())
    return out


def default_timing_shape(df: pd.DataFrame, smooth: int = 5) -> dict[int, list[float]]:
    """When in a loan's life do defaults happen? Monthly default hazard (defaults / loans
    still active) from fully observed past loans, smoothed and scaled to average 1."""
    out = {}
    snapshot = df["last_pymnt_date"].max()
    for term, g in df.groupby("term_months"):
        term = int(term)
        g = g[g["issue_date"] <= snapshot - pd.DateOffset(months=term + 3)]
        m = ((g["last_pymnt_date"].dt.year - g["issue_date"].dt.year) * 12
             + (g["last_pymnt_date"].dt.month - g["issue_date"].dt.month)).fillna(0).astype(int)
        exit_month = np.where(g["is_defaulted"], np.clip(m + 1, 1, term), np.clip(m, 1, term))
        dm = np.clip(m[g["is_defaulted"]] + 1, 1, term)
        defaults = np.bincount(dm, minlength=term + 1)[1:term + 1].astype(float)
        at_risk = np.array([(exit_month >= t).sum() for t in range(1, term + 1)], float)
        h = defaults / np.maximum(at_risk, 1)
        h = pd.Series(h).rolling(smooth, center=True, min_periods=1).mean().to_numpy()
        out[term] = (h / h.mean()).round(4).tolist()
    return out
