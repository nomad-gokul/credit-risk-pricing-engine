"""Approval cut-off optimisation, risk-based pricing and back-testing on real outcomes."""
from __future__ import annotations

import numpy as np
import pandas as pd


def realised_profit(df: pd.DataFrame, cost_of_funds: float, servicing_cost: float) -> pd.Series:
    """What each loan actually earned: cash collected - money lent - funding & servicing cost.
    Funding cost = rate x average outstanding balance x months the loan was live. For an
    amortising loan the average balance falls from ~100% (short life) to ~55% (full term)."""
    months = ((df["last_pymnt_date"].dt.year - df["issue_date"].dt.year) * 12
              + (df["last_pymnt_date"].dt.month - df["issue_date"].dt.month)).fillna(0)
    months = months.clip(lower=1, upper=df["term_months"])
    avg_balance = df["funded_amnt"] * (1 - 0.45 * months / df["term_months"])
    carry = (cost_of_funds + servicing_cost) * avg_balance * months / 12
    return df["total_pymnt"] - df["funded_amnt"] - carry


def cutoff_curve(pd_hat: np.ndarray, profit: np.ndarray, bad: np.ndarray, steps: int = 100) -> pd.DataFrame:
    """Approve the safest x% of applicants (by predicted PD) and add up what actually happened."""
    order = np.argsort(pd_hat)
    p, prof, b = pd_hat[order], profit[order], bad[order]
    cum_profit, cum_bad = np.cumsum(prof), np.cumsum(b)
    rows = []
    n = len(p)
    for k in range(1, steps + 1):
        m = int(round(n * k / steps))
        rows.append({"approval_rate": k / steps, "loans": m, "max_pd": float(p[m - 1]),
                     "total_profit": float(cum_profit[m - 1]), "defaults": int(cum_bad[m - 1]),
                     "default_rate": float(cum_bad[m - 1] / m)})
    return pd.DataFrame(rows)


def best_cutoff(curve: pd.DataFrame) -> pd.Series:
    return curve.loc[curve["total_profit"].idxmax()]


def recommended_rate(break_even: np.ndarray, buffer: float, cap: float, floor: float) -> np.ndarray:
    rate = np.clip(break_even + buffer, floor, cap)
    return np.where(np.isfinite(break_even), rate, np.nan)  # NaN => decline at any legal rate


def assign_band(pd_hat, edges, labels) -> pd.Categorical:
    return pd.cut(pd.Series(pd_hat), bins=edges, labels=labels, include_lowest=True)
