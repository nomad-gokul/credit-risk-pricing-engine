"""Model performance and stability metrics used in bank model validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score


def gini(y, p) -> float:
    """Gini = 2*AUC - 1. 0 = random ranking, 1 = perfect ranking."""
    return 2 * roc_auc_score(y, p) - 1


def ks(y, p) -> float:
    """Kolmogorov-Smirnov: max gap between cumulative bad and good distributions."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)}).sort_values("p", ascending=False)
    cb = df["y"].cumsum() / df["y"].sum()
    cg = (1 - df["y"]).cumsum() / (1 - df["y"]).sum()
    return float((cb - cg).abs().max())


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index between a reference score distribution and a new one.
    Rule of thumb: < 0.10 stable, 0.10-0.25 watch, > 0.25 significant shift."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def capture_rate(y, p, top_share: float = 0.2) -> float:
    """Share of all defaulters found in the riskiest `top_share` of applicants."""
    y, p = np.asarray(y), np.asarray(p)
    k = int(len(p) * top_share)
    idx = np.argsort(-p)[:k]
    return float(y[idx].sum() / y.sum())


def calibration_table(y, p, n: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["decile"] = pd.qcut(df["p"].rank(method="first"), n, labels=False) + 1
    return (df.groupby("decile").agg(loans=("y", "size"), predicted_pd=("p", "mean"), actual_default_rate=("y", "mean"))
              .reset_index())


def summary(y, p) -> dict:
    return {
        "auc": round(float(roc_auc_score(y, p)), 4),
        "gini": round(float(gini(y, p)), 4),
        "ks": round(ks(y, p), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "capture_top20": round(capture_rate(y, p, 0.2), 4),
        "mean_pd": round(float(np.mean(p)), 4),
        "default_rate": round(float(np.mean(y)), 4),
        "n": int(len(y)),
    }
