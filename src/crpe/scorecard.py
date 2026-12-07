"""Champion model: a points-based logistic-regression scorecard on WoE variables.

Why a scorecard as champion? It is what retail lenders actually deploy: every
applicant's score is a sum of points that a credit officer can read, each point
value can be justified, and the reasons for a decline can be printed.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .config import FRIENDLY_NAMES
from .woe import MISSING, WoEBinner


def select_features(binner: WoEBinner, X_woe: pd.DataFrame, min_iv: float, max_corr: float,
                    max_features: int = 15) -> list[str]:
    """Keep predictive variables (IV >= min_iv), then drop the weaker of any highly correlated pair."""
    ivs = binner.iv_table()
    cands = ivs.loc[ivs["iv"] >= min_iv, "feature"].tolist()
    corr = X_woe[cands].corr().abs()
    chosen: list[str] = []
    for f in cands:                                  # already sorted by IV, strongest first
        if all(corr.loc[f, c] < max_corr for c in chosen):
            chosen.append(f)
        if len(chosen) == max_features:
            break
    return chosen


@dataclass
class Scorecard:
    features: list[str]
    intercept: float
    coefs: dict[str, float]
    factor: float
    offset: float
    binner: WoEBinner

    # ---------------------------------------------------------------- scoring
    def log_odds_bad(self, X_woe: pd.DataFrame) -> np.ndarray:
        z = self.intercept + sum(self.coefs[f] * X_woe[f].to_numpy() for f in self.features)
        return np.asarray(z, dtype=float)

    def predict_pd(self, X_woe: pd.DataFrame) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.log_odds_bad(X_woe)))

    def score(self, X_woe: pd.DataFrame) -> np.ndarray:
        # score = offset + factor * ln(good:bad odds)
        return self.offset - self.factor * self.log_odds_bad(X_woe)

    def points_table(self) -> pd.DataFrame:
        n = len(self.features)
        rows = []
        for f in self.features:
            for _, r in self.binner.bins[f].table.iterrows():
                pts = self.offset / n - self.factor * (self.coefs[f] * r["woe"] + self.intercept / n)
                rows.append({"feature": f, "name": FRIENDLY_NAMES.get(f, f), "bin": r["bin"],
                             "share": r["share"], "bad_rate": r["bad_rate"], "woe": r["woe"], "points": pts})
        return pd.DataFrame(rows)

    def reason_codes(self, X_woe_row: pd.Series, top: int = 3) -> list[str]:
        """Variables that cost the applicant the most points vs. the best possible bin."""
        losses = {}
        for f in self.features:
            best = (-self.coefs[f] * self.binner.bins[f].table["woe"]).max()
            losses[f] = best - (-self.coefs[f] * X_woe_row[f])
        worst = sorted(losses, key=losses.get, reverse=True)[:top]
        return [FRIENDLY_NAMES.get(f, f) for f in worst if losses[f] > 1e-9]

    # ---------------------------------------------------------------- export
    def to_json(self) -> dict:
        n = len(self.features)
        out = {"intercept": self.intercept, "factor": self.factor, "offset": self.offset, "variables": []}
        for f in self.features:
            b = self.binner.bins[f]
            bins = []
            for _, r in b.table.iterrows():
                bins.append({"bin": r["bin"], "woe": float(r["woe"]), "bad_rate": float(r["bad_rate"]),
                             "share": float(r["share"]),
                             "points": float(self.offset / n - self.factor * (self.coefs[f] * r["woe"] + self.intercept / n))})
            out["variables"].append({
                "feature": f, "name": FRIENDLY_NAMES.get(f, f), "kind": b.kind, "coef": self.coefs[f],
                "edges": b.edges, "groups": b.groups, "bins": bins, "missing_label": MISSING,
            })
        return out

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_json(), fh, indent=1)


def fit_scorecard(binner: WoEBinner, X_woe: pd.DataFrame, y: pd.Series, features: list[str],
                  pdo: float, base_score: float, base_odds: float) -> Scorecard:
    """Fit logistic regression; drop any variable whose coefficient has the wrong sign
    (WoE is defined so that every coefficient must be negative for P(bad))."""
    feats = list(features)
    while True:
        lr = LogisticRegression(C=1.0, max_iter=2000)
        lr.fit(X_woe[feats], y)
        coefs = dict(zip(feats, lr.coef_[0]))
        wrong = [f for f, c in coefs.items() if c >= 0]
        if not wrong:
            break
        feats.remove(max(wrong, key=lambda f: coefs[f]))
    factor = pdo / math.log(2)
    offset = base_score - factor * math.log(base_odds)
    return Scorecard(features=feats, intercept=float(lr.intercept_[0]), coefs={k: float(v) for k, v in coefs.items()},
                     factor=factor, offset=offset, binner=binner)
