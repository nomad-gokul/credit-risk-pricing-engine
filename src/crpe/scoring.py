"""Production scoring: everything needed to decide on one application (or many),
loaded only from the saved artifacts, so the API never touches training code or data."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import valuation
from .config import ARTIFACTS, load_config


def policy_check(app: dict, policy: dict, rate: float | None) -> list[str]:
    """Hard knock-out rules applied before any score is trusted. Returns the rules broken."""
    out = []
    amt, inc = float(app.get("loan_amnt") or 0), float(app.get("annual_inc") or 0)
    term = int(app.get("term_months") or 36)
    if not policy["min_loan"] <= amt <= policy["max_loan"]:
        out.append(f"Loan amount must be between ${policy['min_loan']:,} and ${policy['max_loan']:,}")
    if inc < policy["min_annual_income"]:
        out.append(f"Annual income below ${policy['min_annual_income']:,}")
    if inc > 0 and amt / inc > policy["max_loan_to_income"]:
        out.append(f"Loan is {amt / inc:.0%} of annual income (limit {policy['max_loan_to_income']:.0%})")
    fico = app.get("fico")
    if fico is not None and float(fico) < policy["min_fico"]:
        out.append(f"Credit score below {policy['min_fico']}")
    if inc > 0 and rate:
        i = rate / 12
        emi = amt * i / (1 - (1 + i) ** (-term))
        after = float(app.get("dti") or 0) + 100 * emi * 12 / inc
        if after > policy["max_debt_to_income_after"]:
            out.append(f"Monthly debt would be {after:.0f}% of income with this loan (limit {policy['max_debt_to_income_after']}%)")
    return out


@dataclass
class Decision:
    score: int
    probability_of_default: float
    risk_band: str
    lifetime_pd: float
    loss_given_default: float
    expected_loss: float
    break_even_rate: float | None
    recommended_rate: float | None
    decision: str
    npv_at_recommended_rate: float | None
    reasons: list[str]
    points: dict[str, float]
    policy_breaches: list[str]


class ScoringEngine:
    def __init__(self, artifacts: str | Path = ARTIFACTS):
        artifacts = Path(artifacts)
        self.card = json.loads((artifacts / "scorecard.json").read_text())
        self.assume = json.loads((artifacts / "assumptions.json").read_text())
        self.vars = self.card["variables"]
        self.lgd = {(r["term_months"], r["risk_band"]): r for r in self.assume["lgd_table"]}
        self.policy = load_config()["policy"]

    # -------------------------------------------------------------- scorecard
    def _bin_index(self, var: dict, values: pd.Series) -> np.ndarray:
        labels = [b["bin"] for b in var["bins"]]
        miss = labels.index(var["missing_label"]) if var["missing_label"] in labels else None
        if var["kind"] == "numeric":
            x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
            idx = np.searchsorted(np.asarray(var["edges"]), x, side="right")
            if miss is not None:
                idx = np.where(np.isnan(x), miss, idx)
            return idx
        groups = var["groups"]
        out = []
        for v in values:
            if v is None or (isinstance(v, float) and np.isnan(v)):
                lab = var["missing_label"]
            else:
                lab = groups.get(str(v), "Other")
            out.append(labels.index(lab) if lab in labels else (labels.index("Other") if "Other" in labels else 0))
        return np.asarray(out)

    def score_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        z = np.full(len(df), self.card["intercept"], float)
        pts = {}
        for var in self.vars:
            idx = self._bin_index(var, df[var["feature"]])
            woe = np.array([b["woe"] for b in var["bins"]])[idx]
            z += var["coef"] * woe
            pts[var["feature"]] = np.array([b["points"] for b in var["bins"]])[idx]
        out = pd.DataFrame(pts, index=df.index)
        out["pd"] = 1 / (1 + np.exp(-z))
        out["score"] = self.card["offset"] - self.card["factor"] * z
        rb = self.assume["risk_bands"]
        out["risk_band"] = pd.cut(out["pd"], bins=rb["edges"], labels=rb["labels"], include_lowest=True).astype(str)
        return out

    # -------------------------------------------------------------- economics
    def economics(self, df: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
        a, v, pr = self.assume, self.assume["valuation"], self.assume["pricing"]
        term = df["term_months"].astype(int).to_numpy()
        mult = np.array([a["lifetime_pd_multiplier"][str(t)] for t in term])
        prepay = np.array([a["monthly_prepayment"][str(t)] for t in term])
        lgd = np.array([self.lgd.get((t, b), {}).get("lgd", a["mean_lgd"]) for t, b in zip(term, scored["risk_band"])])
        ead_share = np.array([self.lgd.get((t, b), {}).get("ead_share", a["mean_ead_share"])
                              for t, b in zip(term, scored["risk_band"])])
        amount = df["loan_amnt"].astype(float).to_numpy()
        pd_life = np.clip(scored["pd"].to_numpy() * mult, 0, 0.99)
        cost = dict(cost_of_funds=v["cost_of_funds_annual"], servicing_cost=v["servicing_cost_annual"],
                    recovery_lag=v["recovery_lag_months"], shape=a.get("default_timing_shape"))
        be = valuation.break_even_rate(amount, term, pd_life, lgd, prepay, v["target_margin"],
                                       pr["rate_floor"], pr["rate_cap"], **cost)
        rec = np.where(np.isfinite(be), np.clip(be + pr["margin_buffer"], pr["rate_floor"], pr["rate_cap"]), np.nan)
        npv_rec = np.where(np.isfinite(rec),
                           valuation.npv(amount, np.nan_to_num(rec, nan=pr["rate_cap"]), term, pd_life, lgd, prepay, **cost),
                           np.nan)
        return pd.DataFrame({"pd_life": pd_life, "lgd": lgd, "expected_loss": pd_life * lgd * ead_share * amount,
                             "break_even_rate": be, "recommended_rate": rec, "npv_at_recommended_rate": npv_rec},
                            index=df.index)

    def reasons(self, points_row: pd.Series, top: int = 3) -> list[str]:
        lost = {}
        for var in self.vars:
            best = max(b["points"] for b in var["bins"])
            lost[var["name"]] = best - points_row[var["feature"]]
        worst = sorted(lost, key=lost.get, reverse=True)[:top]
        return [w for w in worst if lost[w] > 0.5]

    def decide(self, application: dict) -> Decision:
        df = pd.DataFrame([application])
        if "loan_to_income" not in df or pd.isna(df.loc[0, "loan_to_income"]):
            inc = float(df.loc[0, "annual_inc"] or 0)
            df["loan_to_income"] = float(df.loc[0, "loan_amnt"]) / inc if inc > 0 else np.nan
        for var in self.vars:
            if var["feature"] not in df:
                df[var["feature"]] = np.nan
        s = self.score_frame(df)
        e = self.economics(df, s)
        r, row = e.iloc[0], s.iloc[0]
        priced = np.isfinite(r["recommended_rate"])
        breaches = policy_check(application, self.policy,
                                float(r["recommended_rate"]) if priced else self.assume["pricing"]["rate_cap"])
        approve = priced and not breaches
        return Decision(
            score=int(round(row["score"])), probability_of_default=round(float(row["pd"]), 4),
            risk_band=row["risk_band"], lifetime_pd=round(float(r["pd_life"]), 4),
            loss_given_default=round(float(r["lgd"]), 4), expected_loss=round(float(r["expected_loss"]), 2),
            break_even_rate=round(float(r["break_even_rate"]), 4) if approve else None,
            recommended_rate=round(float(r["recommended_rate"]), 4) if approve else None,
            decision="APPROVE" if approve else "DECLINE",
            npv_at_recommended_rate=round(float(r["npv_at_recommended_rate"]), 2) if approve else None,
            reasons=self.reasons(row),
            points={v["name"]: round(float(row[v["feature"]]), 1) for v in self.vars},
            policy_breaches=breaches,
        )
