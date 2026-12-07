import numpy as np
import pandas as pd
import pytest

from crpe import pricing, valuation

COST = dict(cost_of_funds=0.03, servicing_cost=0.0, recovery_lag=0)


def test_no_risk_no_cost_npv_is_zero_at_funding_rate():
    # A risk-free loan priced exactly at the funding rate is worth nothing extra.
    nominal = 12 * (1.03 ** (1 / 12) - 1)          # same monthly rate as the 3% effective discount rate
    v = valuation.npv(10000, nominal, 36, 0.0, 0.9, 0.0, cost_of_funds=0.03, servicing_cost=0.0, recovery_lag=0)
    assert abs(v[0]) < 1


def test_npv_rises_with_rate_and_falls_with_risk():
    rates = valuation.npv(10000, np.array([0.08, 0.12, 0.16]), 36, 0.15, 0.9, 0.02, **COST)
    assert np.all(np.diff(rates) > 0)
    risks = valuation.npv(10000, 0.12, 36, np.array([0.05, 0.15, 0.30]), 0.9, 0.02, **COST)
    assert np.all(np.diff(risks) < 0)


def test_hazard_scale_hits_target_default_share():
    shape = {36: list(np.linspace(0.3, 1.4, 36))}
    target = np.array([0.05, 0.2, 0.4])
    c = valuation.hazard_scale(target, 36, 0.02, shape)
    W = np.asarray(shape[36])
    alive, cum = np.ones(3), np.zeros(3)
    for t in range(36):
        h = c * W[t]
        cum += alive * h
        alive *= (1 - h) * 0.98
    assert np.allclose(cum, target, atol=1e-4)


def test_break_even_rate_increases_with_risk_and_declines_when_uncoverable():
    be = valuation.break_even_rate(np.full(3, 10000.0), 36, np.array([0.05, 0.2, 0.8]), 0.9, 0.02,
                                   0.0, 0.05, 0.36, **COST)
    assert be[0] < be[1]
    assert np.isinf(be[2])                      # 80% default risk cannot be priced under a 36% cap


def test_cutoff_curve_and_recommended_rate():
    pd_hat = np.array([0.05, 0.1, 0.3, 0.5])
    profit = np.array([100.0, 50.0, -80.0, -200.0])
    bad = np.array([0, 0, 1, 1])
    curve = pricing.cutoff_curve(pd_hat, profit, bad, steps=4)
    best = pricing.best_cutoff(curve)
    assert best["approval_rate"] == 0.5 and best["total_profit"] == 150
    rec = pricing.recommended_rate(np.array([0.08, np.inf]), 0.01, 0.36, 0.05)
    assert rec[0] == pytest.approx(0.09) and np.isnan(rec[1])


def test_realised_profit_charges_funding_cost():
    df = pd.DataFrame({"issue_date": pd.to_datetime(["2015-01-01"]), "last_pymnt_date": pd.to_datetime(["2018-01-01"]),
                       "term_months": [36], "funded_amnt": [1000.0], "total_pymnt": [1200.0]})
    p = pricing.realised_profit(df, 0.03, 0.0).iloc[0]
    assert 150 < p < 200
