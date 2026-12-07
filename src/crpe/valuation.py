"""Loan-level valuation: what is this loan worth to the bank today?

For each month of the loan we project, using the borrower's risk:
  * the chance they are still paying, have defaulted, or have repaid early,
  * the cash the bank receives (instalments, early repayments, recoveries after default),
  * the running cost of servicing the loan,
and discount everything at the bank's cost of funds. NPV = value of those cash
flows minus the money lent. NPV > 0 means the loan creates value at that rate.

Expected Loss (EL) = PD x LGD x EAD is reported alongside as the simple,
regulator-style view of credit cost.
"""
from __future__ import annotations

import numpy as np


def _shape_matrix(term: np.ndarray, shape: dict | None) -> np.ndarray:
    """Relative default-timing profile per loan (rows) and month (columns).
    `shape` maps term -> list of relative monthly hazards (mean 1). None = flat profile."""
    T = term.astype(int)
    tmax = int(T.max())
    W = np.zeros((len(T), tmax))
    for t_val in np.unique(T):
        prof = np.ones(t_val) if shape is None or str(t_val) not in {str(k) for k in shape} else \
            np.asarray(shape.get(t_val, shape.get(str(t_val))), float)[:t_val]
        W[T == t_val, :t_val] = prof
    return W


def hazard_scale(pd_life, term, prepay, shape: dict | None = None) -> np.ndarray:
    """Scale c so that monthly hazards h_t = c * shape_t, with early repayment competing
    (a borrower who has repaid can no longer default), produce a share of loans ending
    in default over the term equal to pd_life. Solved by bisection."""
    pdl, T, q = (np.atleast_1d(np.asarray(a, float)) for a in np.broadcast_arrays(pd_life, term, prepay))
    pdl = np.clip(pdl, 1e-6, 0.95)
    W = _shape_matrix(T, shape)
    lo, hi = np.zeros_like(pdl), np.full_like(pdl, 1.0 / max(W.max(), 1e-9))
    for _ in range(40):
        c = (lo + hi) / 2
        alive = np.ones_like(pdl)
        cum = np.zeros_like(pdl)
        for t in range(W.shape[1]):
            h = np.minimum(c * W[:, t], 0.99)
            cum += alive * h
            alive *= (1 - h) * (1 - q) * (W[:, t] > 0) + (W[:, t] == 0)
        too_high = cum > pdl
        hi = np.where(too_high, c, hi)
        lo = np.where(too_high, lo, c)
    return (lo + hi) / 2


def npv(principal, annual_rate, term, pd_life, lgd, prepay_monthly,
        cost_of_funds: float, servicing_cost: float, recovery_lag: int,
        shape: dict | None = None, scale: np.ndarray | None = None) -> np.ndarray:
    """Vectorised NPV per loan (same units as principal). All array inputs are broadcast.
    `shape` = default-timing profile by term; `scale` = pre-computed hazard_scale (optional)."""
    P, r, T, pdl, L, q = (np.atleast_1d(a).astype(float) for a in np.broadcast_arrays(
        principal, annual_rate, term, pd_life, lgd, prepay_monthly))
    if scale is None:
        scale = hazard_scale(pdl, T, q, shape)
    W = _shape_matrix(T, shape)
    i = r / 12.0
    A = P * i / (1 - (1 + i) ** (-T))                       # level monthly instalment
    d = (1 + cost_of_funds) ** (1 / 12) - 1
    s = servicing_cost / 12.0

    value = np.zeros_like(P)
    alive = np.ones_like(P)                                  # still performing at start of month
    bal = P.copy()                                           # balance at start of month
    for t in range(1, W.shape[1] + 1):
        active = t <= T
        h = np.minimum(scale * W[:, t - 1], 0.99)
        disc = (1 + d) ** (-t)
        # default this month: recover (1 - LGD) of the outstanding balance after a lag
        p_def = alive * h
        value += np.where(active, p_def * (1 - L) * bal * (1 + d) ** (-(t + recovery_lag)), 0)
        # survives: pays the instalment, bank pays servicing cost
        p_pay = alive * (1 - h)
        new_bal = np.maximum(bal - (A - bal * i), 0)
        value += np.where(active, (p_pay * A - alive * s * bal) * disc, 0)
        # early repayment of the remaining balance
        value += np.where(active & (t < T), p_pay * q * new_bal * disc, 0)
        alive = np.where(active, p_pay * (1 - q), alive)
        bal = np.where(active, new_bal, bal)
    return value - P


def expected_loss(pd_life, lgd, ead) -> np.ndarray:
    return np.asarray(pd_life) * np.asarray(lgd) * np.asarray(ead)


def break_even_rate(principal, term, pd_life, lgd, prepay_monthly, target_margin: float,
                    floor: float, cap: float, shape: dict | None = None, **cost) -> np.ndarray:
    """Lowest annual rate at which NPV / principal >= target_margin (bisection, vectorised).
    Returns np.inf where even the cap does not break even (=> decline)."""
    principal = np.atleast_1d(np.asarray(principal, float))
    scale = hazard_scale(pd_life, term, prepay_monthly, shape) * np.ones_like(principal)
    lo = np.full(principal.shape, floor, float)
    hi = np.full(principal.shape, cap, float)
    f = lambda rate: npv(principal, rate, term, pd_life, lgd, prepay_monthly, shape=shape, scale=scale,  # noqa: E731
                         **cost) / principal - target_margin
    ok_hi = f(hi) >= 0
    ok_lo = f(lo) >= 0
    for _ in range(30):
        mid = (lo + hi) / 2
        good = f(mid) >= 0
        hi = np.where(good, mid, hi)
        lo = np.where(good, lo, mid)
    out = np.where(ok_lo, floor, hi)
    return np.where(ok_hi, out, np.inf)
