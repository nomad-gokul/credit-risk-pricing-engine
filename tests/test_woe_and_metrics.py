import numpy as np
import pandas as pd
import pytest

from crpe import metrics
from crpe.woe import MISSING, WoEBinner


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(0)
    n = 20000
    fico = rng.normal(700, 30, n)
    p = 1 / (1 + np.exp((fico - 660) / 15))           # higher FICO -> lower risk
    y = (rng.random(n) < p).astype(int)
    fico[rng.random(n) < 0.05] = np.nan               # some missing values
    home = rng.choice(["RENT", "OWN", "MORTGAGE"], n)
    return pd.DataFrame({"fico": fico, "home": home}), pd.Series(y)


def test_numeric_bins_are_monotonic(synthetic):
    X, y = synthetic
    b = WoEBinner(10, 0.05).fit(X, y, ["fico"], ["home"]).bins["fico"]
    rates = b.table[b.table["bin"] != MISSING]["bad_rate"].to_numpy()
    assert np.all(np.diff(rates) <= 1e-12), "bad rate should fall as FICO rises"
    assert b.direction == -1
    assert MISSING in set(b.table["bin"])


def test_woe_sign_matches_risk(synthetic):
    X, y = synthetic
    tab = WoEBinner(10, 0.05).fit(X, y, ["fico"], []).bins["fico"].table
    tab = tab[tab["bin"] != MISSING]
    # safest bin has positive WoE, riskiest negative
    assert tab["woe"].iloc[-1] > 0 > tab["woe"].iloc[0]


def test_transform_handles_unseen_category(synthetic):
    X, y = synthetic
    binner = WoEBinner(10, 0.05).fit(X, y, ["fico"], ["home"])
    out = binner.transform(pd.DataFrame({"fico": [720.0, np.nan], "home": ["BOAT", None]}))
    assert out.notna().all().all()


def test_gini_ks_psi():
    y = np.array([0, 0, 1, 1])
    assert metrics.gini(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert metrics.ks(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    s = np.random.default_rng(1).normal(size=5000)
    assert metrics.psi(s, s) < 1e-6
    assert metrics.psi(s, s + 1.0) > 0.25


def test_capture_rate():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.linspace(1, 0, 10)
    assert metrics.capture_rate(y, p, 0.2) == pytest.approx(1.0)
