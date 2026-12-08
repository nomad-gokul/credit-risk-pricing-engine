"""End-to-end checks on the saved model artifacts through the public API."""
from fastapi.testclient import TestClient

from crpe.api import app

client = TestClient(app)
BASE = {"loan_amnt": 15000, "term_months": 36, "annual_inc": 65000, "fico": 700, "dti": 18,
        "acc_open_past_24mths": 4, "inq_last_6mths": 1, "total_rev_hi_lim": 30000, "mort_acc": 1,
        "percent_bc_gt_75": 50, "revol_util": 55, "verification_status": "Source Verified", "home_ownership": "MORTGAGE"}


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_score_contract():
    r = client.post("/score", json=BASE)
    assert r.status_code == 200
    body = r.json()
    for key in ["score", "probability_of_default", "risk_band", "expected_loss", "recommended_rate", "decision", "reasons"]:
        assert key in body
    assert 0 < body["probability_of_default"] < 1
    assert body["decision"] == "APPROVE"
    assert body["recommended_rate"] > body["break_even_rate"]


def test_higher_fico_means_lower_risk_and_lower_rate():
    low = client.post("/score", json={**BASE, "fico": 665}).json()
    high = client.post("/score", json={**BASE, "fico": 780}).json()
    assert high["probability_of_default"] < low["probability_of_default"]
    assert high["score"] > low["score"]
    assert high["recommended_rate"] < low["recommended_rate"]


def test_missing_optional_fields_still_score():
    minimal = {"loan_amnt": 10000, "annual_inc": 50000, "fico": 710}
    assert client.post("/score", json=minimal).status_code == 200


def test_invalid_input_rejected():
    assert client.post("/score", json={**BASE, "fico": 950}).status_code == 422
    assert client.post("/score", json={**BASE, "term_months": 48}).status_code == 422


def test_policy_rules_override_the_score():
    # Loan far larger than the borrower's income must be declined, whatever the score says.
    body = client.post("/score", json={**BASE, "loan_amnt": 40000, "annual_inc": 12000}).json()
    assert body["decision"] == "DECLINE"
    assert any("income" in b for b in body["policy_breaches"])


def test_low_credit_score_is_declined_by_policy():
    body = client.post("/score", json={**BASE, "fico": 620}).json()
    assert body["decision"] == "DECLINE"
    assert any("Credit score" in b for b in body["policy_breaches"])


def test_good_application_has_no_policy_breaches():
    assert client.post("/score", json=BASE).json()["policy_breaches"] == []
