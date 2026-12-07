"""Loads config.yaml once and exposes it as a plain dictionary."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
DOCS_DATA = ROOT / "docs" / "data"


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# Model inputs: information a bank has at the moment of application.
# The lender's own grade / interest rate are deliberately excluded: we are
# building our own risk price, so using theirs would be circular.
NUMERIC_FEATURES = [
    "loan_amnt", "term_months", "emp_length_years", "annual_inc", "dti",
    "delinq_2yrs", "fico", "inq_last_6mths", "mths_since_last_delinq",
    "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc",
    "credit_history_months", "mort_acc", "pub_rec_bankruptcies",
    "acc_open_past_24mths", "bc_util", "percent_bc_gt_75",
    "mths_since_recent_inq", "num_actv_rev_tl", "total_rev_hi_lim",
    "loan_to_income",
]
CATEGORICAL_FEATURES = ["home_ownership", "verification_status", "purpose", "application_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "bad"

# Plain-English names used in reason codes, the API and the dashboard.
FRIENDLY_NAMES = {
    "loan_amnt": "Loan amount",
    "term_months": "Loan length",
    "emp_length_years": "Years in current job",
    "annual_inc": "Annual income",
    "dti": "Existing debt vs income",
    "delinq_2yrs": "Late payments in last 2 years",
    "fico": "Credit score (FICO)",
    "inq_last_6mths": "Recent credit enquiries",
    "mths_since_last_delinq": "Months since last late payment",
    "open_acc": "Open credit accounts",
    "pub_rec": "Public records (e.g. judgments)",
    "revol_bal": "Credit card balance",
    "revol_util": "Credit card usage %",
    "total_acc": "Total credit accounts",
    "credit_history_months": "Length of credit history",
    "mort_acc": "Mortgage accounts",
    "pub_rec_bankruptcies": "Past bankruptcies",
    "acc_open_past_24mths": "Accounts opened in last 2 years",
    "bc_util": "Bank-card usage %",
    "percent_bc_gt_75": "Share of cards over 75% used",
    "mths_since_recent_inq": "Months since last credit enquiry",
    "num_actv_rev_tl": "Active credit cards",
    "total_rev_hi_lim": "Total credit card limit",
    "loan_to_income": "Loan size vs income",
    "home_ownership": "Home ownership",
    "verification_status": "Income verified?",
    "purpose": "Loan purpose",
    "application_type": "Individual or joint",
}
