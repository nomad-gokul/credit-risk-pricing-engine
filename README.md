# Credit Risk Scorecard & Risk-Based Pricing Engine

**Live dashboard:** https://nomad-gokul.github.io/credit-risk-pricing-engine

An end-to-end lending analytics system built on **2.26 million real Lending Club loans (2007–2018)**. It answers three questions a retail lending team asks every day:

1. **Who is likely to default?** A points-based probability-of-default scorecard (champion) and a LightGBM challenger.
2. **Is this loan worth making?** A loan-level valuation: Expected Loss (PD × LGD × EAD) and a month-by-month cash-flow NPV.
3. **Whom should we approve, and at what rate?** Approval cut-off optimisation and risk-based pricing, back-tested on real outcomes.

## Results (out-of-time: 2015 loans the models never saw)

| | |
|---|---|
| Scorecard discrimination | AUC **0.677**, Gini **0.353**, KS **0.254**. The riskiest 20% of applicants hold **36%** of defaulters |
| LightGBM challenger | Gini **0.392** (+0.039). The scorecard stays champion for explainability |
| Approval cut-off | Approving the safest **82%** raises profit on 2015 3-year loans from **$51.2M → $63.6M (+24%)**; default rate **14.7% → 12.0%** |
| Pricing | **32%** of loans were priced below our break-even rate. They returned **0.0%** vs **+2.0%** for the rest |
| Loss-making segments | 3-year loans in the two riskiest groups lost **$0.66** and **$4.20 per $100 lent** |
| Valuation accuracy | Expected vs realised return within ~1 pt per risk group (2014 loans) |
| Stability | Score PSI ≤ 0.07 on 2015–2018 applicants |

All figures are produced by the pipeline. See [`reports/validation_report.md`](reports/validation_report.md).

## Architecture

```
accepted_2007_to_2018Q4.csv.gz (2.26M loans, 151 columns)
   │
   ▼
SQL data layer (DuckDB) ── src/crpe/sql/clean_loans.sql · 9 data-quality checks
   │   application-time inputs only; 36-month default label; LC grade/rate excluded
   ▼
WoE binning (monotonic bad rates) → IV selection → correlation & sign checks
   │
   ├─► Champion: logistic scorecard in points (13 variables) + reason codes
   ├─► Challenger: LightGBM + SHAP
   │      out-of-time validation · calibration by decile · PSI / CSI monitoring
   ▼
LGD & EAD from real recoveries · default-timing curve · early-repayment rate
   │
   ▼
Valuation: EL = PD × LGD × EAD · cash-flow NPV net of funding & servicing cost
   │
   ▼
Pricing: break-even rate + margin, 36% cap · approval cut-off optimisation
   │
Policy rules first: loan $1k–$40k, income ≥ $10k, loan ≤ 67% of income,
   debt after the loan ≤ 60% of income, FICO ≥ 660 (limits set from approved-loan data)
   │
   ├─► FastAPI scoring service (POST /score, ~70 ms)
   ├─► Dashboard (docs/, GitHub Pages) with an in-browser applicant calculator
   └─► Validation report · model card · business memo
```

## Repository layout

| Path | What it is |
|---|---|
| `src/crpe/data.py`, `sql/clean_loans.sql` | DuckDB ingestion, cleaning, labelling, data-quality checks |
| `src/crpe/woe.py` | Monotonic Weight-of-Evidence binning and Information Value |
| `src/crpe/scorecard.py` | Variable selection, logistic scorecard, points, reason codes |
| `src/crpe/metrics.py` | AUC, Gini, KS, PSI, capture rate, calibration |
| `src/crpe/lgd.py` | LGD/EAD from recoveries, lifetime-PD multiplier, prepayment, default timing |
| `src/crpe/valuation.py` | Cash-flow NPV, Expected Loss, break-even rate |
| `src/crpe/pricing.py` | Realised profit, cut-off curve, recommended rate |
| `src/crpe/pipeline.py` | One-command pipeline producing every artifact and report |
| `src/crpe/scoring.py`, `api.py` | Production scoring engine and FastAPI service |
| `artifacts/` | Saved scorecard, challenger model, assumptions, results |
| `reports/` | Validation report, model card, business memo |
| `docs/` | Live dashboard (GitHub Pages) |
| `tests/` | 16 pytest tests (binning, metrics, valuation, pricing, API) run in CI |

## Run it

```bash
pip install -r requirements.txt
# download accepted_2007_to_2018Q4.csv.gz from Kaggle ("All Lending Club loan data") into data/raw/
python -m crpe.pipeline                          # ~4-5 min: data → models → valuation → reports
uvicorn crpe.api:app --app-dir src               # http://localhost:8000/docs
pytest -q
```

Example request:

```bash
curl -X POST localhost:8000/score -H "Content-Type: application/json" -d '{
  "loan_amnt": 15000, "term_months": 36, "annual_inc": 65000, "fico": 692, "dti": 18.5,
  "acc_open_past_24mths": 4, "inq_last_6mths": 1, "total_rev_hi_lim": 30000, "mort_acc": 1,
  "percent_bc_gt_75": 50, "revol_util": 55, "verification_status": "Source Verified", "home_ownership": "MORTGAGE"}'
```
```json
{"score": 541, "probability_of_default": 0.1346, "risk_band": "C - Moderate", "expected_loss": 1031.91,
 "break_even_rate": 0.0954, "recommended_rate": 0.1054, "decision": "APPROVE", "npv_at_recommended_rate": 172.85,
 "reasons": ["Recent credit enquiries", "Credit score (FICO)", "Accounts opened in last 2 years"], "...": "..."}
```

## Key design decisions
- **No Lending Club grade or rate as inputs.** The engine prices risk itself; using the lender's own price would be circular.
- **Out-of-time validation.** Trained on 2007–2014 and tested on 2015, so performance reflects a future year, not a random split.
- **Scorecard as champion.** It is slightly less accurate than LightGBM but fully explainable: every decision is a sum of points with printable reasons.
- **Policy rules before the score.** A score only ranks applicants who fit the product. Knock-out rules (loan size, minimum income, loan vs income, affordability after the new payment, minimum FICO) decline out-of-range applications first, because WoE bins cap extreme values and a model cannot extrapolate beyond the data it learned from.
- **Every assumption in one place.** Cost of funds, servicing cost, rate cap, risk bands and binning rules all live in `config.yaml`, and the report includes a cost-of-funds sensitivity table.

## Limitations
Reject inference (only approved loans are observed), no price-response model, 2015 default-rate drift, and bureau fields missing before ~2012. Details are in the [model card](reports/model_card.md).
