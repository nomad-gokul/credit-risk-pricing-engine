# Model Validation Report — Credit Risk Scorecard & Risk-Based Pricing Engine

_Generated automatically by `python -m crpe.pipeline` on 2026-12-07._

## 1. Data

- Source: Lending Club accepted loans 2007–2018, **2,260,668** loans.
- Target: **default within 36 months** of issue (charged off / defaulted with last payment inside the window). Only loans observed for the full window are labelled (**887,440** loans, issued 2007–2015).
- Development 373,294 · in-time validation 93,051 · out-of-time (2015) 421,095 · unlabelled monitoring (2016–2018) 1,373,228.
- Inputs are restricted to information available **at application**. Lending Club's own grade and interest rate are excluded so the model prices risk independently.

### Data-quality checks

| Check | Result | Detail |
|---|---|---|
| Row count | PASS | 2,260,668 loans |
| Unique loan id | PASS | 0 duplicates |
| Issue date parsed | PASS | 0 unparsed |
| No negative amounts/income | PASS | 0 rows |
| FICO within 300-850 | PASS | 0 rows |
| Term is 36 or 60 months | PASS | 0 rows |
| Interest rate within 3%-40% | PASS | 0 rows |
| Default rate plausible (5%-35%) | PASS | 16.13% |
| Feature missingness < 60% | PASS | mths_since_last_delinq 51%, mths_since_recent_inq 15%, num_actv_rev_tl 8% |

## 2. Variable selection (Information Value)

| Variable | IV | Selected |
|---|---|---|
| fico | 0.111 | yes |
| loan_to_income | 0.078 | yes |
| term_months | 0.063 | yes |
| acc_open_past_24mths | 0.059 | yes |
| annual_inc | 0.048 | yes |
| dti | 0.046 | yes |
| inq_last_6mths | 0.029 | yes |
| mths_since_recent_inq | 0.028 |  |
| total_rev_hi_lim | 0.027 | yes |
| mort_acc | 0.026 | yes |
| percent_bc_gt_75 | 0.026 | yes |
| bc_util | 0.023 |  |
| verification_status | 0.022 | yes |
| revol_util | 0.022 | yes |
| home_ownership | 0.021 | yes |
| num_actv_rev_tl | 0.018 |  |
| purpose | 0.015 |  |
| credit_history_months | 0.014 |  |
| emp_length_years | 0.008 |  |
| loan_amnt | 0.006 |  |
| revol_bal | 0.005 |  |
| pub_rec_bankruptcies | 0.003 |  |
| open_acc | 0.002 |  |
| total_acc | 0.002 |  |
| pub_rec | 0.002 |  |
| mths_since_last_delinq | 0.001 |  |
| delinq_2yrs | 0.001 |  |
| application_type | 0.000 |  |

Rule: IV ≥ 0.02, pairwise WoE correlation < 0.7, all coefficients with the expected sign, bad rate monotonic across bins.

## 3. Discrimination

| Model | Sample | AUC | Gini | KS | Defaulters caught in riskiest 20% |
|---|---|---|---|---|---|
| Scorecard (champion) | Development | 0.663 | 0.326 | 0.234 | 35.4% |
| Scorecard (champion) | In-time validation | 0.663 | 0.326 | 0.237 | 35.2% |
| Scorecard (champion) | Out-of-time 2015 | 0.677 | 0.353 | 0.254 | 36.3% |
| LightGBM (challenger) | In-time validation | 0.687 | 0.374 | 0.269 | 37.9% |
| LightGBM (challenger) | Out-of-time 2015 | 0.696 | 0.392 | 0.284 | 38.2% |

The challenger adds **+0.039 Gini** out-of-time. The scorecard stays champion because every decision can be explained in points and reason codes; the gap is the measured cost of explainability.

## 4. Calibration (out-of-time, by risk decile)

| Decile | Loans | Predicted PD | Actual default rate |
|---|---|---|---|
| 1 | 42,110 | 5.1% | 4.6% |
| 2 | 42,109 | 7.8% | 8.2% |
| 3 | 42,110 | 9.8% | 10.4% |
| 4 | 42,109 | 11.7% | 12.6% |
| 5 | 42,110 | 13.5% | 14.9% |
| 6 | 42,109 | 15.5% | 16.9% |
| 7 | 42,109 | 17.8% | 19.4% |
| 8 | 42,110 | 20.5% | 23.0% |
| 9 | 42,109 | 24.4% | 26.9% |
| 10 | 42,110 | 32.6% | 35.9% |

Overall predicted 15.9% vs actual 17.3%. Ranking is preserved, but 2015 defaults ran above the development years: **recommend recalibrating the intercept** once 2015 outcomes are complete.

## 5. Stability (PSI of the score vs development sample)

| Population | PSI | Status |
|---|---|---|
| 2015 applicants (out-of-time) | 0.011 | stable |
| 2016 applicants (no outcomes yet) | 0.002 | stable |
| 2017 applicants (no outcomes yet) | 0.027 | stable |
| 2018 applicants (no outcomes yet) | 0.065 | stable |

Characteristic stability (latest year vs development):

| Variable | CSI |
|---|---|
| Total credit card limit | 1.900 |
| Mortgage accounts | 1.303 |
| Accounts opened in last 2 years | 1.269 |
| Share of cards over 75% used | 0.514 |
| Credit card usage % | 0.247 |
| Recent credit enquiries | 0.136 |
| Income verified? | 0.131 |
| Credit score (FICO) | 0.088 |
| Existing debt vs income | 0.053 |
| Loan size vs income | 0.047 |
| Annual income | 0.024 |
| Home ownership | 0.000 |
| Loan length | 0.000 |

High CSI on bureau fields such as total credit limit, mortgage accounts and accounts opened in the last 2 years is driven by data collection, not borrower behaviour: these fields were not recorded for early vintages, so the development sample has a large 'Missing' group that no longer exists in 2018. The overall score PSI remains stable.

## 6. Loss given default, exposure and behaviour

- Exposure-weighted LGD from recoveries on defaulted development loans: **89.1%**; average balance outstanding at default: **63.2%** of the amount lent.
- Lifetime-to-36-month default multiplier: 36m ×1.009, 60m ×1.284.
- Monthly early-repayment rate and the month-by-month default-timing profile are estimated from matured loans.

## 7. Valuation back-test (36-month loans, expected vs realised return on amount lent)

| Sample | Risk band | Loans | Expected | Realised |
|---|---|---|---|---|
| 2014 loans (in-time) | A - Very low | 8,447 | 3.04% | 3.62% |
| 2014 loans (in-time) | B - Low | 43,586 | 3.84% | 4.74% |
| 2014 loans (in-time) | C - Moderate | 50,012 | 3.91% | 4.61% |
| 2014 loans (in-time) | D - Elevated | 42,891 | 2.58% | 3.38% |
| 2014 loans (in-time) | E - High | 15,135 | 0.10% | 0.44% |
| 2014 loans (in-time) | F - Very high | 2,499 | -3.59% | -3.40% |
| 2015 loans (out-of-time) | A - Very low | 17,171 | 2.02% | 2.44% |
| 2015 loans (out-of-time) | B - Low | 78,145 | 2.63% | 2.61% |
| 2015 loans (out-of-time) | C - Moderate | 85,668 | 2.60% | 2.11% |
| 2015 loans (out-of-time) | D - Elevated | 71,725 | 1.53% | 0.40% |
| 2015 loans (out-of-time) | E - High | 25,918 | -0.79% | -2.41% |
| 2015 loans (out-of-time) | F - Very high | 4,546 | -4.38% | -5.97% |

## 8. Decision back-test (2015 36-month loans, realised outcomes)

- Approve everyone Lending Club approved: profit **$51.2M**, default rate 14.7%.
- Approve the safest **82%** (PD ≤ 19.3%): profit **$63.6M** (24.2% vs approve-all), default rate 12.0%.
- 31.7% of loans were priced by Lending Club **below our break-even rate**; they returned -0.01% on amount lent vs 2.04% for the rest.

Sensitivity to the cost of funds:

| Cost of funds | Approve-all profit | Best approval rate | Best profit |
|---|---|---|---|
| 2% | $97.9M | 91% | $104.1M |
| 3% | $51.2M | 82% | $63.6M |
| 4% | $4.6M | 69% | $26.8M |
| 5% | $-42.1M | 1% | $-0.1M |

## 9. Limitations

- **Reject inference**: only approved loans are observed; performance of declined applicants is unknown.
- **Price response**: repricing assumes borrowers accept the new rate and that the rate does not change their risk.
- **Realised profit** approximates funding cost from months on book and an amortising balance; exact cash-flow dates are not public.
- **Missing-data vintages**: several bureau fields only exist from ~2012; their 'Missing' bins describe older loans.
- **Drift**: 2015 default rates exceed development years; PSI on 2018 applicants is rising and should be monitored.
