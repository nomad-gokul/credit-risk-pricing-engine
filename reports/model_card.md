# Model Card — Personal Loan Default Scorecard (champion) & LightGBM (challenger)

| | |
|---|---|
| **Purpose** | Estimate the probability that a personal-loan applicant defaults within 36 months, to drive approve/decline decisions and risk-based pricing. |
| **Owner** | Gokul Kumar |
| **Version** | 1.0 (December 2026) |
| **Status** | Portfolio / research model built on public data. Not used for real credit decisions. |

## Intended use
- Ranking applicants by risk, setting an approval cut-off, and feeding the loan valuation and pricing engine.
- Reason codes ("main factors holding the score back") for declined or high-priced applicants.

**Out of scope:** secured lending, small-business loans, populations very different from US online personal-loan borrowers 2007–2018.

## Data
- Lending Club accepted loans 2007–2018 (2,260,668 loans). Labelled population: 887,440 loans issued 2007–2015 with a complete 36-month performance window.
- **Development:** 2007–2014 vintages (373,294 loans) + 20% random in-time validation (93,051).
- **Out-of-time test:** all 2015 loans (421,095).
- **Monitoring:** 2016–2018 applicants (1,373,228), used without outcomes for stability checks only.
- **Target:** charged off / defaulted with the last payment inside the first 36 months.

## Inputs
13 application-time variables, chosen by Information Value with monotonic WoE binning, a correlation filter and a coefficient-sign check:
credit score (FICO), loan size vs income, loan length, accounts opened in the last 2 years, annual income, debt-to-income,
recent credit enquiries, total credit-card limit, mortgage accounts, share of cards over 75% used, income verification,
credit-card utilisation, home ownership.

**Deliberately excluded:** Lending Club's grade and interest rate (the model prices risk independently; using them would be circular), all post-origination fields (payments, recoveries, status), and geography (fair-lending caution).

## Method
- **Champion:** logistic regression on WoE-transformed variables, converted to points (600 points = 50:1 good:bad odds, 20 points doubles the odds). Intercept calibrated to the latest development vintage.
- **Challenger:** LightGBM (1,041 trees, early stopping on the in-time validation set), explained with SHAP.

## Performance

| Model | Sample | AUC | Gini | KS |
|---|---|---|---|---|
| Scorecard | Development | 0.663 | 0.326 | 0.234 |
| Scorecard | In-time validation | 0.663 | 0.326 | 0.237 |
| Scorecard | **Out-of-time 2015** | **0.677** | **0.353** | **0.254** |
| LightGBM | Out-of-time 2015 | 0.696 | 0.392 | 0.284 |

- The riskiest 20% of 2015 applicants (by scorecard) contain **36%** of all defaulters.
- Calibration: 2015 predicted 15.9% vs actual 17.3%. Ranking holds in every decile, but the level is under-predicted, so **recalibrate the intercept** when 2015 outcomes are final.
- Stability: score PSI ≤ 0.07 for 2015–2018 applicants (stable), rising in 2018.

## Downstream use: valuation & pricing
- LGD 89% (exposure-weighted, from actual recoveries); 55% of the loan still owed at default on average.
- Month-by-month NPV with empirical default timing and early repayment; 3% cost of funds, 1% servicing, 36% rate cap.
- Expected returns track realised returns on 2014 loans within about 1 percentage point per risk band.

## Limitations & risks
- **Reject inference:** trained only on approved loans; behaviour of declined applicants is unknown.
- **Price response:** recommended rates assume acceptance and no change in borrower risk at the new price.
- **Drift:** default rates rose in 2015; several bureau fields were not collected before ~2012.
- **Fairness:** no protected attributes are used, but proxies (income, home ownership) can still correlate with them. Adverse-impact testing is required before any real deployment.

## Monitoring plan
Quarterly score PSI and per-variable CSI, decile calibration against matured outcomes, and challenger-vs-champion Gini. Rebuild if PSI > 0.25 or out-of-time Gini drops below 0.30.
