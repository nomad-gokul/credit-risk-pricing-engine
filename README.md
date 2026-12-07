# Credit Risk Scorecard & Risk-Based Pricing Engine

> **Status: in active development.** The modelling pipeline, dashboard and scoring API are being built and pushed here. This README will be updated with results as each stage lands.

**Live demo:** https://nomad-gokul.github.io/credit-risk-pricing-engine

## What this project does

A bank-style lending analytics system built on 2.2M+ Lending Club loans (2007–2018). It answers three business questions a retail lending team asks every day:

1. **Who is likely to default?** A probability-of-default (PD) scorecard.
2. **Is this loan worth making?** A loan-level valuation using Expected Loss and NPV.
3. **What should we charge, and whom should we approve?** Risk-based pricing and approval cut-off optimisation to maximise portfolio profit.

## Planned architecture

```
raw loan data
   │
   ▼
SQL data layer (DuckDB) ── data-quality checks
   │
   ▼
feature engineering ── only information available at application time
   │
   ├─► PD model: monotonic WoE logistic scorecard (champion) + LightGBM (challenger)
   │      out-of-time validation · calibration · SHAP explanations · PSI stability
   │
   ├─► LGD model: recovery-based loss given default
   │
   ▼
valuation: Expected Loss = PD × LGD × EAD · NPV net of funding cost
   │
   ▼
pricing & cut-off optimisation ──► FastAPI scoring endpoint
   │
   ▼
plain-language dashboard (GitHub Pages)
```

## Tech stack

Python · SQL (DuckDB) · pandas · scikit-learn · LightGBM · SHAP · FastAPI · pytest · GitHub Actions

## Roadmap

- [ ] Data ingestion and SQL data layer
- [ ] Feature engineering and WoE binning
- [ ] PD scorecard + LightGBM challenger, out-of-time validation
- [ ] LGD model and loan valuation (EL, NPV)
- [ ] Risk-based pricing and cut-off optimisation
- [ ] Model card and validation report
- [ ] FastAPI scoring service
- [ ] Interactive dashboard
- [ ] Tests and CI
