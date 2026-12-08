"""Turns pipeline results into (1) the dashboard's data file and (2) the model validation report."""
from __future__ import annotations

import json
from datetime import date

import pandas as pd

from .config import ARTIFACTS, DOCS_DATA, REPORTS


def _pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def _money(x: float) -> str:
    return f"${x / 1e6:,.1f}M"


def dashboard_data(results: dict, card: dict, curve: pd.DataFrame, policy: dict | None = None) -> dict:
    drivers = sorted(({"name": v["name"], "range": max(b["points"] for b in v["bins"]) - min(b["points"] for b in v["bins"])}
                      for v in card["variables"]), key=lambda d: -d["range"])
    bt = results["backtest"]
    return {
        "generated": date.today().isoformat(),
        "kpis": {
            "total_loans": results["total_loans"],
            "labelled_loans": results["labelled_loans"],
            "test_loans": results["split"]["out_of_time"],
            "test_default_rate": results["champion"]["out_of_time"]["default_rate"],
            "test_mean_pd": results["champion"]["out_of_time"]["mean_pd"],
            "capture_top20": results["champion"]["out_of_time"]["capture_top20"],
            "gini_champion": results["champion"]["out_of_time"]["gini"],
            "gini_challenger": results["challenger"]["out_of_time"]["gini"],
            "auc_champion": results["champion"]["out_of_time"]["auc"],
            "ks_champion": results["champion"]["out_of_time"]["ks"],
        },
        "bands": results["band_table"],
        "calibration": results["calibration_oot"],
        "cutoff": {"curve": curve[["approval_rate", "loans", "max_pd", "total_profit", "defaults", "default_rate"]]
                   .to_dict(orient="records"), "approve_all": bt["approve_all"], "best": bt["best_cutoff"],
                   "sensitivity": bt["sensitivity"], "loans": bt["loans"]},
        "underpriced": bt["underpriced"],
        "segments": results["segment_profit"],
        "valuation_check": results["valuation_backtest"],
        "psi": results["psi"],
        "drivers": drivers,
        "scorecard": card,
        "policy": policy or {},
        "assumptions": {k: results["assumptions"][k] for k in
                        ["lgd_table", "mean_lgd", "mean_ead_share", "lifetime_pd_multiplier", "monthly_prepayment",
                         "default_timing_shape", "risk_bands", "valuation", "pricing"]},
    }


def validation_report(results: dict, cfg: dict) -> str:
    ch, cl = results["champion"], results["challenger"]
    bt = results["backtest"]
    L = []
    L.append("# Model Validation Report — Credit Risk Scorecard & Risk-Based Pricing Engine\n")
    L.append(f"_Generated automatically by `python -m crpe.pipeline` on {date.today().isoformat()}._\n")
    L.append("## 1. Data\n")
    s = results["split"]
    L.append(f"- Source: Lending Club accepted loans 2007–2018, **{results['total_loans']:,}** loans.")
    L.append(f"- Target: **default within {cfg['target']['performance_window_months']} months** of issue "
             "(charged off / defaulted with last payment inside the window). Only loans observed for the full window are labelled "
             f"(**{results['labelled_loans']:,}** loans, issued 2007–2015).")
    L.append(f"- Development {s['development']:,} · in-time validation {s['validation']:,} · out-of-time (2015) {s['out_of_time']:,} · "
             f"unlabelled monitoring (2016–2018) {s['monitoring']:,}.")
    L.append("- Inputs are restricted to information available **at application**. Lending Club's own grade and interest rate are "
             "excluded so the model prices risk independently.\n")
    L.append("### Data-quality checks\n")
    L.append("| Check | Result | Detail |\n|---|---|---|")
    L += [f"| {c['check']} | {'PASS' if c['passed'] else 'FAIL'} | {c['detail']} |" for c in results["data_quality"]]
    L.append("\n## 2. Variable selection (Information Value)\n")
    L.append("| Variable | IV | Selected |\n|---|---|---|")
    sel = set(results["features_selected"])
    L += [f"| {r['feature']} | {r['iv']:.3f} | {'yes' if r['feature'] in sel else ''} |" for r in results["iv"]]
    L.append(f"\nRule: IV ≥ {cfg['woe']['min_iv']}, pairwise WoE correlation < {cfg['woe']['max_correlation']}, "
             "all coefficients with the expected sign, bad rate monotonic across bins.\n")
    L.append("## 3. Discrimination\n")
    L.append("| Model | Sample | AUC | Gini | KS | Defaulters caught in riskiest 20% |\n|---|---|---|---|---|---|")
    rows = [("Scorecard (champion)", "Development", ch["development"]), ("Scorecard (champion)", "In-time validation", ch["in_time_validation"]),
            ("Scorecard (champion)", "Out-of-time 2015", ch["out_of_time"]), ("LightGBM (challenger)", "In-time validation", cl["in_time_validation"]),
            ("LightGBM (challenger)", "Out-of-time 2015", cl["out_of_time"])]
    L += [f"| {a} | {b} | {m['auc']:.3f} | {m['gini']:.3f} | {m['ks']:.3f} | {_pct(m['capture_top20'])} |" for a, b, m in rows]
    gap = cl["out_of_time"]["gini"] - ch["out_of_time"]["gini"]
    L.append(f"\nThe challenger adds **{gap:+.3f} Gini** out-of-time. The scorecard stays champion because every decision can be "
             "explained in points and reason codes; the gap is the measured cost of explainability.\n")
    L.append("## 4. Calibration (out-of-time, by risk decile)\n")
    L.append("| Decile | Loans | Predicted PD | Actual default rate |\n|---|---|---|---|")
    L += [f"| {r['decile']} | {r['loans']:,} | {_pct(r['predicted_pd'])} | {_pct(r['actual_default_rate'])} |" for r in results["calibration_oot"]]
    L.append(f"\nOverall predicted {_pct(ch['out_of_time']['mean_pd'])} vs actual {_pct(ch['out_of_time']['default_rate'])}. "
             "Ranking is preserved, but 2015 defaults ran above the development years: **recommend recalibrating the intercept** "
             "once 2015 outcomes are complete.\n")
    L.append("## 5. Stability (PSI of the score vs development sample)\n")
    L.append("| Population | PSI | Status |\n|---|---|---|")
    L += [f"| {r['population']} | {r['psi']:.3f} | {'stable' if r['psi'] < 0.1 else 'watch' if r['psi'] < 0.25 else 'shift'} |" for r in results["psi"]]
    L.append("\nCharacteristic stability (latest year vs development):\n")
    L.append("| Variable | CSI |\n|---|---|")
    L += [f"| {r['name']} | {r['csi']:.3f} |" for r in results["csi_latest"]]
    L.append("\nHigh CSI on bureau fields such as total credit limit, mortgage accounts and accounts opened in the last "
             "2 years is driven by data collection, not borrower behaviour: these fields were not recorded for early "
             "vintages, so the development sample has a large 'Missing' group that no longer exists in 2018. The overall "
             "score PSI remains stable.")
    a = results["assumptions"]
    L.append("\n## 6. Loss given default, exposure and behaviour\n")
    L.append(f"- Exposure-weighted LGD from recoveries on defaulted development loans: **{_pct(a['mean_lgd'])}**; "
             f"average balance outstanding at default: **{_pct(a['mean_ead_share'])}** of the amount lent.")
    L.append(f"- Lifetime-to-36-month default multiplier: 36m ×{a['lifetime_pd_multiplier']['36'] if '36' in a['lifetime_pd_multiplier'] else a['lifetime_pd_multiplier'][36]:.3f}, "
             f"60m ×{a['lifetime_pd_multiplier']['60'] if '60' in a['lifetime_pd_multiplier'] else a['lifetime_pd_multiplier'][60]:.3f}.")
    L.append("- Monthly early-repayment rate and the month-by-month default-timing profile are estimated from matured loans.\n")
    L.append("## 7. Valuation back-test (36-month loans, expected vs realised return on amount lent)\n")
    L.append("| Sample | Risk band | Loans | Expected | Realised |\n|---|---|---|---|---|")
    L += [f"| {r['sample']} | {r['risk_band']} | {r['loans']:,} | {_pct(r['expected_return'], 2)} | {_pct(r['realised_return'], 2)} |"
          for r in results["valuation_backtest"]]
    L.append("\n## 8. Decision back-test (2015 36-month loans, realised outcomes)\n")
    L.append(f"- Approve everyone Lending Club approved: profit **{_money(bt['approve_all']['profit'])}**, default rate {_pct(bt['approve_all']['default_rate'])}.")
    b = bt["best_cutoff"]
    L.append(f"- Approve the safest **{_pct(b['approval_rate'], 0)}** (PD ≤ {_pct(b['max_pd'])}): profit **{_money(b['profit'])}** "
             f"({_pct(b['profit_lift_pct'])} vs approve-all), default rate {_pct(b['default_rate'])}.")
    u = bt["underpriced"]
    L.append(f"- {_pct(u['share'])} of loans were priced by Lending Club **below our break-even rate**; they returned "
             f"{_pct(u['return_underpriced'], 2)} on amount lent vs {_pct(u['return_priced_ok'], 2)} for the rest.\n")
    L.append("Sensitivity to the cost of funds:\n")
    L.append("| Cost of funds | Approve-all profit | Best approval rate | Best profit |\n|---|---|---|---|")
    L += [f"| {_pct(r['cost_of_funds'], 0)} | {_money(r['approve_all_profit'])} | {_pct(r['best_approval_rate'], 0)} | {_money(r['best_profit'])} |"
          for r in bt["sensitivity"]]
    L.append("\n## 9. Limitations\n")
    L.append("- **Reject inference**: only approved loans are observed; performance of declined applicants is unknown.")
    L.append("- **Price response**: repricing assumes borrowers accept the new rate and that the rate does not change their risk.")
    L.append("- **Realised profit** approximates funding cost from months on book and an amortising balance; exact cash-flow dates are not public.")
    L.append("- **Missing-data vintages**: several bureau fields only exist from ~2012; their 'Missing' bins describe older loans.")
    L.append("- **Drift**: 2015 default rates exceed development years; PSI on 2018 applicants is rising and should be monitored.")
    return "\n".join(L) + "\n"


def write_reports(results: dict, card: dict, curve: pd.DataFrame, cfg: dict) -> None:
    for p in (ARTIFACTS, REPORTS, DOCS_DATA):
        p.mkdir(parents=True, exist_ok=True)
    curve.to_csv(ARTIFACTS / "cutoff_curve.csv", index=False)
    (DOCS_DATA / "dashboard.json").write_text(json.dumps(dashboard_data(results, card, curve, cfg.get("policy")), default=float))
    (REPORTS / "validation_report.md").write_text(validation_report(results, cfg), encoding="utf-8")


if __name__ == "__main__":  # rebuild reports from saved artifacts without retraining
    from .config import load_config
    res = json.loads((ARTIFACTS / "results.json").read_text())
    crd = json.loads((ARTIFACTS / "scorecard.json").read_text())
    write_reports(res, crd, pd.read_csv(ARTIFACTS / "cutoff_curve.csv"), load_config())
    print("reports rebuilt")
