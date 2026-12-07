"""One-command pipeline: raw data -> models -> valuation -> pricing -> reports & dashboard data.

    python -m crpe.pipeline            # full run (builds the DuckDB warehouse if missing)
    python -m crpe.pipeline --rebuild  # reload raw CSV first
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import data, lgd, metrics, pricing, valuation
from .config import (ARTIFACTS, CATEGORICAL_FEATURES, DOCS_DATA, FEATURES, FRIENDLY_NAMES, NUMERIC_FEATURES,
                     REPORTS, ROOT, TARGET, load_config)
from .reporting import write_reports
from .scorecard import fit_scorecard, select_features
from .woe import WoEBinner

log = logging.getLogger("crpe")

OUTCOME_COLS = ["loan_id", "issue_date", "vintage", "lc_int_rate", "lc_grade", "loan_status", "funded_amnt",
                "total_pymnt", "total_rec_prncp", "recoveries", "collection_recovery_fee", "last_pymnt_date",
                "is_defaulted"]


def _categorical_frame(df: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    X = df[FEATURES].copy()
    for c in CATEGORICAL_FEATURES:
        X[c] = pd.Categorical(X[c].where(X[c].isin(categories[c])), categories=categories[c])
    return X


def run(rebuild: bool = False) -> dict:
    t0 = time.time()
    cfg = load_config()
    for p in (ARTIFACTS, REPORTS, DOCS_DATA):
        p.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ 1. data
    con = data.connect(cfg)
    has_tables = con.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name='labelled'").fetchone()[0]
    if rebuild or not has_tables:
        log.info("Loading raw extract ...")
        n_raw = data.load_raw(con, ROOT / cfg["data"]["raw_path"])
        log.info("Raw rows: %s", f"{n_raw:,}")
        data.build_tables(con, cfg)
    dq = data.quality_checks(con)
    if not dq.passed:
        raise SystemExit("Data-quality checks failed; see log.")

    cols = ", ".join(dict.fromkeys(OUTCOME_COLS + FEATURES + ["term_months", TARGET]))
    lab = data.fetch(con, f"SELECT {cols} FROM labelled")
    m0, m1 = cfg["split"]["monitor_vintages"]
    monitor = data.fetch(con, f"SELECT vintage, {', '.join(FEATURES)} FROM loans WHERE vintage BETWEEN {m0} AND {m1}")
    total_loans = con.execute("SELECT COUNT(*) FROM loans").fetchone()[0]
    con.close()
    for c in CATEGORICAL_FEATURES:
        lab[c] = lab[c].astype("object")
        monitor[c] = monitor[c].astype("object")

    tr0, tr1 = cfg["split"]["train_vintages"]
    o0, o1 = cfg["split"]["oot_vintages"]
    train = lab[lab["vintage"].between(tr0, tr1)].copy()
    oot = lab[lab["vintage"].between(o0, o1)].copy()
    rng = np.random.RandomState(cfg["split"]["random_seed"])
    is_val = rng.rand(len(train)) < cfg["split"]["validation_fraction"]
    fit, val = train[~is_val], train[is_val]
    log.info("Development %s | in-time validation %s | out-of-time %s | monitoring %s",
             f"{len(fit):,}", f"{len(val):,}", f"{len(oot):,}", f"{len(monitor):,}")

    # ------------------------------------------------------------------ 2. champion scorecard
    w = cfg["woe"]
    binner = WoEBinner(w["max_prebins"], w["min_bin_share"]).fit(fit, fit[TARGET], NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_fit = binner.transform(fit)
    feats = select_features(binner, X_fit, w["min_iv"], w["max_correlation"])
    s = cfg["scorecard"]
    sc = fit_scorecard(binner, X_fit, fit[TARGET], feats, s["pdo"], s["base_score"], s["base_odds"])
    sc.save(ARTIFACTS / "scorecard.json")
    sc.points_table().to_csv(ARTIFACTS / "scorecard_points.csv", index=False)

    def sc_pd(df):
        return sc.predict_pd(binner.transform(df, sc.features))

    # Central-tendency calibration: shift the intercept so the average PD matches the most
    # recent development vintage (default rates drift upward over time). Uses no OOT data.
    latest = fit[fit["vintage"] == fit["vintage"].max()]
    p_latest = sc_pd(latest)
    target_rate = latest[TARGET].mean()
    shift = np.log(target_rate / (1 - target_rate)) - np.log(p_latest.mean() / (1 - p_latest.mean()))
    sc.intercept += float(shift)
    sc.save(ARTIFACTS / "scorecard.json")
    sc.points_table().to_csv(ARTIFACTS / "scorecard_points.csv", index=False)
    log.info("Calibration: intercept shifted by %.3f to match %d default rate %.2f%%", shift,
             int(latest["vintage"].max()), 100 * target_rate)

    lab["pd_champion"] = sc_pd(lab)
    lab["score"] = sc.score(binner.transform(lab, sc.features))
    fit_pd, val_pd, oot_pd = (lab.loc[d.index, "pd_champion"].to_numpy() for d in (fit, val, oot))
    champion = {"development": metrics.summary(fit[TARGET], fit_pd),
                "in_time_validation": metrics.summary(val[TARGET], val_pd),
                "out_of_time": metrics.summary(oot[TARGET], oot_pd)}
    log.info("Champion OOT: %s", champion["out_of_time"])

    # ------------------------------------------------------------------ 3. challenger LightGBM
    categories = {c: sorted(fit[c].dropna().astype(str).unique()) for c in CATEGORICAL_FEATURES}
    lp = dict(cfg["lightgbm"])
    stop = lp.pop("early_stopping_rounds")
    gbm = lgb.LGBMClassifier(**lp, random_state=cfg["split"]["random_seed"], verbose=-1)
    gbm.fit(_categorical_frame(fit, categories), fit[TARGET],
            eval_set=[(_categorical_frame(val, categories), val[TARGET])],
            callbacks=[lgb.early_stopping(stop, verbose=False)])
    gbm.booster_.save_model(str(ARTIFACTS / "challenger_lgbm.txt"), num_iteration=gbm.best_iteration_)
    oot_gbm = gbm.predict_proba(_categorical_frame(oot, categories))[:, 1]
    challenger = {"in_time_validation": metrics.summary(val[TARGET], gbm.predict_proba(_categorical_frame(val, categories))[:, 1]),
                  "out_of_time": metrics.summary(oot[TARGET], oot_gbm), "trees": int(gbm.best_iteration_)}
    log.info("Challenger OOT: %s", challenger["out_of_time"])

    import shap  # local import: heavy
    sample = oot.sample(min(20000, len(oot)), random_state=1)
    sv = shap.TreeExplainer(gbm.booster_).shap_values(_categorical_frame(sample, categories))
    sv = sv[1] if isinstance(sv, list) else sv
    shap_imp = (pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(sv).mean(axis=0)})
                .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
    shap_imp["name"] = shap_imp["feature"].map(FRIENDLY_NAMES)
    shap_imp.to_csv(ARTIFACTS / "challenger_shap_importance.csv", index=False)

    # ------------------------------------------------------------------ 4. calibration & stability
    calib = metrics.calibration_table(oot[TARGET], oot_pd)
    ref_scores = lab.loc[fit.index, "score"].to_numpy()
    mon_scores = sc.score(binner.transform(monitor, sc.features))
    psi_rows = [{"population": f"{y} applicants (out-of-time)", "psi": metrics.psi(ref_scores, lab.loc[oot.index, "score"])}
                for y in [o0]]
    for y in sorted(monitor["vintage"].unique()):
        psi_rows.append({"population": f"{y} applicants (no outcomes yet)",
                         "psi": metrics.psi(ref_scores, mon_scores[monitor["vintage"].to_numpy() == y])})
    psi_df = pd.DataFrame(psi_rows)
    latest = monitor[monitor["vintage"] == monitor["vintage"].max()]
    csi = pd.DataFrame([{"feature": f, "name": FRIENDLY_NAMES[f],
                         "csi": metrics.psi(binner.transform(fit, [f])[f], binner.transform(latest, [f])[f])}
                        for f in sc.features]).sort_values("csi", ascending=False)

    # ------------------------------------------------------------------ 5. risk bands, LGD, behaviour
    rb = cfg["risk_bands"]
    lab["risk_band"] = pricing.assign_band(lab["pd_champion"].to_numpy(), rb["edges"], rb["labels"]).to_numpy()
    defaults = lgd.realised_lgd(lab.loc[train.index].assign(risk_band=lab.loc[train.index, "risk_band"]))
    lgd_tab = lgd.lgd_table(defaults)
    window = cfg["target"]["performance_window_months"]
    life_mult = lgd.lifetime_pd_multiplier(lab.loc[train.index], window)
    prepay = lgd.prepayment_rate(lab.loc[train.index])
    timing = lgd.default_timing_shape(lab.loc[train.index])
    log.info("Lifetime PD multiplier %s | monthly prepayment %s | mean LGD %.3f", life_mult, prepay,
             np.average(defaults["lgd"], weights=defaults["ead"]))

    def attach_assumptions(df: pd.DataFrame) -> pd.DataFrame:
        df = df.merge(lgd_tab[["term_months", "risk_band", "lgd", "ead_share"]], on=["term_months", "risk_band"], how="left")
        df["lgd"] = df["lgd"].fillna(np.average(defaults["lgd"], weights=defaults["ead"]))
        df["ead_share"] = df["ead_share"].fillna(defaults["ead_share"].mean())
        df["pd_life"] = (df["pd_champion"] * df["term_months"].map(life_mult)).clip(upper=0.99)
        df["prepay"] = df["term_months"].map(prepay)
        return df

    # ------------------------------------------------------------------ 6. valuation & pricing (out-of-time book)
    v = cfg["valuation"]
    cost = dict(cost_of_funds=v["cost_of_funds_annual"], servicing_cost=v["servicing_cost_annual"],
                recovery_lag=v["recovery_lag_months"], shape=timing)
    book = attach_assumptions(lab.loc[oot.index].reset_index(drop=True))
    book["expected_loss"] = valuation.expected_loss(book["pd_life"], book["lgd"], book["ead_share"] * book["funded_amnt"])
    book["npv_at_lc_rate"] = valuation.npv(book["funded_amnt"], book["lc_int_rate"], book["term_months"], book["pd_life"],
                                           book["lgd"], book["prepay"], **cost)
    pr = cfg["pricing"]
    book["break_even_rate"] = valuation.break_even_rate(book["funded_amnt"].to_numpy(), book["term_months"].to_numpy(),
                                                        book["pd_life"].to_numpy(), book["lgd"].to_numpy(),
                                                        book["prepay"].to_numpy(), v["target_margin"],
                                                        pr["rate_floor"], pr["rate_cap"], **cost)
    book["recommended_rate"] = pricing.recommended_rate(book["break_even_rate"].to_numpy(), pr["margin_buffer"],
                                                        pr["rate_cap"], pr["rate_floor"])
    book["realised_profit"] = pricing.realised_profit(book, v["cost_of_funds_annual"], v["servicing_cost_annual"])

    book.to_parquet(ROOT / "data" / "book_oot.parquet", index=False)
    # Back-test on loans whose outcome is fully known: 36-month loans of the out-of-time year.
    bt = book[book["term_months"] == 36].reset_index(drop=True)
    curve = pricing.cutoff_curve(bt["pd_champion"].to_numpy(), bt["realised_profit"].to_numpy(), bt[TARGET].to_numpy())
    best = pricing.best_cutoff(curve)
    baseline = curve.iloc[-1]
    npv_policy = bt["npv_at_lc_rate"] >= v["target_margin"] * bt["funded_amnt"]
    underpriced = bt["lc_int_rate"] < bt["break_even_rate"]
    backtest = {
        "population": "36-month loans issued in the out-of-time year (outcomes fully observed)",
        "loans": int(len(bt)),
        "approve_all": {"profit": float(baseline["total_profit"]), "default_rate": float(baseline["default_rate"]),
                        "loans": int(baseline["loans"])},
        "best_cutoff": {"approval_rate": float(best["approval_rate"]), "max_pd": float(best["max_pd"]),
                        "profit": float(best["total_profit"]), "default_rate": float(best["default_rate"]),
                        "loans": int(best["loans"])},
        "npv_rule": {"approval_rate": float(npv_policy.mean()), "profit": float(bt.loc[npv_policy, "realised_profit"].sum()),
                     "default_rate": float(bt.loc[npv_policy, TARGET].mean()), "loans": int(npv_policy.sum())},
        "underpriced": {"share": float(underpriced.mean()),
                        "return_underpriced": float(bt.loc[underpriced, "realised_profit"].sum() / bt.loc[underpriced, "funded_amnt"].sum()),
                        "return_priced_ok": float(bt.loc[~underpriced, "realised_profit"].sum() / bt.loc[~underpriced, "funded_amnt"].sum()),
                        "loss_underpriced": float(bt.loc[underpriced, "realised_profit"].sum())},
    }
    sens = []
    for cf in v["sensitivity_cost_of_funds"]:
        prof = pricing.realised_profit(bt, cf, v["servicing_cost_annual"]).to_numpy()
        cv = pricing.cutoff_curve(bt["pd_champion"].to_numpy(), prof, bt[TARGET].to_numpy())
        bb = pricing.best_cutoff(cv)
        sens.append({"cost_of_funds": cf, "approve_all_profit": float(cv.iloc[-1]["total_profit"]),
                     "best_approval_rate": float(bb["approval_rate"]), "best_profit": float(bb["total_profit"])})
    backtest["sensitivity"] = sens
    backtest["best_cutoff"]["profit_lift_pct"] = float(best["total_profit"] / baseline["total_profit"] - 1)
    backtest["npv_rule"]["profit_lift_pct"] = float(backtest["npv_rule"]["profit"] / baseline["total_profit"] - 1)
    log.info("Back-test: %s", json.dumps(backtest, indent=1))

    # Valuation back-test: does the model's expected return match what loans really earned?
    def val_check(frame: pd.DataFrame, label: str) -> pd.DataFrame:
        f = attach_assumptions(frame.reset_index(drop=True))
        f["exp"] = valuation.npv(f["funded_amnt"], f["lc_int_rate"], f["term_months"], f["pd_life"], f["lgd"],
                                 f["prepay"], **cost)
        f["real"] = pricing.realised_profit(f, v["cost_of_funds_annual"], v["servicing_cost_annual"])
        g = f.groupby("risk_band", observed=True).agg(loans=("loan_id", "size"), exp=("exp", "sum"),
                                                       real=("real", "sum"), lent=("funded_amnt", "sum")).reset_index()
        g["expected_return"] = g["exp"] / g["lent"]
        g["realised_return"] = g["real"] / g["lent"]
        g["sample"] = label
        return g[["sample", "risk_band", "loans", "expected_return", "realised_return"]]

    last_dev = lab[(lab["vintage"] == tr1) & (lab["term_months"] == 36)]
    val_bt = pd.concat([val_check(last_dev, f"{tr1} loans (in-time)"),
                        val_check(lab.loc[oot.index][lab.loc[oot.index, "term_months"] == 36], f"{o0} loans (out-of-time)")])

    # ------------------------------------------------------------------ 7. segment profitability (matured loans)
    matured = lab[((lab["term_months"] == 36) & (lab["vintage"] <= 2015)) |
                  ((lab["term_months"] == 60) & (lab["vintage"] <= 2013))].copy()
    matured["realised_profit"] = pricing.realised_profit(matured, v["cost_of_funds_annual"], v["servicing_cost_annual"])
    seg = (matured.groupby(["term_months", "risk_band"], observed=True)
           .agg(loans=("loan_id", "size"), default_rate=("is_defaulted", "mean"), avg_lc_rate=("lc_int_rate", "mean"),
                profit=("realised_profit", "sum"), lent=("funded_amnt", "sum")).reset_index())
    seg["return_on_lent"] = seg["profit"] / seg["lent"]
    grade_seg = (matured.groupby(["term_months", "lc_grade"]).agg(loans=("loan_id", "size"),
                 profit=("realised_profit", "sum"), lent=("funded_amnt", "sum"), default_rate=("is_defaulted", "mean"))
                 .reset_index())
    grade_seg["return_on_lent"] = grade_seg["profit"] / grade_seg["lent"]

    band_tab = (book.groupby("risk_band", observed=True)
                .agg(loans=("loan_id", "size"), predicted_pd=("pd_champion", "mean"), actual_default_rate=(TARGET, "mean"),
                     lgd=("lgd", "mean"), avg_lc_rate=("lc_int_rate", "mean"), recommended_rate=("recommended_rate", "mean"),
                     declined_share=("recommended_rate", lambda x: float(x.isna().mean())),
                     el_per_100=("expected_loss", lambda x: 0.0)).reset_index())
    band_tab["el_per_100"] = (book.groupby("risk_band", observed=True)
                              .apply(lambda x: 100 * x["expected_loss"].sum() / x["funded_amnt"].sum(), include_groups=False).to_numpy())

    # ------------------------------------------------------------------ 8. save
    assumptions = {"lgd_table": lgd_tab.to_dict(orient="records"),
                   "mean_lgd": float(np.average(defaults["lgd"], weights=defaults["ead"])),
                   "mean_ead_share": float(defaults["ead_share"].mean()),
                   "lifetime_pd_multiplier": life_mult, "monthly_prepayment": prepay,
                   "default_timing_shape": timing,
                   "risk_bands": rb, "valuation": v, "pricing": pr}
    (ARTIFACTS / "assumptions.json").write_text(json.dumps(assumptions, indent=1, default=float))
    results = {"generated_in_seconds": round(time.time() - t0), "total_loans": int(total_loans),
               "labelled_loans": int(len(lab)), "split": {"development": len(fit), "validation": len(val),
               "out_of_time": len(oot), "monitoring": len(monitor)},
               "data_quality": [{"check": n, "passed": p, "detail": d} for n, p, d in dq.checks],
               "features_selected": sc.features, "iv": binner.iv_table().to_dict(orient="records"),
               "champion": champion, "challenger": challenger, "psi": psi_df.to_dict(orient="records"),
               "csi_latest": csi.to_dict(orient="records"), "calibration_oot": calib.to_dict(orient="records"), "calibration_shift": float(shift),
               "backtest": backtest, "valuation_backtest": val_bt.to_dict(orient="records"), "band_table": band_tab.to_dict(orient="records"),
               "segment_profit": seg.to_dict(orient="records"), "grade_profit": grade_seg.to_dict(orient="records"),
               "shap_importance": shap_imp.head(12).to_dict(orient="records"), "assumptions": assumptions}
    (ARTIFACTS / "results.json").write_text(json.dumps(results, indent=1, default=float))
    write_reports(results, sc.to_json(), curve, cfg)
    log.info("Done in %ss", results["generated_in_seconds"])
    return results


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rebuild", action="store_true", help="reload the raw CSV into DuckDB")
    run(rebuild=ap.parse_args().rebuild)


if __name__ == "__main__":
    main()
