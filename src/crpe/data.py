"""SQL data layer: loads the raw extract into DuckDB, builds clean tables and
runs data-quality checks before anything is modelled."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pandas as pd

from .config import FEATURES, ROOT

log = logging.getLogger(__name__)
SQL_DIR = Path(__file__).parent / "sql"

RAW_COLUMNS = [
    "id", "loan_amnt", "funded_amnt", "term", "int_rate", "installment", "grade",
    "emp_length", "home_ownership", "annual_inc", "verification_status", "issue_d",
    "loan_status", "purpose", "dti", "delinq_2yrs", "earliest_cr_line",
    "fico_range_low", "fico_range_high", "inq_last_6mths", "mths_since_last_delinq",
    "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc", "total_pymnt",
    "total_rec_prncp", "recoveries", "collection_recovery_fee", "last_pymnt_d",
    "application_type", "mort_acc", "pub_rec_bankruptcies", "acc_open_past_24mths",
    "bc_util", "percent_bc_gt_75", "mths_since_recent_inq", "num_actv_rev_tl",
    "total_rev_hi_lim",
]


def connect(cfg: dict) -> duckdb.DuckDBPyConnection:
    path = ROOT / cfg["data"]["warehouse_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute("SET memory_limit='4GB'; SET threads=2; SET enable_progress_bar=false;")
    return con


def load_raw(con: duckdb.DuckDBPyConnection, raw_path: str | Path) -> int:
    """Read only the columns we need straight from the gzipped CSV."""
    cols = ", ".join(RAW_COLUMNS)
    con.execute(f"""
        CREATE OR REPLACE TABLE raw_loans AS
        SELECT {cols}
        FROM read_csv('{Path(raw_path).as_posix()}', header=true, all_varchar=true,
                      ignore_errors=true, null_padding=true)
    """)
    return con.execute("SELECT COUNT(*) FROM raw_loans").fetchone()[0]


def build_tables(con: duckdb.DuckDBPyConnection, cfg: dict) -> None:
    sql = (SQL_DIR / "clean_loans.sql").read_text(encoding="utf-8")
    sql = sql.replace("$window", str(cfg["target"]["performance_window_months"]))
    con.execute(sql)


@dataclass
class QualityReport:
    checks: list[tuple[str, bool, str]] = field(default_factory=list)

    def add(self, name: str, passed: bool, detail: str) -> None:
        self.checks.append((name, passed, detail))
        (log.info if passed else log.warning)("DQ %-38s %s  %s", name, "PASS" if passed else "FAIL", detail)

    @property
    def passed(self) -> bool:
        return all(p for _, p, _ in self.checks)

    def to_markdown(self) -> str:
        rows = ["| Check | Result | Detail |", "|---|---|---|"]
        rows += [f"| {n} | {'PASS' if p else 'FAIL'} | {d} |" for n, p, d in self.checks]
        return "\n".join(rows)


def quality_checks(con: duckdb.DuckDBPyConnection) -> QualityReport:
    q = lambda s: con.execute(s).fetchone()[0]  # noqa: E731
    rep = QualityReport()
    n = q("SELECT COUNT(*) FROM loans")
    rep.add("Row count", n > 1_000, f"{n:,} loans")
    dup = q("SELECT COUNT(*) - COUNT(DISTINCT loan_id) FROM loans")
    rep.add("Unique loan id", dup == 0, f"{dup} duplicates")
    bad_dates = q("SELECT COUNT(*) FROM loans WHERE issue_date IS NULL")
    rep.add("Issue date parsed", bad_dates == 0, f"{bad_dates} unparsed")
    neg = q("SELECT COUNT(*) FROM loans WHERE loan_amnt <= 0 OR annual_inc < 0")
    rep.add("No negative amounts/income", neg == 0, f"{neg} rows")
    fico = q("SELECT COUNT(*) FROM loans WHERE fico NOT BETWEEN 300 AND 850")
    rep.add("FICO within 300-850", fico == 0, f"{fico} rows")
    terms = q("SELECT COUNT(*) FROM loans WHERE term_months NOT IN (36, 60)")
    rep.add("Term is 36 or 60 months", terms == 0, f"{terms} rows")
    rate = q("SELECT COUNT(*) FROM loans WHERE lc_int_rate NOT BETWEEN 0.03 AND 0.40")
    rep.add("Interest rate within 3%-40%", rate == 0, f"{rate} rows")
    br = q("SELECT AVG(bad) FROM labelled")
    rep.add("Default rate plausible (5%-35%)", 0.05 <= br <= 0.35, f"{br:.2%}")
    miss = con.execute(f"""SELECT {", ".join(f"AVG(CASE WHEN {c} IS NULL THEN 1 ELSE 0 END) AS {c}" for c in FEATURES)}
                           FROM labelled""").df().T[0]
    worst = miss.sort_values(ascending=False).head(3)
    rep.add("Feature missingness < 60%", bool((miss < 0.6).all()),
            ", ".join(f"{k} {v:.0%}" for k, v in worst.items()))
    return rep


def fetch(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return con.execute(sql).df()
