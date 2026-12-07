"""Writes the validation report, model card and dashboard data (filled in later)."""
from .config import ARTIFACTS
def write_reports(results, sc, curve, cfg):
    curve.to_csv(ARTIFACTS / "cutoff_curve.csv", index=False)
