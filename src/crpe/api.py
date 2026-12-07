"""Real-time loan decision API.

    uvicorn crpe.api:app --reload        (from the src/ folder)
    POST /score  -> score, risk, expected loss, recommended rate, decision, reasons
"""
from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .scoring import ScoringEngine

app = FastAPI(title="Credit Risk & Pricing Engine", version="1.0.0",
              description="Scores a personal-loan application, values it and recommends a risk-based rate.")


class Application(BaseModel):
    loan_amnt: float = Field(..., gt=0, le=40000, description="Requested amount (USD)")
    term_months: Literal[36, 60] = 36
    annual_inc: float = Field(..., gt=0)
    fico: float = Field(..., ge=300, le=850, description="Credit score")
    dti: float | None = Field(None, ge=0, le=100, description="Monthly debt payments / monthly income, %")
    acc_open_past_24mths: float | None = Field(None, ge=0)
    inq_last_6mths: float | None = Field(None, ge=0)
    total_rev_hi_lim: float | None = Field(None, ge=0)
    mort_acc: float | None = Field(None, ge=0)
    percent_bc_gt_75: float | None = Field(None, ge=0, le=100)
    revol_util: float | None = Field(None, ge=0, le=200)
    verification_status: Literal["Not Verified", "Source Verified", "Verified"] | None = None
    home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"] | None = None

    model_config = {"json_schema_extra": {"example": {
        "loan_amnt": 15000, "term_months": 36, "annual_inc": 65000, "fico": 692, "dti": 18.5,
        "acc_open_past_24mths": 4, "inq_last_6mths": 1, "total_rev_hi_lim": 30000, "mort_acc": 1,
        "percent_bc_gt_75": 50, "revol_util": 55, "verification_status": "Source Verified",
        "home_ownership": "MORTGAGE"}}}


@lru_cache(maxsize=1)
def engine() -> ScoringEngine:
    return ScoringEngine()


@app.get("/health")
def health() -> dict:
    e = engine()
    return {"status": "ok", "scorecard_variables": len(e.vars)}


@app.post("/score")
def score(app_in: Application) -> dict:
    return asdict(engine().decide(app_in.model_dump()))
