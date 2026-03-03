"""
STEP 8 - Deployment Layer: FastAPI
====================================
Production-ready API for real-time credit risk prediction.

How This Integrates Into a Real Lending Platform
-------------------------------------------------
1. **Loan Origination System (LOS)** collects borrower application data.
2. LOS calls POST /predict with borrower JSON payload.
3. This service returns:
   - Predicted default probability (PD)
   - Binary decision (approve/reject) based on optimized threshold
   - Risk tier classification
   - Top contributing factors (for adverse action notices)
4. LOS uses the response to:
   - Auto-approve low-risk applicants
   - Route borderline cases to manual underwriting
   - Generate adverse action notices for rejections
5. All predictions are logged for model monitoring and regulatory audits.

In production, this would also include:
- Authentication (API keys / OAuth2)
- Rate limiting
- Input validation against known data distributions
- Model versioning (A/B testing between champion/challenger)
- Prediction logging to a data warehouse
- Monitoring for data drift and model degradation
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List, Dict

# ── Pydantic Schemas ────────────────────────────────────────────────────

class BorrowerInput(BaseModel):
    """Input schema representing a loan application."""
    loan_amount: float = Field(..., ge=1000, le=100000, description="Loan amount in USD")
    interest_rate: float = Field(..., ge=1.0, le=35.0, description="Interest rate (%)")
    annual_income: float = Field(..., ge=10000, description="Annual income in USD")
    dti: float = Field(..., ge=0.0, le=60.0, description="Debt-to-income ratio (%)")
    employment_length: Optional[float] = Field(None, ge=0, le=50, description="Years employed")
    credit_history_years: float = Field(..., ge=0, le=60, description="Years of credit history")
    home_ownership: str = Field(..., description="RENT, OWN, or MORTGAGE")
    purpose: str = Field(..., description="Loan purpose")
    open_accounts: int = Field(..., ge=0, le=50, description="Number of open credit accounts")
    total_credit_limit: float = Field(..., ge=0, description="Total credit limit in USD")
    revol_utilization: Optional[float] = Field(None, ge=0, le=100, description="Revolving utilization (%)")
    inquiries_last_6mo: int = Field(..., ge=0, le=15, description="Hard inquiries in last 6 months")
    delinquencies_2yr: int = Field(..., ge=0, le=15, description="Delinquencies in last 2 years")
    months_since_delinq: Optional[float] = Field(None, ge=0, description="Months since last delinquency")
    pub_record: int = Field(..., ge=0, le=10, description="Number of public records")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "loan_amount": 15000,
                    "interest_rate": 12.5,
                    "annual_income": 65000,
                    "dti": 15.0,
                    "employment_length": 5,
                    "credit_history_years": 10,
                    "home_ownership": "MORTGAGE",
                    "purpose": "debt_consolidation",
                    "open_accounts": 8,
                    "total_credit_limit": 45000,
                    "revol_utilization": 35.0,
                    "inquiries_last_6mo": 1,
                    "delinquencies_2yr": 0,
                    "months_since_delinq": None,
                    "pub_record": 0,
                }
            ]
        }
    }


class PredictionOutput(BaseModel):
    """Output schema for credit risk prediction."""
    default_probability: float = Field(..., description="Predicted probability of default (0-1)")
    decision: str = Field(..., description="APPROVE or REJECT")
    risk_tier: str = Field(..., description="LOW / MEDIUM / HIGH / VERY_HIGH")
    threshold_used: float = Field(..., description="Decision threshold applied")
    top_risk_factors: List[str] = Field(..., description="Top factors driving the prediction")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    threshold: float


# ── Application Setup ──────────────────────────────────────────────────

app = FastAPI(
    title="Credit Risk Scoring API",
    description=(
        "Real-time credit risk assessment for consumer lending. "
        "Returns default probability, approve/reject decision, and risk factors."
    ),
    version="1.0.0",
)

# Global model & preprocessor references (loaded at startup)
MODEL = None
PREPARATOR = None
THRESHOLD = 0.20  # Default; overridden by loaded config


def get_risk_tier(prob: float) -> str:
    """Classify borrower into risk tiers."""
    if prob < 0.05:
        return "LOW"
    elif prob < 0.15:
        return "MEDIUM"
    elif prob < 0.30:
        return "HIGH"
    else:
        return "VERY_HIGH"


def get_risk_factors(data: dict) -> List[str]:
    """
    Generate human-readable risk factors from borrower data.
    In production, this would use SHAP values for the specific prediction.
    """
    factors = []
    if data.get("dti", 0) > 25:
        factors.append("High debt-to-income ratio")
    if data.get("delinquencies_2yr", 0) > 0:
        factors.append("Recent delinquency history")
    if data.get("interest_rate", 0) > 18:
        factors.append("High interest rate (elevated risk pricing)")
    if data.get("revol_utilization") and data["revol_utilization"] > 60:
        factors.append("High revolving credit utilization")
    if data.get("inquiries_last_6mo", 0) > 3:
        factors.append("Multiple recent credit inquiries")
    if data.get("pub_record", 0) > 0:
        factors.append("Public records on file")
    if data.get("credit_history_years", 99) < 5:
        factors.append("Short credit history")
    if data.get("employment_length") and data["employment_length"] < 2:
        factors.append("Short employment tenure")
    if not factors:
        factors.append("No significant risk factors identified")
    return factors[:5]  # Top 5


# ── Startup Event ──────────────────────────────────────────────────────

@app.on_event("startup")
async def load_model():
    """Load model and preprocessor at startup."""
    global MODEL, PREPARATOR, THRESHOLD

    model_path = os.environ.get("MODEL_PATH", "models/advanced_xgboost.joblib")
    prep_path = os.environ.get("PREPARATOR_PATH", "models/preparator.joblib")
    threshold_path = os.environ.get("THRESHOLD_PATH", "models/optimal_threshold.joblib")

    try:
        MODEL = joblib.load(model_path)
        print(f"[api] Model loaded from {model_path}")
    except FileNotFoundError:
        print(f"[api] WARNING: Model not found at {model_path}. Run pipeline first.")

    try:
        PREPARATOR = joblib.load(prep_path)
        print(f"[api] Preparator loaded from {prep_path}")
    except FileNotFoundError:
        print(f"[api] WARNING: Preparator not found at {prep_path}. Run pipeline first.")

    try:
        THRESHOLD = joblib.load(threshold_path)
        print(f"[api] Threshold loaded: {THRESHOLD:.3f}")
    except FileNotFoundError:
        print(f"[api] WARNING: Using default threshold {THRESHOLD}")


# ── Endpoints ──────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if MODEL is not None else "model_not_loaded",
        model_loaded=MODEL is not None,
        threshold=THRESHOLD,
    )


@app.post("/predict", response_model=PredictionOutput)
async def predict(borrower: BorrowerInput):
    """
    Predict credit risk for a loan application.

    Returns default probability, approve/reject decision, risk tier,
    and top risk factors.
    """
    if MODEL is None or PREPARATOR is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run the training pipeline first.",
        )

    # Convert to dict for preprocessing
    data = borrower.model_dump()

    try:
        # Transform through the same pipeline used in training
        X = PREPARATOR.transform_single(data)
        prob = float(MODEL.predict_proba(X)[:, 1][0])
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Prediction error: {str(e)}")

    decision = "APPROVE" if prob < THRESHOLD else "REJECT"
    risk_tier = get_risk_tier(prob)
    risk_factors = get_risk_factors(data)

    return PredictionOutput(
        default_probability=round(prob, 4),
        decision=decision,
        risk_tier=risk_tier,
        threshold_used=THRESHOLD,
        top_risk_factors=risk_factors,
    )


@app.post("/predict/batch", response_model=List[PredictionOutput])
async def predict_batch(borrowers: List[BorrowerInput]):
    """Batch prediction for multiple loan applications."""
    if MODEL is None or PREPARATOR is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    results = []
    for borrower in borrowers:
        data = borrower.model_dump()
        try:
            X = PREPARATOR.transform_single(data)
            prob = float(MODEL.predict_proba(X)[:, 1][0])
            decision = "APPROVE" if prob < THRESHOLD else "REJECT"
            results.append(PredictionOutput(
                default_probability=round(prob, 4),
                decision=decision,
                risk_tier=get_risk_tier(prob),
                threshold_used=THRESHOLD,
                top_risk_factors=get_risk_factors(data),
            ))
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Error processing borrower: {e}")

    return results
