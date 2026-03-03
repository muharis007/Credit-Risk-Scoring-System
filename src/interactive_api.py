"""
Interactive API: Unified server for Credit Risk Scoring System
================================================================
Serves both the static dashboard and the new interactive simulation
endpoints.  Replaces the two-server setup (FastAPI on 8000 + HTTP on 9000)
with a single uvicorn process on port 8000.

Endpoints
---------
  Static / dashboard:
    GET  /                       → redirect to dashboard
    GET  /dashboard/{file}       → serve dashboard static files
    GET  /api/data               → serve pre-computed dashboard data.json

  Interactive (new):
    POST /api/borrower/predict   → single-borrower prediction with validation
    POST /api/portfolio/simulate → portfolio simulation with user params
    POST /api/sensitivity/sweep  → DTI or interest rate sweep
    POST /api/stress/compare     → base vs stressed comparison
    POST /api/stress/sweep       → multi-scenario stress sensitivity
    GET  /api/demo/model-info    → Demo Mode model metadata (ROC, CM, FI)
    GET  /api/health             → health check
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

# Ensure project root on sys.path
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import model_logic
from src.validation_rules import validate_borrower, validate_portfolio
from src.stress_testing import compare_base_vs_stress, stress_sweep, run_portfolio

# ═══════════════════════════════════════════════════════════════════════
# Pydantic schemas
# ═══════════════════════════════════════════════════════════════════════

class BorrowerInput(BaseModel):
    """All fields the model needs.  Loose bounds: validation_rules adds warnings."""
    loan_amount: float = Field(15000, description="Loan amount ($)")
    interest_rate: float = Field(12.5, description="Interest rate (%)")
    annual_income: float = Field(65000, description="Annual income ($)")
    dti: float = Field(15.0, description="Debt-to-income ratio (%)")
    employment_length: Optional[float] = Field(5.0, description="Years employed")
    credit_history_years: float = Field(10.0, description="Credit history (yrs)")
    home_ownership: str = Field("MORTGAGE", description="RENT, OWN, or MORTGAGE")
    purpose: str = Field("debt_consolidation", description="Loan purpose")
    open_accounts: int = Field(8, description="Open credit accounts")
    total_credit_limit: float = Field(45000, description="Total credit limit ($)")
    revol_utilization: Optional[float] = Field(35.0, description="Revolving utilisation (%)")
    inquiries_last_6mo: int = Field(1, description="Hard inquiries (6 mo)")
    delinquencies_2yr: int = Field(0, description="Delinquencies (2 yr)")
    months_since_delinq: Optional[float] = Field(None, description="Months since last delinquency")
    pub_record: int = Field(0, description="Public records")
    # Optional override threshold
    threshold: Optional[float] = Field(None, description="Custom threshold (overrides model default)")


class PortfolioInput(BaseModel):
    portfolio_size: float = Field(10_000_000, description="Portfolio size ($)")
    avg_loan: float = Field(15_000, description="Average loan size ($)")
    interest_rate: float = Field(0.08, description="Net interest margin (decimal)")
    lgd: float = Field(0.75, description="Loss Given Default (0-1)")
    threshold: float = Field(0.20, description="Approval threshold (PD cutoff)")
    stress_multiplier: float = Field(1.20, description="Stress multiplier (1.0 = no stress)")


class SensitivityInput(BaseModel):
    """Sweep one borrower field across a range."""
    base_borrower: BorrowerInput
    field: str = Field("dti", description="Field to sweep (dti, interest_rate, etc.)")
    min_val: float = Field(0, description="Sweep start")
    max_val: float = Field(60, description="Sweep end")
    steps: int = Field(25, description="Number of points")
    portfolio_size: float = Field(10_000_000)
    avg_loan: float = Field(15_000)
    lgd: float = Field(0.75)


# ═══════════════════════════════════════════════════════════════════════
# App setup
# ═══════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="Credit Risk Scoring: Interactive System",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DASHBOARD_DIR = ROOT / "dashboard"
DATA_JSON: str = ""


@app.on_event("startup")
async def startup():
    global DATA_JSON
    model_logic.init()
    print("[api] Model loaded ✓")
    data_path = DASHBOARD_DIR / "data.json"
    if data_path.exists():
        DATA_JSON = data_path.read_text()
        print(f"[api] Dashboard data loaded ({len(DATA_JSON)//1024} KB)")


# ═══════════════════════════════════════════════════════════════════════
# Static / Dashboard routes
# ═══════════════════════════════════════════════════════════════════════

@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse("/dashboard/")


@app.get("/dashboard/", include_in_schema=False)
@app.get("/dashboard/{filepath:path}", include_in_schema=False)
async def serve_dashboard(filepath: str = "index.html"):
    if not filepath or filepath.endswith("/"):
        filepath = "index.html"
    fpath = DASHBOARD_DIR / filepath
    if fpath.exists() and fpath.is_file():
        return FileResponse(fpath)
    return HTMLResponse("<h1>404</h1>", status_code=404)


@app.get("/api/data")
async def dashboard_data():
    """Serve pre-computed pipeline data for the static dashboard charts."""
    if not DATA_JSON:
        raise HTTPException(503, "No dashboard data available")
    return JSONResponse(json.loads(DATA_JSON))


# ═══════════════════════════════════════════════════════════════════════
# Interactive Endpoints
# ═══════════════════════════════════════════════════════════════════════

@app.post("/api/borrower/predict")
async def borrower_predict(inp: BorrowerInput):
    """
    Predict default probability for a single borrower.
    Returns prediction + validation warnings.
    """
    data = inp.model_dump(exclude={"threshold"})

    # Validation
    issues = validate_borrower(data)
    errors = [i for i in issues if i["level"] == "error"]
    if errors:
        return JSONResponse(
            {"prediction": None, "validation": issues},
            status_code=422,
        )

    # Prediction
    threshold = inp.threshold or model_logic.get_threshold()
    try:
        result = model_logic.predict_borrower_at_threshold(data, threshold)
    except Exception as e:
        raise HTTPException(500, f"Prediction failed: {e}")

    return {
        "prediction": result,
        "validation": issues,
        "threshold_used": round(threshold, 4),
    }


@app.post("/api/portfolio/simulate")
async def portfolio_simulate(inp: PortfolioInput):
    """
    Run portfolio simulation with stress comparison.
    Returns base case, stressed case, deltas, and dynamic warnings.
    """
    # Validation
    params = inp.model_dump()
    issues = validate_portfolio(params)
    errors = [i for i in issues if i["level"] == "error"]
    if errors:
        return JSONResponse(
            {"result": None, "validation": issues},
            status_code=422,
        )

    probs, _ = model_logic.get_test_probabilities()

    result = compare_base_vs_stress(
        default_probs=probs,
        threshold=inp.threshold,
        stress_multiplier=inp.stress_multiplier,
        portfolio_size=inp.portfolio_size,
        avg_loan=inp.avg_loan,
        interest_rate=inp.interest_rate,
        lgd=inp.lgd,
    )
    if "error" in result:
        raise HTTPException(400, result["error"])

    return {"result": result, "validation": issues}


@app.post("/api/sensitivity/sweep")
async def sensitivity_sweep_endpoint(inp: SensitivityInput):
    """Sweep one borrower field and return PD + P&L at each point."""
    base_data = inp.base_borrower.model_dump(exclude={"threshold"})
    step_size = (inp.max_val - inp.min_val) / max(inp.steps - 1, 1)
    values = [round(inp.min_val + i * step_size, 2) for i in range(inp.steps)]

    threshold = inp.base_borrower.threshold or model_logic.get_threshold()
    results = model_logic.sensitivity_sweep(
        base_data=base_data,
        field=inp.field,
        values=values,
        threshold=threshold,
        portfolio_size=inp.portfolio_size,
        profit_per_loan=2000,
        lgd=inp.lgd,
        avg_loan=inp.avg_loan,
    )
    return {"field": inp.field, "values": values, "results": results}


@app.post("/api/stress/compare")
async def stress_compare(inp: PortfolioInput):
    """Base vs Stressed comparison: same as portfolio/simulate."""
    probs, _ = model_logic.get_test_probabilities()
    result = compare_base_vs_stress(
        default_probs=probs,
        threshold=inp.threshold,
        stress_multiplier=inp.stress_multiplier,
        portfolio_size=inp.portfolio_size,
        avg_loan=inp.avg_loan,
        interest_rate=inp.interest_rate,
        lgd=inp.lgd,
    )
    if "error" in result:
        raise HTTPException(400, result["error"])
    return result


@app.post("/api/stress/sweep")
async def stress_sweep_endpoint(inp: PortfolioInput):
    """Sweep across stress multipliers 1.0 to 2.0."""
    probs, _ = model_logic.get_test_probabilities()
    results = stress_sweep(
        default_probs=probs,
        threshold=inp.threshold,
        portfolio_size=inp.portfolio_size,
        avg_loan=inp.avg_loan,
        interest_rate=inp.interest_rate,
        lgd=inp.lgd,
    )
    return {"sweep": results}


@app.get("/api/demo/model-info")
async def demo_model_info():
    """Return model metadata for Demo Mode panel."""
    try:
        info = model_logic.demo_model_info()
        return info
    except Exception as e:
        raise HTTPException(500, f"Demo info failed: {e}")


@app.get("/api/health")
async def health():
    return {
        "status": "healthy" if model_logic.is_ready() else "not_ready",
        "model_loaded": model_logic.is_ready(),
        "threshold": model_logic.get_threshold(),
    }


# ═══════════════════════════════════════════════════════════════════════
# Runner
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.interactive_api:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
