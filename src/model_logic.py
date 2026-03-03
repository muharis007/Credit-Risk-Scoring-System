"""
Model Logic: Borrower-Level Prediction Engine
================================================
Encapsulates the trained XGBoost model and preparator into a clean inference
API.  Every public method returns plain-Python types (no numpy/pandas) so the
outputs can be serialised directly to JSON by FastAPI.

Risk-Tier Thresholds  (economically motivated)
-----------------------------------------------
  <  5 %  → LOW         Typical prime consumer; expected loss < profit margin.
  5 to 15 %  → MODERATE    Near-prime; still profitable at scale but needs monitoring.
  15 to 30 % → HIGH        Subprime territory; marginal profitability, high provisioning.
  > 30 %  → VERY HIGH   Deep subprime / distressed; likely unprofitable even with
                         risk-based pricing.  Regulatory scrutiny is elevated here.
"""

from __future__ import annotations

import os
import math
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ── Globals (loaded once at module import or via init()) ────────────────
_MODEL = None
_PREPARATOR = None
_THRESHOLD: float = 0.20


def init(
    model_path: str = "models/advanced_xgboost.joblib",
    preparator_path: str = "models/preparator.joblib",
    threshold_path: str = "models/optimal_threshold.joblib",
) -> None:
    """Load model artefacts into module-level singletons."""
    global _MODEL, _PREPARATOR, _THRESHOLD
    _MODEL = joblib.load(model_path)
    _PREPARATOR = joblib.load(preparator_path)
    try:
        _THRESHOLD = float(joblib.load(threshold_path))
    except FileNotFoundError:
        pass  # keep default


def is_ready() -> bool:
    return _MODEL is not None and _PREPARATOR is not None


def get_threshold() -> float:
    return _THRESHOLD


# ── Single-borrower prediction ─────────────────────────────────────────

def predict_borrower(data: dict) -> Dict:
    """
    Run a single borrower through the trained pipeline.

    Parameters
    ----------
    data : dict
        Raw borrower fields (same keys the API accepts).

    Returns
    -------
    dict  with keys:
        probability  - float  P(default)
        decision     - str    APPROVE | REJECT
        risk_tier    - str    LOW | MODERATE | HIGH | VERY_HIGH
        risk_factors - list[str]  human-readable warnings
    """
    if not is_ready():
        raise RuntimeError("Model not loaded. Call model_logic.init() first.")

    X = _PREPARATOR.transform_single(data)
    prob = float(_MODEL.predict_proba(X)[:, 1][0])

    # Clamp to [0, 1] for safety (XGBoost can occasionally produce ε outside)
    prob = max(0.0, min(1.0, prob))

    return {
        "probability": round(prob, 6),
        "decision": "APPROVE" if prob < _THRESHOLD else "REJECT",
        "risk_tier": _risk_tier(prob),
        "risk_factors": _risk_factors(data),
    }


def predict_borrower_at_threshold(data: dict, threshold: float) -> Dict:
    """Same as predict_borrower but with a caller-specified threshold."""
    result = predict_borrower(data)
    result["decision"] = "APPROVE" if result["probability"] < threshold else "REJECT"
    return result


# ── Sensitivity sweep ──────────────────────────────────────────────────

def sensitivity_sweep(
    base_data: dict,
    field: str,
    values: list,
    threshold: float | None = None,
    portfolio_size: float = 10_000_000,
    profit_per_loan: float = 2_000,
    lgd: float = 0.75,
    avg_loan: float = 15_000,
) -> List[Dict]:
    """
    Sweep one borrower field across *values* and return predicted PD + rough
    portfolio profit at each point.

    The "portfolio profit" here is an approximation: we assume a homogeneous
    book where every borrower looks like the base borrower except for the
    swept field.
    """
    if threshold is None:
        threshold = _THRESHOLD
    results = []
    n_loans = int(portfolio_size / avg_loan) if avg_loan > 0 else 0
    for v in values:
        row = {**base_data, field: v}
        try:
            pred = predict_borrower(row)
            pd_val = pred["probability"]
            # Simple portfolio P&L for a uniform book
            approved = 1 if pd_val < threshold else 0
            if approved and n_loans > 0:
                exp_good = n_loans * (1 - pd_val)
                exp_def = n_loans * pd_val
                profit = exp_good * profit_per_loan - exp_def * avg_loan * lgd
            else:
                profit = 0.0
            results.append({
                "value": v,
                "pd": round(pd_val, 6),
                "decision": pred["decision"],
                "tier": pred["risk_tier"],
                "portfolio_profit": round(profit, 2),
            })
        except Exception:
            results.append({"value": v, "pd": None, "decision": "ERROR",
                            "tier": "ERROR", "portfolio_profit": 0})
    return results


# ── Batch prediction on the test set (used for portfolio sim) ──────────

def get_test_probabilities() -> Tuple[np.ndarray, np.ndarray]:
    """
    Reconstruct X_test / y_test from the saved dataset + preparator so we
    can run portfolio-level simulations with real model scores.
    """
    df = pd.read_csv("data/raw/credit_risk.csv")
    from src.preparation import DataPreparator
    prep = DataPreparator(test_size=0.2, seed=42)
    _, X_test, _, y_test, _ = prep.prepare(df)
    probs = _MODEL.predict_proba(X_test)[:, 1]
    return probs, y_test.values


# ── Demo-mode model info ───────────────────────────────────────────────

def demo_model_info() -> Dict:
    """Return model metadata for the Demo-Mode panel."""
    from sklearn.metrics import roc_auc_score, confusion_matrix
    probs, y_true = get_test_probabilities()
    y_pred = (probs >= _THRESHOLD).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    auc = roc_auc_score(y_true, probs)

    # Calibration score (Brier)
    brier = float(np.mean((probs - y_true) ** 2))

    # Feature importance
    importances = _MODEL.feature_importances_
    feat_names = _PREPARATOR.feature_cols
    fi = sorted(
        [{"feature": f, "importance": round(float(v), 4)}
         for f, v in zip(feat_names, importances)],
        key=lambda x: x["importance"], reverse=True,
    )

    return {
        "roc_auc": round(auc, 4),
        "brier_score": round(brier, 4),
        "confusion_matrix": {
            "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
        },
        "threshold": round(_THRESHOLD, 4),
        "n_test": int(len(y_true)),
        "feature_importance": fi[:16],
    }


# ── Internal helpers ───────────────────────────────────────────────────

def _risk_tier(prob: float) -> str:
    if prob < 0.05:
        return "LOW"
    if prob < 0.15:
        return "MODERATE"
    if prob < 0.30:
        return "HIGH"
    return "VERY_HIGH"


def _risk_factors(data: dict) -> List[str]:
    """Generate human-readable risk factors from raw borrower data."""
    factors: List[str] = []
    dti = data.get("dti", 0) or 0
    income = data.get("annual_income", 1) or 1
    loan = data.get("loan_amount", 0) or 0
    emp = data.get("employment_length")
    rate = data.get("interest_rate", 0) or 0
    revol = data.get("revol_utilization")
    inquiries = data.get("inquiries_last_6mo", 0) or 0
    delinq = data.get("delinquencies_2yr", 0) or 0
    pub = data.get("pub_record", 0) or 0
    credit_yrs = data.get("credit_history_years", 99) or 99

    if dti > 45:
        factors.append("High DTI increases probability of default")
    elif dti > 25:
        factors.append("Elevated debt-to-income ratio")
    if loan > 5 * income:
        factors.append("Loan exceeds 5× annual income: high leverage")
    elif loan > 3 * income:
        factors.append("Loan-to-income ratio is elevated")
    if emp is not None and emp < 1:
        factors.append("Employment < 1 year: income instability risk")
    if rate > 18:
        factors.append("High interest rate (elevated risk pricing)")
    if revol is not None and revol > 60:
        factors.append("High revolving credit utilisation")
    if inquiries > 3:
        factors.append("Multiple recent credit inquiries")
    if delinq > 0:
        factors.append("Recent delinquency history")
    if pub > 0:
        factors.append("Negative public records on file")
    if credit_yrs < 3:
        factors.append("Thin credit file (< 3 years history)")
    if not factors:
        factors.append("No significant risk factors identified")
    return factors[:6]
