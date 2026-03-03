"""
Validation Rules — Input Sanitisation & Financial Guardrails
=============================================================
Every constraint is financially motivated and documented.  The module is
completely stateless: each function takes inputs and returns a list of
warning / error dicts.  Consumers decide what to do with them.

Warning Levels
--------------
  "error"   – Value is impossible or would crash the model.  Block submission.
  "warning" – Value is financially imprudent or unusual.  Allow but flag.
  "info"    – Contextual observation that adds colour to the result.
"""

from __future__ import annotations
from typing import Dict, List

# ═══════════════════════════════════════════════════════════════════════
# BORROWER INPUT VALIDATION
# ═══════════════════════════════════════════════════════════════════════

# Financially reasoned bounds:
#   Income  : $0 is technically possible (unemployed) but we need ≥0 to
#             avoid negative loan-to-income ratios.  The US median is ~$60 K;
#             values > $1 M are unusual but exist.
#   Loan    : Minimum booking amount $500 (below this servicing cost exceeds
#             interest).  Max $500 K to stay within consumer lending scope
#             (above that you enter commercial/mortgage territory).
#   Rate    : Legal usury caps vary by state (6–36 %).  We allow 0.1–60 %
#             for modelling flexibility (some payday-adjacent products).
#   DTI     : 0 – 200 %.  Above 100 % the borrower already owes more per
#             month than they earn — possible with existing mortgages.  Above
#             200 % is data-entry error.
#   Employment : 0 – 60 years.  0 = just started; 60 = approaching retirement.
#   Credit history : 0 – 70 years.

BORROWER_BOUNDS: Dict[str, Dict] = {
    "annual_income":       {"min": 0,     "max": 10_000_000, "label": "Annual income"},
    "loan_amount":         {"min": 500,   "max": 500_000,    "label": "Loan amount"},
    "interest_rate":       {"min": 0.1,   "max": 60,         "label": "Interest rate (%)"},
    "dti":                 {"min": 0,     "max": 200,        "label": "DTI (%)"},
    "employment_length":   {"min": 0,     "max": 60,         "label": "Employment length (yrs)"},
    "credit_history_years":{"min": 0,     "max": 70,         "label": "Credit history (yrs)"},
}


def validate_borrower(data: dict) -> List[Dict]:
    """
    Validate a single-borrower input dict.

    Returns
    -------
    list of  {"level": "error"|"warning"|"info", "field": str, "msg": str}
    """
    issues: List[Dict] = []

    def _err(field, msg):
        issues.append({"level": "error", "field": field, "msg": msg})

    def _warn(field, msg):
        issues.append({"level": "warning", "field": field, "msg": msg})

    def _info(field, msg):
        issues.append({"level": "info", "field": field, "msg": msg})

    # ── Hard bounds ──
    for field, spec in BORROWER_BOUNDS.items():
        val = data.get(field)
        if val is None:
            continue  # optional fields handled elsewhere
        try:
            val = float(val)
        except (TypeError, ValueError):
            _err(field, f"{spec['label']} must be a number.")
            continue
        if val < spec["min"]:
            _err(field, f"{spec['label']} cannot be below {spec['min']}.")
        if val > spec["max"]:
            _err(field, f"{spec['label']} cannot exceed {spec['max']:,}.")

    # ── Risk-aware warnings ──
    dti = _safe_float(data.get("dti"))
    income = _safe_float(data.get("annual_income"))
    loan = _safe_float(data.get("loan_amount"))
    emp = _safe_float(data.get("employment_length"))
    rate = _safe_float(data.get("interest_rate"))
    credit_yrs = _safe_float(data.get("credit_history_years"))

    if dti is not None and dti > 45:
        # 45 % is the Qualified Mortgage (QM) DTI cap under CFPB rules.
        # Borrowers above this are outside the QM safe harbour.
        _warn("dti", "High DTI increases probability of default (above QM safe-harbour limit of 45 %).")
    elif dti is not None and dti > 35:
        _info("dti", "DTI above 35 % — approaching elevated risk zone.")

    if income is not None and loan is not None and income > 0 and loan > 5 * income:
        # A loan > 5× annual income implies >5-year payback at 100 % of income.
        # This is extreme leverage for unsecured consumer credit.
        _warn("loan_amount", "Loan exceeds 5× annual income — high leverage risk.")
    elif income is not None and loan is not None and income > 0 and loan > 3 * income:
        _info("loan_amount", "Loan-to-income ratio above 3× — monitor closely.")

    if emp is not None and emp < 1:
        # < 1 year at current job → unstable income signal.
        _warn("employment_length", "Employment < 1 year — income instability warning.")

    if rate is not None and rate > 25:
        _warn("interest_rate", "Interest rate > 25 % — deep subprime pricing territory.")

    if credit_yrs is not None and credit_yrs < 2:
        _warn("credit_history_years", "Credit history < 2 years — thin credit file.")

    return issues


# ═══════════════════════════════════════════════════════════════════════
# PORTFOLIO INPUT VALIDATION
# ═══════════════════════════════════════════════════════════════════════

PORTFOLIO_BOUNDS: Dict[str, Dict] = {
    "portfolio_size":   {"min": 100_000, "max": 100_000_000, "label": "Portfolio size ($)"},
    "profit_per_loan":  {"min": -10_000, "max": 100_000,     "label": "Profit per loan ($)"},
    "lgd":              {"min": 0,       "max": 1.0,         "label": "Loss Given Default"},
    "threshold":        {"min": 0.01,    "max": 0.99,        "label": "Approval threshold"},
    "stress_multiplier":{"min": 1.0,     "max": 2.0,         "label": "Stress multiplier"},
}


def validate_portfolio(params: dict) -> List[Dict]:
    """
    Validate portfolio-level simulation parameters.

    Returns list of issues (same schema as validate_borrower).
    """
    issues: List[Dict] = []

    def _err(field, msg):
        issues.append({"level": "error", "field": field, "msg": msg})

    def _warn(field, msg):
        issues.append({"level": "warning", "field": field, "msg": msg})

    def _info(field, msg):
        issues.append({"level": "info", "field": field, "msg": msg})

    # ── Hard bounds ──
    for field, spec in PORTFOLIO_BOUNDS.items():
        val = params.get(field)
        if val is None:
            continue
        try:
            val = float(val)
        except (TypeError, ValueError):
            _err(field, f"{spec['label']} must be a number.")
            continue
        if val < spec["min"]:
            _err(field, f"{spec['label']} cannot be below {spec['min']}.")
        if val > spec["max"]:
            _err(field, f"{spec['label']} cannot exceed {spec['max']}.")

    # ── Financial sanity ──
    threshold = _safe_float(params.get("threshold"))
    lgd = _safe_float(params.get("lgd"))
    profit = _safe_float(params.get("profit_per_loan"))
    stress = _safe_float(params.get("stress_multiplier"))

    if threshold is not None and threshold < 0.03:
        # Approving only borrowers with PD < 1-3 % is extremely conservative.
        # Almost no one qualifies → near-zero originations.
        _warn("threshold", "Extremely conservative — very few loans will be approved.")

    if lgd is not None and lgd > 1.0:
        _err("lgd", "LGD above 100 % is impossible — recovery cannot be negative.")

    if profit is not None and profit < 0:
        _warn("profit_per_loan", "Negative profit per loan — irrational assumption (lending at a guaranteed loss).")

    if stress is not None and stress > 1.5:
        _warn("stress_multiplier", "Stress > 1.5× approximates a severe downturn (2008-level).")

    return issues


# ═══════════════════════════════════════════════════════════════════════
# PORTFOLIO RESULT GUARDRAILS  (computed dynamically from outputs)
# ═══════════════════════════════════════════════════════════════════════

def portfolio_guardrails(
    portfolio_size: float,
    base_loss: float,
    base_profit: float,
    stressed_loss: float,
    stressed_profit: float,
) -> List[Dict]:
    """
    Examine portfolio simulation *results* and return dynamic warnings.

    These are NOT hardcoded outcome checks — they depend on the user's own
    inputs flowing through the simulation engine.
    """
    issues: List[Dict] = []

    def _warn(msg):
        issues.append({"level": "warning", "field": "portfolio", "msg": msg})

    def _err(msg):
        issues.append({"level": "error", "field": "portfolio", "msg": msg})

    # Risk-exposure: loss > 20 % of capital → imprudent concentration
    if portfolio_size > 0 and base_loss / portfolio_size > 0.20:
        _err(
            f"Portfolio risk exceeds prudent capital buffer — "
            f"expected loss is {base_loss / portfolio_size:.1%} of capital."
        )
    elif portfolio_size > 0 and base_loss / portfolio_size > 0.10:
        _warn(
            f"Expected loss is {base_loss / portfolio_size:.1%} of capital — monitor closely."
        )

    # Profitability: base case unprofitable
    if base_profit < 0:
        _warn("Base-case portfolio is unprofitable — consider tightening the approval cutoff.")

    # Stress failure: stressed loss exceeds total income
    if stressed_loss > 0 and stressed_profit < 0 and base_profit >= 0:
        _warn(
            "Portfolio vulnerable to mild economic downturn — "
            "stressed losses exceed interest income."
        )

    # Extreme stress: even base income can't cover base losses
    if base_profit < 0 and stressed_profit < 0:
        _err("Portfolio is unprofitable in both base and stress scenarios.")

    return issues


# ═══════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════

def _safe_float(val) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None
