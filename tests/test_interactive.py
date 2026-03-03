"""
Unit Tests — validation, threshold logic, stress testing, edge cases
=====================================================================
Run with:  python3 -m pytest tests/test_interactive.py -v
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.validation_rules import validate_borrower, validate_portfolio, portfolio_guardrails
from src import model_logic
from src.stress_testing import compare_base_vs_stress, stress_sweep


# ═══════════════════════════════════════════════════════════
# FIXTURES
# ═══════════════════════════════════════════════════════════

@pytest.fixture(scope="module", autouse=True)
def load_model():
    model_logic.init()


SAFE_BORROWER = {
    "loan_amount": 15000, "interest_rate": 12.5, "annual_income": 65000,
    "dti": 15.0, "employment_length": 5, "credit_history_years": 10,
    "home_ownership": "MORTGAGE", "purpose": "debt_consolidation",
    "open_accounts": 8, "total_credit_limit": 45000, "revol_utilization": 35.0,
    "inquiries_last_6mo": 1, "delinquencies_2yr": 0,
    "months_since_delinq": None, "pub_record": 0,
}

RISKY_BORROWER = {
    "loan_amount": 150000, "interest_rate": 28, "annual_income": 20000,
    "dti": 90, "employment_length": 0.5, "credit_history_years": 1,
    "home_ownership": "RENT", "purpose": "other",
    "open_accounts": 2, "total_credit_limit": 5000, "revol_utilization": 85,
    "inquiries_last_6mo": 5, "delinquencies_2yr": 3,
    "months_since_delinq": None, "pub_record": 1,
}


# ═══════════════════════════════════════════════════════════
# VALIDATION RULES
# ═══════════════════════════════════════════════════════════

class TestBorrowerValidation:
    def test_safe_borrower_no_errors(self):
        issues = validate_borrower(SAFE_BORROWER)
        errors = [i for i in issues if i["level"] == "error"]
        assert len(errors) == 0

    def test_high_dti_warning(self):
        issues = validate_borrower({"dti": 50})
        msgs = [i["msg"] for i in issues if i["level"] == "warning"]
        assert any("DTI" in m for m in msgs)

    def test_extreme_leverage_warning(self):
        issues = validate_borrower({"loan_amount": 400000, "annual_income": 50000})
        msgs = [i["msg"] for i in issues if i["level"] == "warning"]
        assert any("5×" in m for m in msgs)

    def test_short_employment_warning(self):
        issues = validate_borrower({"employment_length": 0.3})
        msgs = [i["msg"] for i in issues if i["level"] == "warning"]
        assert any("Employment" in m for m in msgs)

    def test_thin_credit_warning(self):
        issues = validate_borrower({"credit_history_years": 1})
        msgs = [i["msg"] for i in issues if i["level"] == "warning"]
        assert any("thin" in m.lower() or "credit history" in m.lower() for m in msgs)

    def test_negative_income_error(self):
        issues = validate_borrower({"annual_income": -5000})
        errors = [i for i in issues if i["level"] == "error"]
        assert len(errors) > 0

    def test_invalid_type_error(self):
        issues = validate_borrower({"annual_income": "abc"})
        errors = [i for i in issues if i["level"] == "error"]
        assert len(errors) > 0

    def test_high_rate_warning(self):
        issues = validate_borrower({"interest_rate": 30})
        msgs = [i["msg"] for i in issues if i["level"] == "warning"]
        assert any("25" in m for m in msgs)


class TestPortfolioValidation:
    def test_valid_params_no_errors(self):
        issues = validate_portfolio({"threshold": 0.20, "lgd": 0.75, "stress_multiplier": 1.2})
        errors = [i for i in issues if i["level"] == "error"]
        assert len(errors) == 0

    def test_extreme_threshold_warning(self):
        issues = validate_portfolio({"threshold": 0.01})
        msgs = [i["msg"] for i in issues if i["level"] == "warning"]
        assert any("conservative" in m.lower() for m in msgs)

    def test_negative_profit_warning(self):
        issues = validate_portfolio({"profit_per_loan": -500})
        msgs = [i["msg"] for i in issues if i["level"] == "warning"]
        assert any("Negative" in m for m in msgs)

    def test_severe_stress_warning(self):
        issues = validate_portfolio({"stress_multiplier": 1.6})
        msgs = [i["msg"] for i in issues if i["level"] == "warning"]
        assert any("1.5" in m for m in msgs)


class TestPortfolioGuardrails:
    def test_profitable_base_no_warnings(self):
        warnings = portfolio_guardrails(
            portfolio_size=10_000_000,
            base_loss=500_000,
            base_profit=300_000,
            stressed_loss=700_000,
            stressed_profit=100_000,
        )
        assert len(warnings) == 0

    def test_unprofitable_base_warning(self):
        warnings = portfolio_guardrails(
            portfolio_size=10_000_000,
            base_loss=1_000_000,
            base_profit=-200_000,
            stressed_loss=1_500_000,
            stressed_profit=100_000,
        )
        msgs = [w["msg"] for w in warnings]
        assert any("unprofitable" in m.lower() for m in msgs)

    def test_stress_failure_warning(self):
        warnings = portfolio_guardrails(
            portfolio_size=10_000_000,
            base_loss=600_000,
            base_profit=200_000,
            stressed_loss=1_200_000,
            stressed_profit=-400_000,
        )
        msgs = [w["msg"] for w in warnings]
        assert any("vulnerable" in m.lower() or "downturn" in m.lower() for m in msgs)

    def test_high_loss_ratio_error(self):
        warnings = portfolio_guardrails(
            portfolio_size=10_000_000,
            base_loss=2_500_000,
            base_profit=-1_700_000,
            stressed_loss=3_000_000,
            stressed_profit=-2_200_000,
        )
        errors = [w for w in warnings if w["level"] == "error"]
        assert len(errors) > 0


# ═══════════════════════════════════════════════════════════
# MODEL LOGIC
# ═══════════════════════════════════════════════════════════

class TestModelLogic:
    def test_model_is_ready(self):
        assert model_logic.is_ready()

    def test_predict_returns_required_keys(self):
        result = model_logic.predict_borrower(SAFE_BORROWER)
        assert "probability" in result
        assert "decision" in result
        assert "risk_tier" in result
        assert "risk_factors" in result

    def test_probability_range(self):
        result = model_logic.predict_borrower(SAFE_BORROWER)
        assert 0.0 <= result["probability"] <= 1.0

    def test_risky_borrower_higher_pd(self):
        safe = model_logic.predict_borrower(SAFE_BORROWER)
        risky = model_logic.predict_borrower(RISKY_BORROWER)
        assert risky["probability"] > safe["probability"]

    def test_risky_borrower_has_risk_factors(self):
        result = model_logic.predict_borrower(RISKY_BORROWER)
        assert len(result["risk_factors"]) > 1

    def test_threshold_override(self):
        # With extremely low threshold, even a safe borrower gets rejected
        result = model_logic.predict_borrower_at_threshold(SAFE_BORROWER, threshold=0.01)
        assert result["decision"] == "REJECT"

        # With extremely high threshold, risky borrower gets approved
        result = model_logic.predict_borrower_at_threshold(RISKY_BORROWER, threshold=0.999)
        assert result["decision"] == "APPROVE"

    def test_sensitivity_sweep_dti(self):
        results = model_logic.sensitivity_sweep(SAFE_BORROWER, "dti", [10, 30, 50])
        assert len(results) == 3
        assert all(r["pd"] is not None for r in results)
        # PD should generally increase with increasing DTI
        assert results[-1]["pd"] >= results[0]["pd"]

    def test_demo_model_info(self):
        info = model_logic.demo_model_info()
        assert "roc_auc" in info
        assert "confusion_matrix" in info
        assert "feature_importance" in info
        assert 0.5 < info["roc_auc"] < 1.0  # should be better than random

    def test_get_test_probabilities(self):
        probs, y_true = model_logic.get_test_probabilities()
        assert len(probs) > 100
        assert len(probs) == len(y_true)
        assert 0 <= probs.mean() <= 1


# ═══════════════════════════════════════════════════════════
# STRESS TESTING
# ═══════════════════════════════════════════════════════════

class TestStressTesting:
    @pytest.fixture(scope="class")
    def test_probs(self):
        probs, _ = model_logic.get_test_probabilities()
        return probs

    def test_compare_base_vs_stress(self, test_probs):
        result = compare_base_vs_stress(test_probs, threshold=0.20, stress_multiplier=1.2, n_simulations=500)
        assert "base" in result
        assert "stressed" in result
        assert "delta" in result
        assert "warnings" in result

    def test_stress_increases_loss(self, test_probs):
        result = compare_base_vs_stress(test_probs, threshold=0.20, stress_multiplier=1.3, n_simulations=500)
        assert result["stressed"]["expected_loss"] > result["base"]["expected_loss"]

    def test_stress_increases_default_rate(self, test_probs):
        result = compare_base_vs_stress(test_probs, threshold=0.20, stress_multiplier=1.5, n_simulations=500)
        assert result["stressed"]["default_rate"] > result["base"]["default_rate"]

    def test_stress_sweep_returns_list(self, test_probs):
        results = stress_sweep(test_probs, threshold=0.20, multipliers=[1.0, 1.2, 1.5], n_simulations=200)
        assert len(results) == 3
        assert results[0]["multiplier"] == 1.0
        assert results[-1]["multiplier"] == 1.5

    def test_severe_stress_reduces_profit(self, test_probs):
        results = stress_sweep(test_probs, threshold=0.20, multipliers=[1.0, 2.0], n_simulations=200)
        assert results[-1]["net_return"] < results[0]["net_return"]

    def test_zero_approvals_handled(self, test_probs):
        """Threshold so low that nobody is approved."""
        result = compare_base_vs_stress(test_probs, threshold=0.001, stress_multiplier=1.2, n_simulations=100)
        assert "error" in result

    def test_all_approved(self, test_probs):
        """Threshold so high that everyone is approved."""
        result = compare_base_vs_stress(test_probs, threshold=0.999, stress_multiplier=1.0, n_simulations=200)
        assert "base" in result


# ═══════════════════════════════════════════════════════════
# EDGE CASES
# ═══════════════════════════════════════════════════════════

class TestEdgeCases:
    def test_zero_income_borrower(self):
        data = {**SAFE_BORROWER, "annual_income": 0}
        issues = validate_borrower(data)
        # Should not crash, might warn about leverage
        result = model_logic.predict_borrower(data)
        assert 0 <= result["probability"] <= 1

    def test_extreme_dti_90(self):
        data = {**SAFE_BORROWER, "dti": 90}
        result = model_logic.predict_borrower(data)
        issues = validate_borrower(data)
        assert result["probability"] > 0.3  # should be elevated
        assert any(i["level"] == "warning" for i in issues)

    def test_loan_10x_income(self):
        data = {**SAFE_BORROWER, "loan_amount": 650000}  # 10× income of 65K
        result = model_logic.predict_borrower(data)
        issues = validate_borrower(data)
        assert any("5×" in i["msg"] for i in issues if i["level"] == "warning")

    def test_all_risk_factors_triggered(self):
        result = model_logic.predict_borrower(RISKY_BORROWER)
        # DTI, leverage, employment, rate, revolving, inquiries, delinquency, pub record, thin file
        assert len(result["risk_factors"]) >= 5
