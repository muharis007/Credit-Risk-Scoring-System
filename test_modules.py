"""Quick smoke test for all new modules."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import model_logic
from src.validation_rules import validate_borrower, validate_portfolio, portfolio_guardrails
from src.stress_testing import compare_base_vs_stress, stress_sweep

# Test model_logic
model_logic.init()
print("model_logic.init() OK")
print("threshold:", model_logic.get_threshold())

# Test a borrower prediction
result = model_logic.predict_borrower({
    "loan_amount": 15000, "interest_rate": 12.5, "annual_income": 65000,
    "dti": 15.0, "employment_length": 5, "credit_history_years": 10,
    "home_ownership": "MORTGAGE", "purpose": "debt_consolidation",
    "open_accounts": 8, "total_credit_limit": 45000, "revol_utilization": 35.0,
    "inquiries_last_6mo": 1, "delinquencies_2yr": 0,
    "months_since_delinq": None, "pub_record": 0,
})
print("predict_borrower OK:", result)

# Test validation
issues = validate_borrower({"dti": 90, "loan_amount": 500000, "annual_income": 20000, "employment_length": 0.5})
print("validate_borrower issues:", issues)

# Test portfolio validation
pissues = validate_portfolio({"threshold": 0.01, "lgd": 0.75, "profit_per_loan": -500, "stress_multiplier": 1.6})
print("validate_portfolio issues:", pissues)

# Test stress testing
probs, _ = model_logic.get_test_probabilities()
print(f"Got {len(probs)} test probabilities, mean PD={probs.mean():.4f}")

result = compare_base_vs_stress(probs, threshold=0.20, stress_multiplier=1.2)
print("Base net return:", result["base"]["net_return"])
print("Stressed net return:", result["stressed"]["net_return"])
print("Warnings:", result["warnings"])

# Test sensitivity sweep
sweep = model_logic.sensitivity_sweep(
    base_data={
        "loan_amount": 15000, "interest_rate": 12.5, "annual_income": 65000,
        "dti": 15.0, "employment_length": 5, "credit_history_years": 10,
        "home_ownership": "MORTGAGE", "purpose": "debt_consolidation",
        "open_accounts": 8, "total_credit_limit": 45000, "revol_utilization": 35.0,
        "inquiries_last_6mo": 1, "delinquencies_2yr": 0,
        "months_since_delinq": None, "pub_record": 0,
    },
    field="dti",
    values=[10, 20, 30, 40, 50, 60],
)
print("DTI sweep PDs:", [(s["value"], s["pd"]) for s in sweep])

# Test demo model info
info = model_logic.demo_model_info()
print("ROC AUC:", info["roc_auc"])
print("Confusion matrix:", info["confusion_matrix"])

print("\n=== ALL MODULE TESTS PASSED ===")
