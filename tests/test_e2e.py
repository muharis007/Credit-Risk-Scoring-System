"""
End-to-End Test — The "Interviewer Stress Test"
=================================================
Simulates the exact scenario from the specification:
  DTI=90%, Loan=10× income, Stress multiplier=1.4
  → PD rises, profit collapses, risk warnings fire.

Run:  python3 tests/test_e2e.py
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import model_logic
from src.validation_rules import validate_borrower, validate_portfolio
from src.stress_testing import compare_base_vs_stress

model_logic.init()

print("=" * 65)
print("  END-TO-END VERIFICATION")
print("=" * 65)

# ── Test 1: Extreme borrower → PD should be very high ──
extreme = {
    "loan_amount": 650000,       # 10× income (interview scenario)
    "interest_rate": 22,
    "annual_income": 65000,
    "dti": 90,                   # interview scenario
    "employment_length": 0.5,
    "credit_history_years": 1,
    "home_ownership": "RENT",
    "purpose": "other",
    "open_accounts": 2,
    "total_credit_limit": 5000,
    "revol_utilization": 90,
    "inquiries_last_6mo": 5,
    "delinquencies_2yr": 3,
    "months_since_delinq": None,
    "pub_record": 1,
}

pred = model_logic.predict_borrower(extreme)
print(f"\n[1] Extreme borrower (DTI=90%, Loan=10×income)")
print(f"    PD:        {pred['probability']:.4f} ({pred['probability']*100:.1f}%)")
print(f"    Decision:  {pred['decision']}")
print(f"    Risk Tier: {pred['risk_tier']}")
print(f"    Factors:   {pred['risk_factors']}")

assert pred["probability"] > 0.5, f"FAIL: PD should be >50%, got {pred['probability']}"
assert pred["decision"] == "REJECT", f"FAIL: Should be REJECT"
assert pred["risk_tier"] == "VERY_HIGH", f"FAIL: Should be VERY_HIGH"
assert len(pred["risk_factors"]) >= 4, f"FAIL: Should have ≥4 risk factors"
print("    ✓ PASS")

# ── Test 2: Validation warnings fire ──
issues = validate_borrower(extreme)
warn_fields = [i["field"] for i in issues if i["level"] == "warning"]
print(f"\n[2] Validation warnings: {len(issues)} issues")
for i in issues:
    print(f"    [{i['level'].upper()}] {i['field']}: {i['msg']}")

assert any("dti" == f for f in warn_fields), "FAIL: DTI warning missing"
assert any("loan_amount" == f for f in warn_fields), "FAIL: Leverage warning missing"
assert any("employment_length" == f for f in warn_fields), "FAIL: Employment warning missing"
print("    ✓ PASS")

# ── Test 3: Stress multiplier 1.4 → profit collapses ──
probs, _ = model_logic.get_test_probabilities()
result = compare_base_vs_stress(probs, threshold=0.20, stress_multiplier=1.4)
base_net = result["base"]["net_return"]
stress_net = result["stressed"]["net_return"]
delta_profit = result["delta"]["profit_change"]

print(f"\n[3] Portfolio stress test (multiplier=1.4)")
print(f"    Base net return:     ${base_net:>12,.0f}")
print(f"    Stressed net return: ${stress_net:>12,.0f}")
print(f"    Profit change:       ${delta_profit:>12,.0f}")
print(f"    Warnings: {len(result['warnings'])}")
for w in result["warnings"]:
    print(f"    [{w['level'].upper()}] {w['msg']}")

assert stress_net < base_net, "FAIL: Stress should reduce profit"
assert delta_profit < 0, "FAIL: Profit change should be negative"
assert len(result["warnings"]) > 0, "FAIL: Should have guardrail warnings"
print("    ✓ PASS")

# ── Test 4: Compare safe vs risky borrower ──
safe = {**extreme, "dti": 15, "loan_amount": 15000, "annual_income": 65000,
        "employment_length": 5, "credit_history_years": 10,
        "home_ownership": "MORTGAGE", "purpose": "debt_consolidation",
        "open_accounts": 8, "total_credit_limit": 45000, "revol_utilization": 35,
        "inquiries_last_6mo": 1, "delinquencies_2yr": 0, "pub_record": 0,
        "interest_rate": 12.5}
safe_pred = model_logic.predict_borrower(safe)

print(f"\n[4] Safe vs Risky borrower comparison")
print(f"    Safe PD:  {safe_pred['probability']:.4f} ({safe_pred['risk_tier']})")
print(f"    Risky PD: {pred['probability']:.4f} ({pred['risk_tier']})")
print(f"    PD difference: {(pred['probability'] - safe_pred['probability'])*100:.1f} pp")

assert pred["probability"] > safe_pred["probability"], "FAIL: Risky > Safe PD"
print("    ✓ PASS")

# ── Test 5: Sensitivity sweep shows monotonic DTI response ──
sweep = model_logic.sensitivity_sweep(safe, "dti", [10, 20, 30, 40, 50, 60, 70, 80])
print(f"\n[5] DTI sensitivity sweep")
for s in sweep:
    print(f"    DTI={s['value']:5.1f}  PD={s['pd']:.4f}  Decision={s['decision']}")

# PD should generally increase (allow small non-monotonicity due to tree model)
assert sweep[-1]["pd"] > sweep[0]["pd"], "FAIL: PD should increase with DTI"
print("    ✓ PASS")

print("\n" + "=" * 65)
print("  ALL E2E TESTS PASSED ✓")
print("=" * 65)
