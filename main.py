"""
Credit Risk Scoring System — Main Pipeline
============================================
Orchestrates the full ML pipeline from data generation to model deployment.

Run:  python main.py
"""

import sys
import warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from src.dataset import generate_credit_dataset, save_dataset
from src.preparation import DataPreparator
from src.baseline_model import BaselineModel
from src.advanced_model import AdvancedModel
from src.threshold_optimizer import ThresholdOptimizer
from src.portfolio_simulation import PortfolioSimulator
from src.explainability import ModelExplainer
from src import visualization as viz


def separator(title: str):
    print("\n" + "╔" + "═" * 68 + "╗")
    print(f"║  {title:<66s}║")
    print("╚" + "═" * 68 + "╝")


def main():
    # ================================================================
    # STEP 1 — Generate Dataset
    # ================================================================
    separator("STEP 1 — Dataset Generation")
    df = generate_credit_dataset(n_samples=25_000, seed=42)
    save_dataset(df, "data/raw/credit_risk.csv")
    print(f"\nDataset shape: {df.shape}")
    print(f"Default rate:  {df['default'].mean():.2%}")
    print(f"Features:      {list(df.columns[:-1])}")

    # ================================================================
    # STEP 2 — Data Preparation
    # ================================================================
    separator("STEP 2 — Data Preparation")
    preparator = DataPreparator(test_size=0.2, seed=42)
    X_train, X_test, y_train, y_test, feature_names = preparator.prepare(df)

    # Save preparator for API deployment
    Path("models").mkdir(parents=True, exist_ok=True)
    joblib.dump(preparator, "models/preparator.joblib")
    print(f"\n[pipeline] Feature names: {feature_names}")

    # ================================================================
    # STEP 3 — Baseline Model (Logistic Regression)
    # ================================================================
    separator("STEP 3 — Baseline Model: Logistic Regression")
    baseline = BaselineModel(class_weight="balanced", C=1.0)
    baseline.train(X_train, y_train)
    baseline_metrics = baseline.evaluate(X_test, y_test)
    coef_df = baseline.interpret_coefficients()
    baseline.save("models/baseline_logistic.joblib")

    # ================================================================
    # STEP 4 — Advanced Model (XGBoost)
    # ================================================================
    separator("STEP 4 — Advanced Model: XGBoost")
    advanced = AdvancedModel(seed=42)
    advanced.train(X_train, y_train, X_val=X_test, y_val=y_test)
    advanced_metrics = advanced.evaluate(X_test, y_test)
    importance_df = advanced.feature_importance()
    advanced.save("models/advanced_xgboost.joblib")

    # ── Model Comparison ──
    separator("Model Comparison Summary")
    print(f"\n  {'Metric':<18s} {'Logistic':>10s} {'XGBoost':>10s} {'Winner':>10s}")
    print("  " + "-" * 50)
    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "avg_precision"]:
        b = baseline_metrics[metric]
        a = advanced_metrics[metric]
        winner = "XGBoost" if a > b else "Logistic" if b > a else "Tie"
        print(f"  {metric:<18s} {b:>10.4f} {a:>10.4f} {winner:>10s}")

    # ── Generate comparison plots ──
    fpr_b, tpr_b, _ = baseline.get_roc_curve(X_test, y_test)
    fpr_a, tpr_a, _ = advanced.get_roc_curve(X_test, y_test)
    viz.plot_roc_comparison(
        fpr_b, tpr_b, baseline_metrics["roc_auc"],
        fpr_a, tpr_a, advanced_metrics["roc_auc"],
    )

    prec_b, rec_b, _ = baseline.get_pr_curve(X_test, y_test)
    prec_a, rec_a, _ = advanced.get_pr_curve(X_test, y_test)
    viz.plot_pr_comparison(
        prec_b, rec_b, baseline_metrics["avg_precision"],
        prec_a, rec_a, advanced_metrics["avg_precision"],
    )

    y_prob_base = baseline.predict_proba(X_test)
    y_prob_adv = advanced.predict_proba(X_test)
    viz.plot_calibration_comparison(y_test.values, y_prob_base, y_prob_adv)

    # ================================================================
    # STEP 5 — Threshold Optimization
    # ================================================================
    separator("STEP 5 — Threshold Optimization")

    # Use the best model (XGBoost) for threshold optimization
    optimizer = ThresholdOptimizer(
        profit_per_good_loan=2_000.0,
        loss_per_default=15_000.0,
    )
    sim_df = optimizer.simulate(y_test.values, y_prob_adv)
    optimal = optimizer.find_optimal(sim_df)
    optimal_threshold = optimal["threshold"]
    optimizer.compare_thresholds(sim_df)

    # Save optimal threshold
    joblib.dump(optimal_threshold, "models/optimal_threshold.joblib")

    viz.plot_threshold_profit(sim_df, optimal_threshold)
    viz.plot_probability_distribution(y_prob_adv, y_test.values, optimal_threshold)

    # Re-evaluate advanced model at optimal threshold
    print(f"\n  Re-evaluating XGBoost at optimal threshold = {optimal_threshold:.3f}:")
    advanced.evaluate(X_test, y_test, threshold=optimal_threshold)

    # ================================================================
    # STEP 6 — Portfolio Simulation
    # ================================================================
    separator("STEP 6 — Portfolio Simulation ($10M Portfolio)")

    simulator = PortfolioSimulator(
        portfolio_size=10_000_000,
        avg_loan_size=15_000,
        avg_interest_income_rate=0.08,
        avg_lgd=0.75,
    )

    base_results = simulator.simulate_portfolio(
        default_probs=y_prob_adv,
        threshold=optimal_threshold,
    )

    stress_results = simulator.stress_test(
        default_probs=y_prob_adv,
        threshold=optimal_threshold,
        stress_multiplier=1.20,
    )

    # ── Scenario comparison ──
    print("\n  Portfolio Scenario Comparison:")
    print(f"  {'Metric':<30s} {'Base Case':>15s} {'Stress (+20%)':>15s}")
    print("  " + "-" * 62)
    print(f"  {'Default Rate':<30s} {base_results['expected_default_rate']:>14.2%} {stress_results['stressed_default_rate']:>14.2%}")
    print(f"  {'Net Return':<30s} ${base_results['expected_net_return']:>13,.0f} ${stress_results['stressed_net_return']:>13,.0f}")
    print(f"  {'ROI':<30s} {base_results['expected_roi']:>14.2%} {stress_results['stressed_roi']:>14.2%}")
    print(f"  {'VaR 95%':<30s} ${base_results['var_95']:>13,.0f} ${stress_results['stressed_var_95']:>13,.0f}")
    print(f"  {'VaR 99%':<30s} ${base_results['var_99']:>13,.0f} ${stress_results['stressed_var_99']:>13,.0f}")

    # ================================================================
    # STEP 7 — Model Explainability (SHAP)
    # ================================================================
    separator("STEP 7 — Model Explainability (SHAP)")

    explainer = ModelExplainer(
        model=advanced.model,
        X_train=X_train,
        model_type="tree",
    )
    shap_values = explainer.compute_shap_values(X_test)
    importance = explainer.global_importance(top_n=10)

    # Explain a specific borrower (first defaulter in test set)
    default_indices = y_test[y_test == 1].index
    if len(default_indices) > 0:
        # Find the position in X_test
        test_default_positions = [i for i, idx in enumerate(X_test.index) if idx in default_indices]
        if test_default_positions:
            explainer.explain_borrower(X_test, idx=test_default_positions[0])

    # Explain a non-defaulter for contrast
    non_default_indices = y_test[y_test == 0].index
    if len(non_default_indices) > 0:
        test_nondefault_positions = [i for i, idx in enumerate(X_test.index) if idx in non_default_indices]
        if test_nondefault_positions:
            print("\n  --- Non-Default Borrower for Contrast ---")
            explainer.explain_borrower(X_test, idx=test_nondefault_positions[0])

    # Save SHAP plots
    explainer.save_summary_plot(X_test)
    explainer.save_bar_plot()

    # ================================================================
    # Summary
    # ================================================================
    separator("PIPELINE COMPLETE")
    print("""
  Artifacts Generated:
  ├── data/raw/credit_risk.csv          — Synthetic dataset (25,000 records)
  ├── models/
  │   ├── baseline_logistic.joblib      — Logistic Regression model
  │   ├── advanced_xgboost.joblib       — XGBoost model
  │   ├── preparator.joblib             — Data preparation pipeline
  │   └── optimal_threshold.joblib      — Optimized decision threshold
  └── outputs/
      ├── roc_comparison.png            — ROC curve comparison
      ├── pr_comparison.png             — Precision-Recall curve
      ├── calibration_comparison.png    — Calibration curves
      ├── threshold_profit.png          — Threshold optimization plot
      ├── probability_distribution.png  — Score distributions
      ├── shap_summary.png             — SHAP beeswarm plot
      └── shap_importance_bar.png      — SHAP feature importance

  To start the API server:
    uvicorn src.api:app --reload --port 8000

  Then test:
    curl -X POST http://localhost:8000/predict \\
      -H "Content-Type: application/json" \\
      -d '{"loan_amount":15000,"interest_rate":12.5,"annual_income":65000,...}'
    """)


if __name__ == "__main__":
    main()
