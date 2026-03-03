"""
Dashboard Data Exporter
========================
Runs after the main pipeline to capture all metrics, curves, and results
into a single JSON file that the HTML dashboard consumes.
"""

import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from src.dataset import generate_credit_dataset
from src.preparation import DataPreparator
from src.baseline_model import BaselineModel
from src.advanced_model import AdvancedModel
from src.threshold_optimizer import ThresholdOptimizer
from src.portfolio_simulation import PortfolioSimulator
from sklearn.calibration import calibration_curve


def export_dashboard_data(output_path: str = "dashboard/data.json"):
    """Re-run metrics collection and export everything the dashboard needs."""

    print("[dashboard] Generating dashboard data...")

    # ── Load dataset ──
    df = pd.read_csv("data/raw/credit_risk.csv")
    n_samples = len(df)
    default_rate = df["default"].mean()
    n_defaults = int(df["default"].sum())
    n_non_defaults = n_samples - n_defaults

    # ── Re-prepare data (same split) ──
    preparator = DataPreparator(test_size=0.2, seed=42)
    X_train, X_test, y_train, y_test, feature_names = preparator.prepare(df)

    # ── Load models ──
    baseline = BaselineModel()
    baseline.train(X_train, y_train)
    advanced = AdvancedModel(seed=42)
    advanced.train(X_train, y_train, X_val=X_test, y_val=y_test)
    optimal_threshold = float(joblib.load("models/optimal_threshold.joblib"))

    # ── Metrics ──
    baseline_metrics = baseline.evaluate(X_test, y_test)
    advanced_metrics = advanced.evaluate(X_test, y_test)

    # ── Probabilities ──
    y_prob_base = baseline.predict_proba(X_test)
    y_prob_adv = advanced.predict_proba(X_test)

    # ── ROC Curves ──
    from sklearn.metrics import roc_curve, precision_recall_curve
    fpr_b, tpr_b, _ = roc_curve(y_test, y_prob_base)
    fpr_a, tpr_a, _ = roc_curve(y_test, y_prob_adv)

    # Downsample ROC curves to ~200 points for JSON size
    def downsample(arr, n=200):
        if len(arr) <= n:
            return arr.tolist()
        idx = np.linspace(0, len(arr) - 1, n, dtype=int)
        return arr[idx].tolist()

    # ── PR Curves ──
    prec_b, rec_b, _ = precision_recall_curve(y_test, y_prob_base)
    prec_a, rec_a, _ = precision_recall_curve(y_test, y_prob_adv)

    # ── Calibration Curves ──
    cal_frac_b, cal_mean_b = calibration_curve(y_test, y_prob_base, n_bins=10)
    cal_frac_a, cal_mean_a = calibration_curve(y_test, y_prob_adv, n_bins=10)

    # ── Coefficient Interpretation ──
    coefs = baseline.model.coef_[0]
    intercept = float(baseline.model.intercept_[0])
    coef_data = []
    for fname, c in zip(feature_names, coefs):
        coef_data.append({
            "feature": fname,
            "coefficient": round(float(c), 4),
            "odds_ratio": round(float(np.exp(c)), 4),
        })
    coef_data.sort(key=lambda x: x["coefficient"], reverse=True)

    # ── XGBoost Feature Importance ──
    xgb_importance = []
    importances = advanced.model.feature_importances_
    for fname, imp in zip(feature_names, importances):
        xgb_importance.append({"feature": fname, "importance": round(float(imp), 4)})
    xgb_importance.sort(key=lambda x: x["importance"], reverse=True)

    # ── SHAP (use pre-computed or recompute top features) ──
    from src.explainability import ModelExplainer
    explainer = ModelExplainer(model=advanced.model, X_train=X_train, model_type="tree")
    shap_values = explainer.compute_shap_values(X_test)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_importance = []
    for fname, sv in zip(feature_names, mean_abs_shap):
        shap_importance.append({"feature": fname, "mean_abs_shap": round(float(sv), 4)})
    shap_importance.sort(key=lambda x: x["mean_abs_shap"], reverse=True)

    # ── Individual borrower explanation ──
    # Find a defaulter
    default_positions = [i for i, idx in enumerate(X_test.index) if y_test.loc[idx] == 1]
    borrower_default_shap = []
    if default_positions:
        idx = default_positions[0]
        sv = shap_values[idx]
        fvals = X_test.iloc[idx]
        for fname, fv, s in zip(feature_names, fvals, sv):
            borrower_default_shap.append({
                "feature": fname,
                "value": round(float(fv), 4),
                "shap": round(float(s), 4),
            })
        borrower_default_shap.sort(key=lambda x: abs(x["shap"]), reverse=True)

    nondefault_positions = [i for i, idx in enumerate(X_test.index) if y_test.loc[idx] == 0]
    borrower_good_shap = []
    if nondefault_positions:
        idx = nondefault_positions[0]
        sv = shap_values[idx]
        fvals = X_test.iloc[idx]
        for fname, fv, s in zip(feature_names, fvals, sv):
            borrower_good_shap.append({
                "feature": fname,
                "value": round(float(fv), 4),
                "shap": round(float(s), 4),
            })
        borrower_good_shap.sort(key=lambda x: abs(x["shap"]), reverse=True)

    # ── Threshold Optimization ──
    optimizer = ThresholdOptimizer(profit_per_good_loan=2_000.0, loss_per_default=15_000.0)
    sim_df = optimizer.simulate(y_test.values, y_prob_adv)
    optimal_info = sim_df.loc[sim_df["net_profit"].idxmax()].to_dict()

    threshold_curve = {
        "thresholds": sim_df["threshold"].tolist(),
        "net_profit": sim_df["net_profit"].tolist(),
        "approval_rate": sim_df["approval_rate"].tolist(),
        "default_rate": sim_df["default_rate_approved"].tolist(),
        "profit_per_loan": sim_df["profit_per_loan"].tolist(),
    }

    key_thresholds = []
    for t in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        row = sim_df.loc[(sim_df["threshold"] - t).abs().idxmin()]
        key_thresholds.append({
            "threshold": round(float(row["threshold"]), 2),
            "approval_rate": round(float(row["approval_rate"]), 4),
            "default_rate": round(float(row["default_rate_approved"]), 4),
            "net_profit": round(float(row["net_profit"]), 2),
            "profit_per_loan": round(float(row["profit_per_loan"]), 2),
        })

    # ── Portfolio Simulation ──
    simulator = PortfolioSimulator(
        portfolio_size=10_000_000,
        avg_loan_size=15_000,
        avg_interest_income_rate=0.08,
        avg_lgd=0.75,
    )
    base_results = simulator.simulate_portfolio(default_probs=y_prob_adv, threshold=optimal_threshold)
    stress_results = simulator.stress_test(default_probs=y_prob_adv, threshold=optimal_threshold, stress_multiplier=1.20)

    # ── Probability distribution histogram ──
    bins = np.linspace(0, 1, 51)
    hist_default, _ = np.histogram(y_prob_adv[y_test.values == 1], bins=bins, density=True)
    hist_nondefault, _ = np.histogram(y_prob_adv[y_test.values == 0], bins=bins, density=True)
    bin_centers = ((bins[:-1] + bins[1:]) / 2).tolist()

    # ── Dataset feature distributions ──
    feature_stats = {}
    for col in ["loan_amount", "interest_rate", "annual_income", "dti",
                 "credit_history_years", "revol_utilization"]:
        if col in df.columns:
            feature_stats[col] = {
                "mean": round(float(df[col].mean()), 2),
                "median": round(float(df[col].median()), 2),
                "std": round(float(df[col].std()), 2),
                "min": round(float(df[col].min()), 2),
                "max": round(float(df[col].max()), 2),
            }

    # ── Missing value report ──
    missing = df.isnull().sum()
    missing_report = []
    for col in df.columns:
        if missing[col] > 0:
            missing_report.append({
                "feature": col,
                "count": int(missing[col]),
                "pct": round(float(missing[col] / len(df) * 100), 2),
            })

    # ── Assemble final JSON ──
    dashboard_data = {
        "dataset": {
            "n_samples": n_samples,
            "n_features": len(feature_names),
            "default_rate": round(default_rate, 4),
            "n_defaults": n_defaults,
            "n_non_defaults": n_non_defaults,
            "feature_names": feature_names,
            "feature_stats": feature_stats,
            "missing_report": missing_report,
        },
        "baseline_metrics": {k: round(v, 4) for k, v in baseline_metrics.items()},
        "advanced_metrics": {k: round(v, 4) for k, v in advanced_metrics.items()},
        "coefficients": coef_data,
        "intercept": round(intercept, 4),
        "xgb_importance": xgb_importance,
        "shap_importance": shap_importance[:15],
        "borrower_default_shap": borrower_default_shap[:10],
        "borrower_good_shap": borrower_good_shap[:10],
        "roc": {
            "baseline": {"fpr": downsample(fpr_b), "tpr": downsample(tpr_b)},
            "advanced": {"fpr": downsample(fpr_a), "tpr": downsample(tpr_a)},
        },
        "pr": {
            "baseline": {"precision": downsample(prec_b), "recall": downsample(rec_b)},
            "advanced": {"precision": downsample(prec_a), "recall": downsample(rec_a)},
        },
        "calibration": {
            "baseline": {"frac_true": cal_frac_b.tolist(), "mean_pred": cal_mean_b.tolist()},
            "advanced": {"frac_true": cal_frac_a.tolist(), "mean_pred": cal_mean_a.tolist()},
        },
        "threshold_optimization": {
            "optimal_threshold": optimal_threshold,
            "optimal_info": {k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
                            for k, v in optimal_info.items()},
            "curve": threshold_curve,
            "key_thresholds": key_thresholds,
        },
        "portfolio": {
            "base": {k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
                     for k, v in base_results.items()},
            "stress": {k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
                       for k, v in stress_results.items()},
        },
        "probability_dist": {
            "bin_centers": bin_centers,
            "hist_default": hist_default.tolist(),
            "hist_nondefault": hist_nondefault.tolist(),
        },
    }

    # Save
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(dashboard_data, f, indent=2)
    print(f"[dashboard] Data exported → {out}")
    return dashboard_data


if __name__ == "__main__":
    export_dashboard_data()
