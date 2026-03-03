"""
Visualization utilities for the Credit Risk Scoring System.
Generates publication-quality plots for model comparison and analysis.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.calibration import calibration_curve
from pathlib import Path


# ── Style Configuration ────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 11,
})

COLORS = {"baseline": "#1976D2", "advanced": "#E53935", "optimal": "#43A047"}


def save(fig, path: str):
    """Save figure to file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] Saved → {out}")


# ── ROC Curve Comparison ───────────────────────────────────────────────

def plot_roc_comparison(
    fpr_base, tpr_base, auc_base,
    fpr_adv, tpr_adv, auc_adv,
    path: str = "outputs/roc_comparison.png",
):
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(fpr_base, tpr_base, color=COLORS["baseline"], lw=2,
            label=f"Logistic Regression (AUC={auc_base:.3f})")
    ax.plot(fpr_adv, tpr_adv, color=COLORS["advanced"], lw=2,
            label=f"XGBoost (AUC={auc_adv:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random (AUC=0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Model Comparison")
    ax.legend(loc="lower right")
    save(fig, path)


# ── Precision-Recall Curve ─────────────────────────────────────────────

def plot_pr_comparison(
    prec_base, rec_base, ap_base,
    prec_adv, rec_adv, ap_adv,
    path: str = "outputs/pr_comparison.png",
):
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(rec_base, prec_base, color=COLORS["baseline"], lw=2,
            label=f"Logistic Regression (AP={ap_base:.3f})")
    ax.plot(rec_adv, prec_adv, color=COLORS["advanced"], lw=2,
            label=f"XGBoost (AP={ap_adv:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve — Model Comparison")
    ax.legend(loc="upper right")
    save(fig, path)


# ── Calibration Curve ──────────────────────────────────────────────────

def plot_calibration_comparison(
    y_test, y_prob_base, y_prob_adv,
    path: str = "outputs/calibration_comparison.png",
):
    fig, ax = plt.subplots(figsize=(8, 7))

    for y_prob, label, color in [
        (y_prob_base, "Logistic Regression", COLORS["baseline"]),
        (y_prob_adv, "XGBoost", COLORS["advanced"]),
    ]:
        frac_true, mean_pred = calibration_curve(y_test, y_prob, n_bins=10)
        ax.plot(mean_pred, frac_true, "s-", color=color, lw=2, label=label)

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Perfect calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Calibration Curve — Model Comparison")
    ax.legend(loc="lower right")
    save(fig, path)


# ── Threshold vs Profit ────────────────────────────────────────────────

def plot_threshold_profit(
    sim_df: pd.DataFrame,
    optimal_threshold: float,
    path: str = "outputs/threshold_profit.png",
):
    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.plot(sim_df["threshold"], sim_df["net_profit"],
             color=COLORS["advanced"], lw=2, label="Net Profit")
    ax1.axvline(x=optimal_threshold, color=COLORS["optimal"], ls="--", lw=2,
                label=f"Optimal ({optimal_threshold:.2f})")
    ax1.set_xlabel("Threshold (P(default) cutoff)")
    ax1.set_ylabel("Net Profit ($)")
    ax1.legend(loc="upper left")
    ax1.set_title("Threshold Optimization — Net Profit vs. Approval Cutoff")

    ax2 = ax1.twinx()
    ax2.plot(sim_df["threshold"], sim_df["default_rate_approved"],
             color=COLORS["baseline"], lw=1.5, ls=":", alpha=0.7,
             label="Default Rate (approved)")
    ax2.set_ylabel("Default Rate (approved pool)")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    save(fig, path)


# ── Portfolio Distribution ─────────────────────────────────────────────

def plot_probability_distribution(
    y_prob: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    path: str = "outputs/probability_distribution.png",
):
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(y_prob[y_true == 0], bins=50, alpha=0.6, color=COLORS["baseline"],
            label="Non-Default", density=True)
    ax.hist(y_prob[y_true == 1], bins=50, alpha=0.6, color=COLORS["advanced"],
            label="Default", density=True)
    ax.axvline(x=threshold, color=COLORS["optimal"], ls="--", lw=2,
               label=f"Threshold ({threshold:.2f})")
    ax.set_xlabel("Predicted Default Probability")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of Predicted Probabilities by Actual Outcome")
    ax.legend()
    save(fig, path)
