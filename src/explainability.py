"""
STEP 7 — Model Explainability (SHAP)
======================================
SHAP (SHapley Additive exPlanations) decomposes each prediction into additive
feature contributions, providing both global and local interpretability.

Why Explainability Is Legally Important in Lending
--------------------------------------------------
1. **Equal Credit Opportunity Act (ECOA)** and **Fair Credit Reporting Act (FCRA)**
   require lenders to provide *specific reasons* when denying credit ("adverse
   action notices"). A black-box model that says "denied, probability 73%" is
   insufficient — the lender must state, e.g., "high debt-to-income ratio" and
   "recent delinquency history."

2. **EU GDPR Article 22** grants individuals the right to "meaningful
   information about the logic involved" in automated decisions.

3. **SR 11-7 (OCC/Fed)** model risk management guidance requires that models
   be "conceptually sound" and that outcomes be explainable to stakeholders.

Regulatory & Fairness Implications
-----------------------------------
- SHAP can reveal if protected-class proxies (e.g., zip code correlating with
  race) are driving decisions — enabling **disparate impact analysis**.
- Feature importance rankings help auditors verify that the model aligns with
  credit domain knowledge (e.g., delinquency history should rank high).
- Individual SHAP explanations serve as machine-generated adverse action reasons.
- SHAP force plots can be converted to consumer-facing "why you were declined"
  explanations, improving regulatory compliance and borrower trust.
"""

import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/CI environments
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional


class ModelExplainer:
    """SHAP-based model explainability for credit risk models."""

    def __init__(self, model, X_train: pd.DataFrame, model_type: str = "tree"):
        """
        Parameters
        ----------
        model : fitted model
            The trained model (XGBoost or sklearn estimator).
        X_train : pd.DataFrame
            Training data for building the SHAP explainer background.
        model_type : str
            'tree' for tree-based models (XGBoost, RF), 'linear' for logistic.
        """
        self.model = model
        self.model_type = model_type
        self.feature_names = list(X_train.columns)

        if model_type == "tree":
            self.explainer = shap.TreeExplainer(model)
        else:
            # For linear models, use a background sample
            background = shap.sample(X_train, min(100, len(X_train)))
            self.explainer = shap.LinearExplainer(model, background)

        self.shap_values = None

    def compute_shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """Compute SHAP values for a dataset."""
        print("[explain] Computing SHAP values...")
        self.shap_values = self.explainer.shap_values(X)

        # For tree explainer returning list (binary classification), take class 1
        if isinstance(self.shap_values, list):
            self.shap_values = self.shap_values[1]

        self._X_explain = X
        print(f"[explain] SHAP values computed for {len(X):,} samples.")
        return self.shap_values

    # ── Global Importance ───────────────────────────────────────────────

    def global_importance(self, top_n: int = 10) -> pd.DataFrame:
        """
        Top features by mean absolute SHAP value.

        Mean |SHAP| represents the average impact of a feature on model
        output magnitude — the most faithful measure of feature importance.
        """
        if self.shap_values is None:
            raise ValueError("Call compute_shap_values() first.")

        mean_abs = np.abs(self.shap_values).mean(axis=0)
        df = pd.DataFrame({
            "feature": self.feature_names,
            "mean_abs_shap": mean_abs,
        }).sort_values("mean_abs_shap", ascending=False)

        print(f"\n  Top {top_n} Features by Mean |SHAP|:")
        print("  " + "-" * 45)
        for i, row in df.head(top_n).iterrows():
            bar = "█" * int(row["mean_abs_shap"] / df["mean_abs_shap"].max() * 30)
            print(f"  {row['feature']:<25s} {row['mean_abs_shap']:.4f}  {bar}")

        return df

    # ── Individual Explanation ──────────────────────────────────────────

    def explain_borrower(self, X: pd.DataFrame, idx: int = 0) -> pd.DataFrame:
        """
        Explain a single borrower's prediction.

        This is the kind of explanation that would appear on an adverse action
        notice: "Your application was declined primarily because of..."
        """
        if self.shap_values is None:
            raise ValueError("Call compute_shap_values() first.")

        sv = self.shap_values[idx]
        features = X.iloc[idx]

        df = pd.DataFrame({
            "feature": self.feature_names,
            "feature_value": features.values,
            "shap_value": sv,
            "abs_shap": np.abs(sv),
        }).sort_values("abs_shap", ascending=False)

        print(f"\n  Borrower #{idx} — Individual SHAP Explanation")
        print("  " + "-" * 65)
        print(f"  {'Feature':<25s} {'Value':>10s} {'SHAP':>10s} {'Direction':>10s}")
        print("  " + "-" * 65)
        for _, row in df.head(10).iterrows():
            direction = "↑ risk" if row["shap_value"] > 0 else "↓ risk"
            print(
                f"  {row['feature']:<25s} "
                f"{row['feature_value']:>10.2f} "
                f"{row['shap_value']:>+10.4f} "
                f"{direction:>10s}"
            )

        base_value = (
            self.explainer.expected_value[1]
            if isinstance(self.explainer.expected_value, (list, np.ndarray))
            and len(self.explainer.expected_value) > 1
            else self.explainer.expected_value
        )
        print(f"\n  Base value (avg log-odds): {float(base_value):.4f}")
        print(f"  Sum of SHAP values:        {sv.sum():.4f}")
        print(f"  Final prediction (margin): {float(base_value) + sv.sum():.4f}")

        return df

    # ── Visualization ───────────────────────────────────────────────────

    def save_summary_plot(self, X: pd.DataFrame, path: str = "outputs/shap_summary.png"):
        """Save SHAP summary (beeswarm) plot."""
        if self.shap_values is None:
            self.compute_shap_values(X)

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)

        plt.figure(figsize=(12, 8))
        shap.summary_plot(self.shap_values, X, show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[explain] SHAP summary plot saved → {out}")

    def save_bar_plot(self, path: str = "outputs/shap_importance_bar.png"):
        """Save SHAP bar importance plot."""
        if self.shap_values is None:
            raise ValueError("Call compute_shap_values() first.")

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)

        mean_abs = np.abs(self.shap_values).mean(axis=0)
        sorted_idx = np.argsort(mean_abs)[::-1][:15]

        plt.figure(figsize=(10, 6))
        plt.barh(
            range(len(sorted_idx)),
            mean_abs[sorted_idx][::-1],
            color="#2196F3",
        )
        plt.yticks(
            range(len(sorted_idx)),
            [self.feature_names[i] for i in sorted_idx[::-1]],
        )
        plt.xlabel("Mean |SHAP value|")
        plt.title("Feature Importance (SHAP)")
        plt.tight_layout()
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[explain] SHAP bar plot saved → {out}")
