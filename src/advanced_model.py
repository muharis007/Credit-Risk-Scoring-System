"""
STEP 4 - Advanced Model: XGBoost
==================================================================
Gradient-boosted trees that typically outperform logistic regression on
structured / tabular data.

Interpretability vs Performance Tradeoff
----------------------------------------
- **Logistic Regression**: Fully interpretable (coefficients, odds ratios),
  monotonic, easily validated by auditors. Preferred by conservative banks and
  regulators for primary decisioning models.

- **XGBoost/Random Forest**: Higher predictive power via non-linear feature
  interactions and automatic handling of missing values. But:
  - Coefficients are not directly readable.
  - Requires post-hoc explainability (SHAP, LIME).
  - Model behavior can change unpredictably with small data changes.

Why Banks Sometimes Prefer Simpler Models
------------------------------------------
1. **Regulatory compliance**: Basel III / SR 11-7 (OCC) require full model
   documentation and independent validation. Simpler models are cheaper to
   validate.
2. **Model Risk Management**: Complex models can overfit to training-period
   idiosyncrasies and fail during regime changes (e.g., COVID-19).
3. **Fair lending audits**: Easier to prove non-discrimination with a linear
   model than with an ensemble of 500 trees.
4. **Operational risk**: A logistic regression can be implemented in SQL or
   even a spreadsheet; XGBoost requires a runtime environment.

In practice, many banks use XGBoost as a *challenger model* to benchmark the
production logistic regression, or deploy it in lower-regulatory-scrutiny
segments (e.g., pre-qualification, marketing targeting).

Calibration
-----------
XGBoost probabilities are often not well-calibrated out of the box.
We compare calibration curves between the baseline and advanced model.
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.calibration import calibration_curve
from typing import Dict, Tuple
import joblib
from pathlib import Path


class AdvancedModel:
    """XGBoost classifier for credit risk scoring."""

    def __init__(self, seed: int = 42, **kwargs):
        defaults = dict(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_alpha=0.1,
            reg_lambda=1.0,
            scale_pos_weight=1,  # will be set dynamically
            random_state=seed,
            eval_metric="auc",
            use_label_encoder=False,
        )
        defaults.update(kwargs)
        self.params = defaults
        self.model = None
        self.feature_names = []

    def train(
        self, X_train: pd.DataFrame, y_train: pd.Series,
        X_val: pd.DataFrame = None, y_val: pd.Series = None,
    ) -> "AdvancedModel":
        """
        Train XGBoost with automatic class-weight adjustment.

        scale_pos_weight = count(non-default) / count(default)
        This reweights the loss function to penalize missed defaults more heavily.
        """
        self.feature_names = list(X_train.columns)

        # Dynamic class weight
        n_neg = (y_train == 0).sum()
        n_pos = (y_train == 1).sum()
        self.params["scale_pos_weight"] = n_neg / n_pos

        self.model = XGBClassifier(**self.params)

        fit_params = {}
        if X_val is not None and y_val is not None:
            fit_params["eval_set"] = [(X_val, y_val)]
            fit_params["verbose"] = False

        self.model.fit(X_train, y_train, **fit_params)
        print(f"[advanced] XGBoost trained: {self.params['n_estimators']} trees, "
              f"max_depth={self.params['max_depth']}")
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return P(default)."""
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Binary prediction at threshold."""
        return (self.predict_proba(X) >= threshold).astype(int)

    # ── Evaluation ──────────────────────────────────────────────────────

    def evaluate(
        self, X_test: pd.DataFrame, y_test: pd.Series, threshold: float = 0.5
    ) -> Dict[str, float]:
        """Compute standard evaluation metrics."""
        y_prob = self.predict_proba(X_test)
        y_pred = (y_prob >= threshold).astype(int)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_prob),
            "avg_precision": average_precision_score(y_test, y_prob),
        }

        print("\n" + "=" * 55)
        print("  ADVANCED MODEL - XGBoost (threshold={:.2f})".format(threshold))
        print("=" * 55)
        for k, v in metrics.items():
            print(f"  {k:<18s}: {v:.4f}")
        print("-" * 55)
        print("\n  Classification Report:")
        print(classification_report(y_test, y_pred, target_names=["Non-Default", "Default"]))
        print("  Confusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(f"  TN={cm[0,0]:,}  FP={cm[0,1]:,}")
        print(f"  FN={cm[1,0]:,}  TP={cm[1,1]:,}")

        return metrics

    # ── Feature Importance ──────────────────────────────────────────────

    def feature_importance(self) -> pd.DataFrame:
        """Return XGBoost native feature importance (gain-based)."""
        importances = self.model.feature_importances_
        df = pd.DataFrame({
            "feature": self.feature_names,
            "importance": importances,
        }).sort_values("importance", ascending=False)

        print("\n  XGBoost Feature Importance (Top 10):")
        for i, row in df.head(10).iterrows():
            bar = "█" * int(row["importance"] * 80)
            print(f"  {row['feature']:<25s} {row['importance']:.4f}  {bar}")
        return df

    # ── Curves ──────────────────────────────────────────────────────────

    def get_roc_curve(self, X_test, y_test):
        y_prob = self.predict_proba(X_test)
        return roc_curve(y_test, y_prob)

    def get_pr_curve(self, X_test, y_test):
        y_prob = self.predict_proba(X_test)
        return precision_recall_curve(y_test, y_prob)

    def get_calibration_curve(self, X_test, y_test, n_bins: int = 10):
        """Return calibration curve data."""
        y_prob = self.predict_proba(X_test)
        fraction_true, mean_predicted = calibration_curve(y_test, y_prob, n_bins=n_bins)
        return fraction_true, mean_predicted

    # ── Persistence ─────────────────────────────────────────────────────

    def save(self, path: str = "models/advanced_xgboost.joblib"):
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, out)
        print(f"[advanced] Model saved → {out}")

    def load(self, path: str = "models/advanced_xgboost.joblib"):
        self.model = joblib.load(path)
        print(f"[advanced] Model loaded ← {path}")
        return self
