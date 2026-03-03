"""
STEP 3 — Baseline Model: Logistic Regression
==============================================
Why Logistic Regression Is Widely Used in Credit Scoring
--------------------------------------------------------
1. **Regulatory transparency**: Regulators (OCC, CFPB, EBA) require that lending
   decisions be explainable. Logistic regression produces a linear decision boundary
   with directly interpretable coefficients.

2. **Odds-ratio interpretation**: Each coefficient β represents the change in
   log-odds of default per unit increase in the feature. exp(β) gives the
   *multiplicative change in odds* — a language risk managers understand.

3. **Monotonicity**: Coefficients enforce a monotonic relationship between each
   feature and default risk (all else equal), which aligns with credit domain
   knowledge (e.g., higher DTI should always increase risk).

4. **Calibration**: Logistic regression outputs well-calibrated probabilities
   without additional post-processing, critical for pricing and provisioning.

5. **Stability**: Linear models are less prone to overfitting on small or noisy
   datasets, and their performance degrades gracefully.

Why Accuracy Is Misleading in Credit Risk
-----------------------------------------
With a 15% default rate, a model that predicts "no default" for everyone achieves
85% accuracy — yet approves every loan that will default. In lending:

- **A single defaulted loan can wipe out the profit from 5-10 good loans.**
  (If avg. profit per good loan is $2,000 and avg. loss per default is $15,000,
   the cost ratio is roughly 7.5:1.)

- **Recall** (sensitivity) measures how many actual defaults we catch.
- **Precision** measures how many of our "default" predictions were correct.
- **ROC-AUC** evaluates the model's ability to rank-order borrowers by risk.

We report all five metrics, but ROC-AUC and Recall are the primary decision metrics.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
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
from typing import Dict, Tuple
import joblib
from pathlib import Path


class BaselineModel:
    """Logistic Regression baseline for credit risk scoring."""

    def __init__(self, class_weight: str = "balanced", C: float = 1.0, seed: int = 42):
        """
        Parameters
        ----------
        class_weight : str
            'balanced' auto-adjusts weights inversely proportional to class
            frequencies — critical for imbalanced credit data.
        C : float
            Inverse regularization strength. Smaller → more regularization.
        """
        self.model = LogisticRegression(
            class_weight=class_weight,
            C=C,
            max_iter=1000,
            random_state=seed,
            solver="lbfgs",
        )
        self.feature_names = []

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> "BaselineModel":
        """Fit logistic regression on training data."""
        self.feature_names = list(X_train.columns)
        self.model.fit(X_train, y_train)
        print("[baseline] Logistic Regression trained.")
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return P(default) for each observation."""
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Binary prediction at given threshold."""
        return (self.predict_proba(X) >= threshold).astype(int)

    # ── Evaluation ──────────────────────────────────────────────────────

    def evaluate(
        self, X_test: pd.DataFrame, y_test: pd.Series, threshold: float = 0.5
    ) -> Dict[str, float]:
        """
        Compute all standard credit risk evaluation metrics.

        Returns dict with accuracy, precision, recall, f1, roc_auc.
        """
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
        print("  BASELINE MODEL — Logistic Regression (threshold={:.2f})".format(threshold))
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

    # ── Coefficient Interpretation ──────────────────────────────────────

    def interpret_coefficients(self) -> pd.DataFrame:
        """
        Interpret logistic regression coefficients as odds ratios.

        Odds Ratio Interpretation
        -------------------------
        For a continuous feature scaled to unit variance:
          - OR > 1 → a 1-SD increase in the feature multiplies default odds by OR.
          - OR < 1 → a 1-SD increase reduces default odds.
          - OR = 1 → no effect.

        Example: If interest_rate has OR = 1.45, then a 1-SD increase in
        interest rate increases the odds of default by 45%.
        """
        coefs = self.model.coef_[0]
        intercept = self.model.intercept_[0]

        df = pd.DataFrame({
            "feature": self.feature_names,
            "coefficient": coefs,
            "odds_ratio": np.exp(coefs),
        }).sort_values("coefficient", ascending=False)

        print("\n" + "=" * 65)
        print("  COEFFICIENT INTERPRETATION (Odds Ratios)")
        print("=" * 65)
        print(f"  Intercept (log-odds): {intercept:.4f}")
        print(f"  Intercept (probability): {1/(1+np.exp(-intercept)):.4f}")
        print("-" * 65)
        for _, row in df.iterrows():
            direction = "↑ risk" if row["odds_ratio"] > 1 else "↓ risk"
            print(
                f"  {row['feature']:<25s}  β={row['coefficient']:+.4f}  "
                f"OR={row['odds_ratio']:.4f}  {direction}"
            )
        print("-" * 65)
        return df

    # ── Curves for Plotting ─────────────────────────────────────────────

    def get_roc_curve(self, X_test, y_test) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return FPR, TPR, thresholds for ROC curve."""
        y_prob = self.predict_proba(X_test)
        return roc_curve(y_test, y_prob)

    def get_pr_curve(self, X_test, y_test) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return precision, recall, thresholds for PR curve."""
        y_prob = self.predict_proba(X_test)
        return precision_recall_curve(y_test, y_prob)

    # ── Persistence ─────────────────────────────────────────────────────

    def save(self, path: str = "models/baseline_logistic.joblib"):
        """Save trained model to disk."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, out)
        print(f"[baseline] Model saved → {out}")

    def load(self, path: str = "models/baseline_logistic.joblib"):
        """Load trained model from disk."""
        self.model = joblib.load(path)
        print(f"[baseline] Model loaded ← {path}")
        return self
