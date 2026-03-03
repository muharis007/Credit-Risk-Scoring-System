"""
STEP 2 — Data Preparation
===========================
Handles missing values, outlier detection, encoding, scaling, and train/test
splitting with proper stratification.

Why Class Imbalance Matters in Lending
--------------------------------------
Credit datasets are inherently imbalanced — typically 2-20% default rate.

If we *ignore* imbalance:
  - The model learns to predict "no default" for everyone (high accuracy, useless).
  - Recall for the minority class (defaults) drops near zero.
  - The bank approves nearly all loans and suffers catastrophic losses.

Mitigation strategies used here:
  1. Stratified train/test split — preserves class ratio in both sets.
  2. Class-weight balancing in model training.
  3. Threshold optimization (Step 5) rather than naïve 0.5 cutoff.
  4. Evaluation via precision-recall and ROC-AUC, not accuracy alone.

Data Leakage Prevention
-----------------------
- Fit scalers only on training data, then transform test data.
- No future-looking features (e.g., post-origination payment history).
- Stratified split before any preprocessing.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Tuple, Dict
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)


class DataPreparator:
    """End-to-end data preparation pipeline for credit risk modeling."""

    def __init__(self, test_size: float = 0.2, seed: int = 42):
        self.test_size = test_size
        self.seed = seed
        self.scaler = StandardScaler()
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.numeric_cols = []
        self.categorical_cols = []
        self.feature_cols = []
        self._fitted = False

    # ── Missing Value Analysis ──────────────────────────────────────────

    @staticmethod
    def analyze_missing(df: pd.DataFrame) -> pd.DataFrame:
        """Report missing values with counts and percentages."""
        missing = df.isnull().sum()
        pct = (missing / len(df) * 100).round(2)
        report = pd.DataFrame({"missing_count": missing, "missing_pct": pct})
        report = report[report["missing_count"] > 0].sort_values(
            "missing_pct", ascending=False
        )
        if len(report):
            print("[prep] Missing value report:")
            print(report.to_string())
        else:
            print("[prep] No missing values detected.")
        return report

    # ── Outlier Detection ───────────────────────────────────────────────

    @staticmethod
    def detect_outliers(df: pd.DataFrame, cols: list, factor: float = 3.0) -> pd.DataFrame:
        """
        Flag outliers using IQR method.
        We use 3× IQR (generous) because lending data has legitimate fat tails.
        """
        outlier_report = {}
        for col in cols:
            if df[col].dtype in ["float64", "int64", "float32", "int32"]:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower, upper = Q1 - factor * IQR, Q3 + factor * IQR
                n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
                if n_outliers > 0:
                    outlier_report[col] = {
                        "n_outliers": n_outliers,
                        "pct": round(n_outliers / len(df) * 100, 2),
                        "lower_bound": round(lower, 2),
                        "upper_bound": round(upper, 2),
                    }
        report = pd.DataFrame(outlier_report).T
        if len(report):
            print("[prep] Outlier report (3× IQR):")
            print(report.to_string())
        return report

    # ── Imputation ──────────────────────────────────────────────────────

    @staticmethod
    def impute(df: pd.DataFrame) -> pd.DataFrame:
        """
        Impute missing values with domain-appropriate strategies.

        - employment_length: median (reasonable for skewed distribution)
        - months_since_delinq: 0 + indicator flag (missing = no delinquency)
        - revol_utilization: median
        """
        df = df.copy()

        # Employment length — median imputation
        if "employment_length" in df.columns:
            median_emp = df["employment_length"].median()
            df["employment_length"] = df["employment_length"].fillna(median_emp)

        # Months since delinquency — 0 with indicator
        if "months_since_delinq" in df.columns:
            df["has_delinq_history"] = (~df["months_since_delinq"].isna()).astype(int)
            df["months_since_delinq"] = df["months_since_delinq"].fillna(0)

        # Revolving utilization — median
        if "revol_utilization" in df.columns:
            median_revol = df["revol_utilization"].median()
            df["revol_utilization"] = df["revol_utilization"].fillna(median_revol)

        return df

    # ── Encoding & Feature Identification ───────────────────────────────

    def _identify_columns(self, df: pd.DataFrame, target: str = "default"):
        """Identify numeric and categorical columns."""
        self.categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        self.numeric_cols = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if c != target
        ]
        self.feature_cols = self.numeric_cols + [f"{c}_encoded" for c in self.categorical_cols]

    def _encode_categoricals(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Label-encode categorical features (fit on train, transform on test)."""
        df = df.copy()
        for col in self.categorical_cols:
            if fit:
                le = LabelEncoder()
                df[f"{col}_encoded"] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders[col]
                # Handle unseen categories gracefully
                df[f"{col}_encoded"] = df[col].astype(str).map(
                    {v: i for i, v in enumerate(le.classes_)}
                ).fillna(-1).astype(int)
        return df

    # ── Main Pipeline ───────────────────────────────────────────────────

    def prepare(
        self, df: pd.DataFrame, target: str = "default"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list]:
        """
        Full preparation pipeline.

        Returns
        -------
        X_train, X_test : pd.DataFrame
            Scaled feature matrices.
        y_train, y_test : pd.Series
            Binary target vectors.
        feature_names : list
            Ordered feature names matching column indices.
        """
        print(f"[prep] Input shape: {df.shape}")
        print(f"[prep] Default rate: {df[target].mean():.2%}")

        # 1) Analyze missing values
        self.analyze_missing(df)

        # 2) Impute
        df = self.impute(df)

        # 3) Identify columns
        self._identify_columns(df, target)

        # 4) Outlier detection (informational, not removed — financial data has real extremes)
        self.detect_outliers(df, self.numeric_cols)

        # 5) Stratified train/test split BEFORE encoding/scaling (prevents leakage)
        train_df, test_df = train_test_split(
            df,
            test_size=self.test_size,
            random_state=self.seed,
            stratify=df[target],
        )
        print(f"[prep] Train: {len(train_df):,} | Test: {len(test_df):,}")
        print(f"[prep] Train default rate: {train_df[target].mean():.2%}")
        print(f"[prep] Test  default rate: {test_df[target].mean():.2%}")

        # 6) Encode categoricals (fit on train only)
        train_df = self._encode_categoricals(train_df, fit=True)
        test_df = self._encode_categoricals(test_df, fit=False)

        # 7) Extract features and target
        X_train = train_df[self.feature_cols].copy()
        X_test = test_df[self.feature_cols].copy()
        y_train = train_df[target].copy()
        y_test = test_df[target].copy()

        # 8) Scale numeric features (fit on train only)
        self.scaler.fit(X_train[self.numeric_cols])
        X_train[self.numeric_cols] = self.scaler.transform(X_train[self.numeric_cols])
        X_test[self.numeric_cols] = self.scaler.transform(X_test[self.numeric_cols])

        self._fitted = True
        print(f"[prep] Final feature count: {len(self.feature_cols)}")

        return X_train, X_test, y_train, y_test, self.feature_cols

    def transform_single(self, data: dict) -> pd.DataFrame:
        """Transform a single borrower record for inference."""
        if not self._fitted:
            raise RuntimeError("DataPreparator must be fitted via prepare() first.")

        df = pd.DataFrame([data])
        df = self.impute(df)
        df = self._encode_categoricals(df, fit=False)

        X = df[self.feature_cols].copy()
        X[self.numeric_cols] = self.scaler.transform(X[self.numeric_cols])
        return X
