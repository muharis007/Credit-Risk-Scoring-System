"""
STEP 1 - Dataset Generation & Feature Engineering
===================================================
Generates a realistic synthetic credit risk dataset modeled after LendingClub data.

We use synthetic data calibrated to real-world distributions so the project is
fully reproducible without requiring external data downloads. Every feature is
chosen because it has a well-documented economic relationship with default risk.

Feature Rationale
-----------------
| Feature              | Why It Predicts Default                                          |
|----------------------|------------------------------------------------------------------|
| loan_amount          | Larger loans → higher absolute loss exposure                     |
| interest_rate        | Higher rates are assigned to riskier borrowers (adverse selection)|
| annual_income        | Higher income → better capacity to service debt                  |
| dti                  | Debt-to-income ratio measures leverage / repayment burden        |
| employment_length    | Longer tenure → income stability                                |
| credit_history_years | Longer history → more data for scoring, lower uncertainty        |
| home_ownership       | Homeowners have collateral / lower mobility → lower risk         |
| purpose              | Loan purpose signals risk (e.g., small-business riskier)         |
| open_accounts        | Proxy for credit utilization behavior                            |
| total_credit_limit   | Higher limits → lender confidence signal                         |
| revol_utilization    | High revolving utilization → financial stress                    |
| inquiries_last_6mo   | Many recent inquiries → credit-seeking behavior (risk signal)    |
| delinquencies_2yr    | Past delinquency is strongest predictor of future default        |
| months_since_delinq  | More recent delinquency → higher risk                            |
| pub_record           | Public records (bankruptcies) → severe credit events             |

Assumptions & Limitations
-------------------------
- Synthetic data cannot capture real-world correlation structures perfectly.
- The default rate (~15-20%) is calibrated to subprime/near-prime segments.
- Feature distributions approximate LendingClub summary statistics.
- No protected-class features (race, gender) are included to avoid
  embedding discriminatory signals, but real-world models must still be
  audited for disparate impact through proxy variables.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_credit_dataset(n_samples: int = 25_000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic synthetic credit risk dataset.

    Parameters
    ----------
    n_samples : int
        Number of loan applications to simulate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Dataset with features and binary target `default` (1 = defaulted).
    """
    rng = np.random.RandomState(seed)

    # ── Continuous features (calibrated to LendingClub-like distributions) ──
    loan_amount = rng.lognormal(mean=9.5, sigma=0.6, size=n_samples).clip(1_000, 40_000)
    interest_rate = rng.normal(loc=13.0, scale=4.5, size=n_samples).clip(5.0, 30.0)
    annual_income = rng.lognormal(mean=11.0, sigma=0.7, size=n_samples).clip(15_000, 500_000)
    dti = rng.normal(loc=18.0, scale=8.0, size=n_samples).clip(0.0, 50.0)
    employment_length = rng.exponential(scale=5.0, size=n_samples).clip(0, 40).astype(int)
    credit_history_years = rng.normal(loc=12.0, scale=6.0, size=n_samples).clip(1, 45)
    open_accounts = rng.poisson(lam=10, size=n_samples).clip(1, 40)
    total_credit_limit = rng.lognormal(mean=10.5, sigma=0.8, size=n_samples).clip(5_000, 500_000)
    revol_utilization = rng.beta(a=2, b=5, size=n_samples) * 100  # 0-100%
    inquiries_last_6mo = rng.poisson(lam=1.2, size=n_samples).clip(0, 10)
    delinquencies_2yr = rng.poisson(lam=0.3, size=n_samples).clip(0, 8)
    months_since_delinq = np.where(
        delinquencies_2yr > 0,
        rng.exponential(scale=18, size=n_samples).clip(1, 120),
        0,
    )
    pub_record = rng.poisson(lam=0.05, size=n_samples).clip(0, 3)

    # ── Categorical features ──
    home_ownership = rng.choice(
        ["RENT", "OWN", "MORTGAGE"], size=n_samples, p=[0.40, 0.12, 0.48]
    )
    purpose = rng.choice(
        ["debt_consolidation", "credit_card", "home_improvement",
         "major_purchase", "small_business", "medical", "other"],
        size=n_samples,
        p=[0.40, 0.20, 0.10, 0.08, 0.07, 0.05, 0.10],
    )

    # ── Generate realistic default probability via logistic function ──
    # Coefficients reflect economic intuition (positive = increases default risk)
    # Intercept calibrated to produce ~15-18% overall default rate
    log_odds = (
        -1.8                                              # intercept (base ~14% default)
        + 0.30  * ((interest_rate - 13) / 4.5)            # higher rate → higher risk
        - 0.50  * ((annual_income - 60_000) / 40_000)     # higher income → lower risk
        + 0.55  * ((dti - 18) / 8)                        # higher DTI → higher risk
        - 0.20  * ((employment_length - 5) / 5)           # longer employment → lower risk
        - 0.30  * ((credit_history_years - 12) / 6)       # longer history → lower risk
        + 0.35  * ((revol_utilization - 30) / 20)         # high utilization → higher risk
        + 0.40  * (inquiries_last_6mo / 2)                # inquiry-seeking → higher risk
        + 0.80  * (delinquencies_2yr / 1.5)               # past delinquency → strongest signal
        + 0.30  * pub_record                              # public records → higher risk
        + 0.15  * ((loan_amount - 15_000) / 10_000)       # larger loan → slightly higher risk
        + 0.20  * np.where(home_ownership == "RENT", 1, 0)
        + 0.35  * np.where(purpose == "small_business", 1, 0)
    )

    default_prob = 1 / (1 + np.exp(-log_odds))
    default = rng.binomial(1, default_prob)

    # ── Introduce realistic missing values ──
    # Employment length: ~5% missing (self-employed / unreported)
    emp_mask = rng.random(n_samples) < 0.05
    employment_length = employment_length.astype(float)
    employment_length[emp_mask] = np.nan

    # Months since delinquency: missing where no delinquency
    months_since_delinq = months_since_delinq.astype(float)
    months_since_delinq[delinquencies_2yr == 0] = np.nan

    # Revolving utilization: ~2% missing
    revol_mask = rng.random(n_samples) < 0.02
    revol_utilization[revol_mask] = np.nan

    df = pd.DataFrame({
        "loan_amount": np.round(loan_amount, 2),
        "interest_rate": np.round(interest_rate, 2),
        "annual_income": np.round(annual_income, 2),
        "dti": np.round(dti, 2),
        "employment_length": employment_length,
        "credit_history_years": np.round(credit_history_years, 1),
        "home_ownership": home_ownership,
        "purpose": purpose,
        "open_accounts": open_accounts,
        "total_credit_limit": np.round(total_credit_limit, 2),
        "revol_utilization": np.round(revol_utilization, 2),
        "inquiries_last_6mo": inquiries_last_6mo,
        "delinquencies_2yr": delinquencies_2yr,
        "months_since_delinq": months_since_delinq,
        "pub_record": pub_record,
        "default": default,
    })

    return df


def save_dataset(df: pd.DataFrame, path: str = "data/raw/credit_risk.csv") -> Path:
    """Persist dataset to CSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[dataset] Saved {len(df):,} records → {out}")
    return out


if __name__ == "__main__":
    df = generate_credit_dataset()
    save_dataset(df)
    print(f"\nDefault rate: {df['default'].mean():.2%}")
    print(f"Shape: {df.shape}")
    print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
