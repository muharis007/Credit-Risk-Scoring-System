"""
STEP 6 — Portfolio Simulation
===============================
Simulate a $10 million lending portfolio to estimate real-world financial
outcomes, risk metrics, and stress-test resilience.

Key Concepts
------------
**Model Risk**:
  The risk that the model itself is wrong — mis-specified features, biased
  training data, or structural shifts in borrower behavior. We quantify this
  by examining the gap between predicted and realized default rates.

**Scenario Risk**:
  The risk that macroeconomic conditions deviate from the training distribution.
  A model trained on 2015-2019 data cannot predict COVID-19-era default spikes.
  Scenario analysis applies multiplicative shocks to default probabilities.

**Stress Testing Logic**:
  Regulators (Fed CCAR/DFAST, EBA) require banks to demonstrate capital
  adequacy under adverse scenarios. We simulate a "downturn" by increasing
  each borrower's PD by 20%, capped at 1.0, and recompute portfolio metrics.

**Value at Risk (Simplified)**:
  VaR estimates the maximum loss at a given confidence level. We use a
  Monte Carlo approach: simulate many portfolio outcomes by drawing defaults
  from Bernoulli(PD) for each loan, then take the 95th/99th percentile of
  the loss distribution.
"""

import numpy as np
import pandas as pd
from typing import Dict


class PortfolioSimulator:
    """Simulate a fixed-size lending portfolio and compute risk metrics."""

    def __init__(
        self,
        portfolio_size: float = 10_000_000.0,
        avg_loan_size: float = 15_000.0,
        avg_interest_income_rate: float = 0.08,  # 8% annualized net interest margin
        avg_lgd: float = 0.75,  # Loss-given-default 75%
        seed: int = 42,
    ):
        self.portfolio_size = portfolio_size
        self.avg_loan_size = avg_loan_size
        self.avg_interest_income_rate = avg_interest_income_rate
        self.avg_lgd = avg_lgd
        self.n_loans = int(portfolio_size / avg_loan_size)
        self.seed = seed

    def simulate_portfolio(
        self,
        default_probs: np.ndarray,
        threshold: float,
        n_simulations: int = 5_000,
    ) -> Dict:
        """
        Monte Carlo simulation of portfolio outcomes.

        Parameters
        ----------
        default_probs : np.ndarray
            Predicted default probabilities for each borrower.
        threshold : float
            Approval threshold — approve if PD < threshold.
        n_simulations : int
            Number of Monte Carlo trials.

        Returns
        -------
        dict with base-case metrics and VaR estimates.
        """
        rng = np.random.RandomState(self.seed)

        # Filter to approved borrowers
        approved_mask = default_probs < threshold
        approved_pds = default_probs[approved_mask]

        if len(approved_pds) == 0:
            return {"error": "No loans approved at this threshold"}

        # Scale to portfolio size (sample with replacement if needed)
        if len(approved_pds) < self.n_loans:
            indices = rng.choice(len(approved_pds), size=self.n_loans, replace=True)
            portfolio_pds = approved_pds[indices]
        else:
            indices = rng.choice(len(approved_pds), size=self.n_loans, replace=False)
            portfolio_pds = approved_pds[indices]

        # ── Base Case Metrics ───────────────────────────────────────
        expected_default_rate = portfolio_pds.mean()
        expected_defaults = expected_default_rate * self.n_loans
        expected_loss = expected_defaults * self.avg_loan_size * self.avg_lgd
        expected_income = self.n_loans * self.avg_loan_size * self.avg_interest_income_rate
        expected_return = expected_income - expected_loss
        expected_roi = expected_return / self.portfolio_size

        # ── Monte Carlo Simulation ──────────────────────────────────
        losses = np.zeros(n_simulations)
        for i in range(n_simulations):
            defaults = rng.binomial(1, portfolio_pds)
            n_defaults = defaults.sum()
            losses[i] = n_defaults * self.avg_loan_size * self.avg_lgd

        net_outcomes = expected_income - losses

        var_95 = np.percentile(losses, 95)
        var_99 = np.percentile(losses, 99)
        expected_shortfall_95 = losses[losses >= var_95].mean()

        results = {
            "portfolio_size": self.portfolio_size,
            "n_loans": self.n_loans,
            "avg_loan_size": self.avg_loan_size,
            "threshold": threshold,
            "expected_default_rate": expected_default_rate,
            "expected_defaults": expected_defaults,
            "expected_interest_income": expected_income,
            "expected_credit_loss": expected_loss,
            "expected_net_return": expected_return,
            "expected_roi": expected_roi,
            "var_95": var_95,
            "var_99": var_99,
            "expected_shortfall_95": expected_shortfall_95,
            "loss_std": losses.std(),
            "worst_case_loss": losses.max(),
            "best_case_loss": losses.min(),
        }

        self._print_base_results(results)
        return results

    def stress_test(
        self,
        default_probs: np.ndarray,
        threshold: float,
        stress_multiplier: float = 1.20,
        n_simulations: int = 5_000,
    ) -> Dict:
        """
        Stress test: increase all default probabilities by a factor.

        A 20% stress multiplier simulates a moderate economic downturn
        (comparable to a Fed CCAR "adverse" scenario, not "severely adverse").

        Parameters
        ----------
        stress_multiplier : float
            Multiplicative shock applied to all PDs. 1.20 = +20%.
        """
        rng = np.random.RandomState(self.seed + 1)

        # Apply stress to PDs (cap at 1.0)
        stressed_pds = np.minimum(default_probs * stress_multiplier, 1.0)

        # Re-approve with original PDs (we already approved these borrowers)
        approved_mask = default_probs < threshold
        stressed_approved_pds = stressed_pds[approved_mask]

        if len(stressed_approved_pds) == 0:
            return {"error": "No loans approved at this threshold"}

        if len(stressed_approved_pds) < self.n_loans:
            indices = rng.choice(len(stressed_approved_pds), size=self.n_loans, replace=True)
            portfolio_pds = stressed_approved_pds[indices]
        else:
            indices = rng.choice(len(stressed_approved_pds), size=self.n_loans, replace=False)
            portfolio_pds = stressed_approved_pds[indices]

        expected_default_rate = portfolio_pds.mean()
        expected_defaults = expected_default_rate * self.n_loans
        expected_loss = expected_defaults * self.avg_loan_size * self.avg_lgd
        expected_income = self.n_loans * self.avg_loan_size * self.avg_interest_income_rate
        expected_return = expected_income - expected_loss

        # Monte Carlo under stress
        losses = np.zeros(n_simulations)
        for i in range(n_simulations):
            defaults = rng.binomial(1, portfolio_pds)
            losses[i] = defaults.sum() * self.avg_loan_size * self.avg_lgd

        var_95 = np.percentile(losses, 95)
        var_99 = np.percentile(losses, 99)

        results = {
            "scenario": f"Downturn (+{(stress_multiplier-1)*100:.0f}% PD)",
            "stressed_default_rate": expected_default_rate,
            "stressed_expected_loss": expected_loss,
            "stressed_net_return": expected_return,
            "stressed_roi": expected_return / self.portfolio_size,
            "stressed_var_95": var_95,
            "stressed_var_99": var_99,
        }

        self._print_stress_results(results, stress_multiplier)
        return results

    # ── Reporting ───────────────────────────────────────────────────────

    @staticmethod
    def _print_base_results(r: Dict):
        print("\n" + "=" * 65)
        print("  PORTFOLIO SIMULATION — Base Case")
        print("=" * 65)
        print(f"  Portfolio size:          ${r['portfolio_size']:>14,.0f}")
        print(f"  Number of loans:         {r['n_loans']:>14,}")
        print(f"  Average loan size:       ${r['avg_loan_size']:>14,.0f}")
        print(f"  Approval threshold:      {r['threshold']:>14.3f}")
        print(f"  ---")
        print(f"  Expected default rate:   {r['expected_default_rate']:>13.2%}")
        print(f"  Expected defaults:       {r['expected_defaults']:>14,.0f}")
        print(f"  ---")
        print(f"  Interest income:         ${r['expected_interest_income']:>14,.0f}")
        print(f"  Expected credit loss:    ${r['expected_credit_loss']:>14,.0f}")
        print(f"  NET RETURN:              ${r['expected_net_return']:>14,.0f}")
        print(f"  ROI:                     {r['expected_roi']:>13.2%}")
        print(f"  ---")
        print(f"  VaR (95%):               ${r['var_95']:>14,.0f}")
        print(f"  VaR (99%):               ${r['var_99']:>14,.0f}")
        print(f"  Expected Shortfall (95): ${r['expected_shortfall_95']:>14,.0f}")
        print(f"  Loss Std Dev:            ${r['loss_std']:>14,.0f}")
        print("=" * 65)

    @staticmethod
    def _print_stress_results(r: Dict, multiplier: float):
        print("\n" + "=" * 65)
        print(f"  STRESS TEST — Economic Downturn (+{(multiplier-1)*100:.0f}% PD Increase)")
        print("=" * 65)
        print(f"  Stressed default rate:   {r['stressed_default_rate']:>13.2%}")
        print(f"  Stressed credit loss:    ${r['stressed_expected_loss']:>14,.0f}")
        print(f"  Stressed net return:     ${r['stressed_net_return']:>14,.0f}")
        print(f"  Stressed ROI:            {r['stressed_roi']:>13.2%}")
        print(f"  Stressed VaR (95%):      ${r['stressed_var_95']:>14,.0f}")
        print(f"  Stressed VaR (99%):      ${r['stressed_var_99']:>14,.0f}")
        print("=" * 65)
