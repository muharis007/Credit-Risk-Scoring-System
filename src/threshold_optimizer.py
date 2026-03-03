"""
STEP 5 - Threshold Optimization
=================================
In production credit scoring, the default probability threshold that separates
"approve" from "reject" is a **business decision**, not a statistical one.
Using 0.5 is arbitrary and suboptimal.

Business Tradeoff: Growth vs Risk
---------------------------------
- **Lower threshold** (e.g., 0.10): Reject more aggressively → fewer defaults,
  but also fewer loans originated → less revenue.
- **Higher threshold** (e.g., 0.40): Approve more borrowers → more revenue,
  but higher default rate → larger losses.

The optimal threshold maximizes **expected portfolio profit**:

    E[Profit] = Σ (approved & non-default) × profit_per_loan
              - Σ (approved & default) × loss_per_default

How Threshold Affects Portfolio Quality
---------------------------------------
Lower thresholds:
  ✓ Better credit quality of approved pool
  ✓ Lower provision requirements
  ✓ Higher ROE per loan
  ✗ Smaller loan book
  ✗ Higher customer acquisition cost per funded loan

Higher thresholds:
  ✓ Larger loan book → more interest income
  ✓ More competitive (higher approval rates)
  ✗ Higher default rates → larger loss reserves
  ✗ Increased regulatory scrutiny
  ✗ Potential adverse selection (riskier mix)
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple


class ThresholdOptimizer:
    """
    Simulate lending P&L across probability thresholds to find the
    economically optimal decision boundary.
    """

    def __init__(
        self,
        profit_per_good_loan: float = 2_000.0,
        loss_per_default: float = 15_000.0,
    ):
        """
        Parameters
        ----------
        profit_per_good_loan : float
            Average net interest income earned from a performing loan over
            its lifetime. Typical range: $1,500-$3,000 for unsecured consumer.
        loss_per_default : float
            Average loss-given-default. Includes outstanding principal minus
            recovery. LGD on unsecured consumer ≈ 70-85% of balance.
        """
        self.profit_good = profit_per_good_loan
        self.loss_default = loss_per_default

    def simulate(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        thresholds: np.ndarray = None,
    ) -> pd.DataFrame:
        """
        Simulate portfolio outcomes across a range of thresholds.

        Decision rule: if P(default) < threshold → APPROVE, else REJECT.

        Returns
        -------
        pd.DataFrame with columns:
            threshold, n_approved, n_rejected, approval_rate,
            n_defaults_approved, default_rate_approved,
            total_profit, total_loss, net_profit, profit_per_loan
        """
        if thresholds is None:
            thresholds = np.arange(0.05, 0.70, 0.01)

        results = []
        n_total = len(y_true)

        for t in thresholds:
            approved = y_prob < t  # approve if predicted default prob is below threshold
            n_approved = approved.sum()
            n_rejected = n_total - n_approved

            if n_approved == 0:
                results.append({
                    "threshold": t,
                    "n_approved": 0,
                    "n_rejected": n_total,
                    "approval_rate": 0.0,
                    "n_defaults_approved": 0,
                    "default_rate_approved": 0.0,
                    "total_profit": 0.0,
                    "total_loss": 0.0,
                    "net_profit": 0.0,
                    "profit_per_loan": 0.0,
                })
                continue

            y_approved = y_true[approved]
            n_defaults = y_approved.sum()
            n_good = n_approved - n_defaults

            total_profit = n_good * self.profit_good
            total_loss = n_defaults * self.loss_default
            net = total_profit - total_loss

            results.append({
                "threshold": round(t, 3),
                "n_approved": int(n_approved),
                "n_rejected": int(n_rejected),
                "approval_rate": round(n_approved / n_total, 4),
                "n_defaults_approved": int(n_defaults),
                "default_rate_approved": round(n_defaults / n_approved, 4) if n_approved else 0,
                "total_profit": round(total_profit, 2),
                "total_loss": round(total_loss, 2),
                "net_profit": round(net, 2),
                "profit_per_loan": round(net / n_approved, 2) if n_approved else 0,
            })

        df = pd.DataFrame(results)
        return df

    def find_optimal(self, sim_df: pd.DataFrame) -> Dict:
        """Find threshold that maximizes net portfolio profit."""
        best_idx = sim_df["net_profit"].idxmax()
        best = sim_df.loc[best_idx].to_dict()

        print("\n" + "=" * 65)
        print("  THRESHOLD OPTIMIZATION RESULTS")
        print("=" * 65)
        print(f"  Optimal threshold:       {best['threshold']:.3f}")
        print(f"  Approval rate:           {best['approval_rate']:.1%}")
        print(f"  Loans approved:          {int(best['n_approved']):,}")
        print(f"  Defaults in approved:    {int(best['n_defaults_approved']):,}")
        print(f"  Default rate (approved): {best['default_rate_approved']:.2%}")
        print(f"  ---")
        print(f"  Total profit (good):     ${best['total_profit']:,.0f}")
        print(f"  Total loss (defaults):   ${best['total_loss']:,.0f}")
        print(f"  NET PROFIT:              ${best['net_profit']:,.0f}")
        print(f"  Profit per loan:         ${best['profit_per_loan']:,.0f}")
        print("=" * 65)

        return best

    def compare_thresholds(self, sim_df: pd.DataFrame) -> None:
        """Print a summary table of key thresholds."""
        key_thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
        print("\n  Threshold Comparison:")
        print(f"  {'Thresh':>7s} {'Appr%':>7s} {'DefRate':>8s} {'NetProfit':>12s} {'$/Loan':>8s}")
        print("  " + "-" * 46)
        for t in key_thresholds:
            row = sim_df.loc[(sim_df["threshold"] - t).abs().idxmin()]
            print(
                f"  {row['threshold']:>7.2f} "
                f"{row['approval_rate']:>6.1%} "
                f"{row['default_rate_approved']:>7.2%} "
                f"${row['net_profit']:>11,.0f} "
                f"${row['profit_per_loan']:>7,.0f}"
            )
