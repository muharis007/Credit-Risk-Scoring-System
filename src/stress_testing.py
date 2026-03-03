"""
Stress Testing — Scenario Analysis Engine
===========================================
Wraps the existing PortfolioSimulator with an ergonomic API for the
interactive dashboard.  Adds base-vs-stressed comparison, multi-scenario
sweeps, and integrates with validation_rules.portfolio_guardrails().

Design Notes
------------
We deliberately keep the Monte Carlo logic inside PortfolioSimulator and
treat *this* module as the orchestration layer.  That way:
  - PortfolioSimulator can still be used independently for batch pipeline runs.
  - This module handles user-facing concerns: parameter packing, comparison
    formatting, and warning generation.
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Tuple

from src.portfolio_simulation import PortfolioSimulator
from src.validation_rules import portfolio_guardrails


# ═══════════════════════════════════════════════════════════════════════
# Single-scenario simulation helper
# ═══════════════════════════════════════════════════════════════════════

def run_portfolio(
    default_probs: np.ndarray,
    threshold: float = 0.20,
    portfolio_size: float = 10_000_000,
    avg_loan: float = 15_000,
    interest_rate: float = 0.08,
    lgd: float = 0.75,
    n_simulations: int = 3_000,
    seed: int = 42,
) -> Dict:
    """
    Run the base-case portfolio simulation.
    Returns a dict of cleaned metrics ready for JSON serialisation.
    """
    sim = PortfolioSimulator(
        portfolio_size=portfolio_size,
        avg_loan_size=avg_loan,
        avg_interest_income_rate=interest_rate,
        avg_lgd=lgd,
        seed=seed,
    )
    raw = sim.simulate_portfolio(default_probs, threshold, n_simulations)
    if "error" in raw:
        return raw
    return _clean(raw)


# ═══════════════════════════════════════════════════════════════════════
# Base vs Stressed comparison (primary dashboard API)
# ═══════════════════════════════════════════════════════════════════════

def compare_base_vs_stress(
    default_probs: np.ndarray,
    threshold: float = 0.20,
    stress_multiplier: float = 1.20,
    portfolio_size: float = 10_000_000,
    avg_loan: float = 15_000,
    interest_rate: float = 0.08,
    lgd: float = 0.75,
    n_simulations: int = 3_000,
    seed: int = 42,
) -> Dict:
    """
    Run base + stress and return a combined comparison dict with warnings.

    Returns
    -------
    {
      "base": { ... base metrics ... },
      "stressed": { ... stressed metrics ... },
      "delta": { ... change metrics ... },
      "warnings": [ { level, field, msg } ... ],
    }
    """
    sim = PortfolioSimulator(
        portfolio_size=portfolio_size,
        avg_loan_size=avg_loan,
        avg_interest_income_rate=interest_rate,
        avg_lgd=lgd,
        seed=seed,
    )

    base_raw = sim.simulate_portfolio(default_probs, threshold, n_simulations)
    if "error" in base_raw:
        return {"error": base_raw["error"]}

    stress_raw = sim.stress_test(
        default_probs, threshold, stress_multiplier, n_simulations,
    )
    if "error" in stress_raw:
        return {"error": stress_raw["error"]}

    base = _clean(base_raw)
    stressed = _clean_stress(stress_raw)

    # ── Delta metrics ──
    delta = {
        "default_rate_change": round(
            stressed["default_rate"] - base["default_rate"], 4,
        ),
        "loss_change": round(
            stressed["expected_loss"] - base["expected_loss"], 2,
        ),
        "profit_change": round(
            stressed["net_return"] - base["net_return"], 2,
        ),
        "roi_change": round(
            stressed["roi"] - base["roi"], 4,
        ),
    }

    # ── Dynamic guardrails ──
    warnings = portfolio_guardrails(
        portfolio_size=portfolio_size,
        base_loss=base["expected_loss"],
        base_profit=base["net_return"],
        stressed_loss=stressed["expected_loss"],
        stressed_profit=stressed["net_return"],
    )

    return {
        "base": base,
        "stressed": stressed,
        "delta": delta,
        "warnings": warnings,
        "stress_multiplier": stress_multiplier,
    }


# ═══════════════════════════════════════════════════════════════════════
# Multi-scenario stress sweep  (for sensitivity charts)
# ═══════════════════════════════════════════════════════════════════════

def stress_sweep(
    default_probs: np.ndarray,
    threshold: float = 0.20,
    multipliers: Optional[List[float]] = None,
    portfolio_size: float = 10_000_000,
    avg_loan: float = 15_000,
    interest_rate: float = 0.08,
    lgd: float = 0.75,
    n_simulations: int = 1_000,
    seed: int = 42,
) -> List[Dict]:
    """
    Sweep across multiple stress multipliers and return a list of
    { multiplier, default_rate, expected_loss, net_return, roi }.
    Useful for charting a stress-sensitivity curve.
    """
    if multipliers is None:
        multipliers = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0]

    results = []
    for m in multipliers:
        sim = PortfolioSimulator(
            portfolio_size=portfolio_size,
            avg_loan_size=avg_loan,
            avg_interest_income_rate=interest_rate,
            avg_lgd=lgd,
            seed=seed,
        )
        if m == 1.0:
            raw = sim.simulate_portfolio(default_probs, threshold, n_simulations)
            if "error" in raw:
                continue
            results.append({
                "multiplier": float(m),
                "default_rate": round(float(raw["expected_default_rate"]), 4),
                "expected_loss": round(float(raw["expected_credit_loss"]), 2),
                "net_return": round(float(raw["expected_net_return"]), 2),
                "roi": round(float(raw["expected_roi"]), 4),
            })
        else:
            raw = sim.stress_test(
                default_probs, threshold, m, n_simulations,
            )
            if "error" in raw:
                continue
            results.append({
                "multiplier": float(m),
                "default_rate": round(float(raw["stressed_default_rate"]), 4),
                "expected_loss": round(float(raw["stressed_expected_loss"]), 2),
                "net_return": round(float(raw["stressed_net_return"]), 2),
                "roi": round(float(raw["stressed_roi"]), 4),
            })
    return results


# ═══════════════════════════════════════════════════════════════════════
# Internal helpers — normalise PortfolioSimulator output dicts
# ═══════════════════════════════════════════════════════════════════════

def _clean(raw: Dict) -> Dict:
    """Normalise base-case output into a flat, JSON-friendly dict."""
    return {
        "portfolio_size": float(raw["portfolio_size"]),
        "n_loans": int(raw["n_loans"]),
        "avg_loan_size": float(raw["avg_loan_size"]),
        "threshold": float(raw["threshold"]),
        "default_rate": round(float(raw["expected_default_rate"]), 4),
        "expected_defaults": round(float(raw["expected_defaults"]), 1),
        "interest_income": round(float(raw["expected_interest_income"]), 2),
        "expected_loss": round(float(raw["expected_credit_loss"]), 2),
        "net_return": round(float(raw["expected_net_return"]), 2),
        "roi": round(float(raw["expected_roi"]), 4),
        "var_95": round(float(raw["var_95"]), 2),
        "var_99": round(float(raw["var_99"]), 2),
        "expected_shortfall_95": round(float(raw["expected_shortfall_95"]), 2),
    }


def _clean_stress(raw: Dict) -> Dict:
    """Normalise stress-case output."""
    return {
        "scenario": str(raw["scenario"]),
        "default_rate": round(float(raw["stressed_default_rate"]), 4),
        "expected_loss": round(float(raw["stressed_expected_loss"]), 2),
        "net_return": round(float(raw["stressed_net_return"]), 2),
        "roi": round(float(raw["stressed_roi"]), 4),
        "var_95": round(float(raw["stressed_var_95"]), 2),
        "var_99": round(float(raw["stressed_var_99"]), 2),
    }
