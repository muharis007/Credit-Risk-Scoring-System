# Credit Risk Scoring System

A production-quality machine learning system for predicting consumer loan defaults, optimizing lending decisions, and simulating portfolio-level financial outcomes.

---

## Business Problem

Consumer lenders face a fundamental tradeoff: **approve more loans to grow revenue, or tighten standards to reduce default losses**. Manual underwriting doesn't scale, and naïve approval rules (e.g., "FICO > 680") leave significant risk unpriced.

This system builds a data-driven credit risk model that:
- Predicts the probability of default (PD) for each loan application
- Optimizes the approval threshold to maximize portfolio profit
- Quantifies portfolio risk under normal and stressed economic conditions
- Provides explainable, auditable predictions suitable for regulatory review

---

## Technical Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                     Credit Risk Scoring System                   │
├──────────────┬───────────────┬────────────────┬──────────────────┤
│   Dataset    │  Preparation  │    Modeling     │   Deployment     │
│  Generation  │   Pipeline    │   & Evaluation  │     Layer        │
├──────────────┼───────────────┼────────────────┼──────────────────┤
│ • Synthetic  │ • Missing     │ • Logistic Reg │ • FastAPI REST   │
│   LendingClub│   value       │   (baseline)   │   /predict       │
│   -calibrated│   imputation  │ • XGBoost      │ • Dockerized     │
│ • 25K loans  │ • Outlier     │   (advanced)   │ • Real-time      │
│ • 15 features│   detection   │ • Threshold    │   scoring        │
│ • ~15-20%    │ • Stratified  │   optimization │ • Risk tiers     │
│   default    │   split       │ • SHAP         │ • Adverse action │
│   rate       │ • Scaling     │   explainability│  reasons        │
└──────────────┴───────────────┴────────────────┴──────────────────┘
```

### Project Structure

```
Credit-Risk-Scoring-System/
├── main.py                    # Full pipeline orchestrator
├── src/
│   ├── __init__.py
│   ├── dataset.py             # Step 1: Data generation
│   ├── preparation.py         # Step 2: Data preparation
│   ├── baseline_model.py      # Step 3: Logistic Regression
│   ├── advanced_model.py      # Step 4: XGBoost
│   ├── threshold_optimizer.py # Step 5: Threshold optimization
│   ├── portfolio_simulation.py# Step 6: $10M portfolio simulation
│   ├── explainability.py      # Step 7: SHAP explainability
│   ├── visualization.py       # Plotting utilities
│   └── api.py                 # Step 8: FastAPI deployment
├── Dockerfile
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Model Methodology

### Feature Engineering

| Feature | Economic Rationale |
|---|---|
| `interest_rate` | Higher rates → adverse selection (riskier borrowers) |
| `dti` | Debt-to-income ratio measures repayment capacity |
| `delinquencies_2yr` | Past delinquency is the strongest predictor of future default |
| `annual_income` | Higher income → better debt-service capacity |
| `revol_utilization` | High credit utilization signals financial stress |
| `credit_history_years` | Longer history → lower uncertainty for the lender |
| `employment_length` | Job tenure proxies income stability |
| `inquiries_last_6mo` | Credit-seeking behavior is a risk signal |

### Baseline: Logistic Regression

- Industry-standard model for credit scoring due to regulatory interpretability
- Coefficients represent log-odds changes → directly convertible to odds ratios
- Class-weight balancing to handle imbalanced default rate
- Serves as the interpretability benchmark

### Advanced: XGBoost

- Gradient-boosted trees capturing non-linear feature interactions
- Higher predictive power than logistic regression
- Dynamic `scale_pos_weight` for class imbalance
- Compared on ROC-AUC, Precision-Recall curves, and calibration

### Threshold Optimization

The default 0.5 cutoff is **not used**. Instead:
1. Simulate lending outcomes across thresholds [0.05, 0.70]
2. Compute net profit = (good loans × $2,000 profit) − (defaults × $15,000 loss)
3. Select the threshold maximizing total portfolio profit
4. This balances growth (approval rate) against risk (default rate)

---

## Financial Interpretation

### Portfolio Simulation

A **$10 million lending portfolio** is simulated with:
- **Monte Carlo simulation** (5,000 trials) for loss distribution
- **Value at Risk (VaR)** at 95th and 99th percentiles
- **Expected Shortfall** (Conditional VaR) for tail risk

### Stress Testing

An **economic downturn scenario** increases all default probabilities by 20%, simulating:
- Increased unemployment
- Reduced income
- Tighter credit conditions

This follows the logic of Federal Reserve CCAR/DFAST stress tests (simplified).

### Key Risk Metrics

| Metric | Description |
|---|---|
| Expected Default Rate | Weighted average PD of approved portfolio |
| Expected Credit Loss | PD × LGD × Exposure |
| Net Return | Interest income − credit losses |
| VaR (95%) | Maximum loss exceeded only 5% of the time |
| Expected Shortfall | Average loss in the worst 5% of scenarios |

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Full Pipeline

```bash
python main.py
```

This generates all models, evaluations, plots, and artifacts.

### 3. Start API Server

```bash
uvicorn src.api:app --reload --port 8000
```

### 4. Make a Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "loan_amount": 15000,
    "interest_rate": 12.5,
    "annual_income": 65000,
    "dti": 15.0,
    "employment_length": 5,
    "credit_history_years": 10,
    "home_ownership": "MORTGAGE",
    "purpose": "debt_consolidation",
    "open_accounts": 8,
    "total_credit_limit": 45000,
    "revol_utilization": 35.0,
    "inquiries_last_6mo": 1,
    "delinquencies_2yr": 0,
    "months_since_delinq": null,
    "pub_record": 0
  }'
```

**Example Response:**
```json
{
  "default_probability": 0.0732,
  "decision": "APPROVE",
  "risk_tier": "MEDIUM",
  "threshold_used": 0.20,
  "top_risk_factors": ["No significant risk factors identified"]
}
```

### 5. Docker Deployment

```bash
docker build -t credit-risk-api .
docker run -p 8000:8000 credit-risk-api
```

---

## Limitations

1. **Synthetic data**: The dataset is generated to approximate LendingClub distributions but cannot capture real-world correlation structures, temporal patterns, or regime changes.

2. **No temporal validation**: A production system should use time-based train/test splits to simulate forward-looking deployment conditions.

3. **Static threshold**: The optimal threshold is computed once; in practice, it should be recalibrated periodically as portfolio composition and economic conditions evolve.

4. **Single-period analysis**: The portfolio simulation assumes a single cohort. Real portfolios are rolling, with vintage-level performance tracking.

5. **No reject inference**: The model is trained only on originated loans (approved applicants). The true default rate of rejected applicants is unknown, introducing selection bias.

6. **Simplified LGD**: Loss-given-default is assumed constant (75%). In practice, LGD varies by collateral type, recovery process, and economic conditions.

7. **No protected-class audit**: While no protected features are included, proxy discrimination through correlated features (e.g., zip code) has not been tested.

---

## Future Improvements

- **Real dataset integration** — Connect to LendingClub or Kaggle datasets for external validation
- **Reject inference** — Implement techniques (e.g., Heckman correction) to account for selection bias
- **Model monitoring** — Add data drift detection (PSI, KS-test) and automated retraining triggers
- **A/B testing framework** — Champion/challenger model comparison in production
- **Fairness audit** — Disparate impact analysis across demographic proxies
- **Vintage analysis** — Track cohort performance over time
- **Dynamic pricing** — Risk-adjusted interest rate recommendations
- **Ensemble stacking** — Combine logistic regression and XGBoost for calibrated + performant scoring
- **CI/CD pipeline** — Automated testing, model validation, and deployment via GitHub Actions

---

## API Documentation

Once the server is running, interactive API documentation is available at:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

*Built as a demonstration of production ML engineering for credit risk assessment.*
