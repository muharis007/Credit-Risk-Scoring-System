# Credit Risk Scoring System

A machine learning project that predicts how likely a loan is to default, finds the most profitable approval threshold, and stress-tests a loan portfolio.

It uses **synthetic data** and is a learning project. It isn't suitable for real lending decisions.

## What it does

- **Predicts default** with logistic regression and XGBoost, then compares them.
- **Chooses an approval threshold** by simulated profit, rather than using a default of 0.5.
- **Simulates a $10 million portfolio** with 5,000 Monte Carlo trials, including Value at Risk and Expected Shortfall.
- **Stress-tests it** by raising every default probability by 20%.
- **Explains predictions** with SHAP.
- **Serves results** through a FastAPI service and an interactive dashboard.

## Results

These are from running `python main.py` with its fixed random seed: 25,000 synthetic loans, 5,000 of them held out for testing. Exact numbers may vary slightly with library versions.

| Metric (threshold 0.5) | Logistic regression | XGBoost |
|---|---|---|
| ROC-AUC | **0.767** | 0.755 |
| Average precision | **0.502** | 0.491 |
| Recall | **0.711** | 0.674 |
| Precision | 0.399 | **0.409** |

Logistic regression slightly beats XGBoost on ROC-AUC. That makes sense here, because the synthetic defaults are generated from a logistic formula. The rest of the pipeline uses XGBoost.

At the chosen threshold of 0.30, the model approves 32% of test loans and 7.3% of those default, compared with 23% across all loans. The simulation assumes $2,000 profit for a good loan and a $15,000 loss for a default.

## Run it

You need Python 3.9 or later.

```bash
git clone https://github.com/muharis007/Credit-Risk-Scoring-System.git
cd Credit-Risk-Scoring-System
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

This creates the dataset, trained models and charts in `data/`, `models/` and `outputs/`. Run it before starting either server below.

**Interactive dashboard**, at [localhost:8000](http://localhost:8000):

```bash
uvicorn src.interactive_api:app --port 8000
```

**Prediction API**, with documentation at [localhost:8000/docs](http://localhost:8000/docs):

```bash
uvicorn src.api:app --port 8000
```

**Prediction API in Docker**, which trains the models during the build:

```bash
docker build -t credit-risk-api .
docker run -p 8000:8000 credit-risk-api
```

**Tests:**

```bash
python -m pytest
```

## Example request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"loan_amount": 15000, "interest_rate": 12.5, "annual_income": 65000,
       "dti": 15.0, "employment_length": 5, "credit_history_years": 10,
       "home_ownership": "MORTGAGE", "purpose": "debt_consolidation",
       "open_accounts": 8, "total_credit_limit": 45000,
       "revol_utilization": 35.0, "inquiries_last_6mo": 1,
       "delinquencies_2yr": 0, "months_since_delinq": null, "pub_record": 0}'
```

```json
{
  "default_probability": 0.3632,
  "decision": "REJECT",
  "risk_tier": "VERY_HIGH",
  "threshold_used": 0.3,
  "top_risk_factors": ["No significant risk factors identified"]
}
```

## Limitations

- **Synthetic data** can't capture how real borrowers behave.
- **Probabilities run high.** XGBoost is weighted to catch more defaults, so its scores overstate the true risk. The example above shows this: a borrower with no flagged risk factors is still rejected. Calibrating the scores is the most useful next step.
- **The threshold is chosen on the test set**, so its profit figure is optimistic.
- **Loss on default is fixed at 75%** in the portfolio simulation.
- **Fairness hasn't been audited.** No protected characteristics are included, but other features could act as stand-ins for them.

## Where things are

| Path | Contents |
|---|---|
| `main.py` | Runs the full pipeline |
| `src/dataset.py`, `src/preparation.py` | Synthetic data and preparation |
| `src/baseline_model.py`, `src/advanced_model.py` | Logistic regression and XGBoost |
| `src/threshold_optimizer.py` | Approval threshold |
| `src/portfolio_simulation.py`, `src/stress_testing.py` | Portfolio and stress tests |
| `src/explainability.py` | SHAP |
| `src/api.py`, `src/interactive_api.py` | Prediction API and dashboard server |
| `tests/` | Automated tests |

Built by [Muhammad Haris Imran](https://github.com/muharis007).
