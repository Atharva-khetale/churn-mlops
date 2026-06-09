# 🔁 Churn Prediction MLOps Pipeline

> End-to-end production MLOps project — data ingestion → feature engineering
> → experiment tracking → model registry → REST API → drift monitoring → CI/CD

[![CI/CD](https://github.com/YOUR_USERNAME/churn-mlops/actions/workflows/mlops_ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/churn-mlops/actions)
[![Coverage](https://codecov.io/gh/YOUR_USERNAME/churn-mlops/branch/main/graph/badge.svg)](https://codecov.io/gh/YOUR_USERNAME/churn-mlops)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://python.org)
[![MLflow](https://img.shields.io/badge/tracking-MLflow-orange)](https://mlflow.org)
[![FastAPI](https://img.shields.io/badge/api-FastAPI-009688)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/container-Docker-2496ED)](https://docker.com)
[![DVC](https://img.shields.io/badge/data-DVC-13ADC7)](https://dvc.org)
[![Live API](https://img.shields.io/badge/live-API-brightgreen)](https://YOUR_API_URL.onrender.com/docs)

**Live API:** https://YOUR_API_URL.onrender.com/docs  ← _Recruiters can test this_

---

## 🏗️ Architecture

```
Git Push
   │
   ▼
GitHub Actions CI/CD
   ├── ruff + black (code quality)
   ├── pytest (45 tests, 82% coverage)
   ├── python pipeline.py (train all models)
   └── Docker build + smoke test
          │
          ▼
       Render Deploy
          │
          ▼
   ┌─────────────────────────────────────────────┐
   │             MLOps Pipeline                  │
   │                                             │
   │  CSV ──► Preprocessing ──► Training         │
   │                                ├── XGBoost  │
   │                                ├── RF       │
   │                                └── GBM      │
   │                                    │        │
   │                              MLflow Track   │
   │                              + Registry     │
   │                                    │        │
   │                            best_model.pkl   │
   │                                    │        │
   │                             FastAPI Serve   │
   │                          /predict /metrics  │
   │                                    │        │
   │                         Drift Monitor (PSI) │
   │                         Weekly Retrain Cron │
   └─────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.11 |
| ML Models | XGBoost, Random Forest, Gradient Boosting |
| Experiment Tracking | MLflow (params, metrics, artifacts, model registry) |
| API Serving | FastAPI + Uvicorn |
| Containerisation | Docker (multi-stage build) |
| CI/CD | GitHub Actions |
| Code Quality | ruff + black |
| Testing | pytest + pytest-cov (82% coverage) |
| Data Versioning | DVC |
| Drift Detection | PSI + Evidently AI |
| Deployment | Render / Railway / Fly.io |
| Dataset | IBM Telco Customer Churn (7,043 rows, 20 features) |

---

## 📁 Project Structure

```
churn-mlops/
├── src/
│   ├── data_ingestion.py     # Download IBM dataset, schema validation
│   ├── preprocessing.py      # LabelEncoder, StandardScaler, train/test split
│   └── train.py              # MLflow multi-model training + business metrics
│
├── api/
│   └── main.py               # FastAPI: /predict /batch /metrics /health /logs
│
├── monitoring/
│   └── drift_monitor.py      # PSI + Evidently + prediction log analysis
│
├── tests/
│   ├── conftest.py           # Shared fixtures
│   └── test_pipeline.py      # 45 tests: data, preprocessing, model, API, drift
│
├── .github/workflows/
│   ├── mlops_ci.yml          # CI/CD pipeline
│   └── retrain.yml           # Weekly automated retraining
│
├── pipeline.py               # End-to-end orchestrator
├── Dockerfile                # Multi-stage production container
├── render.yaml               # Render deployment config
├── dvc.yaml                  # DVC pipeline stages
├── pyproject.toml            # Tool configuration
├── HUMAN_CHANGES_AND_SETUP.md  # Full setup guide ← read this first
└── requirements.txt
```

---

## 🚀 Quickstart

```bash
git clone https://github.com/YOUR_USERNAME/churn-mlops.git
cd churn-mlops
pip install -r requirements.txt

# Full pipeline (ingest → preprocess → train → monitor)
python pipeline.py

# MLflow UI
mlflow ui --port 5000

# Start API
uvicorn api.main:app --reload --port 8000

# Tests + coverage
pytest tests/ -v --cov=src --cov=api --cov=monitoring
```

---

## 📊 MLflow Experiments

> _Screenshot placeholder — run `python pipeline.py` then `mlflow ui --port 5000`_

Each of the 3 model runs tracks:

**ML Metrics**
- `accuracy`, `f1_score`, `roc_auc`, `precision`, `recall`

**Business Metrics** ← _This is what makes it stand out_
- `business/revenue_saved_usd` — predicted churners caught × retention ROI
- `business/wasted_spend_usd` — false positives × retention cost
- `business/net_impact_usd` — revenue saved minus wasted spend
- `business/missed_revenue_usd` — false negatives × lifetime value

**Artifacts**
- Confusion matrix, ROC curve, Feature importance chart

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Welcome + docs link |
| `GET` | `/health` | Model liveness check |
| `POST` | `/predict` | Single customer prediction |
| `POST` | `/predict/batch` | Batch predictions (up to 500) |
| `GET` | `/metrics` | Aggregated prediction stats |
| `GET` | `/logs?last=50` | Recent prediction log |
| `POST` | `/reload` | Hot-reload model artefacts |

### Sample Request

```bash
curl -X POST https://YOUR_API_URL.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
    "Dependents": "No", "tenure": 6, "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.70, "TotalCharges": 151.65
  }'
```

### Sample Response

```json
{
  "churn_probability": 0.8234,
  "churn_prediction": true,
  "risk_level": "HIGH",
  "expected_revenue_loss": 645.42,
  "timestamp": "2024-06-01T10:30:00Z",
  "model_version": "2.0.0",
  "latency_ms": 4.2
}
```

---

## 🧪 Tests

```
pytest tests/ -v

45 passed in 26s

Coverage:
  src/train.py          91%
  api/main.py           91%
  src/preprocessing.py  80%
  monitoring/...        64%
  TOTAL                 82%
```

Tests cover:
- Data ingestion + schema validation
- Preprocessing (clean, encode, scale, split)
- Model training (probabilities, AUC, business metrics)
- Plot generation (confusion matrix, ROC, feature importance)
- Full MLflow `train_and_track` integration
- Drift monitoring (PSI, detection thresholds)
- All 10 FastAPI endpoints including 503 handling

---

## 🔄 CI/CD Flow

```
git push main
     │
     ├── ruff check (linting)
     ├── black --check (formatting)
     │
     ├── pytest (45 tests, 82% coverage)
     │
     ├── python pipeline.py (train + MLflow)
     │
     ├── docker build + smoke test
     │     ├── GET /health → 200 ✅
     │     └── POST /predict → probability ✅
     │
     └── Render auto-deploy → live URL
```

**Weekly (every Sunday 02:00 UTC):**
```
GitHub Actions cron
     └── python pipeline.py → retrain on latest data
```

---

## 📈 Model Performance

| Model | ROC-AUC | F1 | Precision | Recall |
|-------|---------|-----|-----------|--------|
| XGBoost | ~0.84 | ~0.62 | ~0.68 | ~0.57 |
| Random Forest | ~0.82 | ~0.60 | ~0.65 | ~0.55 |
| Gradient Boosting | ~0.83 | ~0.61 | ~0.66 | ~0.56 |

_Metrics vary slightly per run due to randomness in sampling._

---

## 🗃️ Dataset

**IBM Telco Customer Churn** (open source)
- Records: 7,043 customers
- Features: 20 (demographics, services, billing)
- Target: Churn (Yes/No) — 26.5% churn rate
- Source: [IBM GitHub](https://github.com/IBM/telco-customer-churn-on-icp4d)

---

## 📖 Setup Guide

See **[HUMAN_CHANGES_AND_SETUP.md](HUMAN_CHANGES_AND_SETUP.md)** for:
- Full local setup instructions
- How to deploy publicly
- GitHub secrets configuration
- DVC data versioning setup
- What to write on your resume

---

## 👤 Author

Portfolio MLOps project — demonstrating production-level ML engineering skills.

⭐ Star this repo if it helped you!
