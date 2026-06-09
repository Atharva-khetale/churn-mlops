"""
api/main.py
-----------
Production-grade FastAPI service that wraps the trained churn model.

Endpoints
---------
GET  /              → welcome
GET  /health        → liveness / readiness
POST /predict       → single customer prediction
POST /predict/batch → batch predictions (up to 500)
GET  /metrics       → aggregated prediction statistics
GET  /logs          → last N raw prediction logs
POST /reload        → hot-reload model artefacts from disk
"""

from __future__ import annotations

import csv
import json
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
MODELS_DIR   = os.getenv("MODELS_DIR", "models")
MODEL_PATH   = os.path.join(MODELS_DIR, "best_model.pkl")
SCALER_PATH  = os.path.join(MODELS_DIR, "scaler.pkl")
ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoders.pkl")
LOG_PATH     = os.getenv("PREDICTION_LOG_PATH", "data/prediction_logs.csv")
LOG_MAXROWS  = 10_000
RING_SIZE    = 1_000   # in-memory ring buffer for /metrics

# ── Global state ──────────────────────────────────────────────────────────────
_model    = None
_scaler   = None
_encoders = None
_ring: deque[dict] = deque(maxlen=RING_SIZE)


# ── Artefact loader ───────────────────────────────────────────────────────────
def _load_artefacts() -> None:
    global _model, _scaler, _encoders
    for path, name, target in [
        (MODEL_PATH,   "model",   "_model"),
        (SCALER_PATH,  "scaler",  "_scaler"),
        (ENCODER_PATH, "encoders","_encoders"),
    ]:
        if os.path.exists(path):
            globals()[target] = joblib.load(path)
            logger.info("%s loaded ← %s", name, path)
        else:
            logger.warning("%s NOT FOUND at %s", name, path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_artefacts()
    yield


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Churn Prediction API",
    description=(
        "MLOps-grade REST API for predicting Telco customer churn.\n\n"
        "Run `python pipeline.py` first to train and persist model artefacts."
    ),
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────
class CustomerFeatures(BaseModel):
    model_config = {"json_schema_extra": {"example": {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
        "Dependents": "No", "tenure": 24, "PhoneService": "Yes",
        "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "Yes",
        "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "Yes", "StreamingMovies": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.35, "TotalCharges": 1685.65,
    }}}

    gender:           str
    SeniorCitizen:    int   = Field(..., ge=0, le=1)
    Partner:          str
    Dependents:       str
    tenure:           float = Field(..., ge=0)
    PhoneService:     str
    MultipleLines:    str
    InternetService:  str
    OnlineSecurity:   str
    OnlineBackup:     str
    DeviceProtection: str
    TechSupport:      str
    StreamingTV:      str
    StreamingMovies:  str
    Contract:         str
    PaperlessBilling: str
    PaymentMethod:    str
    MonthlyCharges:   float = Field(..., ge=0)
    TotalCharges:     float = Field(..., ge=0)


class PredictionResponse(BaseModel):
    customer_id:        Optional[str] = None
    churn_probability:  float
    churn_prediction:   bool
    risk_level:         str
    expected_revenue_loss: float
    timestamp:          str
    model_version:      str = "2.0.0"
    latency_ms:         float


class BatchRequest(BaseModel):
    customers: list[CustomerFeatures]


# ── Helpers ───────────────────────────────────────────────────────────────────
def _risk(p: float) -> str:
    return "HIGH" if p >= 0.70 else "MEDIUM" if p >= 0.40 else "LOW"


def _preprocess_one(f: CustomerFeatures) -> np.ndarray:
    df = pd.DataFrame([f.model_dump()])
    cat_cols = df.select_dtypes("object").columns.tolist()
    if _encoders:
        for col in cat_cols:
            if col in _encoders:
                df[col] = _encoders[col].transform(df[col].astype(str))
            else:
                df[col] = 0
    return _scaler.transform(df) if _scaler else df.values


def _append_log(row: dict) -> None:
    """Append one prediction row to the CSV log (thread-safe enough for demo)."""
    _ring.append(row)
    Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
    write_header = not Path(LOG_PATH).exists()
    with open(LOG_PATH, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", tags=["Root"])
def root():
    return {
        "message": "Churn Prediction API v2 🚀",
        "docs":    "/docs",
        "health":  "/health",
    }


@app.get("/health", tags=["Health"])
def health():
    return {
        "status":         "healthy" if _model else "degraded",
        "model_loaded":   _model   is not None,
        "scaler_loaded":  _scaler  is not None,
        "encoder_loaded": _encoders is not None,
        "timestamp":      datetime.now(timezone.utc).isoformat(),
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(customer: CustomerFeatures, background: BackgroundTasks):
    if _model is None:
        raise HTTPException(503, "Model not loaded. Run `python pipeline.py` first.")
    t0 = time.perf_counter()
    try:
        X     = _preprocess_one(customer)
        proba = float(_model.predict_proba(X)[0][1])
        pred  = proba >= 0.5
        rev_loss = proba * 65 * 12 if pred else 0.0   # simple expected loss
        latency  = round((time.perf_counter() - t0) * 1000, 2)
        ts       = datetime.now(timezone.utc).isoformat()

        row = {
            "timestamp":          ts,
            "churn_probability":  round(proba, 4),
            "churn_prediction":   int(pred),
            "risk_level":         _risk(proba),
            "expected_rev_loss":  round(rev_loss, 2),
            "latency_ms":         latency,
        }
        background.add_task(_append_log, row)

        return PredictionResponse(
            churn_probability=round(proba, 4),
            churn_prediction=pred,
            risk_level=_risk(proba),
            expected_revenue_loss=round(rev_loss, 2),
            timestamp=ts,
            latency_ms=latency,
        )
    except Exception as exc:
        logger.exception("Prediction error")
        raise HTTPException(500, str(exc)) from exc


@app.post("/predict/batch", tags=["Prediction"])
def predict_batch(batch: BatchRequest, background: BackgroundTasks):
    if _model is None:
        raise HTTPException(503, "Model not loaded.")
    results = []
    for i, customer in enumerate(batch.customers):
        try:
            X     = _preprocess_one(customer)
            proba = float(_model.predict_proba(X)[0][1])
            pred  = proba >= 0.5
            results.append({
                "index":             i,
                "churn_probability": round(proba, 4),
                "churn_prediction":  pred,
                "risk_level":        _risk(proba),
            })
        except Exception as exc:
            results.append({"index": i, "error": str(exc)})
    background.add_task(
        _append_log,
        {"timestamp": datetime.now(timezone.utc).isoformat(),
         "batch_size": len(results), "churn_probability": None,
         "churn_prediction": None, "risk_level": "BATCH",
         "expected_rev_loss": None, "latency_ms": None},
    )
    return {"results": results, "total": len(results)}


@app.get("/metrics", tags=["Monitoring"])
def get_metrics():
    """Return aggregated statistics from the in-memory ring buffer."""
    if not _ring:
        return {"message": "No predictions logged yet."}
    probs = [r["churn_probability"] for r in _ring if r.get("churn_probability") is not None]
    if not probs:
        return {"message": "No scalar predictions yet."}
    arr = np.array(probs)
    return {
        "total_predictions":    len(_ring),
        "avg_churn_probability": round(float(arr.mean()), 4),
        "std_churn_probability": round(float(arr.std()),  4),
        "high_risk_pct":        round(float((arr >= 0.7).mean() * 100), 1),
        "medium_risk_pct":      round(float(((arr >= 0.4) & (arr < 0.7)).mean() * 100), 1),
        "low_risk_pct":         round(float((arr < 0.4).mean() * 100), 1),
        "expected_total_revenue_loss": round(float((arr * 65 * 12).sum()), 2),
    }


@app.get("/logs", tags=["Monitoring"])
def get_logs(last: int = 50):
    """Return last *last* rows from the in-memory ring buffer."""
    rows = list(_ring)[-last:]
    return {"count": len(rows), "logs": rows}


@app.post("/reload", tags=["Admin"])
def reload_model():
    """Hot-reload all model artefacts from disk."""
    _load_artefacts()
    return {"status": "reloaded", "model_loaded": _model is not None}
