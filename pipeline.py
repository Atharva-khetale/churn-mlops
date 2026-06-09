"""
pipeline.py
-----------
End-to-end MLOps pipeline orchestrator.

Stages
------
1  Data ingestion      — download & cache Telco dataset
2  Preprocessing       — clean, encode, scale, split
3  Training            — fit 3 models, track in MLflow, register best
4  Drift monitoring    — PSI check on simulated production data

Usage
-----
    python pipeline.py                   # full run
    python pipeline.py --stage train     # training only
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent / "src"))


# ── Stage runners ─────────────────────────────────────────────────────────────

def stage_ingest():
    from data_ingestion import load_dataset, validate_schema
    logger.info("── STAGE 1/4  DATA INGESTION ──────────────────────────────")
    df = load_dataset()
    valid = validate_schema(df)
    logger.info("  Rows: %d | Cols: %d | Schema valid: %s", *df.shape, valid)
    return df


def stage_preprocess(df):
    from preprocessing import preprocess
    logger.info("── STAGE 2/4  PREPROCESSING ───────────────────────────────")
    X_tr, X_te, y_tr, y_te, feats = preprocess(df)
    logger.info(
        "  Train: %s  Test: %s  Features: %d",
        X_tr.shape, X_te.shape, len(feats),
    )
    return X_tr, X_te, y_tr, y_te, feats


def stage_train(X_tr, X_te, y_tr, y_te, feats):
    from train import train_and_track
    logger.info("── STAGE 3/4  TRAINING + MLFLOW ───────────────────────────")
    model, name, auc = train_and_track(X_tr, X_te, y_tr, y_te, feats)
    logger.info("  Best model: %-20s  ROC-AUC: %.4f", name, auc)
    return model, name, auc


def stage_monitor():
    import pandas as pd
    from monitoring.drift_monitor import (
        check_drift, simulate_drifted_data, analyse_prediction_logs
    )
    logger.info("── STAGE 4/4  DRIFT MONITORING ────────────────────────────")
    train_path = Path("data/train.csv")
    if not train_path.exists():
        logger.warning("  train.csv not found; skipping drift check.")
        return

    reference  = pd.read_csv(train_path)
    production = simulate_drifted_data(reference, drift_factor=0.15)
    report     = check_drift(reference, production)

    status = "⚠️  DRIFT DETECTED" if report["drift_detected"] else "✅ No drift"
    logger.info(
        "  %s  (%d/%d features drifted)",
        status, report["drifted_features"], report["total_features"],
    )

    log_stats = analyse_prediction_logs()
    if log_stats:
        logger.info(
            "  Prediction log: %d entries | mean prob %.3f | score drift: %s",
            log_stats["total_logged"],
            log_stats["overall_mean"],
            log_stats["score_drift_detected"],
        )


# ── Entrypoint ────────────────────────────────────────────────────────────────

def run(stage: str = "all"):
    t0 = time.perf_counter()
    sep = "═" * 60
    logger.info(sep)
    logger.info("  CHURN PREDICTION MLOPS PIPELINE  v2.0")
    logger.info(sep)

    df = stage_ingest()

    if stage in ("all", "preprocess", "train"):
        X_tr, X_te, y_tr, y_te, feats = stage_preprocess(df)
    if stage in ("all", "train"):
        stage_train(X_tr, X_te, y_tr, y_te, feats)
    if stage in ("all", "monitor"):
        stage_monitor()

    elapsed = time.perf_counter() - t0
    logger.info(sep)
    logger.info("  PIPELINE COMPLETE  (%.1f s)", elapsed)
    logger.info("  MLflow UI  →  mlflow ui --port 5000")
    logger.info("  API        →  uvicorn api.main:app --reload --port 8000")
    logger.info(sep)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MLOps Pipeline Runner")
    parser.add_argument(
        "--stage",
        choices=["all", "ingest", "preprocess", "train", "monitor"],
        default="all",
        help="Which pipeline stage to run (default: all)",
    )
    args = parser.parse_args()
    run(stage=args.stage)
