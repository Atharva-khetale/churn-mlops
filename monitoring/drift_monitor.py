"""
monitoring/drift_monitor.py
----------------------------
Real data-drift detection using:
  1. Population Stability Index (PSI) — fast, no extra deps
  2. Evidently AI report (HTML)        — rich visualisation
  3. Prediction-log drift              — tracks score distribution shift

All results are persisted to  monitoring/reports/  so they can be viewed
in a browser or uploaded as CI artefacts.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

REPORT_DIR  = Path(os.getenv("REPORT_DIR", "monitoring/reports"))
LOG_PATH    = Path(os.getenv("PREDICTION_LOG_PATH", "data/prediction_logs.csv"))
DRIFT_THRESHOLD_PSI = 0.10   # industry standard: 0.10 = slight, 0.20 = significant


# ── PSI ───────────────────────────────────────────────────────────────────────

def compute_psi(
    reference: pd.Series,
    current:   pd.Series,
    buckets:   int = 10,
    eps:       float = 1e-6,
) -> float:
    """
    Population Stability Index.
    PSI < 0.10  → no significant drift
    PSI 0.10-0.20 → moderate drift
    PSI > 0.20  → significant drift
    """
    combined  = np.concatenate([reference.dropna(), current.dropna()])
    bin_edges = np.unique(np.percentile(combined, np.linspace(0, 100, buckets + 1)))
    if len(bin_edges) < 2:
        return 0.0

    def _dist(s: pd.Series) -> np.ndarray:
        counts, _ = np.histogram(s, bins=bin_edges)
        counts     = np.where(counts == 0, eps, counts.astype(float))
        return counts / counts.sum()

    ref_p = _dist(reference.dropna())
    cur_p = _dist(current.dropna())
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def check_drift(
    reference: pd.DataFrame,
    current:   pd.DataFrame,
    threshold: float = DRIFT_THRESHOLD_PSI,
) -> dict:
    """Run PSI on every numeric column; return structured drift report."""
    numeric = reference.select_dtypes(include=[np.number]).columns.tolist()
    details: dict[str, dict] = {}

    for col in numeric:
        if col not in current.columns:
            continue
        psi = compute_psi(reference[col], current[col])
        details[col] = {
            "psi":            round(psi, 5),
            "drift_detected": psi > threshold,
            "severity":       (
                "HIGH"   if psi > 0.20 else
                "MEDIUM" if psi > 0.10 else
                "LOW"
            ),
        }

    drifted = [c for c, v in details.items() if v["drift_detected"]]
    report  = {
        "timestamp":        datetime.now(timezone.utc).isoformat(),
        "total_features":   len(numeric),
        "drifted_features": len(drifted),
        "drifted_columns":  drifted,
        "drift_detected":   len(drifted) > 0,
        "threshold_psi":    threshold,
        "details":          details,
    }

    # Persist JSON
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    jpath = REPORT_DIR / f"drift_psi_{ts}.json"
    jpath.write_text(json.dumps(report, indent=2))
    logger.info("PSI drift report saved → %s", jpath)
    return report


# ── Evidently HTML report ─────────────────────────────────────────────────────

def generate_evidently_report(
    reference: pd.DataFrame,
    current:   pd.DataFrame,
) -> str | None:
    """Generate an Evidently HTML drift report; returns path or None."""
    try:
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset, DataQualityPreset
    except ImportError:
        logger.warning("evidently not installed — skipping HTML report.")
        return None

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
    path  = str(REPORT_DIR / f"evidently_report_{ts}.html")

    report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
    report.run(reference_data=reference, current_data=current)
    report.save_html(path)
    logger.info("Evidently report saved → %s", path)
    return path


# ── Prediction-log analyser ───────────────────────────────────────────────────

def analyse_prediction_logs(
    log_path: Path = LOG_PATH,
    window: int = 500,
) -> dict | None:
    """
    Read the prediction CSV written by the API and compute score-distribution
    statistics.  Flags if the average churn probability shifts significantly.
    """
    if not log_path.exists():
        logger.warning("Prediction log not found at %s", log_path)
        return None

    try:
        df = pd.read_csv(log_path)
    except Exception as exc:
        logger.warning("Could not read prediction log: %s", exc)
        return None

    if df.empty or "churn_probability" not in df.columns or df["churn_probability"].dropna().empty:
        return None

    probs = df["churn_probability"].dropna()
    recent = probs.tail(window)

    result = {
        "total_logged":         len(probs),
        "window_size":          window,
        "overall_mean":         round(float(probs.mean()), 4),
        "recent_mean":          round(float(recent.mean()), 4),
        "recent_std":           round(float(recent.std()),  4),
        "high_risk_pct":        round(float((recent >= 0.7).mean() * 100), 1),
        "score_drift_detected": abs(float(probs.mean()) - float(recent.mean())) > 0.05,
    }
    logger.info("Prediction log analysis: %s", result)
    return result


# ── Simulation helper (for testing / demo) ────────────────────────────────────

def simulate_drifted_data(
    reference: pd.DataFrame,
    drift_factor: float = 0.20,
    seed: int = 42,
) -> pd.DataFrame:
    """Return a copy of *reference* with Gaussian shift on first 3 numeric cols."""
    rng  = np.random.default_rng(seed)
    prod = reference.copy()
    num_cols = prod.select_dtypes(include=[np.number]).columns[:3]
    for col in num_cols:
        std = prod[col].std()
        prod[col] = prod[col] + rng.normal(
            loc=drift_factor * std, scale=drift_factor * std, size=len(prod)
        )
    return prod


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train_path = Path("data/train.csv")
    if not train_path.exists():
        print("Run python pipeline.py first to generate data/train.csv")
        raise SystemExit(1)

    reference  = pd.read_csv(train_path)
    production = simulate_drifted_data(reference, drift_factor=0.25)

    report = check_drift(reference, production)
    print(f"\n📊 Drift Report  ({report['timestamp']})")
    print(f"   Drifted: {report['drifted_features']}/{report['total_features']} features")
    for col, info in report["details"].items():
        marker = "⚠️ " if info["drift_detected"] else "✅"
        print(f"   {marker} {col:20s}  PSI={info['psi']:.4f}  {info['severity']}")

    log_stats = analyse_prediction_logs()
    if log_stats:
        print("\n📈 Prediction Log Stats")
        for k, v in log_stats.items():
            print(f"   {k}: {v}")
