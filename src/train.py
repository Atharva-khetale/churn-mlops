"""
src/train.py
------------
Trains three candidate models, tracks every experiment in MLflow (params,
metrics, plots, model artifact), and promotes the best model to the MLflow
Model Registry under the name  "ChurnPredictor".

Business metrics (revenue_saved, retention_impact) are included alongside
standard ML metrics to make the project stand out for recruiters.
"""

import os
import logging
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    precision_score, recall_score, ConfusionMatrixDisplay,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
MODELS_DIR        = os.getenv("MODELS_DIR", "models")
MODEL_PATH        = os.path.join(MODELS_DIR, "best_model.pkl")
MLFLOW_URI        = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
EXPERIMENT_NAME   = "churn-prediction"
REGISTRY_NAME     = "ChurnPredictor"

# Business assumptions (can be overridden via env)
AVG_MONTHLY_REVENUE  = float(os.getenv("AVG_MONTHLY_REVENUE",  "65"))   # USD
AVG_RETENTION_MONTHS = float(os.getenv("AVG_RETENTION_MONTHS", "12"))
RETENTION_COST_RATIO = float(os.getenv("RETENTION_COST_RATIO", "0.15")) # cost to retain / revenue


# ── Model catalogue ───────────────────────────────────────────────────────────
def _candidate_models() -> dict:
    return {
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            random_state=42,
        ),
    }


# ── Business metric helpers ───────────────────────────────────────────────────
def _business_metrics(y_true, y_pred, n_customers: int) -> dict:
    """
    Translate ML predictions into business impact.

    True Positives  → correctly caught churners who can be saved
    False Positives → wrongly targeted (wasted retention spend)
    False Negatives → missed churners (lost revenue)
    """
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    lifetime_value  = AVG_MONTHLY_REVENUE * AVG_RETENTION_MONTHS
    retention_cost  = lifetime_value * RETENTION_COST_RATIO

    revenue_saved       = tp * (lifetime_value - retention_cost)
    wasted_spend        = fp * retention_cost
    missed_revenue_loss = fn * lifetime_value
    net_impact          = revenue_saved - wasted_spend

    return {
        "business/revenue_saved_usd":    round(revenue_saved, 2),
        "business/wasted_spend_usd":     round(wasted_spend, 2),
        "business/missed_revenue_usd":   round(missed_revenue_loss, 2),
        "business/net_impact_usd":       round(net_impact, 2),
        "business/true_positives":       tp,
        "business/false_positives":      fp,
        "business/false_negatives":      fn,
        "business/customers_evaluated":  n_customers,
    }


# ── Plot helpers ──────────────────────────────────────────────────────────────
def _save_confusion_matrix(model, X_test, y_test, name: str) -> str:
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
    path = f"/tmp/cm_{name}.png"
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {name}")
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _save_feature_importance(model, feature_names: list, name: str) -> str | None:
    if not hasattr(model, "feature_importances_"):
        return None
    path = f"/tmp/fi_{name}.png"
    fi = pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
    fi = fi.sort_values("importance", ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(data=fi, x="importance", y="feature", hue="feature", palette="viridis", legend=False, ax=ax)
    ax.set_title(f"Top 15 Feature Importances — {name}")
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _save_roc_curve(y_test, y_proba, name: str) -> str:
    from sklearn.metrics import roc_curve
    path = f"/tmp/roc_{name}.png"
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {name}")
    ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# ── Core training loop ────────────────────────────────────────────────────────
def train_and_track(
    X_train: np.ndarray,
    X_test:  np.ndarray,
    y_train: np.ndarray,
    y_test:  np.ndarray,
    feature_names: list[str],
) -> tuple:
    """
    Train all candidate models, log to MLflow, return (best_model, name, auc).
    Registers the best model in the MLflow Model Registry.
    """
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    candidates = _candidate_models()
    best_model, best_name, best_auc = None, "", 0.0
    best_run_id = None

    for name, model in candidates.items():
        logger.info("Training %s …", name)
        with mlflow.start_run(run_name=name) as run:
            # ── Fit ──────────────────────────────────────────────────────────
            model.fit(X_train, y_train)
            y_pred  = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]

            # ── ML metrics ───────────────────────────────────────────────────
            ml_metrics = {
                "accuracy":  accuracy_score(y_test, y_pred),
                "f1_score":  f1_score(y_test, y_pred),
                "roc_auc":   roc_auc_score(y_test, y_proba),
                "precision": precision_score(y_test, y_pred),
                "recall":    recall_score(y_test, y_pred),
            }

            # ── Business metrics ─────────────────────────────────────────────
            biz_metrics = _business_metrics(y_test, y_pred, len(y_test))

            mlflow.log_params({**model.get_params(), "model_type": name})
            mlflow.log_metrics({**ml_metrics, **biz_metrics})

            net = biz_metrics["business/net_impact_usd"]
            logger.info(
                "  %s -> AUC %.4f | F1 %.4f | Net impact $%s",
                name, ml_metrics["roc_auc"], ml_metrics["f1_score"],
                f"{net:,.0f}",
            )

            # ── Artefacts ─────────────────────────────────────────────────────
            for img_path in [
                _save_confusion_matrix(model, X_test, y_test, name),
                _save_feature_importance(model, feature_names, name),
                _save_roc_curve(y_test, y_proba, name),
            ]:
                if img_path and os.path.exists(img_path):
                    mlflow.log_artifact(img_path, artifact_path="plots")
                    os.remove(img_path)

            # ── Log model ─────────────────────────────────────────────────────
            signature = infer_signature(X_train, model.predict(X_train))
            mlflow.sklearn.log_model(
                model,
                artifact_path="model",
                signature=signature,
                registered_model_name=None,   # register best only, below
            )

            if ml_metrics["roc_auc"] > best_auc:
                best_auc   = ml_metrics["roc_auc"]
                best_model = model
                best_name  = name
                best_run_id = run.info.run_id

    # ── Save best model locally ───────────────────────────────────────────────
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    logger.info("Best model (%s, AUC=%.4f) saved → %s", best_name, best_auc, MODEL_PATH)

    # ── Register in MLflow Model Registry ────────────────────────────────────
    try:
        model_uri = f"runs:/{best_run_id}/model"
        mv = mlflow.register_model(model_uri, REGISTRY_NAME)
        client = mlflow.MlflowClient()
        client.transition_model_version_stage(
            name=REGISTRY_NAME,
            version=mv.version,
            stage="Staging",
        )
        logger.info(
            "Registered %s v%s → Staging in registry '%s'",
            REGISTRY_NAME, mv.version, REGISTRY_NAME,
        )
    except Exception as exc:
        logger.warning("Model registry step skipped: %s", exc)

    return best_model, best_name, best_auc


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    from data_ingestion import load_dataset
    from preprocessing   import preprocess

    raw = load_dataset()
    X_tr, X_te, y_tr, y_te, feats = preprocess(raw)
    best, name, auc = train_and_track(X_tr, X_te, y_tr, y_te, feats)
    print(f"\nBest: {name}  |  ROC-AUC: {auc:.4f}")
    print("MLflow UI:  mlflow ui --port 5000")
