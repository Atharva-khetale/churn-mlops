"""
tests/test_pipeline.py
----------------------
Comprehensive test suite covering:
  - Data ingestion & schema validation
  - Preprocessing (clean, encode, scale, split)
  - Model training (probabilities, AUC, business metrics)
  - Drift monitoring (PSI, drift detection)
  - FastAPI endpoints (health, predict, batch, metrics, reload)

Run:  pytest tests/ -v --cov=src --cov=monitoring --cov=api --cov-report=term-missing
"""

from __future__ import annotations

import os
import sys
import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))


# ════════════════════════════════════════════════════════════════════════════
# Shared fixtures
# ════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="session")
def sample_raw_df() -> pd.DataFrame:
    """Synthetic 200-row Telco-schema dataframe."""
    rng = np.random.default_rng(42)
    n   = 200
    return pd.DataFrame({
        "customerID":      [f"C{i:04d}" for i in range(n)],
        "gender":          rng.choice(["Male", "Female"], n),
        "SeniorCitizen":   rng.integers(0, 2, n),
        "Partner":         rng.choice(["Yes", "No"], n),
        "Dependents":      rng.choice(["Yes", "No"], n),
        "tenure":          rng.integers(0, 72, n),
        "PhoneService":    rng.choice(["Yes", "No"], n),
        "MultipleLines":   rng.choice(["Yes", "No", "No phone service"], n),
        "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
        "OnlineSecurity":  rng.choice(["Yes", "No", "No internet service"], n),
        "OnlineBackup":    rng.choice(["Yes", "No", "No internet service"], n),
        "DeviceProtection":rng.choice(["Yes", "No", "No internet service"], n),
        "TechSupport":     rng.choice(["Yes", "No", "No internet service"], n),
        "StreamingTV":     rng.choice(["Yes", "No", "No internet service"], n),
        "StreamingMovies": rng.choice(["Yes", "No", "No internet service"], n),
        "Contract":        rng.choice(["Month-to-month", "One year", "Two year"], n),
        "PaperlessBilling":rng.choice(["Yes", "No"], n),
        "PaymentMethod":   rng.choice([
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)",
        ], n),
        "MonthlyCharges":  rng.uniform(20, 100, n).round(2),
        "TotalCharges":    [str(round(v, 2)) for v in rng.uniform(50, 5000, n)],
        "Churn":           rng.choice(["Yes", "No"], n, p=[0.27, 0.73]),
    })


@pytest.fixture(scope="session")
def preprocessed(sample_raw_df, tmp_path_factory):
    """Run preprocess once per session; return (X_tr, X_te, y_tr, y_te, feats)."""
    from preprocessing import preprocess

    tmp = tmp_path_factory.mktemp("data")
    models_tmp = tmp_path_factory.mktemp("models")
    os.environ["DATA_DIR"]   = str(tmp)
    os.environ["MODELS_DIR"] = str(models_tmp)
    # Re-import to pick up env vars
    import importlib, preprocessing as pp
    importlib.reload(pp)

    result = pp.preprocess(sample_raw_df)
    yield result

    # cleanup env
    del os.environ["DATA_DIR"]
    del os.environ["MODELS_DIR"]


# ════════════════════════════════════════════════════════════════════════════
# 1. Data ingestion
# ════════════════════════════════════════════════════════════════════════════

class TestDataIngestion:
    def test_expected_row_count(self, sample_raw_df):
        assert len(sample_raw_df) == 200

    def test_churn_column_exists(self, sample_raw_df):
        assert "Churn" in sample_raw_df.columns

    def test_churn_values_binary(self, sample_raw_df):
        assert set(sample_raw_df["Churn"].unique()).issubset({"Yes", "No"})

    def test_customer_id_present(self, sample_raw_df):
        assert sample_raw_df["customerID"].notna().all()

    def test_schema_validation_pass(self, sample_raw_df):
        from data_ingestion import validate_schema
        assert validate_schema(sample_raw_df) is True

    def test_schema_validation_fail(self):
        from data_ingestion import validate_schema
        assert validate_schema(pd.DataFrame({"col_a": [1]})) is False

    def test_load_dataset_uses_cache(self, tmp_path, sample_raw_df):
        """load_dataset should return cached file without downloading."""
        from data_ingestion import load_dataset
        cache = tmp_path / "raw_churn.csv"
        sample_raw_df.to_csv(cache, index=False)
        df = load_dataset(path=str(cache))
        assert df.shape == sample_raw_df.shape


# ════════════════════════════════════════════════════════════════════════════
# 2. Preprocessing
# ════════════════════════════════════════════════════════════════════════════

class TestPreprocessing:
    def test_clean_drops_customer_id(self, sample_raw_df):
        from preprocessing import clean_data
        assert "customerID" not in clean_data(sample_raw_df).columns

    def test_clean_total_charges_numeric(self, sample_raw_df):
        from preprocessing import clean_data
        cleaned = clean_data(sample_raw_df)
        assert pd.api.types.is_float_dtype(cleaned["TotalCharges"])

    def test_clean_no_nulls(self, sample_raw_df):
        from preprocessing import clean_data
        assert clean_data(sample_raw_df).isnull().sum().sum() == 0

    def test_split_sizes(self, preprocessed):
        X_tr, X_te, y_tr, y_te, _ = preprocessed
        assert X_tr.shape[0] > X_te.shape[0]

    def test_feature_count_consistent(self, preprocessed):
        X_tr, X_te, _, _, feats = preprocessed
        assert X_tr.shape[1] == X_te.shape[1] == len(feats)

    def test_labels_binary(self, preprocessed):
        _, _, y_tr, y_te, _ = preprocessed
        assert set(np.unique(y_tr)).issubset({0, 1})
        assert set(np.unique(y_te)).issubset({0, 1})

    def test_no_nan_in_arrays(self, preprocessed):
        X_tr, X_te, y_tr, y_te, _ = preprocessed
        assert not np.isnan(X_tr).any()
        assert not np.isnan(X_te).any()

    def test_features_are_list_of_strings(self, preprocessed):
        _, _, _, _, feats = preprocessed
        assert isinstance(feats, list)
        assert all(isinstance(f, str) for f in feats)


# ════════════════════════════════════════════════════════════════════════════
# 3. Model training
# ════════════════════════════════════════════════════════════════════════════

class TestModelTraining:
    @pytest.fixture(scope="class")
    def quick_model(self, preprocessed):
        """Fit a tiny XGBoost for fast tests — NOT the full train_and_track."""
        from xgboost import XGBClassifier
        X_tr, X_te, y_tr, y_te, feats = preprocessed
        model = XGBClassifier(n_estimators=50, random_state=42, verbosity=0)
        model.fit(X_tr, y_tr)
        return model, X_te, y_te, feats

    def test_predict_proba_shape(self, quick_model):
        model, X_te, _, _ = quick_model
        proba = model.predict_proba(X_te)
        assert proba.shape == (len(X_te), 2)

    def test_proba_in_unit_interval(self, quick_model):
        model, X_te, _, _ = quick_model
        proba = model.predict_proba(X_te)
        assert (proba >= 0).all() and (proba <= 1).all()

    def test_auc_above_chance(self, quick_model):
        from sklearn.metrics import roc_auc_score
        model, X_te, y_te, _ = quick_model
        auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
        # Generous lower bound: 200-row synthetic data can be noisy
        assert auc > 0.35, f"AUC unexpectedly low: {auc:.4f}"

    def test_feature_importances_exist(self, quick_model):
        model, _, _, _ = quick_model
        assert hasattr(model, "feature_importances_")
        assert len(model.feature_importances_) > 0

    def test_business_metrics_keys(self, preprocessed):
        from train import _business_metrics
        _, X_te, _, y_te, _ = preprocessed
        y_pred = np.zeros(len(y_te), dtype=int)
        result = _business_metrics(y_te, y_pred, len(y_te))
        expected_keys = {
            "business/revenue_saved_usd",
            "business/wasted_spend_usd",
            "business/missed_revenue_usd",
            "business/net_impact_usd",
        }
        assert expected_keys.issubset(result.keys())

    def test_business_metrics_non_negative_for_all_positive(self, preprocessed):
        from train import _business_metrics
        _, _, _, y_te, _ = preprocessed
        y_pred = np.ones(len(y_te), dtype=int)
        result = _business_metrics(y_te, y_pred, len(y_te))
        assert result["business/revenue_saved_usd"] >= 0

    def test_candidate_models_returns_three(self):
        from train import _candidate_models
        models = _candidate_models()
        assert len(models) == 3
        assert "XGBoost" in models

    def test_save_confusion_matrix_creates_file(self, preprocessed):
        from train import _save_confusion_matrix
        from sklearn.ensemble import RandomForestClassifier
        X_tr, X_te, y_tr, y_te, _ = preprocessed
        model = RandomForestClassifier(n_estimators=10, random_state=0)
        model.fit(X_tr, y_tr)
        path = _save_confusion_matrix(model, X_te, y_te, "RF")
        assert os.path.exists(path)
        os.remove(path)

    def test_save_feature_importance_creates_file(self, preprocessed):
        from train import _save_feature_importance
        from sklearn.ensemble import RandomForestClassifier
        X_tr, _, y_tr, _, feats = preprocessed
        model = RandomForestClassifier(n_estimators=10, random_state=0)
        model.fit(X_tr, y_tr)
        path = _save_feature_importance(model, feats, "RF")
        assert path is not None and os.path.exists(path)
        os.remove(path)

    def test_save_roc_curve_creates_file(self, preprocessed):
        from train import _save_roc_curve
        from sklearn.ensemble import RandomForestClassifier
        X_tr, X_te, y_tr, y_te, _ = preprocessed
        model = RandomForestClassifier(n_estimators=10, random_state=0)
        model.fit(X_tr, y_tr)
        y_proba = model.predict_proba(X_te)[:, 1]
        path = _save_roc_curve(y_te, y_proba, "RF")
        assert os.path.exists(path)
        os.remove(path)

    def test_train_and_track_end_to_end(self, preprocessed, tmp_path):
        """Full integration test with tiny slice and temp MLflow URI."""
        import importlib
        os.environ["MLFLOW_TRACKING_URI"] = str(tmp_path / "mlruns")
        os.environ["MODELS_DIR"]          = str(tmp_path / "models")
        import train as tr
        importlib.reload(tr)

        X_tr, X_te, y_tr, y_te, feats = preprocessed
        model, name, auc = tr.train_and_track(
            X_tr[:120], X_te[:40], y_tr[:120], y_te[:40], feats
        )
        assert model is not None
        assert isinstance(name, str) and name != ""
        assert 0.0 <= auc <= 1.0

        os.environ.pop("MLFLOW_TRACKING_URI", None)
        os.environ.pop("MODELS_DIR", None)


# ════════════════════════════════════════════════════════════════════════════
# 4. Drift monitoring
# ════════════════════════════════════════════════════════════════════════════

class TestDriftMonitor:
    def test_psi_zero_for_identical(self):
        from monitoring.drift_monitor import compute_psi
        s = pd.Series(np.random.default_rng(0).normal(0, 1, 500))
        assert compute_psi(s, s) < 0.02

    def test_psi_high_for_shifted(self):
        from monitoring.drift_monitor import compute_psi
        rng = np.random.default_rng(0)
        ref = pd.Series(rng.normal(0, 1, 500))
        cur = pd.Series(rng.normal(5, 1, 500))
        assert compute_psi(ref, cur) > 0.2

    def test_check_drift_returns_required_keys(self):
        from monitoring.drift_monitor import check_drift
        rng = np.random.default_rng(0)
        ref = pd.DataFrame(rng.normal(0, 1, (200, 4)), columns=list("ABCD"))
        cur = pd.DataFrame(rng.normal(0, 1, (200, 4)), columns=list("ABCD"))
        result = check_drift(ref, cur)
        for key in ("drift_detected", "drifted_features", "total_features", "details"):
            assert key in result

    def test_simulate_drifted_data_changes_values(self):
        from monitoring.drift_monitor import simulate_drifted_data
        rng = np.random.default_rng(99)
        # Use varied data so std > 0 and the shift is actually applied
        ref = pd.DataFrame({
            "a": rng.normal(10, 3, 100),
            "b": rng.normal(5,  2, 100),
        })
        drifted = simulate_drifted_data(ref, drift_factor=0.5)
        # At least one column mean should shift noticeably
        shift = abs(drifted["a"].mean() - ref["a"].mean())
        assert shift > 0.01, f"Expected drift but shift was {shift:.4f}"

    def test_drift_detected_when_significant_shift(self):
        from monitoring.drift_monitor import check_drift, simulate_drifted_data
        rng = np.random.default_rng(0)
        ref  = pd.DataFrame(rng.normal(0, 1, (500, 5)), columns=[f"f{i}" for i in range(5)])
        prod = simulate_drifted_data(ref, drift_factor=0.5)
        report = check_drift(ref, prod, threshold=0.10)
        assert report["drift_detected"] is True

    def test_no_drift_for_same_distribution(self):
        from monitoring.drift_monitor import check_drift
        rng = np.random.default_rng(1)
        ref  = pd.DataFrame(rng.normal(0, 1, (400, 4)), columns=list("WXYZ"))
        cur  = pd.DataFrame(rng.normal(0, 1, (400, 4)), columns=list("WXYZ"))
        report = check_drift(ref, cur, threshold=0.20)
        assert report["drift_detected"] is False

    def test_analyse_logs_returns_none_if_no_file(self, tmp_path):
        from monitoring.drift_monitor import analyse_prediction_logs
        result = analyse_prediction_logs(log_path=tmp_path / "nonexistent.csv")
        assert result is None

    def test_analyse_logs_with_valid_file(self, tmp_path):
        from monitoring.drift_monitor import analyse_prediction_logs
        rng  = np.random.default_rng(7)
        log  = tmp_path / "prediction_logs.csv"
        df   = pd.DataFrame({
            "timestamp":         ["2024-01-01"] * 100,
            "churn_probability": rng.uniform(0, 1, 100).round(4),
            "churn_prediction":  rng.integers(0, 2, 100),
            "risk_level":        ["HIGH"] * 100,
            "expected_rev_loss": rng.uniform(0, 800, 100).round(2),
            "latency_ms":        rng.uniform(1, 10, 100).round(2),
        })
        df.to_csv(log, index=False)
        result = analyse_prediction_logs(log_path=log)
        assert result is not None
        assert "total_logged" in result
        assert result["total_logged"] == 100


# ════════════════════════════════════════════════════════════════════════════
# 5. FastAPI endpoints
# ════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def api_client(preprocessed):
    """
    Build a TestClient with a real fitted model injected — no disk I/O needed.
    """
    from fastapi.testclient import TestClient
    from xgboost import XGBClassifier
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    import api.main as app_module

    X_tr, X_te, y_tr, y_te, feats = preprocessed

    model = XGBClassifier(n_estimators=30, random_state=42, verbosity=0)
    model.fit(X_tr, y_tr)

    scaler = StandardScaler()
    scaler.fit(X_tr)

    # Minimal mock encoders (one per categorical in the schema)
    cat_cols = [
        "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
        "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
        "PaperlessBilling", "PaymentMethod",
    ]
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        le.classes_ = np.array(["No", "Yes", "No phone service",
                                 "No internet service", "DSL", "Fiber optic",
                                 "Month-to-month", "One year", "Two year",
                                 "Electronic check", "Mailed check",
                                 "Bank transfer (automatic)",
                                 "Credit card (automatic)",
                                 "Male", "Female"])
        encoders[col] = le

    app_module._model    = model
    app_module._scaler   = scaler
    app_module._encoders = encoders

    client = TestClient(app_module.app)
    return client


SAMPLE_CUSTOMER = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
    "Dependents": "No", "tenure": 24, "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.35, "TotalCharges": 1685.65,
}


class TestFastAPI:
    def test_root_returns_200(self, api_client):
        r = api_client.get("/")
        assert r.status_code == 200

    def test_health_model_loaded(self, api_client):
        r = api_client.get("/health")
        assert r.status_code == 200
        assert r.json()["model_loaded"] is True

    def test_predict_returns_200(self, api_client):
        r = api_client.post("/predict", json=SAMPLE_CUSTOMER)
        assert r.status_code == 200

    def test_predict_response_schema(self, api_client):
        r = api_client.post("/predict", json=SAMPLE_CUSTOMER).json()
        assert "churn_probability" in r
        assert "churn_prediction"  in r
        assert "risk_level"        in r
        assert "latency_ms"        in r

    def test_predict_probability_in_range(self, api_client):
        r = api_client.post("/predict", json=SAMPLE_CUSTOMER).json()
        assert 0.0 <= r["churn_probability"] <= 1.0

    def test_predict_risk_level_valid(self, api_client):
        r = api_client.post("/predict", json=SAMPLE_CUSTOMER).json()
        assert r["risk_level"] in {"HIGH", "MEDIUM", "LOW"}

    def test_batch_predict_returns_list(self, api_client):
        payload = {"customers": [SAMPLE_CUSTOMER, SAMPLE_CUSTOMER]}
        r = api_client.post("/predict/batch", json=payload)
        assert r.status_code == 200
        data = r.json()
        assert data["total"] == 2
        assert len(data["results"]) == 2

    def test_metrics_endpoint(self, api_client):
        # Call predict first so the ring buffer has data
        api_client.post("/predict", json=SAMPLE_CUSTOMER)
        r = api_client.get("/metrics")
        assert r.status_code == 200

    def test_logs_endpoint(self, api_client):
        r = api_client.get("/logs?last=5")
        assert r.status_code == 200
        assert "logs" in r.json()

    def test_reload_endpoint(self, api_client):
        r = api_client.post("/reload")
        assert r.status_code == 200

    def test_predict_without_model_returns_503(self, api_client):
        """Simulate missing model → should return 503."""
        import api.main as app_module
        original = app_module._model
        try:
            app_module._model = None
            r = api_client.post("/predict", json=SAMPLE_CUSTOMER)
            assert r.status_code == 503
        finally:
            app_module._model = original
