"""
src/preprocessing.py
--------------------
Feature engineering and preprocessing pipeline for the Telco Churn dataset.
Encodes categorical columns, scales numerics, and splits into train/test.
All artefacts (scaler, encoders) are persisted so the API can reload them at
inference time without re-fitting.
"""

import os
import logging
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR   = os.getenv("DATA_DIR",   "data")
MODELS_DIR = os.getenv("MODELS_DIR", "models")

SCALER_PATH  = os.path.join(MODELS_DIR, "scaler.pkl")
ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoders.pkl")
TRAIN_PATH   = os.path.join(DATA_DIR,   "train.csv")
TEST_PATH    = os.path.join(DATA_DIR,   "test.csv")

# ── Internal helpers ──────────────────────────────────────────────────────────

def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop identifier, coerce TotalCharges, drop nulls."""
    df = df.copy()
    df = df.drop(columns=["customerID"], errors="ignore")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    median_tc = df["TotalCharges"].median()
    df["TotalCharges"] = df["TotalCharges"].fillna(median_tc)
    df = df.dropna()
    return df


def _encode_cats(df: pd.DataFrame, fit: bool = True) -> tuple[pd.DataFrame, dict]:
    """Label-encode all object columns except Churn; encode Churn to 0/1."""
    df = df.copy()
    encoders: dict[str, LabelEncoder] = {}

    cat_cols = [c for c in df.select_dtypes("object").columns if c != "Churn"]

    if fit:
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        os.makedirs(MODELS_DIR, exist_ok=True)
        joblib.dump(encoders, ENCODER_PATH)
        logger.info("Encoders saved → %s", ENCODER_PATH)
    else:
        saved: dict = joblib.load(ENCODER_PATH)
        for col in cat_cols:
            if col in saved:
                df[col] = saved[col].transform(df[col].astype(str))
            else:
                df[col] = 0

    df["Churn"] = (df["Churn"].astype(str).str.strip().str.lower() == "yes").astype(int)
    return df, encoders


def _scale(X_train, X_test, fit: bool = True):
    """Fit (or reload) a StandardScaler and transform both splits."""
    if fit:
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s  = scaler.transform(X_test)
        os.makedirs(MODELS_DIR, exist_ok=True)
        joblib.dump(scaler, SCALER_PATH)
        logger.info("Scaler saved → %s", SCALER_PATH)
    else:
        scaler    = joblib.load(SCALER_PATH)
        X_train_s = scaler.transform(X_train)
        X_test_s  = scaler.transform(X_test)
    return X_train_s, X_test_s


# ── Public API ────────────────────────────────────────────────────────────────

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Thin public wrapper so tests can import the helper directly."""
    return _clean(df)


def encode_features(df: pd.DataFrame, fit: bool = True):
    return _encode_cats(df, fit=fit)


def preprocess(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """
    Full pipeline: clean → encode → scale → split.

    Returns
    -------
    X_train, X_test, y_train, y_test : np.ndarray
    feature_names                     : list[str]
    """
    df = _clean(df)
    df, _ = _encode_cats(df, fit=True)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    X_train_s, X_test_s = _scale(X_train, X_test, fit=True)

    # Persist processed splits (used by drift monitor)
    os.makedirs(DATA_DIR, exist_ok=True)
    train_df = pd.DataFrame(X_train_s, columns=X.columns)
    train_df["Churn"] = y_train.values
    test_df = pd.DataFrame(X_test_s, columns=X.columns)
    test_df["Churn"] = y_test.values

    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH,   index=False)
    logger.info("Processed data saved → %s / %s", TRAIN_PATH, TEST_PATH)

    return X_train_s, X_test_s, y_train.values, y_test.values, list(X.columns)


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    from data_ingestion import load_dataset

    raw = load_dataset()
    X_tr, X_te, y_tr, y_te, feats = preprocess(raw)
    print(f"Train {X_tr.shape}  Test {X_te.shape}")
    print("Features:", feats)
