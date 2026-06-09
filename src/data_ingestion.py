"""
src/data_ingestion.py
---------------------
Downloads the IBM Telco Customer Churn dataset from the open-source GitHub
mirror and caches it locally.  All I/O paths respect DATA_DIR so the module
works both locally and inside Docker / CI.
"""

import os
import logging
import pandas as pd
import requests

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR = os.getenv("DATA_DIR", "data")
RAW_PATH = os.path.join(DATA_DIR, "raw_churn.csv")

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

EXPECTED_COLUMNS = {
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
}

# ── Public API ────────────────────────────────────────────────────────────────

def download_dataset(
    url: str = DATASET_URL,
    save_path: str = RAW_PATH,
    timeout: int = 30,
) -> pd.DataFrame:
    """Download dataset from *url* and persist to *save_path*."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    logger.info("Downloading dataset from %s", url)

    response = requests.get(url, timeout=timeout)
    response.raise_for_status()

    with open(save_path, "wb") as fh:
        fh.write(response.content)

    df = pd.read_csv(save_path)
    logger.info("Downloaded %d rows × %d cols → %s", *df.shape, save_path)
    return df


def load_dataset(path: str = RAW_PATH) -> pd.DataFrame:
    """Return the dataset, downloading it if not already cached."""
    if not os.path.exists(path):
        logger.info("Cache miss — fetching from remote.")
        return download_dataset(save_path=path)

    df = pd.read_csv(path)
    logger.info("Loaded %d rows × %d cols from %s", *df.shape, path)
    return df


def validate_schema(df: pd.DataFrame) -> bool:
    """Return True if *df* contains all expected columns."""
    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        logger.warning("Schema mismatch — missing columns: %s", missing)
        return False
    return True


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    frame = load_dataset()
    print(frame.head())
    print(f"\nSchema valid: {validate_schema(frame)}")
