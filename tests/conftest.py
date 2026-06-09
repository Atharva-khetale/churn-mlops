"""conftest.py — shared pytest configuration."""
import os
import pytest


@pytest.fixture(autouse=True)
def _restore_env(monkeypatch):
    """Ensure DATA_DIR / MODELS_DIR env vars don't leak between tests."""
    original = {k: os.environ.get(k) for k in ("DATA_DIR", "MODELS_DIR", "MLFLOW_TRACKING_URI")}
    yield
    for key, val in original.items():
        if val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = val
