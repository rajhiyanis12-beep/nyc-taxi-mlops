"""One place for paths and environment settings. Secrets and URLs come from the environment (.env)."""
import hashlib
import os
import subprocess
from pathlib import Path

import yaml

RAW_DIR = Path("data/raw")
HOURLY = Path("data/hourly.parquet")
TLC_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{month}.parquet"


def tracking_uri() -> str:
    return os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")


def model_name() -> str:
    return os.getenv("MODEL_NAME", "taxi-demand")


def model_alias() -> str:
    return os.getenv("MODEL_ALIAS", "production")


def prediction_log() -> Path:
    return Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))


def load_params(overrides: list[str] | None = None) -> dict:
    """params.yaml, with optional CLI overrides of the model section: max_depth=8"""
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    for item in overrides or []:
        key, value = item.split("=")
        params["model"][key] = type(params["model"][key])(value)
    return params


def all_months(params: dict) -> list[str]:
    d = params["data"]
    return sorted(d["train_months"] + d["test_months"] + d["drift_months"])


def git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def data_md5(path: Path = HOURLY) -> str:
    """Fingerprint of the data file. For a single file this is the md5 DVC stores in dvc.lock."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
