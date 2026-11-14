"""Tests never download TLC data and never need a running MLflow server:
a small synthetic dataset is trained and registered in a throwaway local MLflow store.
That is what lets the integration tests run in CI."""
import mlflow
import numpy as np
import pandas as pd
import pytest

from taxi.features import add_features


def make_hourly(zones=(10, 20, 30), weeks=5, scale=1.0, seed=0) -> pd.DataFrame:
    """Synthetic demand with a daily rhythm, one row per zone and hour."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2019-07-01", periods=weeks * 168, freq="h")
    frames = []
    for z in zones:
        level = z * scale * (1 + np.sin(2 * np.pi * (ts.hour - 6) / 24))
        frames.append(pd.DataFrame({"zone": z, "ts": ts, "pickups": rng.poisson(level)}))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="session")
def hourly() -> pd.DataFrame:
    return make_hourly()


@pytest.fixture(scope="session")
def registry(tmp_path_factory, hourly):
    """A local MLflow store with one model registered as taxi-demand@production."""
    from taxi import config
    from taxi.register import register
    from taxi.train import log_run

    root = tmp_path_factory.mktemp("mlflow")
    mp = pytest.MonkeyPatch()
    mp.chdir(root)  # log_run fingerprints data/hourly.parquet and reads params from here
    mp.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    mp.setenv("PREDICTION_LOG", str(root / "logs" / "predictions.jsonl"))
    mp.delenv("ADMIN_TOKEN", raising=False)

    (root / "data").mkdir()
    hourly.to_parquet(root / "data" / "hourly.parquet")
    mlflow.set_tracking_uri(config.tracking_uri())
    mlflow.create_experiment("test", artifact_location=(root / "artifacts").as_uri())
    mlflow.set_experiment("test")

    feats = add_features(hourly)
    cut = feats.ts.max() - pd.Timedelta(weeks=1)
    params = {"model": {"learning_rate": 0.1, "max_iter": 30, "max_depth": 4, "seed": 42}}
    run_id, metrics = log_run(params, feats[feats.ts <= cut], feats[feats.ts > cut])
    register(run_id)
    yield {"root": root, "run_id": run_id, "metrics": metrics, "params": params, "feats": feats}
    mp.undo()
