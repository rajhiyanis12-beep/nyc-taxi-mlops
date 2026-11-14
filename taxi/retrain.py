"""Retrain on a recent sliding window and promote the candidate only if it beats production.
Usage: python -m taxi.retrain [UNTIL]     e.g. python -m taxi.retrain 2020-04-15
"""
import sys

import mlflow
import pandas as pd
from sklearn.metrics import mean_absolute_error

from taxi import config
from taxi.features import FEATURES, TARGET, add_features
from taxi.register import register
from taxi.rollback import reload_service
from taxi.train import log_run, setup_mlflow


def retrain(until: pd.Timestamp | None = None) -> dict:
    params = config.load_params()
    setup_mlflow()
    feats = add_features(pd.read_parquet(config.HOURLY))
    until = until or feats.ts.max()
    holdout_start = until - pd.Timedelta(weeks=params["retrain"]["holdout_weeks"])
    train_start = holdout_start - pd.Timedelta(weeks=params["retrain"]["train_weeks"])
    train = feats[(feats.ts > train_start) & (feats.ts <= holdout_start)]
    holdout = feats[(feats.ts > holdout_start) & (feats.ts <= until)]  # the most recent week, never trained on

    run_id, metrics = log_run(params, train, holdout, {"trigger": "retrain"})

    # the gate: production and candidate are judged on the same recent week
    name, alias = config.model_name(), config.model_alias()
    production = mlflow.pyfunc.load_model(f"models:/{name}@{alias}")
    production_mae = mean_absolute_error(holdout[TARGET], production.predict(holdout[FEATURES].astype("float64")))

    result = {"run_id": run_id, "candidate_mae": metrics["mae"], "production_mae": production_mae, "promoted": False}
    if metrics["mae"] < production_mae:
        result["version"] = register(run_id, alias)
        result["promoted"] = True
        result["service"] = reload_service()
    return result


def summary(r: dict) -> str:
    verdict = f"PROMOTED to v{r['version']}" if r["promoted"] else "NOT promoted: production stays"
    return f"candidate MAE {r['candidate_mae']:.3f} | production MAE {r['production_mae']:.3f} | {verdict}"


if __name__ == "__main__":
    print(summary(retrain(pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else None)))
