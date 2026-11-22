"""Retrain on a recent sliding window and promote the candidate only if it clearly beats production.
Usage: python -m taxi.retrain [UNTIL]     e.g. python -m taxi.retrain 2020-04-15
"""
import sys
from math import isclose

import mlflow
import pandas as pd
from sklearn.metrics import mean_absolute_error

from taxi import config
from taxi.features import FEATURES, TARGET, add_features
from taxi.register import register
from taxi.rollback import reload_service
from taxi.train import log_run, setup_mlflow


def relative_gain(candidate_mae: float, production_mae: float) -> float:
    """Share of the production MAE that the candidate removes: 0.05 = 5% lower, negative = worse."""
    if production_mae <= 0:
        return 0.0  # production is already perfect on this week: there is nothing to gain
    return (production_mae - candidate_mae) / production_mae


def should_promote(candidate_mae: float, production_mae: float, min_gain: float) -> bool:
    """The gate: promote only a gain of at least min_gain; a smaller gain is noise, not a better model."""
    gain = relative_gain(candidate_mae, production_mae)
    return gain > 0 and (gain >= min_gain or isclose(gain, min_gain, rel_tol=1e-12))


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
    min_gain = params["retrain"]["min_gain"]

    result = {
        "run_id": run_id,
        "candidate_mae": metrics["mae"],
        "production_mae": production_mae,
        "relative_gain": relative_gain(metrics["mae"], production_mae),
        "min_gain": min_gain,
        "promoted": False,
    }
    if should_promote(metrics["mae"], production_mae, min_gain):
        result["version"] = register(run_id, alias)
        result["promoted"] = True
        result["service"] = reload_service()
    return result


def summary(r: dict) -> str:
    verdict = f"PROMOTED to v{r['version']}" if r["promoted"] else "NOT promoted: production stays"
    return (
        f"candidate MAE {r['candidate_mae']:.3f} | production MAE {r['production_mae']:.3f} | "
        f"gain {r['relative_gain']:+.1%} (min {r['min_gain']:.0%}) | {verdict}"
    )


if __name__ == "__main__":
    print(summary(retrain(pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else None)))
