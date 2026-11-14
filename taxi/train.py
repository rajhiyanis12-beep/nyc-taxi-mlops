"""Train the demand model and log everything needed to rebuild it.
Usage: python -m taxi.train [key=value ...]   e.g. python -m taxi.train max_depth=8
"""
import os
import sys

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from taxi import config
from taxi.features import FEATURES, TARGET, add_features, in_months


def evaluate(y_true: pd.Series, y_pred) -> dict:
    """MAE in pickups per hour, and WAPE = total error / total demand.
    No MAPE: many zone-hours have 0 pickups and MAPE divides by them."""
    mae = mean_absolute_error(y_true, y_pred)
    return {"mae": mae, "wape": float(abs(y_true - y_pred).sum() / max(y_true.sum(), 1))}


def fit(model_params: dict, train: pd.DataFrame, test: pd.DataFrame):
    """Pure function: same params + same data => same model. No MLflow in here."""
    model = HistGradientBoostingRegressor(
        loss="poisson",  # counts: never predicts a negative demand
        learning_rate=model_params["learning_rate"],
        max_iter=model_params["max_iter"],
        max_depth=model_params["max_depth"],
        random_state=model_params["seed"],
    ).fit(train[FEATURES], train[TARGET])
    metrics = evaluate(test[TARGET], model.predict(test[FEATURES]))
    # the bar to beat: "same hour last week"
    metrics["baseline_mae"] = mean_absolute_error(test[TARGET], test["lag_168"])
    return model, metrics


def log_run(params: dict, train: pd.DataFrame, test: pd.DataFrame, extra_tags: dict | None = None):
    """Fit, then record params, metrics, code version and data fingerprint. Returns (run_id, metrics)."""
    with mlflow.start_run() as run:
        model, metrics = fit(params["model"], train, test)
        mlflow.log_params(params["model"])
        mlflow.log_metrics(metrics)
        mlflow.set_tags(
            {
                "git_commit": config.git("rev-parse", "HEAD"),
                "git_dirty": str(bool(config.git("status", "--porcelain"))),
                "data_md5": config.data_md5(),
                # the monitor reads these two to know what "normal" means for this model
                "train_start": train.ts.min().isoformat(),
                "train_end": train.ts.max().isoformat(),
                "test_start": test.ts.min().isoformat(),
                "test_end": test.ts.max().isoformat(),
                "train_rows": str(len(train)),
                **(extra_tags or {}),
            }
        )
        X_example = test[FEATURES].head(3).astype("float64")
        mlflow.sklearn.log_model(
            model,
            name="model",
            # we trust the model we just trained ourselves (same setting as in the session 1 lab)
            skops_trusted_types=["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"],
            signature=infer_signature(X_example, model.predict(X_example)),
            input_example=X_example,
        )
        return run.info.run_id, metrics


def setup_mlflow() -> None:
    mlflow.set_tracking_uri(config.tracking_uri())
    mlflow.set_experiment(os.getenv("EXPERIMENT", "taxi-demand"))


if __name__ == "__main__":
    params = config.load_params(sys.argv[1:])
    setup_mlflow()
    feats = add_features(pd.read_parquet(config.HOURLY))
    # split by time, never at random: the test months come after the training months
    train = in_months(feats, params["data"]["train_months"])
    test = in_months(feats, params["data"]["test_months"])
    run_id, m = log_run(params, train, test)
    print(f"MAE {m['mae']:.3f} | WAPE {m['wape']:.3f} | baseline MAE {m['baseline_mae']:.3f}")
    print(f"run_id = {run_id}")
