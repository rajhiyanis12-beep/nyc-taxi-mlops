"""Put a run's model in the Registry and move an alias to it.
Usage: python -m taxi.register RUN_ID [alias]
"""
import sys

import mlflow
from mlflow import MlflowClient

from taxi import config


def register(run_id: str, alias: str | None = None) -> str:
    alias = alias or config.model_alias()
    version = mlflow.register_model(f"runs:/{run_id}/model", config.model_name())
    MlflowClient().set_registered_model_alias(config.model_name(), alias, version.version)
    return str(version.version)


if __name__ == "__main__":
    mlflow.set_tracking_uri(config.tracking_uri())
    alias = sys.argv[2] if len(sys.argv) > 2 else config.model_alias()
    v = register(sys.argv[1], alias)
    print(f"{config.model_name()} v{v} is now @{alias}")
