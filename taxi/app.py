"""Serve the model behind the @production alias as a REST API.
Usage: uvicorn taxi.app:app --port 8000
"""
import asyncio
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
# MLflow retries a failed call about 7 times with backoff: with the registry down, the service
# took 4 minutes to start. A service must fail fast and say why, so 2 retries of 5 s at most.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")

import mlflow
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from taxi import config
from taxi.features import FEATURES

logging.getLogger("mlflow.utils.requirements_utils").setLevel(logging.ERROR)
log = logging.getLogger("uvicorn.error")

state: dict = {}
log_lock = threading.Lock()


def load_model() -> str:
    """Load whatever version the alias points to right now. Called at startup and by /reload."""
    mlflow.set_tracking_uri(config.tracking_uri())
    name, alias = config.model_name(), config.model_alias()
    version = mlflow.MlflowClient().get_model_version_by_alias(name, alias).version
    state["model"] = mlflow.pyfunc.load_model(f"models:/{name}/{version}")
    state["version"] = str(version)
    log.info("loaded %s@%s = v%s", name, alias, version)
    return state["version"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        load_model()  # once, at startup
    except Exception as e:  # noqa: BLE001  the service still starts: /health says why, /reload fixes it
        log.warning("no model loaded: %s", e)
    yield
    state.clear()


app = FastAPI(title="NYC taxi demand", lifespan=lifespan)


class DemandRequest(BaseModel):
    """The API contract: one zone, the hour to predict, and the demand already observed."""

    zone: int = Field(ge=1, le=263)
    ts: datetime  # the hour we predict
    lag_1: float = Field(ge=0)  # pickups one hour before ts
    lag_2: float = Field(ge=0)
    lag_3: float = Field(ge=0)
    lag_24: float = Field(ge=0)  # same hour yesterday
    lag_168: float = Field(ge=0)  # same hour last week


class Prediction(BaseModel):
    pickups: float
    model_version: str
    model_ms: float


def score(req: DemandRequest) -> float:
    """Preprocessing lives here: callers send a timestamp, the model wants hour and day of week."""
    row = req.model_dump()
    row["hour"], row["dow"] = req.ts.hour, req.ts.weekday()
    X = pd.DataFrame([row])[FEATURES].astype("float64")
    return float(state["model"].predict(X)[0])


def log_prediction(req: DemandRequest, pickups: float) -> None:
    """Append what monitoring needs. No personal data: a zone, an hour and counts."""
    record = {**req.model_dump(mode="json"), "prediction": pickups, "model_version": state["version"]}
    path = config.prediction_log()
    path.parent.mkdir(parents=True, exist_ok=True)
    with log_lock, open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.1f}"
    return response


@app.get("/health")
async def health() -> dict:
    if "model" not in state:
        raise HTTPException(503, "no model loaded")
    return {"status": "ok", "model_version": state["version"]}


@app.post("/predict")
async def predict(req: DemandRequest) -> Prediction:
    if "model" not in state:
        raise HTTPException(503, "no model loaded")
    t0 = time.perf_counter()
    pickups = await asyncio.to_thread(score, req)  # keep the event loop free while the CPU works
    ms = (time.perf_counter() - t0) * 1000
    await asyncio.to_thread(log_prediction, req, pickups)
    return Prediction(pickups=pickups, model_version=state["version"], model_ms=ms)


@app.post("/reload")
async def reload(x_admin_token: str | None = Header(default=None)) -> dict:
    """Pick up the version behind the alias without restarting: used after a promotion or a rollback."""
    expected = os.getenv("ADMIN_TOKEN")
    if expected and x_admin_token != expected:
        raise HTTPException(401, "bad admin token")
    before = state.get("version")
    try:
        after = await asyncio.to_thread(load_model)
    except Exception as e:
        raise HTTPException(503, f"reload failed, still serving v{before}: {e}") from e
    return {"before": before, "after": after}
