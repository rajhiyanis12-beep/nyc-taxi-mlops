"""Integration tests: the real app, the real model loading path, a real (local) registry."""
import json

import mlflow
import pytest
from fastapi.testclient import TestClient

from taxi import config
from taxi.register import register
from taxi.rollback import rollback
from taxi.train import log_run

GOOD = {"zone": 10, "ts": "2019-08-01T08:00:00", "lag_1": 12, "lag_2": 10, "lag_3": 8, "lag_24": 11, "lag_168": 13}


@pytest.fixture(scope="module")
def client(registry):
    from taxi.app import app

    with TestClient(app) as c:  # the `with` runs the startup: the model gets loaded
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": "1"}


def test_predict_returns_a_demand_and_the_model_version(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert body["pickups"] >= 0
    assert body["model_version"] == "1"
    assert "X-Process-Time-Ms" in r.headers


@pytest.mark.parametrize("bad", [{"zone": 999}, {"lag_1": -3}, {"ts": "yesterday"}])
def test_bad_input_is_rejected(client, bad):
    assert client.post("/predict", json={**GOOD, **bad}).status_code == 422


def test_predictions_are_logged_for_monitoring(client):
    client.post("/predict", json=GOOD)
    last = json.loads(config.prediction_log().read_text().splitlines()[-1])
    assert last["zone"] == 10 and "prediction" in last and last["model_version"] == "1"


def test_promote_then_rollback_without_restart(client, registry):
    feats = registry["feats"]
    run_id, _ = log_run(registry["params"], feats, feats.tail(500))
    assert register(run_id) == "2"
    assert client.post("/reload").json() == {"before": "1", "after": "2"}
    assert client.post("/predict", json=GOOD).json()["model_version"] == "2"

    assert rollback() == ("2", "1")
    assert client.post("/reload").json()["after"] == "1"
    assert client.get("/health").json()["model_version"] == "1"
    in_registry = mlflow.MlflowClient().get_model_version_by_alias(config.model_name(), "production").version
    assert str(in_registry) == "1"
