# NYC taxi demand: the MLOps layer

Predict the number of yellow taxi pickups in a New York zone for the next hour, and operate
that model: reproduce it, watch it, retrain it, roll it back.

Data: NYC Taxi & Limousine Commission trip records,
https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page. Raw files are never committed:
`taxi/download.py` and DVC rebuild them.

```
TLC Parquet --download--> data/raw --aggregate--> data/hourly.parquet      (DVC: dvc.yaml)
                                                        |
                                                   taxi.train --> MLflow tracking
                                                        |          (params, metrics, git commit, data md5)
                                                        v
                                         MLflow Registry: taxi-demand@production
                                                        |  loaded at startup, POST /reload
                                                        v
client / taxi.replay --> FastAPI /predict /health --> logs/predictions.jsonl
                                                        |
                                                   taxi.monitor  (PSI + live WAPE)
                                                        | alert (exit code 2)
                                      +-----------------+-----------------+
                                      v                                   v
                               taxi.retrain                         taxi.rollback
                        (promote only if better)              (alias -> previous version)
```

## Quickstart from a fresh clone

The only requirement is Docker (Docker Desktop on Windows and macOS) and about 1 GB of disk
for the raw data. Everything runs in containers, so the result does not depend on your machine.

```bash
docker compose up --build -d                              # MLflow :5000 and the API :8000
docker compose run --rm tools dvc repro                   # download 12 months of trips, aggregate them (3 min)
docker compose run --rm tools python -m taxi.train        # prints the run_id (1 min)
docker compose run --rm tools python -m taxi.register <run_id>
docker compose run --rm tools python -m taxi.rollback --reload-only   # the API picks up the model
```

`tools` is a container with the full environment (uv, DVC, pytest, git) and the repository
mounted in it. `docker compose run --rm tools <command>` runs one command and exits.

Check it:

```bash
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"zone": 161, "ts": "2020-02-03T08:00:00", "lag_1": 310, "lag_2": 180, "lag_3": 90, "lag_24": 150, "lag_168": 320}'
```

```json
{"status":"ok","model_version":"1"}
{"pickups":337.9,"model_version":"1","model_ms":4.1}
```

The MLflow UI is on http://localhost:5000 and the interactive API docs on http://localhost:8000/docs.

Settings come from the environment: copy `.env.example` to `.env` to change them. Every value
has a working default, and `.env` is never committed.

<details><summary>Without Docker, with uv</summary>

```bash
uv sync                                   # exact versions from uv.lock
uv run mlflow server --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts
uv run dvc repro
uv run python -m taxi.train
uv run python -m taxi.register <run_id>
uv run uvicorn taxi.app:app --port 8000
```

Then drop the `docker compose run --rm tools` prefix from the commands below and use `uv run`.
</details>

## Operating it

Every command below is prefixed with `docker compose run --rm tools`.

| Task | Command |
|---|---|
| Replay a week of history through the API | `python -m taxi.replay 2020-02-03 2020-02-10` |
| Check for drift (exit code 2 = alert) | `python -m taxi.monitor` |
| Check, and retrain when it alerts | `python -m taxi.monitor --retrain` |
| Retrain on the 8 weeks before a date | `python -m taxi.retrain 2020-04-20` |
| Roll back to the previous version | `python -m taxi.rollback` |
| Roll back to a given version | `python -m taxi.rollback 1` |
| Tests and lint | `pytest -q` and `ruff check .` |

### The incident, step by step

```bash
alias t="docker compose run --rm tools"

t python -m taxi.replay 2020-02-03 2020-02-10      # a normal week
t python -m taxi.monitor                           # OK: no drift

t python -m taxi.replay 2020-03-23 2020-03-30      # lockdown: demand collapses
t python -m taxi.monitor                           # DRIFT ALERT

t python -m taxi.retrain 2020-04-20                # candidate trained on recent weeks, promoted if better
t python -m taxi.rollback                          # or: go back one version
```

For the injected outage, start with production model v1 and an empty prediction log. Move
any previous `logs/predictions.jsonl` aside first: the monitor scores the latest logged week.

```bash
t python -m taxi.replay 2020-02-10 2020-02-17 --silence 161
t python -m taxi.monitor                           # flagged_zones: [161]
t python -m taxi.replay 2020-02-17 2020-02-24
t python -m taxi.monitor                           # OK: no drift
```

What happened when we ran it is written up in [docs/incident-report.md](docs/incident-report.md).

## Reproducing a model

Every run in MLflow carries three tags: `git_commit`, `git_dirty` and `data_md5`. To rebuild
a model from its run:

```bash
git checkout <git_commit>
docker compose run --rm tools dvc repro            # same params.yaml => same months => same data
docker compose run --rm tools python -c "from taxi import config; print(config.data_md5())"   # equals data_md5
docker compose run --rm tools python -m taxi.train # same metrics: the seed is fixed
```

Commit before training, so that `git_dirty` is `False` and the commit really describes the code.

## Design choices

- **Split by time.** Train July to December 2019, test January and February 2020, drift from
  March 2020. Never a random split: the model would see the future.
- **Metrics: MAE and WAPE**, plus the MAE of "same hour last week" as the bar to beat. No MAPE:
  many zone-hours have zero pickups.
- **A simple model.** Gradient boosting on five lags and two calendar features. Model quality
  is not the point here; a model we can retrain in a minute is.
- **One definition of the features** (`taxi/features.py`), used by training, serving, replay
  and monitoring.
- **Stateless service.** The caller sends the recent demand (the lags). The service keeps no
  history, so any replica can answer and a restart loses nothing. Cost: the caller must know
  the last hours.
- **Aliases, not file paths.** The service loads `taxi-demand@production`. Promotion and
  rollback move the alias; `POST /reload` applies it without a restart. Every answer says
  which `model_version` produced it.
- **The reference follows the model.** The monitor compares live traffic with the period the
  production model was trained on (read from the run's `train_start` and `train_end` tags).
  After a retraining, "normal" is the new training window, so the alert can clear.
- **Two drift signals.** PSI on inputs and predictions needs no ground truth and fires at once.
  Live WAPE against the WAPE on the reference period, on the same zones, needs the real demand
  and fires later, but measures what matters. WAPE and not MAE: when demand collapses the
  absolute error shrinks with it, the relative error does not.
- **A gate on retraining.** The candidate must reduce production MAE by at least 2% on the
  same held-out week. Change the threshold with `retrain.min_gain` in `params.yaml`.
- **Data rebuilt, not shipped.** `dvc repro` downloads from the TLC and aggregates. `dvc.lock`
  pins the hash of every file, so a silent change at the source is detected.
- **A small serving image.** The API depends on `mlflow-skinny`, the MLflow client without the
  server and its UI; the full MLflow lives in a `server` dependency group used only by the MLflow
  container and the tests. A two-stage build keeps uv out of the final image. The API image went
  from 2.3 GB (517 MB compressed) to 836 MB (185 MB compressed): the first version was too big
  for the free package storage of a private repository, and GHCR refused it.
- **CI without a server.** Tests train a small model on synthetic data and register it in a
  local MLflow store, so they run on a clean runner.

## What we would do with another month

- Keep the last hours of demand in the service (or a feature store), so callers send only a zone and a time.
- Schedule the monitor (cron or a scheduled workflow) instead of running it by hand, and send the alert somewhere.
- Shadow deployment: let a candidate answer next to production for a week before the gate decides.
- A real DVC remote (S3 or MinIO) so the team shares the aggregated data without downloading it again.
- Load test against a latency budget, as in session 3.

## Layout

```
taxi/        config, download, aggregate, features, train, register, app, monitor, retrain, rollback, replay
tests/       unit tests (aggregation, features, PSI) and integration tests (API, promotion, rollback)
docs/        incident report and the drift reports it quotes
dvc.yaml     the data pipeline          params.yaml   periods, hyperparameters, thresholds
Dockerfile   tools, MLflow and API images   compose.yaml  MLflow + API + tools
```

## Team

| Member | Contribution | Reviewed by |
|---|---|---|
| Yanis | Data pipeline, training and registry, FastAPI service, drift monitor, retraining and rollback, Docker images, CI, incident report | |
| Rayan | Minimum relative gain at the quality gate (`retrain.min_gain`, `tests/test_retrain.py`) | Mohamed |
| Mohamed | Per-zone WAPE in the monitor, to catch a single zone going silent | Jules |
| Jules | Locust load test of `/predict` and the latency analysis in [Load test](#load-test) | Rayan |

Each change after the first version went through a branch, a pull request reviewed by another
member, and a green CI run. `git log` shows who wrote what.
