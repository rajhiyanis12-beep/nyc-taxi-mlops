"""Load test of POST /predict, adapted from the session 3 lab.
Usage: locust -f locustfile.py --headless -u 50 -r 10 -t 30s --host http://api:8000 --only-summary
"""
import random

import pandas as pd
from locust import HttpUser, between, task

from taxi import config
from taxi.features import LAG_COLS
from taxi.replay import requests_for

# Realistic traffic, built exactly like taxi.replay: the 20 busiest zones, lags from add_features().
# February 2020 is a normal month (before the COVID drift). Built once at import, not per user,
# so Locust (on the same machine as the API) does not compete with the API for the CPU.
history = requests_for(pd.read_parquet(config.HOURLY), "2020-02-01", "2020-03-01", 20, None)
ROWS = [
    {"zone": int(row.zone), "ts": row.ts.isoformat(), **{c: float(getattr(row, c)) for c in LAG_COLS}}
    for row in history.sample(2000, random_state=42).itertuples()
]


class PredictUser(HttpUser):
    """One user sends about one request per second, so N users make about N requests per second."""

    wait_time = between(0.5, 1.5)

    @task
    def predict(self):
        self.client.post("/predict", json=random.choice(ROWS))
