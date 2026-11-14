"""Replay a period of history through the running API, as if the hours were happening now.
This is how the incident is simulated: replay the drift period, then run the monitor.

Usage: python -m taxi.replay START END [--zones N] [--silence ZONE]
  e.g. python -m taxi.replay 2020-03-16 2020-03-23
       python -m taxi.replay 2020-02-01 2020-02-08 --silence 161   # injected drift: a zone goes silent
"""
import argparse
import os

import httpx
import pandas as pd

from taxi import config
from taxi.features import LAG_COLS, add_features


def requests_for(hourly: pd.DataFrame, start: str, end: str, zones: int, silence: int | None) -> pd.DataFrame:
    busiest = hourly.groupby("zone").pickups.sum().nlargest(zones).index
    hourly = hourly[hourly.zone.isin(busiest)].copy()
    if silence is not None:  # the sensor of one zone breaks at START: it reports 0 from then on
        hourly.loc[(hourly.zone == silence) & (hourly.ts >= start), "pickups"] = 0
    feats = add_features(hourly)
    return feats[(feats.ts >= start) & (feats.ts < end)].sort_values(["ts", "zone"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("start")
    p.add_argument("end")
    p.add_argument("--zones", type=int, default=20, help="replay the N busiest zones")
    p.add_argument("--silence", type=int, help="zone id that reports 0 pickups from START")
    args = p.parse_args()

    rows = requests_for(pd.read_parquet(config.HOURLY), args.start, args.end, args.zones, args.silence)
    url = os.getenv("API_URL", "http://localhost:8000")
    with httpx.Client(base_url=url, timeout=10) as client:
        for i, row in enumerate(rows.itertuples(), 1):
            body = {"zone": int(row.zone), "ts": row.ts.isoformat(), **{c: float(getattr(row, c)) for c in LAG_COLS}}
            client.post("/predict", json=body).raise_for_status()
            if i % 1000 == 0:
                print(f"{i}/{len(rows)} requests, now at {row.ts}")
    print(f"replayed {len(rows)} requests from {args.start} to {args.end}")
