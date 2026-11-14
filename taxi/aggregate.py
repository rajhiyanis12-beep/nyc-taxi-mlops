"""Turn raw trips into one row per zone and hour: data/hourly.parquet (zone, ts, pickups).
Usage: python -m taxi.aggregate
"""
from pathlib import Path

import duckdb
import pandas as pd

from taxi.config import HOURLY, RAW_DIR, all_months, load_params

QUERY = """
COPY (
    WITH counts AS (
        SELECT PULocationID AS zone, date_trunc('hour', tpep_pickup_datetime) AS ts, count(*) AS pickups
        FROM read_parquet($files, union_by_name = true)
        -- raw files contain trips dated years away from their month: keep the period only
        WHERE tpep_pickup_datetime >= $start AND tpep_pickup_datetime < $end
          AND PULocationID BETWEEN 1 AND 263          -- 264 and 265 mean "unknown"
        GROUP BY ALL
    ),
    -- every zone x every hour, so an hour without a trip is a 0 and not a missing row
    grid AS (
        SELECT zone, ts
        FROM (SELECT DISTINCT zone FROM counts)
        CROSS JOIN (SELECT unnest(generate_series($start, $end - INTERVAL 1 HOUR, INTERVAL 1 HOUR)) AS ts)
    )
    SELECT zone::INTEGER AS zone, ts, coalesce(pickups, 0)::INTEGER AS pickups
    FROM grid LEFT JOIN counts USING (zone, ts)
    ORDER BY zone, ts
) TO '{out}' (FORMAT parquet)
"""


def aggregate(files: list[Path], months: list[str], out: Path) -> None:
    start = pd.Timestamp(f"{months[0]}-01")
    end = pd.Timestamp(f"{months[-1]}-01") + pd.offsets.MonthBegin(1)
    out.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    # two threads: reading 12 files in parallel through a Docker bind mount runs out of memory,
    # and a fixed thread count also makes the output file byte-for-byte reproducible
    con.execute("SET threads = 2")
    con.execute(
        QUERY.format(out=out.as_posix()),
        {"files": [f.as_posix() for f in files], "start": start.to_pydatetime(), "end": end.to_pydatetime()},
    )


if __name__ == "__main__":
    months = all_months(load_params())
    files = [RAW_DIR / f"yellow_tripdata_{m}.parquet" for m in months]
    aggregate(files, months, HOURLY)
    df = pd.read_parquet(HOURLY)
    print(f"{HOURLY}: {len(df):,} rows | {df.zone.nunique()} zones | {df.ts.min()} -> {df.ts.max()}")
