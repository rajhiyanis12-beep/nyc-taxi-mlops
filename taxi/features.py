"""Features shared by training, serving, replay and monitoring: one definition, no train/serve skew."""
import pandas as pd

LAGS = [1, 2, 3, 24, 168]  # last hours, same hour yesterday, same hour last week
LAG_COLS = [f"lag_{lag}" for lag in LAGS]
FEATURES = ["zone", "hour", "dow", *LAG_COLS]
TARGET = "pickups"


def calendar(ts: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"hour": ts.dt.hour, "dow": ts.dt.day_of_week}, index=ts.index)


def add_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """hourly: zone, ts, pickups on a complete zone x hour grid (see aggregate.py).
    Lags only look backwards, so a row never sees its own hour or the future."""
    df = hourly.sort_values(["zone", "ts"]).reset_index(drop=True)
    by_zone = df.groupby("zone")[TARGET]
    for lag, col in zip(LAGS, LAG_COLS):
        df[col] = by_zone.shift(lag)
    df = df.join(calendar(df.ts))
    return df.dropna(subset=LAG_COLS).reset_index(drop=True)


def in_months(df: pd.DataFrame, months: list[str]) -> pd.DataFrame:
    return df[df.ts.dt.strftime("%Y-%m").isin(months)]
