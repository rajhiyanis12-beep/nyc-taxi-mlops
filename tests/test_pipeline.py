"""Unit tests of the pure logic: aggregation, features, PSI."""
import numpy as np
import pandas as pd

from taxi.aggregate import aggregate
from taxi.features import LAG_COLS, add_features
from taxi.monitor import build_report, psi


def test_aggregate_fills_missing_hours_with_zero(tmp_path):
    raw = pd.DataFrame(
        {
            "tpep_pickup_datetime": pd.to_datetime(
                ["2019-07-01 08:10", "2019-07-01 08:50", "2019-07-01 10:05", "2008-12-31 23:00", "2019-07-02 09:00"]
            ),
            "PULocationID": [5, 5, 5, 5, 264],  # one trip dated 2008, one in the "unknown" zone
        }
    )
    raw.to_parquet(tmp_path / "raw.parquet")
    out = tmp_path / "hourly.parquet"
    aggregate([tmp_path / "raw.parquet"], ["2019-07"], out)
    df = pd.read_parquet(out).set_index("ts")

    assert list(df.zone.unique()) == [5]
    assert len(df) == 31 * 24  # the full month, hour by hour
    assert df.loc["2019-07-01 08:00", "pickups"] == 2
    assert df.loc["2019-07-01 09:00", "pickups"] == 0
    assert df.pickups.sum() == 3


def test_lags_look_backwards_only(hourly):
    feats = add_features(hourly)
    one = feats[feats.zone == 10].set_index("ts")
    raw = hourly[hourly.zone == 10].set_index("ts").pickups
    ts = one.index[50]
    assert one.loc[ts, "lag_1"] == raw[ts - pd.Timedelta(hours=1)]
    assert one.loc[ts, "lag_168"] == raw[ts - pd.Timedelta(hours=168)]
    assert feats[LAG_COLS].notna().all().all()
    assert feats.ts.min() == hourly.ts.min() + pd.Timedelta(hours=168)  # the first week has no lag_168


def test_psi_is_zero_for_same_distribution_and_large_after_a_shift():
    rng = np.random.default_rng(0)
    ref = rng.poisson(50, 5000)
    assert psi(ref, rng.poisson(50, 5000)) < 0.05
    assert psi(ref, rng.poisson(10, 5000)) > 0.2  # demand collapses


def test_report_alerts_when_demand_collapses(hourly):
    feats = add_features(hourly).assign(prediction=lambda d: d.lag_168, model_version="1")
    recent = feats[feats.ts > feats.ts.max() - pd.Timedelta(hours=168)]
    thresholds = {"psi_threshold": 0.2, "wape_ratio_threshold": 1.5}

    calm = build_report(feats, recent, hourly, thresholds)
    assert not calm["alert"]

    collapsed = recent.assign(lag_1=recent.lag_1 * 0.1, lag_24=recent.lag_24 * 0.1)
    actuals = hourly.assign(pickups=(hourly.pickups * 0.1).round())  # real demand fell, predictions did not
    alarm = build_report(feats, collapsed, actuals, thresholds)
    assert alarm["alert"]
    assert alarm["wape_ratio"] > 1.5


def test_report_flags_only_the_silent_zone(hourly):
    feats = add_features(hourly).assign(prediction=lambda d: d.lag_168, model_version="1")
    cutoff = feats.ts.max() - pd.Timedelta(hours=168)
    reference = feats[feats.ts <= cutoff]
    recent = feats[feats.ts > cutoff]
    thresholds = {
        "psi_threshold": 0.2,
        "wape_ratio_threshold": 1.5,
        "zone_wape_ratio_threshold": 2.0,
        "zone_min_pickups": 100,
    }

    calm = build_report(reference, recent, hourly, thresholds)
    assert calm["flagged_zones"] == []
    assert not calm["alert"]

    actuals = hourly.copy()
    actuals.loc[(actuals.zone == 20) & (actuals.ts > cutoff), "pickups"] = 0
    alarm = build_report(reference, recent, actuals, thresholds)
    assert alarm["alert"]
    assert alarm["flagged_zones"] == [20]
    zone_reasons = [reason for reason in alarm["reasons"] if reason.startswith("zone ")]
    assert len(zone_reasons) == 1
    assert zone_reasons[0].startswith("zone 20: live WAPE ")
