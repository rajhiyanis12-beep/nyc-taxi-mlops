"""Drift monitoring: compare what the service saw recently with what the model was trained on.

Two signals:
- PSI on inputs and predictions: available immediately, no ground truth needed
- live WAPE vs WAPE on the training period, same zones: needs the real demand, so it arrives later

Usage: python -m taxi.monitor [--retrain]     exit code 0 = fine, 2 = drift alert
"""
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from taxi import config
from taxi.features import FEATURES, add_features

WATCHED = ["lag_1", "lag_24", "prediction"]


def psi(reference, current, bins: int = 10) -> float:
    """Population Stability Index. 0 = same distribution, > 0.2 = significant shift.
    Bin edges are the reference deciles, so each bin holds about 10% of the reference."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:  # constant reference: any other value is a shift
        return 0.0 if np.all(current == edges[0]) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, 1e-4, None), np.clip(cur, 1e-4, None)  # avoid log(0)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def read_log(path: Path, window_hours: int) -> pd.DataFrame:
    """The last `window_hours` of predictions, by predicted hour. Latest answer wins on duplicates."""
    df = pd.read_json(path, lines=True, convert_dates=["ts"])
    df = df.drop_duplicates(["zone", "ts"], keep="last")
    return df[df.ts > df.ts.max() - pd.Timedelta(hours=window_hours)]


def wape(actual: pd.Series, predicted: pd.Series) -> float:
    """Total error / total demand. Scale-free, so a busy zone and a quiet week stay comparable."""
    return float((actual - predicted).abs().sum() / max(actual.sum(), 1))


def build_report(reference: pd.DataFrame, current: pd.DataFrame, actuals: pd.DataFrame, thresholds: dict) -> dict:
    """reference: training features + the model's predictions on them (column `prediction`)."""
    zones = current.zone.unique()
    reference = reference[reference.zone.isin(zones)]  # compare like with like
    scores = {col: psi(reference[col], current[col]) for col in WATCHED}

    # only the hours whose real demand is already known
    joined = current[["zone", "ts", "prediction"]].merge(actuals, on=["zone", "ts"], how="inner")
    reference_wape = wape(reference.pickups, reference.prediction)  # same zones as the live traffic
    live_wape = wape(joined.pickups, joined.prediction) if len(joined) else None
    wape_ratio = live_wape / reference_wape if live_wape is not None and reference_wape else None

    reasons = [f"PSI {c} = {s:.2f}" for c, s in scores.items() if s > thresholds["psi_threshold"]]
    if wape_ratio is not None and wape_ratio > thresholds["wape_ratio_threshold"]:
        reasons.append(f"live WAPE {live_wape:.2f} is {wape_ratio:.1f}x the reference WAPE {reference_wape:.2f}")

    zone_threshold = thresholds.get("zone_wape_ratio_threshold", 2.0)
    min_pickups = thresholds.get("zone_min_pickups", 100)
    window_hours = thresholds.get("window_hours", 168)
    reference_by_zone = dict(tuple(reference.groupby("zone")))
    flagged_zones = []
    for zone, live_zone in joined.groupby("zone"):
        ref_zone = reference_by_zone.get(zone)
        if ref_zone is None or ref_zone.pickups.mean() * window_hours < min_pickups:
            continue
        zone_reference_wape = wape(ref_zone.pickups, ref_zone.prediction)
        if not zone_reference_wape:
            continue
        zone_live_wape = wape(live_zone.pickups, live_zone.prediction)
        zone_ratio = zone_live_wape / zone_reference_wape
        if zone_ratio > zone_threshold:
            flagged_zones.append(int(zone))
            reasons.append(
                f"zone {zone}: live WAPE {zone_live_wape:.2f} is {zone_ratio:.1f}x "
                f"its reference {zone_reference_wape:.2f}"
            )

    return {
        "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "window": [str(current.ts.min()), str(current.ts.max())],
        "rows": len(current),
        "model_versions": sorted(current.model_version.astype(str).unique()),
        "psi": scores,
        "live_wape": live_wape,
        "reference_wape": reference_wape,
        "wape_ratio": wape_ratio,
        "flagged_zones": flagged_zones,
        "alert": bool(reasons),
        "reasons": reasons,
    }


def run() -> dict:
    params = config.load_params()
    mlflow.set_tracking_uri(config.tracking_uri())
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias(config.model_name(), config.model_alias())
    model = mlflow.pyfunc.load_model(f"models:/{config.model_name()}/{version.version}")

    # the reference is what THIS model was trained on: after a retraining, "normal" moves with it
    tags = client.get_run(version.run_id).data.tags
    hourly = pd.read_parquet(config.HOURLY)
    feats = add_features(hourly)
    reference = feats[(feats.ts >= tags["train_start"]) & (feats.ts <= tags["train_end"])].copy()
    reference["prediction"] = model.predict(reference[FEATURES].astype("float64"))

    current = read_log(config.prediction_log(), params["monitor"]["window_hours"])
    report = build_report(reference, current, hourly, params["monitor"])
    report["production_version"] = str(version.version)
    report["reference_period"] = [tags["train_start"], tags["train_end"]]
    return report


if __name__ == "__main__":
    report = run()
    out = Path("reports") / f"drift_{report['window'][1][:13].replace(' ', 'T').replace(':', '')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report["alert"]:
        print("OK: no drift")
        sys.exit(0)
    print("DRIFT ALERT: " + "; ".join(report["reasons"]))
    if "--retrain" in sys.argv:  # the retraining trigger
        from taxi.retrain import retrain, summary

        # only data up to the end of the window: the trigger must not see the future
        print("retrain: " + summary(retrain(until=pd.Timestamp(report["window"][1]))))
    sys.exit(2)
