"""Member 4: temporal checks on the shared dataset and the shared folds.

Reads shared_cleaned_dataset.csv and folds_*.json (positions = row_id), keeps the
development rows only (set != test), and writes small CSV tables to results/parts/.

    python -m src.m4_shared_check --csv path/shared_cleaned_dataset.csv --folds path/to/folds_dir
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src import config
from src.features import TemporalFeatures, build_features
from src.pipeline import build_pipeline

RENAME = {"sensor_name": "station_id", "id": "gee_id", "latitude": "lat", "longitude": "lon",
          "NO2": "no2", "CO": "co", "O3": "o3", "AOD": "aod", "target": "pm25"}


def load_shared(csv):
    raw = pd.read_csv(csv, parse_dates=["date"])
    assert (raw["row_id"].to_numpy() == np.arange(len(raw))).all(), "row_id must equal position"
    data = raw.rename(columns=RENAME)
    dev = data[data["set"] != "test"].drop(columns=["row_id", "fold", "set"])
    assert dev.index.max() == len(dev) - 1, "development rows must come first"
    return raw, dev


def load_folds(path):
    return [(np.array(f["train_indices"]), np.array(f["validation_indices"])) for f in json.load(open(path))]


def segments_table(dev):
    """One row per station-day, with a segment id that restarts after a date gap or a metadata change."""
    daily = (dev.groupby(["station_id", "date"], sort=True)
             .agg(pm25=("pm25", "median"), gee_id=("gee_id", "first"),
                  lat=("lat", "first"), lon=("lon", "first"),
                  n_ids=("gee_id", "nunique")).reset_index())
    same_station = daily["station_id"].eq(daily["station_id"].shift())
    consecutive = daily["date"].diff().dt.days.eq(1)
    same_meta = (daily["gee_id"].eq(daily["gee_id"].shift())
                 & daily["lat"].eq(daily["lat"].shift()) & daily["lon"].eq(daily["lon"].shift()))
    mixed = (daily["n_ids"] > 1) | (daily["n_ids"].shift() > 1)
    new_segment = ~(same_station & consecutive & same_meta) | mixed
    daily["segment"] = new_segment.cumsum()
    size = daily.groupby("segment").size()
    daily["position"] = daily.groupby("segment").cumcount()
    return daily, size


def acf(values, max_lag=14):
    x = np.asarray(values, float) - np.mean(values)
    denom = (x ** 2).sum()
    return np.array([(x[:-k] * x[k:]).sum() / denom for k in range(1, max_lag + 1)])


def long_segment_acf(feats, min_days=30):
    rows = []
    for _, part in feats.groupby("segment"):
        if len(part) >= min_days and part["pm25"].notna().all():
            rows.append(acf(part["pm25"].to_numpy()))
    return np.array(rows)


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    mae = np.abs(y - p).mean()
    rmse = np.sqrt(((y - p) ** 2).mean())
    r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return mae, rmse, r2


def temporal_models(dev, folds):
    y, X = dev["pm25"], dev.drop(columns="pm25")
    out = []
    for k, (train, val) in enumerate(folds):
        med = y.iloc[train].median()
        steps = TemporalFeatures(history=dev).fit(X.iloc[train])
        lag = steps.transform(X.iloc[val])["pm25_lag_1"].to_numpy()
        has_lag = ~np.isnan(lag)
        persist = np.where(has_lag, lag, med)
        pipe = build_pipeline(Ridge(alpha=1.0), features=TemporalFeatures(history=dev))
        pipe.fit(X.iloc[train], y.iloc[train])
        ridge = pipe.predict(X.iloc[val])
        yv = y.iloc[val].to_numpy()
        for name, pred in [("train median", np.full(len(val), med)), ("persistence (lag 1)", persist),
                           ("Ridge + TemporalFeatures", ridge)]:
            mae, rmse, r2 = metrics(yv, pred)
            out.append(dict(fold=k, model=name, rows=len(val), rows_with_lag1_pct=round(100 * has_lag.mean(), 1),
                            MAE=round(mae, 3), RMSE=round(rmse, 3), R2=round(r2, 3)))
    return pd.DataFrame(out)


def spatial_check(dev, folds):
    out = []
    for k, (train, val) in enumerate(folds):
        shared = sorted(set(dev["station_id"].iloc[train]) & set(dev["station_id"].iloc[val]))
        rows = int(dev["station_id"].iloc[val].isin(shared).sum())
        out.append(dict(fold=k, stations_in_both=len(shared), validation_rows_of_those=rows,
                        names="; ".join(shared)))
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--folds", required=True)
    args = parser.parse_args()
    out_dir = config.PARTS
    out_dir.mkdir(parents=True, exist_ok=True)

    raw, dev = load_shared(args.csv)
    folds_dir = Path(args.folds)
    print(f"development rows {len(dev):,} | sensors {dev['station_id'].nunique()} | "
          f"{dev['date'].min().date()} to {dev['date'].max().date()}")

    feats, size = segments_table(dev)
    n = len(feats)
    pos = feats["position"]
    summary = pd.DataFrame([
        dict(metric="station_days", value=n),
        dict(metric="continuous_segments", value=len(size)),
        dict(metric="segment_median_days", value=float(size.median())),
        dict(metric="segment_max_days", value=int(size.max())),
        dict(metric="rows_with_lag1_pct", value=round(100 * (pos >= 1).mean(), 1)),
        dict(metric="rows_with_lag3_pct", value=round(100 * (pos >= 3).mean(), 1)),
        dict(metric="segments_30plus_days", value=int((size >= 30).sum())),
    ])
    a = long_segment_acf(feats)
    if len(a):
        summary = pd.concat([summary, pd.DataFrame([
            dict(metric="acf_lag1_median_long_segments", value=round(float(np.median(a[:, 0])), 3)),
            dict(metric="acf_lag7_median_long_segments", value=round(float(np.median(a[:, 6])), 3))])])
    summary.to_csv(out_dir / "m4_shared_segments.csv", index=False)
    print(summary.to_string(index=False))

    model_table = temporal_models(dev, load_folds(folds_dir / "folds_temporal.json"))
    model_table.to_csv(out_dir / "m4_shared_temporal_models.csv", index=False)
    print(model_table.to_string(index=False))

    spatial = spatial_check(dev, load_folds(folds_dir / "folds_spatial.json"))
    spatial.to_csv(out_dir / "m4_shared_spatial_check.csv", index=False)
    print(spatial.to_string(index=False))


if __name__ == "__main__":
    main()
