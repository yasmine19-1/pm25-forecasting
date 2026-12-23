"""Load the teacher's shared dataset and folds (Part 2).

Every model in Part 2 reads its data and folds through this module, so all of
them see the same rows in the same order.

    from src import data
    dev = data.load_dev()                       # 31,172 development rows, set != "test"
    for k, (train, val) in enumerate(data.load_folds("temporal", dev)):
        model.fit(dev.iloc[train], dev["pm25"].iloc[train])
        pred = model.predict(dev.iloc[val])

The test period (set = "test", 1 Jan 2025 to 6 Apr 2026) is reserved for one
final run: `load_test()` refuses unless it is called with
`unlock="final-test"`.

Column names are mapped to the ones the Phase 1 modules use:

    target -> pm25, NO2/CO/O3/AOD -> no2/co/o3/aod, id -> gee_id,
    latitude/longitude -> lat/lon

`station_id` is one series per GEE id ("<sensor_name> #<id>"). Four stations
(LA ALJORRA, MOLINA DE SEGURA, MOMPEAN, SAN BASILIO) have two GEE ids, and two
of them have both ids on 30 Aug 2024, so the sensor name alone is not a unique
daily key. The teacher's spatial folds also group by GEE id.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

COLUMN_MAP = {
    "target": "pm25",
    "NO2": "no2",
    "CO": "co",
    "O3": "o3",
    "AOD": "aod",
    "id": "gee_id",
    "latitude": "lat",
    "longitude": "lon",
}
PREDICTORS = ["temperature_celsius", "pressure_mb", "wind_u", "wind_v", "no2", "co", "o3", "aod"]
SETS = {"training", "validation", "test"}
UNLOCK_WORD = "final-test"


class DataError(ValueError):
    """The shared files are missing, modified or not what the code expects."""


def _require(condition, message):
    if not condition:
        raise DataError(message)


def sha256(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_files(folder: Path | None = None) -> None:
    """Fail if a shared file is missing or differs from the copy the teacher sent."""
    folder = Path(folder or config.SHARED)
    for name, expected in config.SHARED_SHA256.items():
        path = folder / name
        _require(path.exists(), f"{path} not found. Unpack the teacher's archive "
                                f"PM25_Shared_Dataset_and_Folds into {folder}/")
        _require(sha256(path) == expected, f"{path.name} differs from the teacher's file (sha256).")


def load_shared(path: Path | None = None, verify: bool = True) -> pd.DataFrame:
    """All rows (development and test), in the teacher's row order (index = row_id)."""
    path = Path(path or config.SHARED_FILE)
    if verify and path == config.SHARED_FILE:
        check_files(path.parent)
    raw = pd.read_csv(path, encoding="utf-8")
    _require(set(COLUMN_MAP) | {"row_id", "date", "fold", "set", "sensor_name"} <= set(raw.columns),
             f"unexpected columns in {path.name}: {sorted(raw.columns)}")
    df = raw.rename(columns=COLUMN_MAP)
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    df["station_id"] = df["sensor_name"].str.strip() + " #" + df["gee_id"].astype(str)

    _require(df["row_id"].to_numpy().tolist() == list(range(len(df))), "row_id must be 0..n-1 in file order")
    df = df.set_index("row_id", drop=False)
    df.index.name = None
    _require(df["date"].is_monotonic_increasing, "rows must be sorted by date")
    _require(set(df["set"]) <= SETS, f"unknown set values: {set(df['set']) - SETS}")
    _require(not df.duplicated(["station_id", "date"]).any(), "station_id/date must be unique")
    _require(df[config.TARGET].between(0, 500, inclusive="neither").all(), "PM2.5 outside (0, 500)")
    test = df["set"].eq("test")
    _require(df.loc[test, "date"].min() >= pd.Timestamp(config.TEST_START), "test rows before TEST_START")
    _require(df.loc[~test, "date"].max() < pd.Timestamp(config.TEST_START), "development rows after TEST_START")
    _require(df.loc[test, "fold"].eq(-1).all(), "test rows must have fold = -1")
    return df


def load_dev(path: Path | None = None, verify: bool = True) -> pd.DataFrame:
    """Development rows (set = training or validation). Row position == row_id."""
    df = load_shared(path, verify)
    dev = df[df["set"] != "test"].copy()
    # the file is sorted by date and the test period comes last, so positions equal row_ids
    _require(dev["row_id"].to_numpy().tolist() == list(range(len(dev))),
             "development rows must be the first rows of the file")
    return dev


def load_test(unlock: str | None = None, path: Path | None = None) -> pd.DataFrame:
    """Final test rows. Only for the single final evaluation (ground rule 1)."""
    if unlock != UNLOCK_WORD:
        raise PermissionError("The final test period is locked. Call load_test(unlock='final-test') "
                              "only for the one final run, after the configuration is frozen.")
    df = load_shared(path)
    return df[df["set"] == "test"].copy()


def load_folds(scheme: str, dev: pd.DataFrame, folder: Path | None = None):
    """[(train_positions, val_positions), ...] for one scheme, checked against `dev`.

    Positions index `dev` with .iloc. They are the teacher's row_ids, which equal
    positions in the development frame.
    """
    _require(scheme in config.SHARED_SCHEMES, f"scheme must be one of {config.SHARED_SCHEMES}")
    path = Path(folder or config.SHARED) / f"folds_{scheme}.json"
    _require(path.exists(), f"{path} not found")
    payload = json.loads(path.read_text(encoding="utf-8"))
    folds = []
    for expected, item in enumerate(payload):
        _require(item["fold"] == expected, f"{path.name}: folds out of order")
        train = np.asarray(item["train_indices"], dtype=int)
        val = np.asarray(item["validation_indices"], dtype=int)
        folds.append((train, val))
    verify_folds(scheme, folds, dev)
    return folds


def verify_folds(scheme: str, folds, dev: pd.DataFrame) -> None:
    """The checks every fold file must pass before any model uses it."""
    _require(len(folds) == 5, "expected five folds")
    n = len(dev)
    for k, (train, val) in enumerate(folds):
        _require(len(train) and len(val), f"fold {k}: empty train or validation")
        _require(train.min() >= 0 and val.min() >= 0 and max(train.max(), val.max()) < n,
                 f"fold {k}: index outside the development rows (test rows are never in a fold)")
        _require(len(np.unique(train)) == len(train) and len(np.unique(val)) == len(val),
                 f"fold {k}: repeated indices")
        _require(not np.intersect1d(train, val).size, f"fold {k}: a row is in train and validation")
        if scheme == "temporal":
            last_train = dev["date"].iloc[train].max()
            first_val = dev["date"].iloc[val].min()
            _require(first_val - last_train >= pd.Timedelta(days=2),
                     f"fold {k}: less than a 1-day gap between training and validation")
            _require((dev["fold"].iloc[val] == k).all(), f"fold {k}: validation rows disagree with the fold column")
        if scheme == "spatial":
            shared = set(dev["gee_id"].iloc[train]) & set(dev["gee_id"].iloc[val])
            _require(not shared, f"fold {k}: GEE ids in both train and validation: {sorted(shared)[:5]}")
    if scheme in ("spatial", "standard"):
        all_val = np.concatenate([v for _, v in folds])
        _require(np.array_equal(np.sort(all_val), np.arange(n)),
                 f"{scheme}: validation folds must cover every development row exactly once")


def daily_timeline(df: pd.DataFrame, columns=None) -> pd.DataFrame:
    """One row per station and calendar day between its first and last observation.

    Missing days stay NaN (nothing is filled or interpolated), which is what a
    state-space model such as statsmodels' SARIMAX expects. `observed` marks real rows
    and `row_id` points back to them.
    """
    columns = list(columns or [config.TARGET] + PREDICTORS)
    parts = []
    for station, rows in df.groupby("station_id", sort=True):
        rows = rows.set_index("date").sort_index()
        days = pd.date_range(rows.index.min(), rows.index.max(), freq="D", name="date")
        block = rows[columns + ["row_id"]].reindex(days)
        block["observed"] = block["row_id"].notna()
        block["station_id"] = station
        parts.append(block.reset_index())
    out = pd.concat(parts, ignore_index=True)
    out["row_id"] = out["row_id"].astype("Int64")
    return out[["station_id", "date", "observed", "row_id"] + columns]


if __name__ == "__main__":
    dev = load_dev()
    print(f"development: {len(dev):,} rows, {dev['station_id'].nunique()} series, "
          f"{dev['sensor_name'].nunique()} stations, {dev['date'].min():%Y-%m-%d} to {dev['date'].max():%Y-%m-%d}")
    for scheme in config.SHARED_SCHEMES:
        folds = load_folds(scheme, dev)
        sizes = ", ".join(f"{len(t):,}/{len(v):,}" for t, v in folds)
        print(f"{scheme:9s} ok  train/val per fold: {sizes}")


def load_dev_and_splits(scheme: str):
    """Loader for src/tune.py: the development rows and the shared folds of one scheme."""
    dev = load_dev()
    return dev, load_folds(scheme, dev)
