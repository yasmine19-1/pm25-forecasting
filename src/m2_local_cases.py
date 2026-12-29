"""Member 2: five local cases, top three models compared on the same station-days (Part 3, section 12).

Reads the saved temporal cross-validation predictions (results/<GROUP_CODE>/predictions/); nothing
is refitted and the 2025-2026 test period is not used. The three models are the three lowest mean
temporal RMSEs: BiLSTM alone, the hybrid, SARIMA alone.

The cases are chosen by a fixed rule, not by hand. The error of a station-day is the mean of the
three models' absolute errors, so that no model is favoured:
    low, medium, high, extreme   the station-day whose error is the median of its PM2.5 level
                                 (<10, 10-25, 25-50, >50 ug/m3), i.e. a typical day of that level
    largest error                the station-day with the largest error of all
Ties go to the smallest row_id. The table describes the forecasts; it does not explain the causes.

    python -m src.m2_local_cases

Writes results/<GROUP_CODE>/parts/m2_local_cases.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config, data

MODELS = ("bilstm", "sarima_bilstm", "sarima")
CASES = ("low", "medium", "high", "extreme")
LEVEL_EDGES = [0, 10, 25, 50, np.inf]          # same levels as error_analysis.csv


def load_predictions(scheme: str = "temporal") -> pd.DataFrame:
    """One row per validation station-day: observed PM2.5 and one column per model."""
    frames = [pd.read_parquet(config.PREDICTIONS / f"{m}_{scheme}.parquet").set_index("row_id") for m in MODELS]
    first = frames[0]
    for f in frames[1:]:
        if not (f.index.equals(first.index) and np.allclose(f["observed"], first["observed"])):
            raise ValueError("the saved predictions do not cover the same rows")
    return first[["fold", "observed"]].assign(**{m: f["predicted"] for m, f in zip(MODELS, frames)}).reset_index()


def choose_cases(p: pd.DataFrame) -> pd.DataFrame:
    p = p.sort_values("row_id").reset_index(drop=True)
    p["mean_abs_error"] = np.mean([(p[m] - p["observed"]).abs() for m in MODELS], axis=0)
    level = pd.cut(p["observed"], LEVEL_EDGES, labels=CASES, right=False)
    p["level"] = level.astype(str)
    p["level_n"] = p.groupby("level")["row_id"].transform("size")
    p["level_median_error"] = p.groupby("level")["mean_abs_error"].transform("median")
    gap = (p["mean_abs_error"] - p["level_median_error"]).abs()
    picks = [gap[level == c].idxmin() for c in CASES] + [p["mean_abs_error"].idxmax()]
    out = p.loc[picks].reset_index(drop=True)
    out.insert(0, "case", [*CASES, "largest error"])
    return out


def add_context(cases: pd.DataFrame, dev: pd.DataFrame) -> pd.DataFrame:
    """Station, date, PM2.5 of the day before (empty if not observed) and each model's error."""
    past = dev.set_index(["station_id", "date"])[config.TARGET]
    c = cases.merge(dev[["row_id", "station_id", "date"]], on="row_id", how="left", validate="one_to_one")
    c["pm25_day_before"] = [past.get((s, d - pd.Timedelta(days=1)), np.nan)
                            for s, d in zip(c["station_id"], c["date"])]
    for m in MODELS:
        c[f"error_{m}"] = c[m] - c["observed"]
    c["closest_model"] = c[[f"error_{m}" for m in MODELS]].abs().idxmin(axis=1).str.removeprefix("error_")
    c = c.rename(columns={m: f"predicted_{m}" for m in MODELS})
    return c[["case", "level", "station_id", "date", "row_id", "fold", "pm25_day_before", "observed",
              *(f"predicted_{m}" for m in MODELS), *(f"error_{m}" for m in MODELS),
              "closest_model", "mean_abs_error", "level_median_error", "level_n"]]


def main():
    cases = add_context(choose_cases(load_predictions()), data.load_dev())
    path = config.GROUP_PARTS / "m2_local_cases.csv"
    cases.to_csv(path, index=False, encoding="utf-8", date_format="%Y-%m-%d")
    print(cases.assign(date=cases["date"].dt.strftime("%Y-%m-%d")).round(2).T.to_string(header=False))
    print("saved", path)


if __name__ == "__main__":
    main()
