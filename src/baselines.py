"""Reference forecasts every Part 2 model must beat, run on the teacher's folds.

    python -m src.baselines            # all three schemes, writes results/<GROUP_CODE>/

Two baselines, as in Phase 1:
  * TrainingMean: the mean PM2.5 of the training fold, for every row.
  * Persistence: the station's PM2.5 on the previous calendar day (next-day scenario:
    it is known at the end of day t-1). When that day was not observed, the training
    mean is used instead. Not run on spatial folds: a held-out station has no PM2.5
    history at forecast time (Phase 1 cold-start rule).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from src import config


class TrainingMean(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


class Persistence(RegressorMixin, BaseEstimator):
    """Yesterday's PM2.5 at the same station; the training mean when yesterday is missing.

    `history` holds the observations that exist at forecast time (station_id, date, pm25):
    the development rows for cross-validation, development + test rows for the final test.
    Only the value of day t-1 is ever read for day t.
    """

    def __init__(self, history=None):
        self.history = history

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        h = self.history if self.history is not None else X.assign(**{config.TARGET: np.asarray(y)})
        self.lookup_ = h.set_index(["station_id", "date"])[config.TARGET]
        if not self.lookup_.index.is_unique:
            raise ValueError("history must have one row per station and day")
        return self

    def predict(self, X):
        yesterday = pd.MultiIndex.from_arrays([X["station_id"], X["date"] - pd.Timedelta(days=1)])
        values = self.lookup_.reindex(yesterday).to_numpy(dtype=float)
        self.fallback_share_ = float(np.isnan(values).mean())
        return np.where(np.isnan(values), self.mean_, values)


def main():
    """Run both baselines on every scheme they are valid for, then consolidate."""
    from src.final_run import run_cross_validation   # late import: registry imports this module

    for model_id in ("training_mean", "persistence"):
        run_cross_validation(model_id)


if __name__ == "__main__":
    main()
