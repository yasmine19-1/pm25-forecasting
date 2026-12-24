"""Fold-local preprocessing that keeps the identifiers (Phase 2).

The Phase 1 Pipeline drops station_id and date before the model. SARIMA works station by station
on a daily timeline, so the hybrid must still receive them. prepare_fold applies the same two
learned steps (OutlierClipper, S5PImputer), fitted on the training rows only, to the predictors,
and puts station_id and date back in front.

Hybrid contract assumed here (check against src/hybrid.py):
    model.fit(X_train, y_train); model.predict(X_val)
    X has columns station_id, date, then the predictors; rows keep their order.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.imputation import S5PImputer
from src.outliers import OutlierClipper

ID_KEEP = ("station_id", "date")
ERRORS_FILE = config.PARTS / "m2_extremes_investigation.csv"


def probable_error_positions(dev, path=ERRORS_FILE):
    """Row positions of the PM2.5 values labelled 'possible data error' (the 35 of Phase 1)."""
    ext = pd.read_csv(path)
    bad = ext.loc[ext["verdict"] == "possible data error", ["station_id", "date"]]
    keys = set(zip(bad["station_id"], pd.to_datetime(bad["date"]).dt.strftime("%Y-%m-%d")))
    # the list uses station names without the " #<gee_id>" suffix of the shared dataset
    names = dev["station_id"].astype(str).str.replace(r" #\d+$", "", regex=True)
    dev_keys = zip(names, pd.to_datetime(dev["date"]).dt.strftime("%Y-%m-%d"))
    return np.array([i for i, k in enumerate(dev_keys) if k in keys], dtype=int)


def predictor_columns(dev):
    return [c for c in dev.columns if c not in config.NON_FEATURE_COLS and c != config.TARGET]


def prepare_fold(dev, train, val, *, clip=True, indicator=True, drop_positions=None):
    """Return X_train, y_train, X_val, y_val. Learned steps see `train` rows only.

    drop_positions: row positions removed from the TRAINING rows (never from validation).
    """
    train = np.asarray(train)
    if drop_positions is not None and len(drop_positions):
        train = train[~np.isin(train, drop_positions)]
    val = np.asarray(val)
    cols = predictor_columns(dev)
    clipper = OutlierClipper(enabled=clip)
    imputer = S5PImputer(add_indicator=indicator)
    tr = imputer.fit_transform(clipper.fit_transform(dev.iloc[train][cols]))
    va = imputer.transform(clipper.transform(dev.iloc[val][cols]))
    ids = list(ID_KEEP)
    X_tr = pd.concat([dev.iloc[train][ids], tr], axis=1)
    X_va = pd.concat([dev.iloc[val][ids], va], axis=1)
    return X_tr, dev.iloc[train][config.TARGET], X_va, dev.iloc[val][config.TARGET]
