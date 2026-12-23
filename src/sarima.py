"""Member 4: SARIMA per station on a regular daily timeline (statsmodels SARIMAX).

Rules this file follows (Part 2 plan):
* Missing days stay empty (NaN); the Kalman filter skips them, nothing is interpolated.
* Coefficients are estimated on TRAINING rows only (and, for held-out stations, on
  training stations only: their median coefficients are reused).
* Next-day, rolling forecasts: the prediction for day t uses observations up to day t-1
  and never refits on validation rows. The fold's 1-day gap is kept because no row exists
  for that day.
* Seed 42 (SARIMAX itself is deterministic).

One pass over the station's timeline gives both the in-sample one-step residuals of the
training rows (for the BiLSTM) and the rolling next-day predictions of the validation rows.
"""
from __future__ import annotations

import hashlib
import json
import time
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

SEED = 42
MIN_FIT_OBS = 30            # below this a station has no coefficients of its own
HIGH_PM25 = 25.0            # ug/m3, for the high-day RMSE
ORDER_GRID = [(p, d, q) for p in range(4) for d in range(3) for q in range(4)]   # G11-G12 ranges


def config_hash(**config) -> str:
    return hashlib.md5(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:10]


def daily_series(rows: pd.DataFrame, start=None, end=None) -> pd.Series:
    """PM2.5 of one station on a regular daily index; days without a row are NaN."""
    series = rows.groupby("date")["pm25"].median()
    if series.empty:
        return pd.Series(dtype=float)
    start = series.index.min() if start is None else start
    end = series.index.max() if end is None else end
    return series.reindex(pd.date_range(start, end, freq="D"))


def _model(y, order, seasonal):
    return SARIMAX(y, order=order, seasonal_order=seasonal, trend="c",
                   enforce_stationarity=True, enforce_invertibility=True)


def fit_params(y: pd.Series, order, seasonal=(0, 0, 0, 0), maxiter=100):
    """Return (params, aic, bic) fitted on the training series, or None when the fit fails."""
    if y.notna().sum() < MIN_FIT_OBS:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = _model(y, order, seasonal).fit(disp=False, maxiter=maxiter)
        if not np.all(np.isfinite(result.params)):
            return None
        return np.asarray(result.params), float(result.aic), float(result.bic)
    except Exception:
        return None


def one_step_predictions(y_full: pd.Series, params, order, seasonal=(0, 0, 0, 0), fallback=0.0):
    """Rolling next-day predictions with FIXED coefficients (no refit).

    prediction[t] uses only y_full[:t]. The first observations of a differenced model
    are not reliable, so they get `fallback` (the training mean).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _model(y_full, order, seasonal).smooth(params)
        pred = np.array(result.get_prediction(start=0, end=len(y_full) - 1, dynamic=False).predicted_mean, dtype=float)
    burn = order[1] + seasonal[1] * seasonal[3]
    pred[:burn + 1] = fallback
    return pd.Series(pred, index=y_full.index)


def forecast_fold(dev, train_pos, val_pos, order, seasonal=(0, 0, 0, 0), shared_params=None,
                  orders_by_station=None):
    """Fit on training rows, predict validation rows. Returns (train_residuals, val_predictions, timing).

    dev                DataFrame with station_id, date, pm25 (row position = index)
    orders_by_station  optional {station: (order, seasonal)} overriding the shared order
    shared_params      optional pooled coefficients for stations without their own fit
    """
    t0 = time.perf_counter()
    train, val = dev.iloc[train_pos], dev.iloc[val_pos]
    stations = sorted(set(train["station_id"]) | set(val["station_id"]))
    fitted, spec = {}, {}
    for s in stations:
        o, sz = (orders_by_station or {}).get(s, (order, seasonal))
        spec[s] = (o, sz)
        y_tr = daily_series(train[train["station_id"] == s])
        out = fit_params(y_tr, o, sz) if len(y_tr) else None
        if out is not None:
            fitted[s] = out[0]
    fit_time = time.perf_counter() - t0

    if shared_params is None:        # median of the training stations that use the shared order
        same = [p for s, p in fitted.items() if spec[s] == (order, seasonal)]
        shared_params = np.median(np.vstack(same), axis=0) if same else None

    t1 = time.perf_counter()
    train_rows, val_rows = [], []
    for s in stations:
        o, sz = spec[s]
        params = fitted.get(s, shared_params if spec[s] == (order, seasonal) else None)
        if params is None:
            continue
        tr_s, va_s = train[train["station_id"] == s], val[val["station_id"] == s]
        both = pd.concat([tr_s, va_s])
        y_full = daily_series(both)                                  # training + validation days observed
        fallback = float(tr_s["pm25"].mean()) if len(tr_s) else float(train["pm25"].mean())
        pred = one_step_predictions(y_full, params, o, sz, fallback)
        for rows, store in ((tr_s, train_rows), (va_s, val_rows)):
            if len(rows):
                frame = rows[["station_id", "date", "pm25"]].copy()
                frame["sarima_pred"] = pred.reindex(frame["date"]).to_numpy()
                frame["row_id"] = rows.index
                store.append(frame)
    inference_time = time.perf_counter() - t1
    cols = ["row_id", "station_id", "date", "pm25", "sarima_pred"]
    train_out = pd.concat(train_rows)[cols] if train_rows else pd.DataFrame(columns=cols)
    val_out = pd.concat(val_rows)[cols] if val_rows else pd.DataFrame(columns=cols)
    train_out["residual"] = train_out["pm25"] - train_out["sarima_pred"]
    val_out["residual"] = val_out["pm25"] - val_out["sarima_pred"]
    return train_out.reset_index(drop=True), val_out.reset_index(drop=True), dict(
        fit_time_sec=fit_time, inference_time_sec=inference_time, stations_fitted=len(fitted))


def metrics(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    ok = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[ok], pred[ok]
    err = y - pred
    high = y > HIGH_PM25
    return {"RMSE": float(np.sqrt((err ** 2).mean())), "MAE": float(np.abs(err).mean()),
            "R2": float(1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "RMSE_above_25": float(np.sqrt((err[high] ** 2).mean())) if high.any() else float("nan"),
            "n_scored": int(len(y))}
