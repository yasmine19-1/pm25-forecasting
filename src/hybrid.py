"""G23 SARIMA-BiLSTM hybrid: SARIMA next-day forecast + a BiLSTM forecast of SARIMA's error.

    prediction(t) = SARIMA(t) + BiLSTM(t),  clipped at 0 (PM2.5 cannot be negative)

SARIMA (Member 4's code in src/sarima.py, used unchanged): one order for every station,
coefficients estimated per station on the TRAINING rows only; stations with fewer than
30 training days (and stations held out in spatial CV) get the median coefficients of
the training stations. Missing days stay empty: the Kalman filter skips them.

BiLSTM: learns the residual r(t) = PM2.5(t) - SARIMA(t) of the training rows. Its inputs
for day t are
    sequence (the `window` days before t): residual, PM2.5, and an "observed" flag
                                            (missing days are 0 with flag 0)
    day t: the SARIMA forecast, weather and Sentinel-5P values of day t (outlier
           clipping and median imputation with missing flags, learned on training
           rows: the Phase 1 steps), and the day of year (sine, cosine).

No look-ahead: everything about PM2.5 comes from days before t. Weather and satellite
values of day t are allowed, as in Phase 1 (they are known when the forecast is made).
Past PM2.5 is read from `history` (every observation that exists at forecast time),
so the model works with any X that holds station_id and date, including the frames
the tuner (src/tune.py) sends.

mode="sarima" gives SARIMA alone and mode="bilstm" the BiLSTM alone (it predicts PM2.5
from the same inputs, without SARIMA), for the "does the hybrid beat its parts" check.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, RegressorMixin
from torch import nn

from src import config
from src.imputation import S5PImputer
from src.outliers import OutlierClipper
from src.sarima import MIN_FIT_OBS, daily_series, fit_params, one_step_predictions

EXOG = ["temperature_celsius", "pressure_mb", "wind_u", "wind_v", "no2", "co", "o3", "aod"]
MODES = ("hybrid", "sarima", "bilstm")
_SARIMA_CACHE: dict = {}           # (order, training rows, history) -> fitted SARIMA; the tuner reuses fits
_TIMELINE_CACHE: dict = {}


def _key(*parts) -> str:
    h = hashlib.md5()
    for p in parts:
        h.update(np.asarray(p).tobytes() if isinstance(p, np.ndarray) else repr(p).encode())
    return h.hexdigest()


class _Timeline:
    """Each station's PM2.5 on a regular daily index (NaN on days without a row)."""

    def __init__(self, history: pd.DataFrame):
        self.y, self.start = {}, {}
        for s, g in history.groupby("station_id", sort=True):
            series = daily_series(g)
            self.y[s] = series
            self.start[s] = series.index[0]
        keys = pd.MultiIndex.from_frame(history[["station_id", "date"]])
        self.exog = pd.DataFrame(history[EXOG].to_numpy(), index=keys, columns=EXOG)
        self.key = _key(history["station_id"].to_numpy().astype(str), history["date"].to_numpy(),
                        history[config.TARGET].to_numpy())

    @classmethod
    def of(cls, history):
        k = (id(history), len(history))
        if k not in _TIMELINE_CACHE:
            _TIMELINE_CACHE.clear()
            _TIMELINE_CACHE[k] = cls(history)
        return _TIMELINE_CACHE[k]


def _fit_station(station, y, order):
    out = fit_params(y, order)
    return station, None if out is None else out[0]


class SarimaBiLSTM(RegressorMixin, BaseEstimator):
    def __init__(self, history=None, mode="hybrid", order=(2, 0, 2), window=3, hidden_size=64,
                 num_layers=1, dropout=0.1, learning_rate=1e-3, batch_size=64, max_epochs=50,
                 patience=5, early_stopping_fraction=0.10, n_jobs=-1, seed=config.SEED, clip=True):
        self.history = history
        self.clip = clip              # predictor clipping at 3 x IQR (off only for the outlier comparison)
        self.mode = mode
        self.order = order
        self.window = window
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.early_stopping_fraction = early_stopping_fraction
        self.n_jobs = n_jobs
        self.seed = seed

    # ---------------------------------------------------------------- SARIMA part
    def _fit_sarima(self, train):
        order = tuple(self.order)
        key = _key(order, self.timeline_.key, train["station_id"].to_numpy().astype(str),
                   train["date"].to_numpy())
        if key not in _SARIMA_CACHE:
            jobs = [(s, daily_series(g), order) for s, g in train.groupby("station_id", sort=True)]
            fits = dict(Parallel(n_jobs=self.n_jobs)(delayed(_fit_station)(*j) for j in jobs))
            fitted = {s: p for s, p in fits.items() if p is not None}
            shared = np.median(np.vstack(list(fitted.values())), axis=0) if fitted else None
            means = train.groupby("station_id")[config.TARGET].mean().to_dict()
            _SARIMA_CACHE[key] = (fitted, shared, means, float(train[config.TARGET].mean()))
        self.sarima_params_, self.shared_params_, self.station_means_, self.train_mean_ = _SARIMA_CACHE[key]
        self.n_stations_own_fit_ = len(self.sarima_params_)
        self._onestep = {}

    def _sarima_series(self, station):
        """One-step-ahead SARIMA forecast for every day of the station's timeline."""
        if station not in self._onestep:
            y = self.timeline_.y[station]
            params = self.sarima_params_.get(station, self.shared_params_)
            fallback = self.station_means_.get(station, self.train_mean_)
            if params is None:
                pred = pd.Series(fallback, index=y.index)
            else:
                pred = one_step_predictions(y, params, tuple(self.order), fallback=fallback)
            self._onestep[station] = pred.to_numpy()
        return self._onestep[station]

    # ---------------------------------------------------------------- inputs
    def _arrays(self, X):
        """Sequence and day-t inputs, SARIMA forecast and PM2.5 for the rows of X."""
        L = self.window
        n = len(X)
        seq = np.zeros((n, L, 3), dtype=np.float32)
        sar = np.empty(n)
        obs = np.empty(n)
        stations = X["station_id"].to_numpy()
        dates = pd.to_datetime(X["date"]).to_numpy()
        for s in pd.unique(stations):
            rows = np.flatnonzero(stations == s)
            y = self.timeline_.y[s].to_numpy()
            p = self._sarima_series(s) if self.mode != "bilstm" else np.zeros(len(y))
            r = y - p
            idx = ((dates[rows] - np.datetime64(self.timeline_.start[s])) // np.timedelta64(1, "D")).astype(int)
            sar[rows], obs[rows] = p[idx], y[idx]
            for k in range(1, L + 1):
                j = idx - k
                ok = j >= 0
                jj = np.where(ok, j, 0)
                seen = ok & np.isfinite(y[jj])
                seq[rows, L - k, 0] = np.where(seen, r[jj] / self.res_scale_, 0.0)
                seq[rows, L - k, 1] = np.where(seen, (y[jj] - self.y_mean_) / self.y_scale_, 0.0)
                seq[rows, L - k, 2] = seen
        keys = pd.MultiIndex.from_arrays([stations, dates])
        ex = self.timeline_.exog.reindex(keys)
        ex.index = X.index
        ex = self.imputer_.transform(self.clipper_.transform(ex))
        ex = (ex.to_numpy(dtype=float) - self.ex_mean_) / self.ex_scale_
        doy = 2 * np.pi * pd.DatetimeIndex(dates).dayofyear.to_numpy() / 365.25
        static = np.column_stack([(sar - self.y_mean_) / self.y_scale_, ex, np.sin(doy), np.cos(doy)])
        return seq, static.astype(np.float32), sar, obs

    # ---------------------------------------------------------------- fit / predict
    def fit(self, X, y=None):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.history is None:
            raise ValueError("SarimaBiLSTM needs history= (the frame its past PM2.5 is read from)")
        X = X.copy()
        X["date"] = pd.to_datetime(X["date"])
        self.timeline_ = _Timeline.of(self.history)
        target = self._target_of(X, y)
        X = X.assign(**{config.TARGET: target})
        if self.mode != "bilstm":
            self._fit_sarima(X)
        else:
            self.train_mean_ = float(target.mean())
        self.y_mean_ = float(target.mean())
        self.y_scale_ = float(target.std()) or 1.0
        self.res_scale_ = self.y_scale_
        if self.mode == "sarima":
            return self
        keys = pd.MultiIndex.from_arrays([X["station_id"].to_numpy(), X["date"].to_numpy()])
        ex = self.timeline_.exog.reindex(keys)
        self.clipper_ = OutlierClipper(enabled=self.clip).fit(ex)
        self.imputer_ = S5PImputer(add_indicator=True).fit(self.clipper_.transform(ex))
        ex_t = self.imputer_.transform(self.clipper_.transform(ex)).to_numpy(dtype=float)
        self.ex_mean_, self.ex_scale_ = ex_t.mean(axis=0), ex_t.std(axis=0)
        self.ex_scale_[self.ex_scale_ == 0] = 1.0
        if self.mode == "hybrid":                                   # residual scale of the training rows
            _, _, sar, obs = self._arrays(X)
            self.res_scale_ = float(np.nanstd(obs - sar)) or 1.0
        seq, static, sar, obs = self._arrays(X)
        goal = (obs - sar) / self.res_scale_
        self.net_, self.epochs_, self.best_val_loss_ = self._train(seq, static, goal, X["date"].to_numpy())
        return self

    def _target_of(self, X, y):
        if y is not None:
            return pd.Series(np.asarray(y, dtype=float), index=X.index)
        return X[config.TARGET].astype(float)

    def predict(self, X):
        X = X.copy()
        X["date"] = pd.to_datetime(X["date"])
        if self.mode == "sarima":
            sar = np.empty(len(X))
            stations, dates = X["station_id"].to_numpy(), X["date"].to_numpy()
            for s in pd.unique(stations):
                rows = np.flatnonzero(stations == s)
                idx = ((dates[rows] - np.datetime64(self.timeline_.start[s])) // np.timedelta64(1, "D")).astype(int)
                sar[rows] = self._sarima_series(s)[idx]
            return np.clip(sar, 0, None)
        seq, static, sar, _ = self._arrays(X)
        self.net_.eval()
        with torch.no_grad():
            out = self.net_(torch.from_numpy(seq), torch.from_numpy(static)).numpy().ravel()
        return np.clip(sar + out * self.res_scale_, 0, None)

    # ---------------------------------------------------------------- the network
    def _train(self, seq, static, goal, dates):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        days = np.unique(dates)                         # early stopping: the last 10% of training dates
        cut = days[int(len(days) * (1 - self.early_stopping_fraction))]
        stop = dates >= cut
        net = _Net(seq.shape[2], static.shape[1], self.hidden_size, self.num_layers, self.dropout)
        opt = torch.optim.Adam(net.parameters(), lr=self.learning_rate)
        loss_fn = nn.MSELoss()
        S, T, G = (torch.from_numpy(a) for a in (seq, static, goal.astype(np.float32)))
        tr, va = np.flatnonzero(~stop), np.flatnonzero(stop)
        gen = torch.Generator().manual_seed(self.seed)
        best, best_state, bad, epochs = np.inf, None, 0, 0
        for epoch in range(self.max_epochs):
            net.train()
            order = tr[torch.randperm(len(tr), generator=gen).numpy()]
            for b in range(0, len(order), self.batch_size):
                i = order[b:b + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(net(S[i], T[i]).ravel(), G[i])
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                val = float(loss_fn(net(S[va], T[va]).ravel(), G[va]))
            epochs = epoch + 1
            if val < best - 1e-6:
                best, bad = val, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best_state)
        return net, epochs, best

    def __getstate__(self):                             # model size: count the weights, not the data
        state = self.__dict__.copy()
        for k in ("history", "timeline_", "_onestep"):
            state.pop(k, None)
        return state


class _Net(nn.Module):
    """Bidirectional LSTM over the past days, joined with the day-t inputs, then a small head."""

    def __init__(self, n_seq, n_static, hidden, layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_seq, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(2 * hidden + n_static, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, seq, static):
        _, (h, _) = self.lstm(seq)
        return self.head(torch.cat([h[-2], h[-1], static], dim=1))   # last layer, both directions


# ---------------------------------------------------------------- for src/tune.py
_DEV = {}


def _dev():
    if "dev" not in _DEV:
        from src import data
        _DEV["dev"] = data.load_dev()
    return _DEV["dev"]


def build_hybrid(params: dict) -> SarimaBiLSTM:
    """Builder for the tuner: flat params as src.tune.sample_params writes them."""
    order = (int(params.get("sarima_p", 2)), int(params.get("sarima_d", 0)), int(params.get("sarima_q", 2)))
    if any(params.get(k, 0) for k in ("sarima_P", "sarima_Q", "sarima_s")):
        raise ValueError("seasonal terms were rejected by Member 4's diagnostics (s = 0)")
    keep = ("window", "hidden_size", "num_layers", "dropout", "learning_rate", "batch_size",
            "max_epochs", "patience", "early_stopping_fraction")
    return SarimaBiLSTM(history=_dev(), order=order, **{k: params[k] for k in keep if k in params})
