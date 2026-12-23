"""SARIMA-BiLSTM hybrid: no look-ahead, training rows only, same SARIMA as Member 4, reproducible."""
import pickle

import numpy as np
import pandas as pd
import pytest

from src import hybrid
from src.hybrid import EXOG, SarimaBiLSTM
from src.sarima import forecast_fold

SMALL = dict(window=3, hidden_size=8, max_epochs=3, patience=2, n_jobs=1)


def frame(n_days=150, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2023-01-01", periods=n_days, freq="D")
    rows = []
    for s in ("A #1", "B #2"):
        level = 10.0
        for d in days:
            level = 0.7 * level + 3 + rng.normal(0, 2)
            rows.append(dict(station_id=s, date=d, pm25=max(level, 0.5),
                             **{c: rng.normal() for c in EXOG}))
    df = pd.DataFrame(rows)
    df = df.drop(df.sample(frac=0.1, random_state=1).index).reset_index(drop=True)   # missing days
    df["row_id"] = np.arange(len(df))
    return df


def split(df, cut="2023-04-15"):
    train = np.flatnonzero(df["date"] < cut)
    val = np.flatnonzero(df["date"] > pd.Timestamp(cut) + pd.Timedelta(days=1))
    return train, val


@pytest.fixture(autouse=True)
def fresh_caches():
    hybrid._SARIMA_CACHE.clear()
    hybrid._TIMELINE_CACHE.clear()


def fit_predict(history, train, X, mode="hybrid", **kw):
    m = SarimaBiLSTM(history=history, mode=mode, **{**SMALL, **kw}).fit(history.iloc[train], history["pm25"].iloc[train])
    return m, m.predict(X)


@pytest.mark.parametrize("mode", ["hybrid", "sarima", "bilstm"])
def test_forecast_for_day_t_uses_no_value_from_day_t_or_later(mode):
    df = frame()
    train, val = split(df)
    day = pd.Timestamp("2023-05-10")
    target = df[df["date"] == day]
    kw = dict(max_epochs=20, patience=20)          # trained enough that predictions are above 0
    _, before = fit_predict(df, train, target, mode, **kw)
    assert (before > 0).all()

    later = df.copy()
    later.loc[later["date"] >= day, "pm25"] += 50.0
    _, after = fit_predict(later, train, target, mode, **kw)
    np.testing.assert_allclose(after, before, rtol=1e-5, atol=1e-5)

    earlier = df.copy()
    earlier.loc[earlier["date"] == day - pd.Timedelta(days=1), "pm25"] += 50.0
    _, moved = fit_predict(earlier, train, target, mode, **kw)
    assert not np.allclose(moved, before)                  # yesterday does matter


def test_sarima_coefficients_come_from_training_rows_only():
    df = frame()
    train, val = split(df)
    m1, _ = fit_predict(df, train, df.iloc[val], "sarima")
    changed = df.copy()
    changed.loc[changed.index[val], "pm25"] *= 3
    hybrid._SARIMA_CACHE.clear()
    m2, _ = fit_predict(changed, train, df.iloc[val], "sarima")
    for s in m1.sarima_params_:
        np.testing.assert_allclose(m1.sarima_params_[s], m2.sarima_params_[s])


def test_sarima_part_matches_member4_forecast_fold():
    df = frame()
    train, val = split(df)
    # Member 4 forecasts from the training and validation days only, so leave the gap day
    # out of the history here; then both give the same forecast for every validation row.
    seen = df.iloc[np.concatenate([train, val])].reset_index(drop=True)
    tr, va = np.arange(len(train)), np.arange(len(train), len(seen))
    _, ours = fit_predict(seen, tr, seen.iloc[va], "sarima")
    _, theirs, _ = forecast_fold(seen, tr, va, (2, 0, 2))
    theirs = theirs.set_index("row_id").loc[seen.index[va], "sarima_pred"].to_numpy()
    np.testing.assert_allclose(ours, np.clip(theirs, 0, None), rtol=1e-6, atol=1e-6)


def test_fit_is_reproducible_and_size_excludes_data():
    df = frame()
    train, val = split(df)
    m, a = fit_predict(df, train, df.iloc[val])
    _, b = fit_predict(df, train, df.iloc[val])
    np.testing.assert_allclose(a, b)
    assert (a >= 0).all()
    assert len(pickle.dumps(m)) < len(pickle.dumps(df)) / 2


def test_works_with_the_frames_the_tuner_sends():
    df = frame()
    train, val = split(df)
    m = SarimaBiLSTM(history=df, **SMALL).fit(df.iloc[train][["station_id", "date"]], df["pm25"].iloc[train])
    pred = m.predict(df.iloc[val][["station_id", "date"]])
    assert np.isfinite(pred).all() and len(pred) == len(val)


def test_build_hybrid_refuses_seasonal_terms():
    with pytest.raises(ValueError):
        hybrid.build_hybrid({"sarima_p": 1, "sarima_d": 0, "sarima_q": 1, "sarima_P": 1})
