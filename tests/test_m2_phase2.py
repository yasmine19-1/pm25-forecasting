import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge

from src.m2_outlier_comparison import VARIANTS, run_comparison
from src.m2_prep import prepare_fold, probable_error_positions
from src.tune import (config_hash, hyperparameter_rows, inner_split, load_space, robustness,
                      run_study, top_configs)


def synthetic(n=900, seed=0):
    rng = np.random.default_rng(seed)
    days = n // 3
    d = pd.DataFrame({
        "date": pd.date_range("2018-01-01", periods=days, freq="D").repeat(3),
        "station_id": ["A", "B", "C"] * days, "gee_id": 1, "lat": 40.0, "lon": 0.0,
        "temperature_celsius": rng.normal(18, 6, n), "pressure_mb": rng.normal(995, 10, n),
        "wind_u": rng.normal(0, 2, n), "wind_v": rng.normal(0, 1, n),
        "no2": rng.normal(9e-5, 2e-5, n), "co": rng.normal(0.03, 0.004, n),
        "o3": rng.normal(0.14, 0.01, n), "aod": np.abs(rng.normal(0.15, 0.1, n)),
    })
    d.loc[:150, ["no2", "co", "o3"]] = np.nan
    d["pm25"] = 5 + 0.2 * d["temperature_celsius"] + rng.gamma(2, 2, n)
    return d


class StubHybrid(RegressorMixin, BaseEstimator):
    """Per-station mean plus a Ridge on the rest: needs station_id and date, like the real hybrid."""

    def __init__(self, dropout=0.1, hidden_size=64):
        self.dropout = dropout
        self.hidden_size = hidden_size

    def fit(self, X, y):
        assert {"station_id", "date"} <= set(X.columns)
        self.mean_ = y.groupby(X["station_id"]).mean()
        self.glob_ = float(y.mean())
        feats = X.drop(columns=["station_id", "date"])
        self.cols_ = list(feats.columns)
        resid = y.to_numpy() - X["station_id"].map(self.mean_).fillna(self.glob_).to_numpy()
        self.ridge_ = Ridge(alpha=0.1 + 10 * self.dropout + 64 / self.hidden_size).fit(feats, resid)
        return self

    def predict(self, X):
        base = X["station_id"].map(self.mean_).fillna(self.glob_).to_numpy()
        return base + self.ridge_.predict(X[self.cols_])


def build(params):
    return StubHybrid(dropout=params["dropout"], hidden_size=params["hidden_size"])


@pytest.fixture
def setup():
    dev = synthetic()
    idx = np.arange(len(dev))
    splits = [(idx[: 300 + 100 * k], idx[303 + 100 * k: 400 + 100 * k]) for k in range(3)]
    space = load_space()
    space["n_trials"] = 12
    return dev, splits, space


def test_prepare_fold_keeps_ids_and_learns_on_train_only():
    dev = synthetic()
    train, val = np.arange(0, 300), np.arange(303, 400)
    X_tr, y_tr, X_va, y_va = prepare_fold(dev, train, val)
    assert list(X_tr.columns[:2]) == ["station_id", "date"]
    assert "lat" not in X_tr and "pm25" not in X_tr and "no2_missing" in X_tr
    assert not X_tr.isna().any().any() and not X_va.isna().any().any()
    assert len(X_va) == 97 and (X_va.index == dev.index[val]).all()
    shifted = dev.copy()
    shifted.iloc[val, shifted.columns.get_loc("temperature_celsius")] += 1000   # validation only
    X_tr2, *_ = prepare_fold(shifted, train, val)
    pd.testing.assert_frame_equal(X_tr, X_tr2)                                   # train unchanged


def test_prepare_fold_drops_errors_from_training_only():
    dev = synthetic()
    train, val = np.arange(0, 300), np.arange(303, 400)
    X_tr, _, X_va, _ = prepare_fold(dev, train, val, drop_positions=np.array([5, 6, 350]))
    assert len(X_tr) == 298 and len(X_va) == 97


def test_inner_split_respects_time_and_gap():
    dev = synthetic()
    tr, va = inner_split(dev, np.arange(600), frac=0.2, gap_days=1)
    d = pd.to_datetime(dev["date"])
    assert d.iloc[tr].max() < d.iloc[va].min() - pd.Timedelta(days=1) + pd.Timedelta(days=1)
    assert (d.iloc[va].min() - d.iloc[tr].max()).days >= 2 and len(va) > 0


def test_study_top3_robustness_and_csv_rows(setup):
    dev, splits, space = setup
    study = run_study(build, dev, splits, space, max_folds=2)
    assert len(study.trials) == 12
    top = top_configs(study, space)
    assert len(top) == 3 and len({tuple(sorted(p.items())) for p, _ in top}) == 3
    assert top[0][1] <= top[1][1] <= top[2][1]
    rob = robustness(top, build, dev, splits, space, max_folds=2)
    assert set(rob.config_rank) == {1, 2, 3} and (rob.parameter == "WORST_CASE").sum() == 3
    hp = hyperparameter_rows(top, rob, space)
    assert list(hp.columns) == ["model_id", "model_group", "cv_repetition", "cv_fold", "config_rank",
                                "is_selected", "hyperparameter", "value"]
    assert set(hp[hp.hyperparameter == "robustness_verdict"].value) <= {"stable", "not stable"}
    assert hp[hp.is_selected].config_rank.eq(1).all()


def test_study_is_reproducible(setup):
    dev, splits, space = setup
    a = run_study(build, dev, splits, space, max_folds=1, n_trials=6)
    b = run_study(build, dev, splits, space, max_folds=1, n_trials=6)
    assert [t.params for t in a.trials] == [t.params for t in b.trials]


def test_study_uses_candidate_orders_when_given(setup):
    dev, splits, space = setup
    space["sarima"]["candidates"] = [dict(p=1, d=0, q=1, P=0, Q=0, s=0), dict(p=2, d=1, q=0, P=0, Q=0, s=0)]
    study = run_study(build, dev, splits, space, max_folds=1, n_trials=6)
    top = top_configs(study, space, k=2)
    assert all((p["sarima_p"], p["sarima_d"]) in {(1, 0), (2, 1)} for p, _ in top)


def test_outlier_comparison_same_validation_rows_and_schema(setup):
    dev, splits, _ = setup
    params = {"dropout": 0.1, "hidden_size": 64}
    rows, summary = run_comparison(dev, splits, build, params, error_positions=np.array([5, 6]), n_boot=50)
    assert set(rows.variant) == set(VARIANTS)
    n = rows[(rows.fold >= 0) & (rows.metric == "rmse")].groupby(["variant", "fold"]).n_samples.first()
    for f in range(3):                                  # identical validation rows in every variant
        assert len({n[(v, f)] for v in VARIANTS}) == 1
    ref = summary[(summary.variant == "with_clipping") & (summary.metric != "rmse_above_25")]
    assert (ref.delta_vs_with_clipping == 0).all()          # rmse_above_25 is NaN without days > 25
    for c in ("model_id", "component", "cv_scheme", "fold", "metric", "value", "n_samples",
              "fit_time_sec", "inference_time_sec", "seed", "config_hash"):
        assert c in rows.columns
    assert rows.seed.eq(42).all() and rows.config_hash.eq(config_hash(params)).all()
