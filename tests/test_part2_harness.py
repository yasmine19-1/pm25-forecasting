"""Part 2 harness: metrics, bootstrap, result format, baselines, final-test path.

Runs on small synthetic frames, so it needs no data file.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src import config, data, evaluate
from src.baselines import Persistence, TrainingMean
from src.final_run import evaluate_final


def frame(n_days=60, stations=("A #1", "B #2"), seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-01-01", periods=n_days, freq="D")
    rows = [dict(station_id=s, date=d, pm25=float(rng.gamma(2, 5)) + 0.1) for d in days for s in stations]
    df = pd.DataFrame(rows)
    df["row_id"] = np.arange(len(df))
    return df


def test_metrics_match_sklearn():
    rng = np.random.default_rng(1)
    y = rng.gamma(2, 5, 500) + 0.1
    p = y + rng.normal(0, 3, 500)
    m = evaluate.metrics(y, p)
    assert m["rmse"] == pytest.approx(root_mean_squared_error(y, p))
    assert m["mae"] == pytest.approx(mean_absolute_error(y, p))
    assert m["r2"] == pytest.approx(r2_score(y, p))


def test_mape_skips_low_days_and_high_rmse_is_nan_without_high_days():
    y = np.array([0.01, 10.0, 20.0])
    p = np.array([1.01, 11.0, 18.0])
    m = evaluate.metrics(y, p)
    assert m["mape"] == pytest.approx((10 + 10) / 2)          # the 0.01 day is left out
    assert np.isnan(m["rmse_high"]) and m["n_high"] == 0


def test_metrics_reject_nan_predictions():
    with pytest.raises(ValueError):
        evaluate.metrics([1.0, 2.0], [1.0, np.nan])


def test_bootstrap_mean_ci_is_reproducible_and_brackets_the_mean():
    v = [9.1, 10.4, 8.7, 11.2, 9.9]
    a = evaluate.bootstrap_mean_ci(v, n_boot=2000)
    assert a == evaluate.bootstrap_mean_ci(v, n_boot=2000)
    assert a[0] < np.mean(v) < a[1]
    assert all(np.isnan(evaluate.bootstrap_mean_ci([5.0])))


def test_bootstrap_metric_ci_resamples_whole_groups():
    y = np.arange(1.0, 41.0)
    p = y + np.tile([1.0, -1.0], 20)
    lo, hi = evaluate.bootstrap_metric_ci(y, p, groups=np.repeat(np.arange(10), 4), n_boot=500)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)  # every day has RMSE 1


def test_config_hash_ignores_key_order():
    assert evaluate.config_hash({"a": 1, "b": 2}) == evaluate.config_hash({"b": 2, "a": 1})
    assert evaluate.config_hash({"a": 1}) != evaluate.config_hash({"a": 2})


def test_check_results_refuses_bad_format():
    good = pd.DataFrame([dict.fromkeys(evaluate.RESULT_COLUMNS, 0)])
    good[["component", "cv_scheme", "metric"]] = ["baseline", "temporal", "rmse"]
    evaluate.check_results(good)
    with pytest.raises(ValueError):
        evaluate.check_results(good.drop(columns="seed"))
    with pytest.raises(ValueError):
        evaluate.check_results(pd.concat([good, good]))
    with pytest.raises(ValueError):
        evaluate.check_results(good.assign(component="lstm"))


def test_summary_and_optimism_gap():
    rows = []
    for scheme, base in [("temporal", 10.0), ("spatial", 11.0), ("standard", 9.0)]:
        for k in range(5):
            rows.append(dict(model_id="m", component="other", cv_scheme=scheme, fold=k,
                             metric="rmse", value=base + 0.1 * k))
    s = evaluate.summarize(pd.DataFrame(rows), n_boot=500)
    assert set(s["n_folds"]) == {5}
    g = evaluate.optimism_gaps(s).iloc[0]
    assert g["gap_standard_minus_temporal"] == pytest.approx(-1.0)
    assert g["gap_standard_minus_spatial"] == pytest.approx(-2.0)


def test_persistence_reads_only_yesterday():
    df = frame()
    model = Persistence(history=df).fit(df.iloc[:20], df["pm25"].iloc[:20])
    target = df[(df.station_id == "A #1") & (df.date == "2024-01-30")]
    before = model.predict(target)[0]
    yesterday = df[(df.station_id == "A #1") & (df.date == "2024-01-29")]["pm25"].iloc[0]
    assert before == pytest.approx(yesterday)

    changed = df.copy()
    changed.loc[(changed.date >= "2024-01-30"), "pm25"] += 100        # today and later
    model2 = Persistence(history=changed).fit(df.iloc[:20], df["pm25"].iloc[:20])
    assert model2.predict(target)[0] == pytest.approx(before)

    changed.loc[(changed.date == "2024-01-29"), "pm25"] += 7           # yesterday
    model3 = Persistence(history=changed).fit(df.iloc[:20], df["pm25"].iloc[:20])
    assert model3.predict(target)[0] == pytest.approx(before + 7)


def test_persistence_falls_back_to_training_mean():
    df = frame()
    gap = df[df.date != "2024-01-29"]
    model = Persistence(history=gap).fit(df.iloc[:20], df["pm25"].iloc[:20])
    target = df[(df.station_id == "A #1") & (df.date == "2024-01-30")]
    assert model.predict(target)[0] == pytest.approx(df["pm25"].iloc[:20].mean())


class Spy(RegressorMixin, BaseEstimator):
    seen = []

    def fit(self, X, y):
        Spy.seen.append(set(X["row_id"]))
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


def test_run_cv_fits_on_training_rows_only():
    df = frame()
    n = len(df)
    folds = [(np.arange(0, 20 * (k + 1)), np.arange(20 * (k + 1) + 2, 20 * (k + 2))) for k in range(5)]
    Spy.seen = []
    res, preds, exp = evaluate.run_cv(Spy, df, "temporal", model_id="spy", component="other", folds=folds)
    for (train, val), seen in zip(folds, Spy.seen):
        assert seen == set(train) and not seen & set(val)
    evaluate.check_results(res)
    assert len(preds) == sum(len(v) for _, v in folds) and exp["n_folds"] == 5
    assert set(res["metric"]) >= {"rmse", "mae", "r2", "mape", "rmse_high"}
    assert n > 0


def test_evaluate_final_on_stand_in_frames():
    df = frame(n_days=90)
    train, test = df[df.date < "2024-03-01"], df[df.date >= "2024-03-01"]
    res, ci, monthly, preds = evaluate_final(TrainingMean(), train, test, model_id="mean",
                                             component="baseline", n_boot=200)
    evaluate.check_results(res)
    assert set(res["fold"]) == {-1} and set(res["cv_scheme"]) == {"final_test"}
    assert list(monthly["month"]) == ["2024-03"]
    assert (ci["ci95_low"] <= ci["value"]).all() and (ci["value"] <= ci["ci95_high"]).all()
    assert len(preds) == len(test)


def test_final_test_is_locked():
    with pytest.raises(PermissionError):
        data.load_test()
    with pytest.raises(PermissionError):
        data.load_test(unlock="yes")


def test_daily_timeline_keeps_gaps_empty():
    df = frame(n_days=10, stations=("A #1",))
    df = df[~df.date.isin(pd.to_datetime(["2024-01-04", "2024-01-05"]))]
    tl = data.daily_timeline(df, columns=["pm25"])
    assert len(tl) == 10 and tl["observed"].sum() == 8
    assert tl.loc[~tl["observed"], "pm25"].isna().all()
    assert config.TARGET == "pm25"


# ---------------------------------------------------------------- per-fold CIs and station errors
from src import fold_report


def test_fold_ci_point_values_match_metrics_and_ci_is_reproducible():
    rng = np.random.default_rng(3)
    days = np.repeat(pd.date_range("2024-01-01", periods=60), 5)
    y = rng.gamma(2, 5, len(days)) + 0.1
    p = y + rng.normal(0, 3, len(days))
    out = fold_report.fold_ci(y, p, days, n_boot=2000)
    m = evaluate.metrics(y, p)
    for name in ("rmse", "mae", "r2"):
        value, lo, hi = out[name]
        assert value == pytest.approx(m[name])
        assert lo < value < hi
    assert out == fold_report.fold_ci(y, p, days, n_boot=2000)
    lo, hi = evaluate.bootstrap_metric_ci(y, p, groups=days, n_boot=2000)       # same resampling scheme
    assert out["rmse"][1] == pytest.approx(lo, rel=0.05) and out["rmse"][2] == pytest.approx(hi, rel=0.05)


def test_station_errors_use_spatial_folds_only():
    preds = pd.DataFrame({
        "model_id": "m", "cv_scheme": ["spatial"] * 4 + ["temporal"] * 2, "fold": [0, 0, 1, 1, 0, 0],
        "station_id": ["A #1", "A #1", "B #2", "B #2", "A #1", "A #1"], "gee_id": [1, 1, 2, 2, 1, 1],
        "lat": 40.0, "lon": 0.0, "observed": [10.0, 20, 5, 5, 10, 10], "predicted": [12.0, 16, 5, 7, 99, 99]})
    e = fold_report.station_errors(preds).set_index("station_id")
    assert e.loc["A #1", "rmse"] == pytest.approx(np.sqrt((4 + 16) / 2))
    assert e.loc["A #1", "bias"] == pytest.approx(-1.0) and e.loc["B #2", "n"] == 2


def test_search_row_is_marked_and_older_rows_default_to_cv(tmp_path, monkeypatch):
    exp = evaluate.search_experiment(model_id="m", component="hybrid", scheme="temporal",
                                     started_utc="2026-12-23T20:48:58+00:00", search_time_sec=100.0,
                                     n_trials=50, trials_time_sec=60.0, robustness_time_sec=40.0,
                                     n_folds=5, params={"a": 1})
    assert exp["stage"] == "search" and exp["search_time_sec"] == 100.0
    from src import consolidate
    parts = tmp_path / "parts"
    parts.mkdir()
    pd.DataFrame([exp]).to_csv(parts / "experiments_m_search.csv", index=False)
    pd.DataFrame([{"run_id": "old", "model_id": "m"}]).to_csv(parts / "experiments_m_temporal.csv", index=False)
    row = dict.fromkeys(evaluate.RESULT_COLUMNS, 0)
    row.update(component="baseline", cv_scheme="temporal", metric="rmse", model_id="m")
    pd.DataFrame([row]).to_csv(parts / "results_m_temporal.csv", index=False)
    monkeypatch.setattr(config, "GROUP_RESULTS", tmp_path)
    written = consolidate.consolidate(parts)
    assert sorted(written["experiments.csv"]["stage"]) == ["cv", "search"]
