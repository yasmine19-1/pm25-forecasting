import numpy as np
import pandas as pd
import pytest

from src.m2_ablation import VARIANTS, probable_error_positions, run_ablation


def synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-01", periods=n // 3, freq="D").repeat(3)
    d = pd.DataFrame({
        "date": dates, "station_id": ["A", "B", "C"] * (n // 3), "gee_id": 1, "lat": 40.0, "lon": 0.0,
        "temperature_celsius": rng.normal(18, 6, n), "pressure_mb": rng.normal(995, 10, n),
        "wind_u": rng.normal(0, 2, n), "wind_v": rng.normal(0, 1, n),
        "no2": rng.normal(9e-5, 2e-5, n), "co": rng.normal(0.03, 0.004, n),
        "o3": rng.normal(0.14, 0.01, n), "aod": np.abs(rng.normal(0.15, 0.1, n)),
    })
    d.loc[:150, ["no2", "co", "o3"]] = np.nan
    d["pm25"] = 5 + 0.2 * d["temperature_celsius"] + rng.gamma(2, 2, n)
    return d


def test_ablation_table_shape_and_reference_delta_zero():
    from sklearn.linear_model import Ridge
    dev = synthetic()
    idx = np.arange(len(dev))
    splits = [(idx[: 200 + 80 * k], idx[210 + 80 * k: 290 + 80 * k]) for k in range(5)]
    table = run_ablation(dev, splits, lambda: Ridge(random_state=42), model_id="ridge",
                         error_positions=np.array([5, 50]), n_boot=50)
    assert set(table.variant) == {"reference", *VARIANTS}
    ref = table[table.variant == "reference"]
    assert (ref.delta_vs_full == 0).all()
    agg = table[(table.cv_fold == -1) & (table.variant != "reference") & (table.metric == "rmse")]
    assert len(agg) == len(VARIANTS) and agg.delta_ci_lower.notna().all()
    assert table[(table.variant == "reference")].shape[0] == 5 * 3 + 3


def test_probable_errors_dropped_from_training_only():
    from src import m2_ablation
    seen = {}

    from sklearn.base import BaseEstimator, RegressorMixin

    class Spy(RegressorMixin, BaseEstimator):
        def fit(self, X, y):
            seen.setdefault("n", []).append(len(X)); self.fitted_ = True; return self
        def predict(self, X):
            return np.zeros(len(X))

    dev = synthetic(300)
    splits = [(np.arange(0, 150), np.arange(160, 200))]
    m2_ablation.run_ablation(dev, splits, Spy, model_id="spy", error_positions=np.array([3, 4]), n_boot=5)
    # reference + 3 variants fit on 150 rows, probable-error variant on 148
    assert sorted(seen["n"]) == [148, 150, 150, 150, 150]


def test_probable_error_lookup_matches_repo_table(tmp_path):
    dev = pd.DataFrame({"station_id": ["CENCA1", "X"], "date": ["2024-09-04", "2024-09-04"]})
    f = tmp_path / "e.csv"
    pd.DataFrame({"station_id": ["CENCA1"], "date": ["2024-09-04"],
                  "verdict": ["possible data error"]}).to_csv(f, index=False)
    assert list(probable_error_positions(dev, f)) == [0]
