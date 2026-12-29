"""Part 3, Member 2: preprocessing variants of the hybrid and choice of the local cases."""
import numpy as np
import pandas as pd
import pytest

from src import hybrid, m2_ablation
from src.hybrid import EXOG, SarimaBiLSTM
from src.m2_ablation import (ABLATION_COLUMNS, LogTargetHybrid, NoIndicatorHybrid, ablation_rows,
                             log_history, run, s5p_stability, summarise)
from src.m2_local_cases import MODELS, choose_cases

SMALL = dict(window=3, hidden_size=8, max_epochs=8, patience=8, n_jobs=1)


def frame(n_days=150, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in ("A #1", "B #2"):
        level = 10.0
        for i, d in enumerate(pd.date_range("2023-01-01", periods=n_days, freq="D")):
            level = 0.7 * level + 3 + rng.normal(0, 2)
            rows.append(dict(station_id=s, date=d, pm25=max(level, 0.5), **{c: rng.normal() for c in EXOG}))
            if i < 30:                                    # S5P starts later, as in the real data
                rows[-1].update(no2=np.nan, co=np.nan, o3=np.nan)
    df = pd.DataFrame(rows).sort_values(["date", "station_id"]).reset_index(drop=True)
    df["row_id"] = np.arange(len(df))
    return df


@pytest.fixture(autouse=True)
def fresh_caches():
    hybrid._SARIMA_CACHE.clear()
    hybrid._TIMELINE_CACHE.clear()


@pytest.fixture
def dev():
    return frame()


@pytest.fixture
def split(dev):
    return np.flatnonzero(dev["date"] < "2023-04-15"), np.flatnonzero(dev["date"] > "2023-04-16")


def fitted(cls, history, dev, train):
    return cls(history=history, **SMALL).fit(dev.iloc[train], dev["pm25"].iloc[train])


def test_no_indicator_variant_removes_only_the_three_indicators(dev, split):
    train, val = split
    full = fitted(SarimaBiLSTM, dev, dev, train)._arrays(dev.iloc[val])[1]
    cut = fitted(NoIndicatorHybrid, dev, dev, train)._arrays(dev.iloc[val])[1]
    assert full.shape[1] == 14 and cut.shape[1] == 11     # SARIMA, 8 predictors, (3 flags), 2 calendar terms
    np.testing.assert_allclose(cut, np.delete(full, [9, 10, 11], axis=1))


def test_log_variant_learns_log1p_and_predicts_in_ug(dev, split):
    train, val = split
    m = fitted(LogTargetHybrid, log_history(dev), dev, train)
    assert m.y_mean_ == pytest.approx(np.log1p(dev["pm25"].iloc[train]).mean())
    pred = m.predict(dev.iloc[val])
    assert (pred >= 0).all() and abs(pred.mean() - dev["pm25"].iloc[val].mean()) < 3


@pytest.mark.parametrize("cls", [NoIndicatorHybrid, LogTargetHybrid])
def test_variants_use_no_value_from_day_t_or_later(cls, dev, split):
    train, _ = split
    day = pd.Timestamp("2023-05-10")
    target = dev[dev["date"] == day]
    later = dev.copy()
    later.loc[later["date"] >= day, "pm25"] += 50.0
    frames = [log_history(f) if cls is LogTargetHybrid else f for f in (dev, later)]
    before, after = (fitted(cls, h, dev, train).predict(target) for h in frames)
    np.testing.assert_allclose(after, before, rtol=1e-5, atol=1e-5)


def test_knn_check_needs_every_pair_to_be_stable(dev):
    rng = np.random.default_rng(0)
    x = rng.normal(size=len(dev))
    half = len(dev) // 2
    stable = dev.assign(no2=x, co=x, o3=x)
    folds = [(np.arange(half), None), (np.arange(half, len(dev)), None)]
    assert s5p_stability(stable, folds)[1] is True
    flipped = stable.assign(o3=np.where(np.arange(len(dev)) < half, x, -x))
    table, allowed = s5p_stability(flipped, folds)
    notes = table[table["metric"] == "spearman_spread"].set_index("pair")["note"]
    assert allowed is False and notes["no2~co"] == "stable" and notes["co~o3"] == "not stable"


def test_run_and_summary_are_paired_by_fold(dev, split):
    rows = run(dev, {"temporal": [split, (split[0][:-20], split[1])]}, SMALL, seeds=(42,))
    assert len(rows) == 3 * 2 * len(m2_ablation.METRICS)
    s = summarise(rows, n_boot=200)
    r = rows[rows["metric"] == "rmse"].pivot(index="fold", columns="variant", values="value")
    got = s[(s["metric"] == "rmse") & (s["variant"] == "log1p_target")].iloc[0]
    assert got["delta_mean"] == pytest.approx((r["log1p_target"] - r["reference"]).mean())
    assert "rmse_s5p_missing" not in set(s["metric"])      # no gap in these validation rows
    out = ablation_rows(s)
    assert list(out.columns) == ABLATION_COLUMNS and set(out["variant"]) == {"no_indicators", "log1p_target"}


def test_cases_one_per_level_plus_the_largest_error():
    observed = np.array([5.0] * 5 + [15.0] * 5 + [30.0] * 5 + [80.0] * 4 + [400.0])
    error = np.array([1, 2, 3, 4, 50] * 3 + [10, 20, 30, 40, 390], dtype=float)
    p = pd.DataFrame({"row_id": np.arange(20), "observed": observed} | {m: observed - error for m in MODELS})
    c = choose_cases(p).set_index("case")
    assert c.loc["low", "row_id"] == 2 and c.loc["medium", "row_id"] == 7 and c.loc["high", "row_id"] == 12
    assert c.loc["extreme", "row_id"] == 17                # median of 10, 20, 30, 40, 390
    assert c.loc["largest error", "row_id"] == 19
