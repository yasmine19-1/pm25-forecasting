"""Paired comparisons (src/compare.py) on small synthetic scores with known answers."""
import numpy as np
import pandas as pd
import pytest

from src import compare


def _results(offsets, metric="rmse"):
    folds = np.array([5.0, 7.0, 9.0, 11.0, 6.0])
    rows = []
    for scheme in compare.SCHEMES:
        for model, off in offsets.items():
            for k, base in enumerate(folds):
                rows.append(dict(cv_scheme=scheme, model_id=model, fold=k, metric=metric,
                                 value=base + off * (1 + k / 10)))
    return pd.DataFrame(rows)


def test_holm_matches_hand_calculation():
    # sorted p: 0.01*3 = 0.03, 0.02*2 = 0.04, 0.04*1 -> kept monotone at 0.04
    assert compare._holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert max(compare._holm([0.5, 0.6, 0.9])) == 1.0


def test_model_that_wins_every_fold():
    r = _results({"sarima_bilstm": 0.0, "bilstm": 1.0})
    c = compare.fold_comparisons(r, np.random.default_rng(42), [("sarima_bilstm", "bilstm")])
    row = c[c.cv_scheme == "temporal"].iloc[0]
    assert row.mean_diff == pytest.approx(-1.2)
    assert row.folds_a_better == 5
    assert row.effect_rank_biserial == -1.0
    assert row.p_wilcoxon == row.p_permutation == 0.0625      # smallest value with five folds
    assert row.diff_ci95_low < row.mean_diff < row.diff_ci95_high < 0


def test_all_ten_pairs_are_distinct():
    pairs = compare.HYBRID_PAIRS + compare.OTHER_PAIRS
    assert len(pairs) == len({frozenset(p) for p in pairs}) == 10
    assert {m for p in pairs for m in p} == set(compare.MODELS)


@pytest.mark.parametrize("metric", compare.METRICS)
def test_independent_period_difference(metric):
    idx = pd.RangeIndex(40)
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(np.repeat(np.arange(10), 4), "D")
    obs = np.linspace(5, 20, 40)
    T = {m: pd.DataFrame(dict(observed=obs, predicted=obs + k + 1, date=dates), index=idx)
         for k, m in enumerate(compare.MODELS)}      # constant errors 1, 2, 3, 4, 5
    c = compare.test_comparisons(T, np.random.default_rng(42), [("sarima_bilstm", "sarima")], metric)
    assert c.iloc[0][["mean_a", "mean_b", "mean_diff"]].tolist() == pytest.approx([1, 3, -2])
    assert c.iloc[0].diff_ci95_low == pytest.approx(-2)


def test_part_files_reach_the_standard_files():
    """The rows of every part file must survive a rerun of the scripts."""
    from src import config
    keys = ["variant", "cv_scheme"]
    final = pd.read_csv(config.GROUP_RESULTS / "ablation.csv").set_index(keys)
    for name in ("ablation_m2_preprocessing.csv", "ablation_m4_features.csv"):
        rows = pd.read_csv(config.GROUP_PARTS / name).set_index(keys)
        assert np.allclose(final.loc[rows.index, "delta_rmse"], rows["delta_rmse"])
    imp = pd.read_csv(config.GROUP_PARTS / "m3_feature_importance.csv")
    pd.testing.assert_frame_equal(imp, pd.read_csv(config.GROUP_RESULTS / "feature_importance.csv"))
    part = pd.read_csv(config.GROUP_PARTS / "m3_ranking_stability_features.csv")
    rank = pd.read_csv(config.GROUP_RESULTS / "ranking_stability.csv")
    assert np.allclose(rank[rank.metric.str.startswith("feature_")]["value"], part["value"])
