"""Paired comparisons, ablation table and error analysis for the report (brief 6.4.1, 7, 8, 9.3).

    python -m src.compare

Reads only saved results (results.csv, the saved predictions and the members' part files);
nothing is refitted and no model is chosen here. Writes, in results/<GROUP_CODE>/:

    comparisons.csv          all ten pairs of the five models, on RMSE and MAE, same folds: mean
                             difference (model_a - model_b) with a 95% bootstrap CI (10,000
                             resamples), relative difference, folds won, exact Wilcoxon
                             signed-rank p-value, Holm-Bonferroni correction over the ten pairs
                             of a scheme and metric, matched-pairs rank-biserial effect size and
                             exact sign-flip permutation p-value. With five folds the smallest
                             two-sided Wilcoxon p-value is 0.0625.
                             Rows with cv_scheme = final_test: the same differences on the
                             independent period, CI from resampling whole days (saved
                             predictions, no new run).
    ablation.csv             every ablation variant in one table: components (BiLSTM only,
                             SARIMA only), outlier treatment, preprocessing (missing-value
                             indicators, log target), input families, lagged predictors,
                             training size.
                             delta_rmse = RMSE(variant) - RMSE(reference).
    error_analysis.csv       hybrid errors by observed PM2.5 level (temporal CV and independent
                             period), by season (temporal CV) and the share of squared error
                             due to the worst 1% of rows.
    feature_importance.csv   permutation importance of the inputs of the hybrid and of the BiLSTM
                             alone on the temporal, spatial and random folds: mean, SD, 95%
                             bootstrap CI and rank (from src.m3_importance).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src import config, data

SEED = config.SEED
REFS = ("bilstm", "sarima", "persistence", "training_mean")
MODELS = ("sarima_bilstm",) + REFS
HYBRID_PAIRS = [("sarima_bilstm", m) for m in REFS]
OTHER_PAIRS = list(itertools.combinations(REFS, 2))
METRICS = ("rmse", "mae")
SCHEMES = ("temporal", "spatial", "standard")
N_BOOT = 10_000
LEVELS = ([0, 10, 25, 50, np.inf], ["<10", "10-25", "25-50", ">50"])
SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
          6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}


def _holm(p):
    p = pd.Series(p)
    order = p.sort_values().index
    k = len(p)
    adj = np.minimum(np.maximum.accumulate([(k - i) * p[j] for i, j in enumerate(order)]), 1)
    return pd.Series(adj, index=order).reindex(p.index).to_numpy()


def fold_comparisons(results: pd.DataFrame, rng, pairs, metric="rmse") -> pd.DataFrame:
    rows = []
    for scheme in SCHEMES:
        f = results[(results.cv_scheme == scheme) & (results.metric == metric)].pivot_table(
            index="fold", columns="model_id", values="value")
        for a, m in pairs:
            d = (f[a] - f[m]).to_numpy()
            rk = pd.Series(np.abs(d)).rank().to_numpy()
            boots = np.array([rng.choice(d, len(d)).mean() for _ in range(N_BOOT)])
            signs = itertools.product([1, -1], repeat=len(d))
            perm = np.mean([abs((d * np.array(s)).mean()) >= abs(d.mean()) - 1e-12 for s in signs])
            rows.append(dict(cv_scheme=scheme, model_a=a, model_b=m, metric=metric,
                             n_folds=len(d), mean_a=f[a].mean(), mean_b=f[m].mean(),
                             mean_diff=d.mean(), diff_ci95_low=np.percentile(boots, 2.5),
                             diff_ci95_high=np.percentile(boots, 97.5), folds_a_better=int((d < 0).sum()),
                             p_wilcoxon=wilcoxon(d, method="exact").pvalue,
                             effect_rank_biserial=(rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum(),
                             p_permutation=perm))
    return pd.DataFrame(rows)


def _test_predictions():
    shared = data.load_shared()        # dates and stations of the test rows only; no refit
    keys = shared[shared["set"] == "test"][["row_id", "date", "station_id"]].set_index("row_id")
    folder = config.GROUP_RESULTS / "predictions"
    return {m: pd.read_parquet(folder / f"{m}_final_test.parquet").set_index("row_id").join(keys)
            for m in ("sarima_bilstm",) + REFS}


def test_comparisons(T, rng, pairs, metric="rmse") -> pd.DataFrame:
    h = T["sarima_bilstm"]
    days, inv = np.unique(h["date"].to_numpy(), return_inverse=True)
    n = np.bincount(inv, minlength=len(days))
    boots = [rng.integers(0, len(days), len(days)) for _ in range(N_BOOT)]
    loss, final = (np.square, np.sqrt) if metric == "rmse" else (np.abs, lambda x: x)

    def daily(model):
        o = T[model].loc[h.index]
        return np.bincount(inv, weights=loss((o.observed - o.predicted).to_numpy()), minlength=len(days))

    def score(s, b=slice(None)):
        return final(s[b].sum() / n[b].sum())

    sums = {m: daily(m) for m in MODELS}
    resampled = {m: np.array([score(s, b) for b in boots]) for m, s in sums.items()}
    rows = []
    for a, m in pairs:
        bs = resampled[a] - resampled[m]
        rows.append(dict(cv_scheme="final_test", model_a=a, model_b=m, metric=metric,
                         n_folds=np.nan, mean_a=score(sums[a]), mean_b=score(sums[m]),
                         mean_diff=score(sums[a]) - score(sums[m]),
                         diff_ci95_low=np.percentile(bs, 2.5), diff_ci95_high=np.percentile(bs, 97.5),
                         folds_a_better=np.nan, p_wilcoxon=np.nan, effect_rank_biserial=np.nan,
                         p_permutation=np.nan))
    return pd.DataFrame(rows)


def comparisons(results: pd.DataFrame, T, seed=SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for metric, pairs in (("rmse", HYBRID_PAIRS), ("rmse", OTHER_PAIRS), ("mae", HYBRID_PAIRS + OTHER_PAIRS)):
        parts += [fold_comparisons(results, rng, pairs, metric), test_comparisons(T, rng, pairs, metric)]
    c = pd.concat(parts, ignore_index=True)
    c.insert(c.columns.get_loc("mean_diff") + 1, "diff_pct_of_b", 100 * c.mean_diff / c.mean_b)
    c["p_holm"] = np.nan
    for _, g in c[c.cv_scheme != "final_test"].groupby(["cv_scheme", "metric"]):
        c.loc[g.index, "p_holm"] = _holm(g.p_wilcoxon)
    order = {s: i for i, s in enumerate(SCHEMES + ("final_test",))}
    pair = {p: i for i, p in enumerate(HYBRID_PAIRS + OTHER_PAIRS)}
    c["_k"] = [(METRICS.index(r.metric), order[r.cv_scheme], pair[(r.model_a, r.model_b)]) for r in c.itertuples()]
    return c.sort_values("_k").drop(columns="_k").reset_index(drop=True)


def ablation(comp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in comp[(comp.model_a == "sarima_bilstm") & (comp.metric == "rmse")
                  & comp.model_b.isin(["bilstm", "sarima"])].itertuples():
        rows.append(dict(axis="component", variant=f"{r.model_b}_only", reference="sarima_bilstm",
                         cv_scheme=r.cv_scheme, rmse_reference=r.mean_a, rmse_variant=r.mean_b,
                         delta_rmse=-r.mean_diff, ci95_low=-r.diff_ci95_high, ci95_high=-r.diff_ci95_low))
    out = config.PARTS / "m2_outlier_summary_temporal.csv"
    if out.exists():
        o = pd.read_csv(out).query("metric == 'rmse'").set_index("variant")
        for v in ("without_clipping", "without_probable_errors"):
            rows.append(dict(axis="outliers", variant=v, reference="with_clipping", cv_scheme="temporal",
                             rmse_reference=o.loc["with_clipping", "mean"], rmse_variant=o.loc[v, "mean"],
                             delta_rmse=o.loc[v, "delta_vs_with_clipping"], ci95_low=o.loc[v, "delta_ci_lower"],
                             ci95_high=o.loc[v, "delta_ci_upper"]))
    for name in ("ablation_m2_preprocessing.csv", "ablation_m4_features.csv"):
        if (config.GROUP_PARTS / name).exists():
            rows += pd.read_csv(config.GROUP_PARTS / name).to_dict("records")
    lags = config.GROUP_PARTS / "m3_inputs_lags.csv"
    if lags.exists():
        g = pd.read_csv(lags).groupby("variant").inner_rmse.mean()
        rows.append(dict(axis="lagged_predictors", variant="with_lags_t-1_to_t-3", reference="frozen",
                         cv_scheme="temporal_inner", rmse_reference=g["frozen"], rmse_variant=g["with_lags"],
                         delta_rmse=g["with_lags"] - g["frozen"], ci95_low=np.nan, ci95_high=np.nan))
    for model in ("sarima_bilstm", "sarima"):
        f = config.GROUP_PARTS / f"m4_training_size_{model}.csv"
        if f.exists():
            t = pd.read_csv(f)
            full = float(t.loc[t.train_fraction == 1.0, "rmse"].iloc[0])
            for r in t.itertuples():
                rows.append(dict(axis="training_size", variant=f"{model}_{int(r.train_fraction * 100)}pct",
                                 reference=f"{model}_100pct", cv_scheme="training_size", rmse_reference=full,
                                 rmse_variant=r.rmse, delta_rmse=r.rmse - full, ci95_low=np.nan, ci95_high=np.nan))
    return pd.DataFrame(rows)


def _summary(e: pd.Series) -> dict:
    return dict(n=len(e), rmse=float(np.sqrt((e ** 2).mean())), mae=float(e.abs().mean()), bias=float(e.mean()))


def error_analysis(T) -> pd.DataFrame:
    dev = data.load_dev()[["row_id", "date", "station_id"]]
    tc = pd.read_parquet(config.GROUP_RESULTS / "predictions" / "sarima_bilstm_temporal.parquet").merge(dev, on="row_id")
    sets = {"temporal": tc, "final_test": T["sarima_bilstm"].reset_index()}
    rows = []
    for name, df in sets.items():
        e = df.predicted - df.observed
        lvl = pd.cut(df.observed, LEVELS[0], labels=LEVELS[1], right=False)
        for g in LEVELS[1]:
            rows.append(dict(evaluation=name, group_by="pm25_level", group=g, **_summary(e[lvl == g])))
        e2 = np.sort((e ** 2).to_numpy())[::-1]
        k = len(e2) // 100
        rows.append(dict(evaluation=name, group_by="worst_1pct", group="share_of_squared_error",
                         n=k, rmse=float(np.sqrt(e2[k:].mean())), mae=np.nan, bias=float(e2[:k].sum() / e2.sum())))
    e = tc.predicted - tc.observed
    season = tc.date.dt.month.map(SEASON)
    for s in ("winter", "spring", "summer", "autumn"):
        rows.append(dict(evaluation="temporal", group_by="season", group=s, **_summary(e[season == s])))
    out = pd.DataFrame(rows)
    out.loc[out.group_by == "worst_1pct", "note"] = "bias column = share of squared error; rmse = RMSE without the worst 1%"
    return out


def feature_importance() -> pd.DataFrame:
    """Importance of every input of the hybrid and of the BiLSTM alone, on the three schemes."""
    return pd.read_csv(config.GROUP_PARTS / "m3_feature_importance.csv")


def main():
    results = pd.read_csv(config.GROUP_RESULTS / "results.csv")
    T = _test_predictions()
    comp = comparisons(results, T)
    comp.to_csv(config.GROUP_RESULTS / "comparisons.csv", index=False)
    ablation(comp).to_csv(config.GROUP_RESULTS / "ablation.csv", index=False)
    error_analysis(T).to_csv(config.GROUP_RESULTS / "error_analysis.csv", index=False)
    feature_importance().to_csv(config.GROUP_RESULTS / "feature_importance.csv", index=False)
    print(comp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
