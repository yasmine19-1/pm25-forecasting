"""Member 2: preprocessing ablation of the frozen hybrid (Part 3, report section 10).

Every variant is the frozen hybrid (configs/frozen_hybrid.yaml) retrained on the same shared
folds, with one preprocessing choice changed:

    reference       PM2.5 in ug/m3, S5P gaps filled with the training median + missing indicators
    no_indicators   same medians, but the no2/co/o3 missing indicators are not given to the network
    log1p_target    SARIMA and BiLSTM both learn log1p(PM2.5); forecasts go back to ug/m3 with expm1

src/hybrid.py is not modified: the variants are small subclasses of it. All scores are in ug/m3.

KNN imputation is only worth testing if the NO2/CO/O3 correlations are stable across the temporal
training folds (Phase 1 rule: Spearman max - min below 0.15 for every pair). The Phase 1 file
results/parts/m2_s5p_stability.csv used the Phase 1 folds, so the check is redone here on the
shared folds.

    python -m src.m2_ablation                      # about 20 min on a 2-core CPU
    python -m src.m2_ablation --seeds 42           # main result only

Seed 42 is the result to report. Seeds 43 and 44 only show how much a difference moves when the
network starts from other weights. The 2025-2026 test period is never read.

Writes, in results/<GROUP_CODE>/parts/:
    ablation_m2_preprocessing.csv   rows for ablation.csv (same columns; seed 42)
    m2_ablation_summary.csv         mean, SD, 95% CI, and paired difference with the reference
    m2_ablation_folds.csv           every score of every fold and seed
    m2_s5p_stability_shared.csv     the KNN check on the shared folds
"""
from __future__ import annotations

import argparse
from itertools import combinations

import numpy as np
import pandas as pd

from src import config, data, evaluate
from src.hybrid import SarimaBiLSTM
from src.imputation import S5P_DEFAULT
from src.registry import frozen

SCHEMES = ("temporal", "spatial")
SEEDS = (config.SEED, 43, 44)
TOL = 0.15          # Phase 1 rule, same value as src/m2_s5p_stability.py
METRICS = ("rmse", "mae", "r2", "rmse_high", "bias", "rmse_s5p_missing")
ABLATION_COLUMNS = ["axis", "variant", "reference", "cv_scheme", "rmse_reference", "rmse_variant",
                    "delta_rmse", "ci95_low", "ci95_high"]


# --------------------------------------------------------------------------- the variants
class NoIndicatorHybrid(SarimaBiLSTM):
    """The hybrid without the no2/co/o3 missing indicators among the day-t inputs."""

    def _arrays(self, X):
        seq, static, sar, obs = super()._arrays(X)
        names = ["sarima_forecast", *self.imputer_.get_feature_names_out(), "doy_sin", "doy_cos"]
        assert len(names) == static.shape[1], "the hybrid's day-t inputs have changed"
        keep = [i for i, name in enumerate(names) if not name.endswith("_missing")]
        return seq, static[:, keep], sar, obs


class LogTargetHybrid(SarimaBiLSTM):
    """The hybrid on log1p(PM2.5). `history` must come from log_history(); y stays in ug/m3."""

    def fit(self, X, y=None):
        return super().fit(X, np.log1p(self._target_of(X, y)))

    def predict(self, X):
        return np.expm1(super().predict(X))


def log_history(dev: pd.DataFrame) -> pd.DataFrame:
    return dev.assign(**{config.TARGET: np.log1p(dev[config.TARGET])})


VARIANTS = {"reference": SarimaBiLSTM, "no_indicators": NoIndicatorHybrid, "log1p_target": LogTargetHybrid}


# --------------------------------------------------------------------------- KNN check
def s5p_stability(dev: pd.DataFrame, folds) -> tuple[pd.DataFrame, bool]:
    """Spearman correlations of the S5P columns per training fold, and the KNN verdict."""
    cols = list(S5P_DEFAULT)
    rows = []
    for k, (train, _) in enumerate(folds):
        complete = dev.iloc[train][cols].dropna()
        corr = complete.corr(method="spearman")
        rows += [dict(pair=f"{a}~{b}", group=f"train_fold_{k}", metric="spearman",
                      value=corr.loc[a, b], n_complete_rows=len(complete), note="")
                 for a, b in combinations(cols, 2)]
    table = pd.DataFrame(rows)
    verdict = []
    for pair, g in table.groupby("pair", sort=False):
        spread = g["value"].max() - g["value"].min() if g["value"].notna().all() else np.nan
        verdict.append(dict(pair=pair, group="all_folds", metric="spearman_spread", value=spread,
                            n_complete_rows=np.nan, note="stable" if spread < TOL else "not stable"))
    allowed = all(v["note"] == "stable" for v in verdict)
    verdict.append(dict(pair="all", group="all_folds", metric="knn_imputation_allowed", value=float(allowed),
                        n_complete_rows=np.nan, note=f"needs a spread below {TOL} for every pair"))
    return pd.concat([table, pd.DataFrame(verdict)], ignore_index=True), allowed


# --------------------------------------------------------------------------- runs
def fold_scores(y, pred, s5p_missing) -> dict:
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    out = evaluate.metrics(y, pred)
    out["bias"] = float(np.mean(pred - y))
    out["rmse_s5p_missing"] = (float(np.sqrt(np.mean((pred - y)[s5p_missing] ** 2)))
                               if s5p_missing.any() else float("nan"))
    return out


def run(dev: pd.DataFrame, folds_by_scheme: dict, params: dict, seeds=SEEDS) -> pd.DataFrame:
    # one log frame for the whole run: the hybrid's timeline cache recognises a history by its id()
    histories = {name: dev for name in VARIANTS} | {"log1p_target": log_history(dev)}
    missing = dev[list(S5P_DEFAULT)].isna().any(axis=1).to_numpy()
    y = dev[config.TARGET]
    rows = []
    for scheme, folds in folds_by_scheme.items():
        for seed in seeds:
            for name, cls in VARIANTS.items():
                for k, (train, val) in enumerate(folds):
                    evaluate.set_seed(seed)
                    model = cls(history=histories[name], seed=seed, **params)
                    model.fit(dev.iloc[train], y.iloc[train])
                    scores = fold_scores(y.iloc[val], model.predict(dev.iloc[val]), missing[val])
                    rows += [dict(variant=name, cv_scheme=scheme, seed=seed, fold=k, metric=m,
                                  value=scores[m], n_train=len(train), n_samples=len(val),
                                  n_train_s5p_missing=int(missing[train].sum()),
                                  n_val_s5p_missing=int(missing[val].sum())) for m in METRICS]
                done = [r["value"] for r in rows[-len(folds) * len(METRICS):] if r["metric"] == "rmse"]
                print(f"{scheme:8s} seed {seed} {name:14s} RMSE {np.mean(done):.3f} ± {np.std(done, ddof=1):.3f}",
                      flush=True)
    return pd.DataFrame(rows)


def summarise(folds: pd.DataFrame, n_boot: int | None = None) -> pd.DataFrame:
    """Mean, SD and 95% bootstrap CI over the folds; delta = variant - reference, paired by fold."""
    out = []
    for (scheme, seed, metric), g in folds.groupby(["cv_scheme", "seed", "metric"], sort=False):
        wide = g.pivot(index="fold", columns="variant", values="value").sort_index()
        for name in VARIANTS:
            v = wide[name].to_numpy()
            if np.isnan(v).all():                       # no such validation rows in this scheme
                continue
            lo, hi = evaluate.bootstrap_mean_ci(v, n_boot=n_boot)
            row = dict(variant=name, cv_scheme=scheme, seed=seed, metric=metric, n_folds=len(v),
                       mean=v.mean(), sd=v.std(ddof=1), ci95_low=lo, ci95_high=hi)
            if name != "reference":
                d = v - wide["reference"].to_numpy()
                dlo, dhi = evaluate.bootstrap_mean_ci(d, n_boot=n_boot)
                row |= dict(delta_mean=d.mean(), delta_sd=d.std(ddof=1), delta_ci95_low=dlo,
                            delta_ci95_high=dhi, folds_delta_below_0=int((d < 0).sum()))
            out.append(row)
    return pd.DataFrame(out)


def ablation_rows(summary: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    """The rows for results/<GROUP_CODE>/ablation.csv, in that file's columns."""
    s = summary[(summary["metric"] == "rmse") & (summary["seed"] == seed)]
    ref = s[s["variant"] == "reference"].set_index("cv_scheme")["mean"]
    rows = [dict(axis="preprocessing", variant=r.variant, reference="median_indicators_raw_pm25",
                 cv_scheme=r.cv_scheme, rmse_reference=ref[r.cv_scheme], rmse_variant=r.mean,
                 delta_rmse=r.delta_mean, ci95_low=r.delta_ci95_low, ci95_high=r.delta_ci95_high)
            for r in s[s["variant"] != "reference"].itertuples()]
    return pd.DataFrame(rows, columns=ABLATION_COLUMNS)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=config.SHARED_SCHEMES)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args(argv)
    if config.SEED not in args.seeds:
        parser.error(f"--seeds must include {config.SEED}, the seed of the reported result")

    dev = data.load_dev()
    parts = config.GROUP_PARTS
    parts.mkdir(parents=True, exist_ok=True)

    stability, allowed = s5p_stability(dev, data.load_folds("temporal", dev))
    stability.to_csv(parts / "m2_s5p_stability_shared.csv", index=False, encoding="utf-8")
    print(stability[stability["group"] == "all_folds"][["pair", "metric", "value", "note"]].to_string(index=False))
    print("KNN imputation:", "allowed, so it still has to be tested" if allowed else "not tested (check failed)")

    folds = run(dev, {s: data.load_folds(s, dev) for s in args.schemes}, frozen(), args.seeds)
    summary = summarise(folds)
    folds.to_csv(parts / "m2_ablation_folds.csv", index=False, encoding="utf-8")
    summary.to_csv(parts / "m2_ablation_summary.csv", index=False, encoding="utf-8")
    rows = ablation_rows(summary)
    rows.to_csv(parts / "ablation_m2_preprocessing.csv", index=False, encoding="utf-8")
    print(rows.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
