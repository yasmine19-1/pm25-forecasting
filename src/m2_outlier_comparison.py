"""Outlier treatment with and without, on the same held-out rows (brief 5.3.3, Part 2).

Variants, all evaluated on the SAME validation rows and on the original PM2.5 scale:
    with_clipping            reference: predictors clipped at 3 x IQR learned on the training fold
    without_clipping         clipping off (AOD == 0 is still treated as missing)
    without_probable_errors  clipping on, the 35 possible data errors removed from TRAINING rows only

Metrics: MAE, RMSE, R2 and RMSE on days above 25 ug/m3. Rows follow the Part 2 results schema
(model_id, component, cv_scheme, fold, metric, value, n_samples, fit_time_sec, inference_time_sec,
seed, config_hash) plus a `variant` column; fold = -1 is the mean over folds. A second file gives
each variant's difference with the reference and a bootstrap 95 % CI over the folds (five folds:
low power, say so in the report).

    python -m src.m2_outlier_comparison --scheme temporal --builder src.hybrid:build_hybrid \
        --loader src.data:load_dev_and_splits --params results/parts/m2_hyperparameters_temporal.csv
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config
from src.m2_prep import prepare_fold, probable_error_positions
from src.tune import _load, config_hash

VARIANTS = {"with_clipping": dict(clip=True, drop=False),
            "without_clipping": dict(clip=False, drop=False),
            "without_probable_errors": dict(clip=True, drop=True)}
METRICS = ("mae", "rmse", "r2", "rmse_above_25")


def _scores(y, pred):
    y = np.asarray(y)
    pred = np.asarray(pred)
    hi = y > 25
    return {"mae": float(mean_absolute_error(y, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": float(r2_score(y, pred)),
            "rmse_above_25": float(np.sqrt(np.mean((y[hi] - pred[hi]) ** 2))) if hi.any() else np.nan}


def _nanmean(a):
    a = np.asarray(a, dtype=float)
    return float(np.mean(a[~np.isnan(a)])) if (~np.isnan(a)).any() else np.nan


def _nansd(a):
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    return float(np.std(a, ddof=1)) if len(a) > 1 else np.nan


def run_comparison(dev, splits, build, params, *, model_id="g23_sarima_bilstm", component="hybrid",
                   cv_scheme="temporal", error_positions=None, n_boot=2000, seed=config.SEED):
    if error_positions is None:
        error_positions = probable_error_positions(dev)
    h = config_hash(params)
    rows, per_fold = [], {}
    for fold, (train, val) in enumerate(splits):
        for name, opt in VARIANTS.items():
            X_tr, y_tr, X_va, y_va = prepare_fold(
                dev, train, val, clip=opt["clip"],
                drop_positions=error_positions if opt["drop"] else None)
            t0 = time.perf_counter()
            model = build(params)
            if "clip" in model.get_params():          # the hybrid clips its own predictors
                model.set_params(clip=opt["clip"])
            model = model.fit(X_tr, y_tr)
            fit_t = time.perf_counter() - t0
            t0 = time.perf_counter()
            pred = model.predict(X_va)
            inf_t = time.perf_counter() - t0
            per_fold[(name, fold)] = sc = _scores(y_va, pred)
            for metric, value in sc.items():
                rows.append({"model_id": model_id, "component": component, "variant": name,
                             "cv_scheme": cv_scheme, "fold": fold, "metric": metric, "value": value,
                             "n_samples": len(y_va), "fit_time_sec": fit_t, "inference_time_sec": inf_t,
                             "seed": seed, "config_hash": h})
    n = len(splits)
    rng = np.random.default_rng(seed)
    summary = []
    for name in VARIANTS:
        for metric in METRICS:
            v = np.array([per_fold[(name, f)][metric] for f in range(n)])
            ref = np.array([per_fold[("with_clipping", f)][metric] for f in range(n)])
            d = v - ref
            if name == "with_clipping" or np.isnan(d).any():
                lo = hi = np.nan
            else:
                boots = [rng.choice(d, n, replace=True).mean() for _ in range(n_boot)]
                lo, hi = np.percentile(boots, [2.5, 97.5])
            summary.append({"variant": name, "metric": metric, "mean": _nanmean(v),
                            "sd": _nansd(v), "delta_vs_with_clipping": _nanmean(d),
                            "delta_ci_lower": lo, "delta_ci_upper": hi})
            rows.append({"model_id": model_id, "component": component, "variant": name,
                         "cv_scheme": cv_scheme, "fold": -1, "metric": metric, "value": _nanmean(v),
                         "n_samples": sum(len(s[1]) for s in splits), "fit_time_sec": np.nan,
                         "inference_time_sec": np.nan, "seed": seed, "config_hash": h})
    return pd.DataFrame(rows), pd.DataFrame(summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scheme", default="temporal", choices=["temporal", "spatial", "standard"])
    ap.add_argument("--builder", default="src.hybrid:build_hybrid")
    ap.add_argument("--loader", default="src.data:load_dev_and_splits")
    ap.add_argument("--params", required=True, help="m2_hyperparameters_<scheme>.csv (rank 1 is used)")
    args = ap.parse_args()
    hp = pd.read_csv(args.params)
    best = hp[hp.config_rank == 1].set_index("hyperparameter")["value"]
    params = {}
    for k, v in best.items():
        if k in ("inner_rmse", "robustness_worst_pct", "robustness_verdict"):
            continue
        params[k] = float(v) if "." in str(v) or "e-" in str(v) else int(v)
    dev, splits = _load(args.loader)(args.scheme)
    rows, summary = run_comparison(dev, splits, _load(args.builder), params, cv_scheme=args.scheme)
    rows.to_csv(config.PARTS / f"m2_outlier_comparison_{args.scheme}.csv", index=False)
    summary.to_csv(config.PARTS / f"m2_outlier_summary_{args.scheme}.csv", index=False)
    print(summary.query("metric == 'rmse'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
