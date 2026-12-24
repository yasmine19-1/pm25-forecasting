"""Preprocessing ablation (brief 8.3), model-agnostic.

Compares, on the SAME folds and the same validation rows, a reference pipeline
(clipping on, missingness indicators on, raw target) with four variants:

    without_missing_indicator   impute__add_indicator=False
    without_clipping            outliers__enabled=False (AOD 0 -> missing is kept)
    log1p_target                TransformedTargetRegressor(log1p / expm1)
    without_probable_errors     the 35 "possible data error" PM2.5 rows are dropped
                                from the TRAINING rows only; validation is unchanged

Every score is computed on the original PM2.5 scale (ug/m3). delta = variant - reference,
so a positive RMSE delta means the variant is worse (brief 8.2/8.3). KNNImputer is not
tested: its stability condition cannot be evaluated (results/phase1_methodology.md).

Output rows follow ablation.csv: per fold, plus cv_fold = -1 with the mean and a
bootstrap 95 % CI of the fold deltas (seed 42, five folds -> low power).

Python use (model_factory returns a fresh, unfitted estimator, e.g. the hybrid wrapper):

    from src.m2_ablation import run_ablation
    table = run_ablation(dev, splits, lambda: ElasticNet(random_state=42),
                         model_id="elasticnet", model_group="G2", cv_scheme="temporal")

Command line (needs data/processed/clean_dev.parquet and the fold files):

    python -m src.m2_ablation --model elasticnet --scheme temporal
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config
from src.pipeline import build_pipeline

VARIANTS = ("without_missing_indicator", "without_clipping", "log1p_target",
            "without_probable_errors")
METRICS = ("rmse", "mae", "r2")
ERRORS_FILE = config.PARTS / "m2_extremes_investigation.csv"


def probable_error_positions(dev, path=ERRORS_FILE):
    """Row positions of the PM2.5 values labelled 'possible data error'."""
    ext = pd.read_csv(path)
    bad = ext.loc[ext["verdict"] == "possible data error", ["station_id", "date"]]
    keys = set(zip(bad["station_id"], pd.to_datetime(bad["date"]).dt.strftime("%Y-%m-%d")))
    dev_keys = zip(dev["station_id"], pd.to_datetime(dev["date"]).dt.strftime("%Y-%m-%d"))
    return np.array([i for i, k in enumerate(dev_keys) if k in keys], dtype=int)


def _scores(y_true, y_pred):
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred))}


def _fit_predict(model_factory, X, y, train, val, variant, error_pos, features):
    train = np.asarray(train)
    if variant == "without_probable_errors":
        train = train[~np.isin(train, error_pos)]
    pipe = build_pipeline(model_factory(), features=features)
    if variant == "without_missing_indicator":
        pipe.set_params(impute__add_indicator=False)
    if variant == "without_clipping":
        pipe.set_params(outliers__enabled=False)
    est = pipe
    if variant == "log1p_target":
        est = TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    est.fit(X.iloc[train], y.iloc[train])
    return est.predict(X.iloc[val])


def run_ablation(dev, splits, model_factory, *, model_id, model_group="",
                 cv_scheme="temporal", error_positions=None, features=None,
                 n_boot=2000, seed=config.SEED):
    """Return the ablation rows (per fold and aggregated) as a DataFrame."""
    y = dev[config.TARGET]
    X = dev.drop(columns=config.TARGET)
    if error_positions is None:
        error_positions = probable_error_positions(dev)
    rows, fold_scores = [], {}
    for fold, (train, val) in enumerate(splits):
        for variant in ("reference",) + VARIANTS:
            pred = _fit_predict(model_factory, X, y, train, val, variant, error_positions, features)
            fold_scores[(variant, fold)] = _scores(y.iloc[val], pred)

    rng = np.random.default_rng(seed)
    n_folds = len(splits)

    def row(variant, fold, metric, value, delta, lo=np.nan, hi=np.nan, note=""):
        return {"model_id": model_id, "model_group": model_group,
                "ablation_axis": "preprocessing", "variant": variant, "cv_scheme": cv_scheme,
                "cv_fold": fold, "metric": metric, "value": value, "delta_vs_full": delta,
                "delta_ci_lower": lo, "delta_ci_upper": hi, "random_state": seed, "notes": note}

    for variant in ("reference",) + VARIANTS:
        for metric in METRICS:
            vals = np.array([fold_scores[(variant, f)][metric] for f in range(n_folds)])
            ref = np.array([fold_scores[("reference", f)][metric] for f in range(n_folds)])
            deltas = vals - ref
            for f in range(n_folds):
                rows.append(row(variant, f, metric, vals[f], deltas[f]))
            if variant == "reference":
                lo = hi = np.nan
            else:
                boots = [rng.choice(deltas, n_folds, replace=True).mean() for _ in range(n_boot)]
                lo, hi = np.percentile(boots, [2.5, 97.5])
            note = "mean over folds; CI = bootstrap of fold deltas" if variant != "reference" else "reference"
            rows.append(row(variant, -1, metric, vals.mean(), deltas.mean(), lo, hi, note))
    return pd.DataFrame(rows)


def _factory(name):
    if name == "elasticnet":
        from sklearn.linear_model import ElasticNet
        return lambda: ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=1000, random_state=config.SEED), "G2"
    if name == "svr":
        from sklearn.svm import SVR
        return lambda: SVR(kernel="rbf", C=1, gamma="scale", epsilon=0.1), "G5"
    if name == "xgboost":
        from xgboost import XGBRegressor
        return lambda: XGBRegressor(n_estimators=100, learning_rate=0.3, max_depth=6,
                                    random_state=config.SEED), "G8"
    raise SystemExit(f"unknown model {name}")


def main():
    from src.folds import load_folds
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="elasticnet", choices=["elasticnet", "svr", "xgboost"])
    ap.add_argument("--scheme", default="temporal", choices=["temporal", "spatial"])
    args = ap.parse_args()
    dev = pd.read_parquet(config.PROCESSED / "clean_dev.parquet")
    splits = load_folds(config.FOLDS / f"folds_{args.scheme}.json", dev)
    factory, group = _factory(args.model)
    table = run_ablation(dev, splits, factory, model_id=args.model, model_group=group,
                         cv_scheme=args.scheme)
    out = config.PARTS / f"m2_ablation_{args.model}_{args.scheme}.csv"
    table.to_csv(out, index=False)
    print(table[table.cv_fold == -1].query("metric == 'rmse'")
          [["variant", "value", "delta_vs_full", "delta_ci_lower", "delta_ci_upper"]].to_string(index=False))
    print("written", out)


if __name__ == "__main__":
    main()
