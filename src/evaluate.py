"""Evaluation harness for Part 2: metrics, bootstrap CIs, timing, run metadata, result files.

Every model is scored through `run_cv`, so all of them get the same metrics, the
same timing and the same file format.

    from src import data, evaluate
    dev = data.load_dev()
    res, preds, exp = evaluate.run_cv(lambda: MyModel(**cfg), dev, "temporal",
                                      model_id="sarima_bilstm", component="hybrid", params=cfg)
    evaluate.save_run(res, preds, exp, name="sarima_bilstm_temporal")

A model is any object with `fit(X, y)` and `predict(X)`. X is the development
frame itself (ids, station_id and date included), so a model that needs a
station's history can use them; the Phase 1 Pipeline drops them before learning.

Files (brief 9.3), all in results/<GROUP_CODE>/:
    parts/results_<name>.csv      fold-level rows, RESULT_COLUMNS
    parts/experiments_<name>.csv  one row per run: versions, seeds, hardware, config hash
    predictions/<name>.parquet    row_id, fold, observed, predicted (for Part 3 error analysis)
`python -m src.consolidate` merges the parts into results.csv, summary.csv,
optimism_gaps.csv and experiments.csv.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import platform
import random
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata

import numpy as np
import pandas as pd

from src import config

RESULT_COLUMNS = ["run_id", "model_id", "component", "cv_scheme", "fold", "metric", "value",
                  "n_train", "n_samples", "fit_time_sec", "inference_time_sec", "seed", "config_hash"]
COMPONENTS = {"hybrid", "sarima", "bilstm", "baseline", "other"}
SCHEMES = ("temporal", "spatial", "standard", "final_test")
ERROR_METRICS = ("rmse", "mae", "mape", "rmse_high")       # lower is better
PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "statsmodels", "torch", "optuna", "pyarrow")


# --------------------------------------------------------------------------- metrics
def metrics(y_true, y_pred) -> dict:
    """RMSE, MAE, R2 on all rows; MAPE on days >= MAPE_MIN_PM25; RMSE on days > HIGH_PM25.

    MAPE divides by the observed value, and PM2.5 goes down to 0.007 ug/m3, where a 1 ug/m3
    error is a 14,000% error. So MAPE is reported only on days at or above
    config.MAPE_MIN_PM25 (stated in the report, brief 6.3).
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    if y.shape != p.shape or not len(y):
        raise ValueError("y_true and y_pred must be non-empty and the same length")
    if not np.isfinite(p).all():
        raise ValueError("predictions contain NaN or infinity")
    err = p - y
    ss_tot = float(((y - y.mean()) ** 2).sum())
    out = {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - (err ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
    }
    big = y >= config.MAPE_MIN_PM25
    out["mape"] = float(np.mean(np.abs(err[big]) / y[big]) * 100) if big.any() else float("nan")
    high = y > config.HIGH_PM25
    out["rmse_high"] = float(np.sqrt(np.mean(err[high] ** 2))) if high.any() else float("nan")
    out["n_high"] = int(high.sum())
    return out


# --------------------------------------------------------------------------- bootstrap
def bootstrap_mean_ci(values, n_boot: int | None = None, seed: int = config.SEED, level: float = 0.95):
    """Percentile CI for the mean of fold-level scores (brief 6.3, 7.2).

    With five folds the interval is coarse; the report must say so (brief 7.1).
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot or config.N_BOOTSTRAP, len(v)))
    means = v[idx].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def bootstrap_metric_ci(y_true, y_pred, groups=None, metric: str = "rmse",
                        n_boot: int | None = None, seed: int = config.SEED, level: float = 0.95):
    """Percentile CI of one metric on one prediction set (e.g. the final test year).

    `groups` (e.g. the date) resamples whole groups, because stations on the same day
    are not independent. Without groups, single rows are resampled.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    keys = np.arange(len(y)) if groups is None else pd.factorize(np.asarray(groups))[0]
    members = pd.Series(np.arange(len(y))).groupby(keys).apply(np.asarray).to_list()
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_boot or config.N_BOOTSTRAP):
        pick = rng.integers(0, len(members), size=len(members))
        rows = np.concatenate([members[i] for i in pick])
        value = metrics(y[rows], p[rows]).get(metric, float("nan"))
        scores.append(value)
    scores = np.asarray(scores)
    scores = scores[np.isfinite(scores)]
    a = (1 - level) / 2
    return float(np.quantile(scores, a)), float(np.quantile(scores, 1 - a))


# --------------------------------------------------------------------------- reproducibility
def set_seed(seed: int = config.SEED) -> None:
    """Seed Python, NumPy and (if installed) PyTorch, with deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def config_hash(cfg: dict) -> str:
    """Short, stable hash of a configuration (key order does not matter)."""
    text = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def model_size_bytes(model) -> int | None:
    """Size of the fitted model once serialised (brief 6.3). None if it cannot be pickled."""
    try:
        return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))
    except Exception:
        return None


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return ""


def environment() -> dict:
    """Software and hardware facts for experiments.csv (brief 6.3, 7.5)."""
    info = {
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except ImportError:
        info["ram_gb"] = None
    for name in PACKAGES:
        try:
            info[f"v_{name}"] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            info[f"v_{name}"] = ""
    return info


@contextmanager
def timer():
    """with timer() as t: ...  then t() gives the elapsed seconds."""
    start = time.perf_counter()
    elapsed = [None]
    yield lambda: elapsed[0] if elapsed[0] is not None else time.perf_counter() - start
    elapsed[0] = time.perf_counter() - start


# --------------------------------------------------------------------------- running a model
def _rows(run_id, model_id, component, scheme, fold, scores, n_train, n_val, fit_s, inf_s, chash):
    return [dict(run_id=run_id, model_id=model_id, component=component, cv_scheme=scheme, fold=fold,
                 metric=m, value=v, n_train=n_train, n_samples=n_val, fit_time_sec=fit_s,
                 inference_time_sec=inf_s, seed=config.SEED, config_hash=chash)
            for m, v in scores.items()]


def run_cv(make_model, dev: pd.DataFrame, scheme: str, *, model_id: str, component: str,
           params: dict | None = None, folds=None, notes: str = ""):
    """Fit a fresh model on each training fold and score it on the validation fold.

    make_model: a function with no argument that returns a new, unfitted model.
    Returns (results, predictions, experiment): two DataFrames and a one-row dict.
    """
    from src import data as data_module

    if component not in COMPONENTS:
        raise ValueError(f"component must be one of {sorted(COMPONENTS)}")
    cfg = dict(params or {})
    chash = config_hash({"model_id": model_id, **cfg})
    started = datetime.now(timezone.utc)
    run_id = f"{started:%Y%m%dT%H%M%S}-{model_id}-{scheme}"
    folds = folds if folds is not None else data_module.load_folds(scheme, dev)
    y = dev[config.TARGET]

    rows, preds, sizes = [], [], []
    set_seed()
    with timer() as total:
        for k, (train, val) in enumerate(folds):
            model = make_model()
            with timer() as fit_t:
                model.fit(dev.iloc[train], y.iloc[train])
            with timer() as inf_t:
                pred = np.asarray(model.predict(dev.iloc[val]), dtype=float)
            scores = metrics(y.iloc[val].to_numpy(), pred)
            rows += _rows(run_id, model_id, component, scheme, k, scores, len(train), len(val),
                          fit_t(), inf_t(), chash)
            preds.append(pd.DataFrame({"row_id": dev["row_id"].iloc[val].to_numpy(), "fold": k,
                                       "observed": y.iloc[val].to_numpy(), "predicted": pred}))
            sizes.append(model_size_bytes(model))
    results = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    predictions = pd.concat(preds, ignore_index=True).assign(model_id=model_id, component=component,
                                                            cv_scheme=scheme, run_id=run_id)
    experiment = dict(run_id=run_id, stage="cv", started_utc=started.isoformat(timespec="seconds"),
                      model_id=model_id, component=component, cv_scheme=scheme, seed=config.SEED,
                      n_folds=len(folds), total_time_sec=round(total(), 3),
                      model_size_bytes=int(np.nanmax([s for s in sizes if s is not None]))
                      if any(s is not None for s in sizes) else None,
                      config_hash=chash, config_json=json.dumps(cfg, sort_keys=True, default=str),
                      data_sha256=config.SHARED_SHA256["shared_cleaned_dataset.csv"],
                      notes=notes, **environment())
    return results, predictions, experiment


def save_run(results: pd.DataFrame, predictions: pd.DataFrame | None, experiment: dict | None, name: str):
    """Write the three outputs of one run under results/<GROUP_CODE>/ (overwrites `name`)."""
    check_results(results)
    cfg = config
    cfg.GROUP_PARTS.mkdir(parents=True, exist_ok=True)
    paths = [cfg.GROUP_PARTS / f"results_{name}.csv"]
    results.to_csv(paths[0], index=False, encoding="utf-8")
    if experiment is not None:
        paths.append(cfg.GROUP_PARTS / f"experiments_{name}.csv")
        pd.DataFrame([experiment]).to_csv(paths[-1], index=False, encoding="utf-8")
    if predictions is not None:
        cfg.PREDICTIONS.mkdir(parents=True, exist_ok=True)
        paths.append(cfg.PREDICTIONS / f"{name}.parquet")
        predictions.to_parquet(paths[-1], index=False)
    return paths


def search_experiment(*, model_id: str, component: str, scheme: str, started_utc: str,
                      search_time_sec: float, n_trials: int, trials_time_sec: float,
                      robustness_time_sec: float, n_folds: int, params: dict, notes: str = "") -> dict:
    """One experiments.csv row for a hyperparameter search (brief 6.3: total search time)."""
    return dict(run_id=f"{started_utc.replace('-', '').replace(':', '')[:15]}-{model_id}-{scheme}-search",
                stage="search", started_utc=started_utc, model_id=model_id, component=component,
                cv_scheme=scheme, seed=config.SEED, n_folds=n_folds, total_time_sec=round(search_time_sec, 1),
                search_time_sec=round(search_time_sec, 1), n_trials=n_trials,
                trials_time_sec=round(trials_time_sec, 1), robustness_time_sec=round(robustness_time_sec, 1),
                config_hash=config_hash({"model_id": model_id, **params}),
                config_json=json.dumps(params, sort_keys=True, default=str),
                data_sha256=config.SHARED_SHA256["shared_cleaned_dataset.csv"], notes=notes, **environment())


def save_experiment(experiment: dict, name: str):
    config.GROUP_PARTS.mkdir(parents=True, exist_ok=True)
    path = config.GROUP_PARTS / f"experiments_{name}.csv"
    pd.DataFrame([experiment]).to_csv(path, index=False, encoding="utf-8")
    return path


def check_results(results: pd.DataFrame) -> None:
    """The shared results format (ground rule 5): fail early on a malformed part file."""
    if list(results.columns) != RESULT_COLUMNS:
        raise ValueError(f"results columns must be exactly {RESULT_COLUMNS}, got {list(results.columns)}")
    bad = set(results["component"]) - COMPONENTS
    if bad:
        raise ValueError(f"unknown component values: {bad}")
    bad = set(results["cv_scheme"]) - set(SCHEMES)
    if bad:
        raise ValueError(f"unknown cv_scheme values: {bad}")
    key = ["model_id", "component", "cv_scheme", "fold", "metric"]
    if results.duplicated(key).any():
        raise ValueError("duplicate rows for the same model, scheme, fold and metric")


# --------------------------------------------------------------------------- summaries
def summarize(results: pd.DataFrame, n_boot: int | None = None) -> pd.DataFrame:
    """Mean, SD, 95% bootstrap CI and coefficient of variation per model, scheme and metric."""
    cv = results[results["cv_scheme"] != "final_test"]
    out = []
    for (model_id, component, scheme, metric), g in cv.groupby(
            ["model_id", "component", "cv_scheme", "metric"], sort=True):
        v = g.sort_values("fold")["value"].to_numpy(dtype=float)
        lo, hi = bootstrap_mean_ci(v, n_boot=n_boot)
        mean = float(np.nanmean(v))
        sd = float(np.nanstd(v, ddof=1)) if np.isfinite(v).sum() > 1 else float("nan")
        out.append(dict(model_id=model_id, component=component, cv_scheme=scheme, metric=metric,
                        n_folds=int(np.isfinite(v).sum()), mean=mean, sd=sd, ci95_low=lo, ci95_high=hi,
                        cv_coef=sd / mean if metric in ERROR_METRICS and mean > 0 else float("nan")))
    return pd.DataFrame(out)


def optimism_gaps(summary: pd.DataFrame) -> pd.DataFrame:
    """Random K-fold RMSE minus temporal RMSE, and minus spatial RMSE (brief 6.4.1, 7.2).

    A negative gap means random splitting looks better (more optimistic) than the honest scheme.
    """
    rmse = summary[summary["metric"] == "rmse"].pivot_table(
        index=["model_id", "component"], columns="cv_scheme", values="mean")
    out = pd.DataFrame(index=rmse.index)
    for other in ("temporal", "spatial"):
        if "standard" in rmse and other in rmse:
            out[f"gap_standard_minus_{other}"] = rmse["standard"] - rmse[other]
    return out.reset_index()
