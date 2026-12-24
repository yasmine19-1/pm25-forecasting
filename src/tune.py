"""Hyperparameter search and robustness for the hybrid (brief 6.5).

    Optuna TPE, seed 42, 50 trials. The objective is the RMSE on an INNER split inside each
    outer training fold (the last inner_fraction of the training dates, after a 1-day gap),
    never on the validation fold. Preprocessing is refitted on the inner training rows.
    Then: top 3 distinct configurations, one step up/down on each key parameter, a verdict,
    and hyperparameters.csv rows.

Usage:
    python -m src.tune --scheme temporal --builder src.hybrid:build_hybrid \
                       --loader src.data:load_dev_and_splits

    builder(params: dict) -> unfitted estimator with fit(X, y) / predict(X)
    loader(scheme: str)   -> (dev_frame, [(train_positions, val_positions), ...])
(both names are assumptions: adjust to the real modules.)
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import yaml
from sklearn.metrics import mean_squared_error

from src import config
from src.m2_prep import prepare_fold

SPACE_FILE = config.ROOT / "configs" / "search_space.yaml"
SARIMA_KEYS = ("p", "d", "q", "P", "Q", "s")
ORDERED = {  # parameter -> (section, key) in the yaml, used for the +/- one step moves
    "sarima_p": ("sarima", "p"), "sarima_d": ("sarima", "d"), "sarima_q": ("sarima", "q"),
    "sarima_P": ("sarima", "P"), "sarima_Q": ("sarima", "Q"),
    "hidden_size": ("bilstm", "hidden_size"), "num_layers": ("bilstm", "num_layers"),
    "dropout": ("bilstm", "dropout"), "learning_rate": ("bilstm", "learning_rate"),
}


def load_space(path=SPACE_FILE):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def sample_params(trial, space):
    """One configuration. Uses Member 4's candidate orders when the yaml lists them."""
    cands = space["sarima"].get("candidates") or []
    if cands:
        order = cands[trial.suggest_int("sarima_candidate", 0, len(cands) - 1)]
    else:
        order = {k: trial.suggest_categorical(f"sarima_{k}", space["sarima"][k]) for k in SARIMA_KEYS}
    params = {f"sarima_{k}": order[k] for k in SARIMA_KEYS}
    for k, values in space["bilstm"].items():
        params[k] = trial.suggest_categorical(k, values)
    return params


def inner_split(dev, train, *, frac, gap_days, scheme="temporal", seed=config.SEED):
    """Split one outer training fold into inner train / inner validation (positions)."""
    train = np.asarray(train)
    if scheme == "temporal":
        dates = pd.to_datetime(dev["date"].iloc[train]).to_numpy()
        days = np.unique(dates)
        cut = days[int(len(days) * (1 - frac))]
        gap = np.timedelta64(gap_days, "D")
        return train[dates < cut - gap], train[dates >= cut]
    stations = dev["station_id"].iloc[train].to_numpy()                 # spatial / random: by station
    uniq = np.unique(stations)
    held = set(np.random.default_rng(seed).permutation(uniq)[: max(1, int(len(uniq) * frac))])
    mask = np.array([s in held for s in stations])
    return train[~mask], train[mask]


def inner_rmse(params, build, dev, splits, space, *, scheme="temporal", max_folds=None,
               clip=True, indicator=True):
    """Mean over outer folds of the RMSE on the inner validation block."""
    scores = []
    for train, _ in list(splits)[: max_folds or len(splits)]:
        tr, va = inner_split(dev, train, frac=space["inner_fraction"],
                             gap_days=space["gap_days"], scheme=scheme)
        X_tr, y_tr, X_va, y_va = prepare_fold(dev, tr, va, clip=clip, indicator=indicator)
        model = build(params).fit(X_tr, y_tr)
        scores.append(float(np.sqrt(mean_squared_error(y_va, model.predict(X_va)))))
    return float(np.mean(scores))


def run_study(build, dev, splits, space, *, scheme="temporal", max_folds=None, n_trials=None):
    sampler = optuna.samplers.TPESampler(seed=space["seed"])
    study = optuna.create_study(direction="minimize", sampler=sampler)

    def objective(trial):
        return inner_rmse(sample_params(trial, space), build, dev, splits, space,
                          scheme=scheme, max_folds=max_folds)

    study.optimize(objective, n_trials=n_trials or space["n_trials"],
                   catch=(np.linalg.LinAlgError, ValueError, FloatingPointError))
    return study


def top_configs(study, space, k=3):
    """Top k distinct parameter sets (different values, not only different seeds)."""
    done = sorted((t for t in study.trials if t.value is not None), key=lambda t: t.value)
    seen, out = set(), []
    for t in done:
        # rebuild the flat params (the candidate index expands to the order it stands for)
        fake = optuna.trial.FixedTrial(t.params)
        flat = sample_params(fake, space)
        key = json.dumps(flat, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append((flat, t.value))
        if len(out) == k:
            break
    return out


def _neighbours(space, name, value):
    section, key = ORDERED[name]
    grid = list(space[section][key])
    if value not in grid:
        return {}
    i = grid.index(value)
    return {d: grid[i + s] for d, s in (("down", -1), ("up", 1)) if 0 <= i + s < len(grid)}


def robustness(top, build, dev, splits, space, *, scheme="temporal", max_folds=None):
    """One step up and down on each key parameter of each top configuration."""
    rows = []
    for rank, (params, base) in enumerate(top, start=1):
        worst = 0.0
        for name in ORDERED:
            for direction, new in _neighbours(space, name, params[name]).items():
                varied = {**params, name: new}
                try:
                    rmse = inner_rmse(varied, build, dev, splits, space, scheme=scheme, max_folds=max_folds)
                except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                    continue
                change = (rmse - base) / base
                worst = max(worst, abs(change))
                rows.append({"config_rank": rank, "parameter": name, "direction": direction,
                             "value": new, "inner_rmse": rmse, "pct_change": 100 * change})
        rows.append({"config_rank": rank, "parameter": "WORST_CASE", "direction": "",
                     "value": "", "inner_rmse": np.nan, "pct_change": 100 * worst})
    return pd.DataFrame(rows)


def hyperparameter_rows(top, rob, space, *, model_id="g23_sarima_bilstm", model_group="G23"):
    """Rows in the hyperparameters.csv schema (one value per line)."""
    rows = []
    for rank, (params, score) in enumerate(top, start=1):
        worst = rob.loc[(rob.config_rank == rank) & (rob.parameter == "WORST_CASE"), "pct_change"]
        worst = float(worst.iloc[0]) if len(worst) else float("nan")
        stable = bool(worst < 100 * space["robustness_threshold"])
        extra = {**params, "inner_rmse": round(score, 4), "robustness_worst_pct": round(worst, 2),
                 "robustness_verdict": "stable" if stable else "not stable"}
        for name, value in extra.items():
            rows.append({"model_id": model_id, "model_group": model_group, "cv_repetition": 0,
                         "cv_fold": -1, "config_rank": rank, "is_selected": rank == 1,
                         "hyperparameter": name, "value": value})
    return pd.DataFrame(rows)


def config_hash(params):
    return hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:10]


def _load(spec):
    mod, func = spec.split(":")
    return getattr(importlib.import_module(mod), func)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scheme", default="temporal", choices=["temporal", "spatial", "standard"])
    ap.add_argument("--builder", default="src.hybrid:build_hybrid")
    ap.add_argument("--loader", default="src.data:load_dev_and_splits")
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--max-folds", type=int, default=None)
    args = ap.parse_args()
    import time
    from datetime import datetime, timezone

    from src import evaluate

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t0 = time.perf_counter()
    space, build = load_space(), _load(args.builder)
    dev, splits = _load(args.loader)(args.scheme)
    study = run_study(build, dev, splits, space, scheme=args.scheme,
                      max_folds=args.max_folds, n_trials=args.trials)
    top = top_configs(study, space)
    t1 = time.perf_counter()
    rob = robustness(top, build, dev, splits, space, scheme=args.scheme, max_folds=args.max_folds)
    t2 = time.perf_counter()
    config.PARTS.mkdir(parents=True, exist_ok=True)
    rob.to_csv(config.PARTS / f"m2_robustness_{args.scheme}.csv", index=False)
    out = config.PARTS / f"m2_hyperparameters_{args.scheme}.csv"
    hyperparameter_rows(top, rob, space).to_csv(out, index=False)
    study.trials_dataframe().to_csv(config.PARTS / f"m2_optuna_trials_{args.scheme}.csv", index=False)
    print("best inner RMSE", round(top[0][1], 4), "->", out)
    exp = evaluate.search_experiment(
        model_id="sarima_bilstm", component="hybrid", scheme=args.scheme, started_utc=started,
        search_time_sec=t2 - t0, n_trials=len(study.trials), trials_time_sec=t1 - t0,
        robustness_time_sec=t2 - t1, n_folds=args.max_folds or len(splits), params=top[0][0],
        notes="Optuna TPE, seed 42; inner splits of the training folds; time includes the robustness check")
    print("search time", round(t2 - t0), "s ->", evaluate.save_experiment(exp, f"sarima_bilstm_{args.scheme}_search"))


if __name__ == "__main__":
    main()
