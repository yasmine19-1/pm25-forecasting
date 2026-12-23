"""Member 4: SARIMA order selection and SARIMA-alone results on the shared folds.

Order selection (training rows of each fold only):
    python -m src.m4_sarima_run select --csv shared_cleaned_dataset.csv --folds . --fold 0
Fit on training rows, score validation rows, write residual files for Member 3:
    python -m src.m4_sarima_run run --csv shared_cleaned_dataset.csv --folds . --scheme temporal --order 2,0,2

Schemes: temporal (folds_temporal.json), spatial (folds_spatial.json), random (folds_standard.json).
Outputs go to results/parts/ (config.PARTS).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import config
from src.m4_shared_check import load_folds, load_shared
from src.sarima import (MIN_FIT_OBS, ORDER_GRID, SEED, config_hash, daily_series, fit_params,
                        forecast_fold, metrics)

FOLD_FILES = {"temporal": "folds_temporal.json", "spatial": "folds_spatial.json", "random": "folds_standard.json"}
SMALL_GRID = [(p, d, q) for p in range(3) for d in range(2) for q in range(3)]
SEASONAL_TESTS = [(1, 0, 0, 7), (0, 0, 1, 7), (1, 0, 1, 7)]


def parse_tuple(text):
    return tuple(int(x) for x in text.split(","))


def _fit_one(station, y, order, seasonal):
    out = fit_params(y, order, seasonal)
    return dict(station_id=station, order=str(order), seasonal=str(seasonal), n_obs=int(y.notna().sum()),
                aic=np.nan if out is None else out[1], bic=np.nan if out is None else out[2])


def select(args):
    dev = load_shared(args.csv)[1]
    train, _ = load_folds(Path(args.folds) / FOLD_FILES[args.scheme])[args.fold]
    rows = dev.iloc[train]
    series = {s: daily_series(g) for s, g in rows.groupby("station_id")}
    rich = {s: y for s, y in series.items() if y.notna().sum() >= args.min_obs}
    stations = sorted(rich)[: args.max_stations] if args.max_stations else sorted(rich)
    grid = SMALL_GRID if args.grid == "small" else ORDER_GRID
    print(f"{args.scheme} fold {args.fold}: {len(series)} training stations, {len(stations)} with >= {args.min_obs} days, "
          f"{len(grid)} orders -> {len(stations) * len(grid)} fits")
    t0 = time.perf_counter()
    jobs = [(s, rich[s], o, (0, 0, 0, 0)) for s in stations for o in grid]
    log = pd.DataFrame(Parallel(n_jobs=args.jobs)(delayed(_fit_one)(*j) for j in jobs))
    log["fold"] = args.fold
    log["scheme"] = args.scheme
    ranked = (log.dropna(subset=["aic"]).groupby("order")
              .agg(stations=("station_id", "nunique"), total_aic=("aic", "sum"), total_bic=("bic", "sum"))
              .reset_index())
    ranked = ranked[ranked["stations"] == ranked["stations"].max()].sort_values("total_aic")
    best = log.dropna(subset=["aic"]).sort_values("aic").groupby("station_id").head(1)
    ranked["stations_where_best"] = ranked["order"].map(best["order"].value_counts()).fillna(0).astype(int)
    top = eval(ranked.iloc[0]["order"])

    seas_jobs = [(s, rich[s], top, sz) for s in stations for sz in SEASONAL_TESTS]
    seas = pd.DataFrame(Parallel(n_jobs=args.jobs)(delayed(_fit_one)(*j) for j in seas_jobs))
    base = log[log["order"] == str(top)].set_index("station_id")[["aic", "bic"]]
    seas_rows = []
    for sz, part in seas.groupby("seasonal"):
        part = part.dropna(subset=["aic"]).set_index("station_id")
        common = base.index.intersection(part.index)
        seas_rows.append(dict(order=str(top), seasonal=sz, stations=len(common),
                              delta_total_aic=float((part.loc[common, "aic"] - base.loc[common, "aic"]).sum()),
                              delta_total_bic=float((part.loc[common, "bic"] - base.loc[common, "bic"]).sum())))
    seas_table = pd.DataFrame(seas_rows)
    seas_table["supports_s7"] = (seas_table["delta_total_aic"] < 0) & (seas_table["delta_total_bic"] < 0)

    config.PARTS.mkdir(parents=True, exist_ok=True)
    log.to_csv(config.PARTS / f"m4_sarima_order_selection_log_{args.scheme}_fold{args.fold}.csv", index=False)
    ranked.to_csv(config.PARTS / f"m4_sarima_top_orders_{args.scheme}_fold{args.fold}.csv", index=False)
    seas_table.to_csv(config.PARTS / f"m4_sarima_seasonal_test_{args.scheme}_fold{args.fold}.csv", index=False)
    print(f"done in {time.perf_counter() - t0:.0f}s")
    print("top 3 shared orders by total AIC:\n", ranked.head(3).to_string(index=False))
    print("seasonal s=7 vs none (negative delta = better with seasonal term):\n", seas_table.to_string(index=False))


def run(args):
    dev = load_shared(args.csv)[1]
    folds = load_folds(Path(args.folds) / FOLD_FILES[args.scheme])
    order = parse_tuple(args.order)
    seasonal = parse_tuple(args.seasonal) if args.seasonal else (0, 0, 0, 0)
    cfg = config_hash(order=order, seasonal=seasonal, trend="c", min_fit_obs=MIN_FIT_OBS)
    model_id = "sarima_" + "".join(map(str, order)) + ("" if not any(seasonal) else "_s" + "".join(map(str, seasonal)))
    result_rows = []
    config.PARTS.mkdir(parents=True, exist_ok=True)
    chosen = range(len(folds)) if args.fold is None else [args.fold]
    for k in chosen:
        train, val = folds[k]
        tr_out, va_out, info = forecast_fold(dev, train, val, order, seasonal)
        tr_out.to_csv(config.PARTS / f"sarima_residuals_{args.scheme}_fold{k}.csv", index=False)
        va_out.to_csv(config.PARTS / f"sarima_val_predictions_{args.scheme}_fold{k}.csv", index=False)
        m = metrics(va_out["pm25"], va_out["sarima_pred"])
        covered = len(va_out) / len(val)
        print(f"{args.scheme} fold {k}: val rows {len(val)} (predicted {covered:.1%}) RMSE {m['RMSE']:.3f} "
              f"MAE {m['MAE']:.3f} R2 {m['R2']:.3f} RMSE>25 {m['RMSE_above_25']:.2f} | "
              f"fit {info['fit_time_sec']:.0f}s, stations fitted {info['stations_fitted']}")
        for name in ("RMSE", "MAE", "R2", "RMSE_above_25"):
            result_rows.append(dict(model_id=model_id, component="sarima", cv_scheme=args.scheme, fold=k,
                                    metric=name, value=m[name], n_samples=m["n_scored"],
                                    fit_time_sec=round(info["fit_time_sec"], 2),
                                    inference_time_sec=round(info["inference_time_sec"], 2),
                                    seed=SEED, config_hash=cfg))
    out = config.PARTS / f"m4_sarima_alone_{args.scheme}.csv"
    pd.DataFrame(result_rows).to_csv(out, index=False)
    print("saved", out)


def ljungbox(args):
    """What is left in the SARIMA residuals (training rows), per station and pooled."""
    from statsmodels.stats.diagnostic import acorr_ljungbox
    rows = []
    for k in range(5):
        path = config.PARTS / f"sarima_residuals_{args.scheme}_fold{k}.csv"
        if not path.exists():
            continue
        res = pd.read_csv(path, parse_dates=["date"]).sort_values(["station_id", "date"])
        p7, p14, tested = [], [], 0
        for _, g in res.groupby("station_id"):
            r = g["residual"].dropna().to_numpy()
            if len(r) >= 40:
                lb = acorr_ljungbox(r, lags=[7, 14], return_df=True)["lb_pvalue"]
                p7.append(lb.iloc[0]); p14.append(lb.iloc[1]); tested += 1
        prev = res.groupby("station_id")["residual"].shift()
        consecutive = res.groupby("station_id")["date"].diff().dt.days.eq(1)
        pair = pd.DataFrame({"r": res["residual"], "p": prev}).where(consecutive).dropna()
        rows.append(dict(scheme=args.scheme, fold=k, stations_tested=tested,
                         share_p_below_0_05_lag7=round(float(np.mean(np.array(p7) < 0.05)), 3),
                         share_p_below_0_05_lag14=round(float(np.mean(np.array(p14) < 0.05)), 3),
                         median_p_lag7=round(float(np.median(p7)), 4),
                         residual_autocorr_lag1_consecutive_days=round(float(pair["r"].corr(pair["p"])), 3)))
    table = pd.DataFrame(rows)
    out = config.PARTS / f"m4_sarima_ljungbox_{args.scheme}.csv"
    table.to_csv(out, index=False)
    print(table.to_string(index=False)); print("saved", out)


def training_size(args):
    """RMSE against training size: 10, 25, 50, 75, 100% of the development pool in time order,
    each scored on the same next temporal block (the last 20% of development rows)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dev = load_shared(args.csv)[1]
    order = parse_tuple(args.order)
    seasonal = parse_tuple(args.seasonal) if args.seasonal else (0, 0, 0, 0)
    sorted_dates = np.sort(dev["date"].to_numpy())
    val_start = pd.Timestamp(sorted_dates[int(0.8 * len(dev))])
    pool = dev[dev["date"] < val_start - pd.Timedelta(days=1)].sort_values("date")      # 1-day gap kept
    val_pos = np.flatnonzero((dev["date"] >= val_start).to_numpy())
    rows = []
    for frac in (0.10, 0.25, 0.50, 0.75, 1.00):
        part = pool.iloc[: max(int(round(frac * len(pool))), 1)]
        cutoff = part["date"].iloc[-1]
        train_pos = np.flatnonzero((dev["date"] <= cutoff).to_numpy())
        _, va, info = forecast_fold(dev, train_pos, val_pos, order, seasonal)
        m = metrics(va["pm25"], va["sarima_pred"])
        rows.append(dict(train_fraction=frac, train_rows=len(train_pos), train_end=cutoff.date(),
                         validation_rows=len(val_pos), RMSE=round(m["RMSE"], 4), MAE=round(m["MAE"], 4),
                         R2=round(m["R2"], 4), fit_time_sec=round(info["fit_time_sec"], 1), seed=SEED))
        print(rows[-1])
    table = pd.DataFrame(rows)
    table["rmse_gain_pct_vs_previous"] = (-table["RMSE"].pct_change() * 100).round(2)
    plateau = table[table["rmse_gain_pct_vs_previous"] < 5]
    table["plateau_reached"] = table["train_fraction"].ge(plateau["train_fraction"].iloc[0]) if len(plateau) else False
    out = config.PARTS / "m4_sarima_training_size.csv"
    table.to_csv(out, index=False)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(table["train_fraction"] * 100, table["RMSE"], marker="o", color="#e45756")
    ax.set_xlabel("Share of the development training pool (%)")
    ax.set_ylabel("RMSE on the next temporal block (ug/m3)")
    ax.set_title("SARIMA: RMSE against training size"); ax.set_xticks([10, 25, 50, 75, 100])
    fig.tight_layout(); fig.savefig(config.FIGURES / "m4_sarima_training_size.png", dpi=150); plt.close(fig)
    print(table.to_string(index=False)); print("saved", out)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("select", "run", "training_size"):
        p = sub.add_parser(name)
        p.add_argument("--csv", required=True)
        p.add_argument("--folds", required=(name != "training_size"), help="folder with the three fold files")
        if name != "training_size":
            p.add_argument("--fold", type=int, default=None)
    s = sub.choices["select"]
    s.add_argument("--scheme", choices=list(FOLD_FILES), default="temporal")
    s.add_argument("--grid", choices=["small", "full"], default="full")
    s.add_argument("--min-obs", type=int, default=100)
    s.add_argument("--max-stations", type=int, default=None)
    s.add_argument("--jobs", type=int, default=-1)
    r = sub.choices["run"]
    r.add_argument("--scheme", choices=list(FOLD_FILES), default="temporal")
    r.add_argument("--order", default="1,0,1")
    r.add_argument("--seasonal", default=None, help="P,D,Q,s  e.g. 1,0,1,7")
    t = sub.choices["training_size"]
    t.add_argument("--order", default="1,0,1")
    t.add_argument("--seasonal", default=None)
    lb = sub.add_parser("ljungbox")
    lb.add_argument("--scheme", choices=list(FOLD_FILES), default="temporal")
    args = parser.parse_args()
    np.random.seed(SEED)
    {"select": select, "run": run, "training_size": training_size, "ljungbox": ljungbox}[args.command](args)


if __name__ == "__main__":
    main()
