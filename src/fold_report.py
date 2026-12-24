"""Results by fold with 95% CIs, and station-level errors in spatial CV (brief 6.4.3).

    python -m src.fold_report

Reads the saved CV predictions (results/<GROUP_CODE>/predictions/<model>_<scheme>.parquet)
and writes, in results/<GROUP_CODE>/:
    fold_metrics_ci.csv   RMSE, MAE and R2 of every model, scheme and fold, with a 95% CI
                          from a day-cluster bootstrap inside the fold (10,000 resamples,
                          seed 42): stations on the same day are not independent, so
                          whole days are resampled, as on the final test.
    station_errors.csv    spatial CV: RMSE, MAE and mean error (bias) of each held-out
                          station, from the fold in which it was held out.
    figures/station_rmse_map_<model>.png   those station RMSEs on a longitude/latitude map.

Nothing is refitted: the numbers come from the same runs as results.csv.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, data

METRICS = ("rmse", "mae", "r2")


def _sums(observed, predicted, groups):
    """Per-group sums from which RMSE, MAE and R2 of any set of groups follow exactly."""
    y, p = np.asarray(observed, float), np.asarray(predicted, float)
    frame = pd.DataFrame({"g": pd.factorize(np.asarray(groups))[0], "n": 1.0, "y": y, "y2": y * y,
                          "se": (y - p) ** 2, "ae": np.abs(y - p)})
    return frame.groupby("g")[["n", "y", "y2", "se", "ae"]].sum().to_numpy()


def _scores(s):
    """s: (..., 5) sums of n, y, y2, se, ae -> rmse, mae, r2 along the last axis."""
    n, y, y2, se, ae = (s[..., i] for i in range(5))
    sst = y2 - y * y / n
    return np.sqrt(se / n), ae / n, 1 - se / sst


def fold_ci(observed, predicted, days, n_boot: int | None = None, seed: int = config.SEED,
            level: float = 0.95) -> dict:
    """Point value and day-cluster bootstrap CI of RMSE, MAE and R2 on one prediction set."""
    sums = _sums(observed, predicted, days)
    point = _scores(sums.sum(axis=0))
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(sums), size=(n_boot or config.N_BOOTSTRAP, len(sums)))
    boot = np.stack(_scores(sums[pick].sum(axis=1)), axis=1)
    a = (1 - level) / 2
    out = {}
    for i, m in enumerate(METRICS):
        col = boot[:, i][np.isfinite(boot[:, i])]
        out[m] = (float(point[i]), float(np.quantile(col, a)), float(np.quantile(col, 1 - a)))
    return out


def load_predictions(dev: pd.DataFrame, folder=None) -> pd.DataFrame:
    folder = folder or config.PREDICTIONS
    frames = [pd.read_parquet(f) for f in sorted(folder.glob("*.parquet")) if not f.stem.endswith("final_test")]
    preds = pd.concat(frames, ignore_index=True)
    keys = dev[["row_id", "date", "station_id", "gee_id", "lat", "lon"]]
    return preds.merge(keys, on="row_id", how="left", validate="many_to_one")


def fold_metrics(preds: pd.DataFrame, n_boot: int | None = None) -> pd.DataFrame:
    rows = []
    for (model, component, scheme, fold), g in preds.groupby(["model_id", "component", "cv_scheme", "fold"]):
        ci = fold_ci(g["observed"], g["predicted"], g["date"], n_boot=n_boot)
        row = dict(model_id=model, component=component, cv_scheme=scheme, fold=int(fold),
                   n_samples=len(g), n_days=g["date"].nunique(), n_stations=g["station_id"].nunique())
        for m, (v, lo, hi) in ci.items():
            row.update({m: v, f"{m}_ci95_low": lo, f"{m}_ci95_high": hi})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["component", "model_id", "cv_scheme", "fold"])


def station_errors(preds: pd.DataFrame) -> pd.DataFrame:
    sp = preds[preds["cv_scheme"] == "spatial"].assign(err=lambda d: d["predicted"] - d["observed"])
    out = (sp.groupby(["model_id", "station_id"])
             .agg(gee_id=("gee_id", "first"), lat=("lat", "first"), lon=("lon", "first"), fold=("fold", "first"),
                  n=("err", "size"), mean_pm25=("observed", "mean"),
                  rmse=("err", lambda e: float(np.sqrt(np.mean(e ** 2)))),
                  mae=("err", lambda e: float(np.mean(np.abs(e)))), bias=("err", "mean"))
             .reset_index())
    return out.sort_values(["model_id", "rmse"], ascending=[True, False])


def plot_station_map(errors: pd.DataFrame, model_id: str, path):
    e = errors[errors["model_id"] == model_id].sort_values("rmse")     # worst drawn last, on top
    fig, ax = plt.subplots(figsize=(8, 5))
    vmax = float(np.quantile(e["rmse"], 0.95))
    sc = ax.scatter(e["lon"], e["lat"], c=e["rmse"], s=20 + 3 * np.sqrt(e["n"]), cmap="viridis_r",
                    vmin=0, vmax=vmax, edgecolor="black", linewidth=0.4)
    middle = e["lon"].mean()
    for k, (_, r) in enumerate(e.nlargest(3, "rmse").iterrows()):
        name = r["station_id"].split(" #")[0].title()
        right = r["lon"] < middle                       # label on the side facing the centre
        ax.annotate(f"{name}: {r['rmse']:.1f}", (r["lon"], r["lat"]), textcoords="offset points",
                    xytext=(25 if right else -25, 30 - 22 * k), ha="left" if right else "right",
                    fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.5),
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
    fig.colorbar(sc, ax=ax, label="RMSE (µg/m³), capped at the 95th percentile", extend="max")
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.set_title(f"{model_id}: RMSE per station, spatial CV (station held out)\n"
                 "marker size = number of days; labels = the 3 largest RMSEs")
    ax.set_aspect(1 / np.cos(np.deg2rad(e["lat"].mean())))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    dev = data.load_dev()
    preds = load_predictions(dev)
    if preds["date"].isna().any():
        raise SystemExit("some predictions do not match a development row")
    out = config.GROUP_RESULTS
    folds = fold_metrics(preds)
    folds.to_csv(out / "fold_metrics_ci.csv", index=False)
    errors = station_errors(preds)
    errors.to_csv(out / "station_errors.csv", index=False)
    config.GROUP_FIGURES.mkdir(parents=True, exist_ok=True)
    for model in errors["model_id"].unique():
        plot_station_map(errors, model, config.GROUP_FIGURES / f"station_rmse_map_{model}.png")
    sp = folds[folds["cv_scheme"] == "spatial"]
    show = sp.assign(rmse_ci=sp.apply(lambda r: f"{r.rmse:.2f} [{r.rmse_ci95_low:.2f}, {r.rmse_ci95_high:.2f}]", axis=1))
    print(show.pivot(index="model_id", columns="fold", values="rmse_ci").to_string())
    print(f"written: fold_metrics_ci.csv ({len(folds)} rows), station_errors.csv, "
          f"{errors['model_id'].nunique()} station maps")


if __name__ == "__main__":
    main()
