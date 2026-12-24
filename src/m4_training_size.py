"""Member 4: training-size sensitivity of a registered model (brief 6.4.2).

Trains the model on the first 10, 25, 50, 75 and 100% of the development training pool in
time order, and scores every size on the SAME next temporal block (the last 20% of the
development rows, after a 1-day gap). Plateau: the RMSE gain over the previous size is
below 5% from that size on.

    python -m src.m4_training_size --model sarima_bilstm      # the frozen hybrid (needs torch)
    python -m src.m4_training_size --model sarima             # SARIMA alone (quick)

Writes results/<GROUP_CODE>/parts/m4_training_size_<model>.csv and a figure in
results/<GROUP_CODE>/figures/.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src import config, data, evaluate
from src.registry import MODELS

FRACTIONS = (0.10, 0.25, 0.50, 0.75, 1.00)


def split_blocks(dev: pd.DataFrame, val_share: float = 0.20, gap_days: int = 1):
    dates = dev["date"].reset_index(drop=True)
    val_start = pd.Timestamp(np.sort(dates.to_numpy())[int((1 - val_share) * len(dev))])
    pool = np.flatnonzero((dates < val_start - pd.Timedelta(days=gap_days)).to_numpy())
    pool = pool[np.argsort(dates.iloc[pool].to_numpy(), kind="stable")]       # time order
    val = np.flatnonzero((dates >= val_start).to_numpy())
    return pool, val


def run(model_id: str, fractions=FRACTIONS):
    spec = MODELS[model_id]
    dev = data.load_dev().reset_index(drop=True)
    y = dev[config.TARGET]
    pool, val = split_blocks(dev)
    rows = []
    for frac in fractions:
        part = pool[: max(int(round(frac * len(pool))), 1)]
        cutoff = dev["date"].iloc[part].max()
        train = np.flatnonzero((dev["date"] <= cutoff).to_numpy() & np.isin(np.arange(len(dev)), pool))
        evaluate.set_seed()
        model = spec.make(dev)
        with evaluate.timer() as fit_t:
            model.fit(dev.iloc[train], y.iloc[train])
        with evaluate.timer() as inf_t:
            pred = np.asarray(model.predict(dev.iloc[val]), dtype=float)
        m = evaluate.metrics(y.iloc[val].to_numpy(), pred)
        rows.append(dict(model_id=model_id, component=spec.component, cv_scheme="training_size",
                         train_fraction=frac, train_rows=len(train), train_end=cutoff.date(),
                         validation_rows=len(val), rmse=m["rmse"], mae=m["mae"], r2=m["r2"],
                         rmse_high=m["rmse_high"], fit_time_sec=round(fit_t(), 2),
                         inference_time_sec=round(inf_t(), 2), seed=config.SEED))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()
               if k in ("train_fraction", "train_rows", "rmse", "mae", "r2", "fit_time_sec")}, flush=True)
    table = pd.DataFrame(rows)
    table["rmse_gain_pct_vs_previous"] = (-table["rmse"].pct_change() * 100).round(2)
    small = (table["rmse_gain_pct_vs_previous"] < 5).to_numpy()
    plateau = next((i for i in range(1, len(table)) if small[i:].all()), None)
    table["plateau_from_here"] = [plateau is not None and i >= plateau for i in range(len(table))]
    return table


def save(table: pd.DataFrame, model_id: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    config.GROUP_PARTS.mkdir(parents=True, exist_ok=True)
    config.GROUP_FIGURES.mkdir(parents=True, exist_ok=True)
    out = config.GROUP_PARTS / f"m4_training_size_{model_id}.csv"
    table.to_csv(out, index=False, encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(table["train_fraction"] * 100, table["rmse"], marker="o", color="#e45756")
    ax.set_xlabel("Share of the development training pool (%)")
    ax.set_ylabel("RMSE on the next temporal block (ug/m3)")
    ax.set_title(f"{model_id}: RMSE against training size")
    ax.set_xticks([10, 25, 50, 75, 100])
    fig.tight_layout()
    fig.savefig(config.GROUP_FIGURES / f"m4_training_size_{model_id}.png", dpi=150)
    plt.close(fig)
    print("saved", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="sarima_bilstm", choices=sorted(MODELS))
    args = parser.parse_args()
    table = run(args.model)
    print(table[["train_fraction", "train_rows", "rmse", "mae", "r2", "rmse_gain_pct_vs_previous",
                 "plateau_from_here"]].to_string(index=False))
    save(table, args.model)


if __name__ == "__main__":
    main()
