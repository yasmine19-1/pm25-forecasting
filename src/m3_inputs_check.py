"""Member 3: BiLSTM parameter count, weather/satellite lags and usefulness of each input.

The frozen hybrid (src/hybrid.py, configs/frozen_hybrid.yaml) is not changed.

1. Lags: frozen model vs the same model with t-1..t-window values of the weather and
   satellite variables, on INNER splits of the temporal training folds (as in tuning),
   three seeds. Validation folds and the test period are not used for this choice.
2. Usefulness: permutation importance on the temporal validation folds (explanation
   only, nothing is selected from it).
3. Parameter count of the fitted network.

    python -m src.m3_inputs_check
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from src import config, data
from src.hybrid import EXOG, SarimaBiLSTM
from src.tune import inner_split

SEEDS = (42, 43, 44)
REPEATS = 10
THRESHOLD = 5.0        # % RMSE gain needed to reopen the frozen model (our choice, fixed before running)
KEYS = ("order", "window", "hidden_size", "num_layers", "dropout", "learning_rate",
        "batch_size", "max_epochs", "patience", "early_stopping_fraction")


class LaggedHybrid(SarimaBiLSTM):
    """The same hybrid with past weather/satellite values added to the day-t inputs."""

    def _arrays(self, X):
        seq, static, sar, obs = super()._arrays(X)
        stations = X["station_id"].to_numpy()
        dates = pd.DatetimeIndex(X["date"])
        extra = []
        for k in range(1, self.window + 1):     # exact calendar days: never jumps over a gap
            keys = pd.MultiIndex.from_arrays([stations, dates - pd.Timedelta(days=k)])
            lag = self.timeline_.exog.reindex(keys)
            lag = self.imputer_.transform(self.clipper_.transform(lag)).to_numpy(dtype=float)
            extra.append(((lag - self.ex_mean_) / self.ex_scale_).astype(np.float32))
        return seq, np.hstack([static, *extra]), sar, obs


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def fit(cls, dev, rows, params, seed):
    model = cls(history=dev, seed=seed, **params)
    return model.fit(dev.iloc[rows], dev[config.TARGET].iloc[rows])


def compare_lags(dev, splits, params, seeds):
    out = []
    for fold, (train, _) in enumerate(splits):
        tr, va = inner_split(dev, train, frac=0.2, gap_days=1)
        for seed in seeds:
            for name, cls in (("frozen", SarimaBiLSTM), ("with_lags", LaggedHybrid)):
                model = fit(cls, dev, tr, params, seed)
                out.append({"fold": fold, "seed": seed, "variant": name,
                            "inner_rmse": rmse(dev[config.TARGET].iloc[va], model.predict(dev.iloc[va]))})
                print(f"lags: fold {fold} seed {seed} {name} {out[-1]['inner_rmse']:.4f}", flush=True)
    return pd.DataFrame(out)


def input_groups(model, dev):
    """Columns of the day-t input vector that belong to each input."""
    ex = model.timeline_.exog.iloc[:5]
    names = list(model.imputer_.transform(model.clipper_.transform(ex)).columns)
    columns = ["sarima_forecast", *names, "doy_sin", "doy_cos"]
    groups = {"sarima_forecast": [0], "day_of_year": [len(columns) - 2, len(columns) - 1]}
    for v in EXOG:          # a variable together with its missing-value flag
        groups[v] = [i for i, c in enumerate(columns) if v in c.split("_") or c == v or c.startswith(v + "_")]
    return groups


def importance(dev, splits, params, repeats):
    out, counts = [], {}
    for fold, (train, val) in enumerate(splits):
        model = fit(SarimaBiLSTM, dev, train, params, config.SEED)
        counts = {"bilstm_layer": sum(p.numel() for p in model.net_.lstm.parameters()),
                  "dense_head": sum(p.numel() for p in model.net_.head.parameters()),
                  "total": sum(p.numel() for p in model.net_.parameters())}
        rows = dev.iloc[val]
        seq, static, sar, _ = model._arrays(rows.assign(date=pd.to_datetime(rows["date"])))
        y = rows[config.TARGET].to_numpy()

        def score(s, t):
            model.net_.eval()
            with torch.no_grad():
                res = model.net_(torch.from_numpy(s), torch.from_numpy(t)).numpy().ravel()
            return rmse(y, np.clip(sar + res * model.res_scale_, 0, None))

        base = score(seq, static)
        rng = np.random.default_rng(config.SEED)
        targets = [(g, "static", c) for g, c in input_groups(model, dev).items() if c]
        targets += [(f"past_{n}", "seq", i) for i, n in enumerate(("sarima_error", "pm25", "observed_flag"))]
        for name, kind, cols in targets:
            deltas = []
            for _ in range(repeats):
                p = rng.permutation(len(y))
                s, t = seq.copy(), static.copy()
                if kind == "static":
                    # the SARIMA value inside the network is shuffled; the added forecast stays
                    t[:, cols] = static[p][:, cols]
                else:
                    s[:, :, cols] = seq[p][:, :, cols]
                deltas.append(score(s, t) - base)
            out.append({"fold": fold, "input": name, "delta_rmse": float(np.mean(deltas))})
        print(f"importance: fold {fold} done", flush=True)
    return pd.DataFrame(out), counts


def run(dev, splits, params, parts, figures, seeds=SEEDS, repeats=REPEATS):
    parts.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    lags = compare_lags(dev, splits, params, seeds)
    imp, counts = importance(dev, splits, params, repeats)
    lags.to_csv(parts / "m3_inputs_lags.csv", index=False)
    imp.to_csv(parts / "m3_inputs_importance.csv", index=False)
    pd.DataFrame([counts]).to_csv(parts / "m3_inputs_parameters.csv", index=False)

    per_fold = lags.groupby(["fold", "variant"])["inner_rmse"].mean().unstack()
    mean = per_fold.mean()
    gain = 100 * (mean["frozen"] - mean["with_lags"]) / mean["frozen"]
    better = int((per_fold["with_lags"] < per_fold["frozen"]).sum())
    summary = imp.groupby("input")["delta_rmse"].agg(["mean", "std"]).sort_values("mean", ascending=False)
    positive = imp.assign(up=imp["delta_rmse"] > 0).groupby("input")["up"].sum()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(summary.index[::-1], summary["mean"][::-1], xerr=summary["std"][::-1])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("RMSE increase when shuffled (ug/m3), mean and sd over 5 folds")
    fig.tight_layout()
    fig.savefig(figures / "m3_inputs_importance.png", dpi=150)
    plt.close(fig)

    decision = ("keep the frozen inputs: the gain from lags is below the threshold." if gain < THRESHOLD else
                "the lags pass the threshold; the team must decide on retuning. The final test has already "
                "been run, so any change has to be reported as made after it.")
    lines = [
        "# SARIMA-BiLSTM inputs and size (Member 3)", "",
        "## Parameter count",
        f"Trainable parameters: {counts['total']:,} (BiLSTM layer {counts['bilstm_layer']:,}, "
        f"dense layers {counts['dense_head']:,}). SARIMA coefficients are estimated separately per station.",
        "", "## Weather and satellite lags",
        f"Method: frozen model against the same model with t-1 to t-{params['window']} weather and satellite "
        f"values, inner splits of the temporal training folds, seeds {', '.join(map(str, seeds))}.",
        "Results:", "", "| fold | frozen RMSE | with lags RMSE |", "| --- | ---: | ---: |",
        *[f"| {f} | {r['frozen']:.4f} | {r['with_lags']:.4f} |" for f, r in per_fold.iterrows()],
        "", f"Mean: {mean['frozen']:.4f} without, {mean['with_lags']:.4f} with; gain {gain:.2f}%, "
        f"better in {better} of {len(per_fold)} folds.",
        f"Decision (threshold {THRESHOLD}%): {decision}",
        "", "## Usefulness of each input",
        f"Method: permutation importance on the temporal validation folds, {repeats} shuffles.",
        "Results:", "", "| input | mean RMSE increase | sd | folds above 0 |", "| --- | ---: | ---: | ---: |",
        *[f"| {n} | {r['mean']:.4f} | {r['std']:.4f} | {positive[n]} |" for n, r in summary.iterrows()],
        "", "Interpretation: a larger increase means the network relies more on that input. Values near or "
        "below zero show no measured benefit on these folds. Correlated inputs can share importance, "
        "and this is not evidence of a causal effect.",
        "Limit: sarima_forecast here is only its use as a network input; the SARIMA term of the sum is kept.",
    ]
    (parts / "m3_inputs_notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


if __name__ == "__main__":
    frozen = yaml.safe_load((config.ROOT / "configs" / "frozen_hybrid.yaml").read_text(encoding="utf-8"))
    params = {k: frozen[k] for k in KEYS}
    dev = data.load_dev()
    print("\n".join(run(dev, data.load_folds("temporal", dev), params,
                        config.GROUP_PARTS, config.GROUP_FIGURES)))
