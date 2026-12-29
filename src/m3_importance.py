"""Member 3, Part 3: permutation importance and stability of the important inputs.

Frozen hybrid and BiLSTM alone (configs/frozen_hybrid.yaml, seed 42), shared temporal,
spatial and random folds, development rows only. SARIMA alone and the baselines do
not use the weather and satellite inputs, so they are not included.

    python -m src.m3_importance            # resumes from parts/m3_importance_folds.csv

Importance = increase in validation RMSE (ug/m3) when one input is shuffled
(mean of 10 shuffles). Writes results/18/parts/m3_*.csv, m3_importance_notes.md and
results/18/figures/m3_importance_schemes.png.
"""
from __future__ import annotations

import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from src import config, data, evaluate
from src.m3_inputs_check import input_groups, rmse
from src.registry import MODELS

MODEL_IDS = ("sarima_bilstm", "bilstm")
SCHEMES = ("temporal", "spatial", "standard")
REPEATS = 10
PARTS = config.GROUP_PARTS
FOLDS_FILE = PARTS / "m3_importance_folds.csv"
FLAGS = {"feature_spearman": 0.8, "feature_jaccard_top5": 0.6}


def targets(model, dev, model_id):
    """(input name, array, columns) for every input that the model really receives."""
    out = [(g, "static", c) for g, c in input_groups(model, dev).items() if c]
    if model_id == "bilstm":
        # no SARIMA: the forecast column is constant and both sequence channels hold past PM2.5
        out = [t for t in out if t[0] != "sarima_forecast"]
        return out + [("past_pm25", "seq", [0, 1]), ("past_observed_flag", "seq", [2])]
    return out + [("past_sarima_error", "seq", [0]), ("past_pm25", "seq", [1]),
                  ("past_observed_flag", "seq", [2])]


def one_fold(dev, model_id, train, val):
    evaluate.set_seed()
    model = MODELS[model_id].make(dev)
    model.fit(dev.iloc[train], dev[config.TARGET].iloc[train])
    rows = dev.iloc[val]
    seq, static, sar, _ = model._arrays(rows.assign(date=pd.to_datetime(rows["date"])))
    y = rows[config.TARGET].to_numpy()

    def score(s, t):
        model.net_.eval()
        with torch.no_grad():
            out = model.net_(torch.from_numpy(s), torch.from_numpy(t)).numpy().ravel()
        return rmse(y, np.clip(sar + out * model.res_scale_, 0, None))

    base = score(seq, static)
    # the shortcut above must reproduce the model's own predictions
    assert abs(base - rmse(y, model.predict(rows))) < 0.01, "scoring differs from predict()"
    rng = np.random.default_rng(config.SEED)
    result = []
    for name, kind, cols in targets(model, dev, model_id):
        deltas = []
        for _ in range(REPEATS):
            p = rng.permutation(len(y))
            s, t = seq.copy(), static.copy()
            if kind == "static":
                t[:, cols] = static[p][:, cols]
            else:
                s[:, :, cols] = seq[p][:, :, cols]
            deltas.append(score(s, t) - base)
        result.append({"input": name, "delta_rmse": float(np.mean(deltas)), "base_rmse": base})
    return result


def compute():
    dev = data.load_dev()
    done = pd.read_csv(FOLDS_FILE) if FOLDS_FILE.exists() else pd.DataFrame(
        columns=["model_id", "cv_scheme", "fold", "input", "delta_rmse", "base_rmse"])
    have = set(zip(done["model_id"], done["cv_scheme"], done["fold"].astype(int)))
    for model_id, scheme in itertools.product(MODEL_IDS, SCHEMES):
        for fold, (train, val) in enumerate(data.load_folds(scheme, dev)):
            if (model_id, scheme, fold) in have:
                continue
            new = pd.DataFrame(one_fold(dev, model_id, train, val)).assign(
                model_id=model_id, cv_scheme=scheme, fold=fold)[done.columns]
            done = new if done.empty else pd.concat([done, new], ignore_index=True)
            done.to_csv(FOLDS_FILE, index=False)
            print(model_id, scheme, fold, f"RMSE {new['base_rmse'].iloc[0]:.3f}", flush=True)
    return done


def summarise(folds):
    rng = np.random.default_rng(config.SEED)
    rows = []
    for (m, s, name), g in folds.groupby(["model_id", "cv_scheme", "input"]):
        v = g["delta_rmse"].to_numpy()
        boot = rng.choice(v, (10000, len(v))).mean(axis=1)
        rows.append(dict(model_id=m, method=f"permutation_{s}_cv", input=name, mean=v.mean(),
                         sd=v.std(ddof=1), folds_positive=int((v > 0).sum()),
                         ci95_low=np.percentile(boot, 2.5), ci95_high=np.percentile(boot, 97.5)))
    out = pd.DataFrame(rows)
    out["rank"] = out.groupby(["model_id", "method"])["mean"].rank(ascending=False).astype(int)
    return out.sort_values(["model_id", "method", "rank"])


def agreement(pairs):
    """Mean and minimum Spearman rho and top-k Jaccard over pairs of importance vectors."""
    values = {"feature_spearman": [], "feature_jaccard_top3": [], "feature_jaccard_top5": []}
    for a, b in pairs:
        b = b.reindex(a.index)
        values["feature_spearman"].append(spearmanr(a, b)[0])
        for k in (3, 5):
            x, y = set(a.nlargest(k).index), set(b.nlargest(k).index)
            values[f"feature_jaccard_top{k}"].append(len(x & y) / len(x | y))
    return {name: (float(np.mean(v)), float(np.min(v))) for name, v in values.items()}


def stability(folds):
    rows = []

    def add(comparison, scheme, model, pairs):
        for metric, (mean, low) in agreement(pairs).items():
            rows.append(dict(cv_scheme=scheme, fold=-1, model_id=model, comparison=comparison,
                             metric=metric, value=mean, min_value=low))

    wide = {key: g.pivot(index="input", columns="fold", values="delta_rmse")
            for key, g in folds.groupby(["model_id", "cv_scheme"])}
    for (m, s), t in wide.items():
        add("folds", s, m, [(t[a], t[b]) for a, b in itertools.combinations(t.columns, 2)])
    for m in MODEL_IDS:
        for a, b in itertools.combinations(SCHEMES, 2):
            add("schemes", f"{a}|{b}", m, [(wide[m, a].mean(axis=1), wide[m, b].mean(axis=1))])
    for s in SCHEMES:
        a, b = wide[MODEL_IDS[0], s].mean(axis=1), wide[MODEL_IDS[1], s].mean(axis=1)
        common = a.index.intersection(b.index)
        add("models", s, "|".join(MODEL_IDS), [(a[common], b[common])])
    return pd.DataFrame(rows)


def report(table, stab):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    order = (table.query("model_id == 'sarima_bilstm' and method == 'permutation_temporal_cv'")
             .sort_values("mean")["input"].tolist())
    for ax, m in zip(axes, MODEL_IDS):
        for i, s in enumerate(SCHEMES):
            g = table[(table.model_id == m) & (table.method == f"permutation_{s}_cv")].set_index("input")
            g = g.reindex(order)
            ax.barh(np.arange(len(order)) + (i - 1) * 0.27, g["mean"], 0.27, xerr=g["sd"],
                    label="random" if s == "standard" else s)
        ax.set_yticks(range(len(order)), order)
        ax.set_title("SARIMA-BiLSTM" if m == "sarima_bilstm" else "BiLSTM alone")
        ax.set_xlabel("RMSE increase when shuffled (ug/m3)")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(config.GROUP_FIGURES / "m3_importance_schemes.png", dpi=150)
    plt.close(fig)

    lines = ["# Permutation importance and stability (Member 3, Part 3)", ""]
    for m in MODEL_IDS:
        lines += [f"## Importance, {m} (RMSE increase, ug/m3: mean +/- SD [95% bootstrap CI])", "",
                  "| input | temporal | spatial | random |", "| --- | --- | --- | --- |"]
        g = table[table.model_id == m].set_index(["input", "method"])
        names = table[(table.model_id == m) & (table.method == "permutation_temporal_cv")]["input"]
        for n in names:
            cells = [g.loc[(n, f"permutation_{s}_cv")] for s in SCHEMES]
            lines.append(f"| {n} | " + " | ".join(
                f"{c['mean']:.3f} +/- {c['sd']:.3f} [{c['ci95_low']:.3f}, {c['ci95_high']:.3f}]"
                for c in cells) + " |")
        lines.append("")
    lines += ["## Stability (mean over pairs, minimum in brackets)",
              "References: Spearman 0.8, top-5 Jaccard 0.6.", "",
              "| comparison | scheme | model | Spearman | top-3 Jaccard | top-5 Jaccard |",
              "| --- | --- | --- | --- | --- | --- |"]
    for key, g in stab.groupby(["comparison", "cv_scheme", "model_id"], sort=False):
        g = g.set_index("metric")
        cell = lambda k: f"{g.loc[k, 'value']:.2f} ({g.loc[k, 'min_value']:.2f})"
        lines.append("| " + " | ".join([key[0], key[1].replace("|", " / "), key[2].replace("|", " / "),
                     cell("feature_spearman"), cell("feature_jaccard_top3"), cell("feature_jaccard_top5")]) + " |")
    (PARTS / "m3_importance_notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    folds = compute()
    table, stab = summarise(folds), stability(folds)
    table.to_csv(PARTS / "m3_feature_importance.csv", index=False)
    stab.to_csv(PARTS / "m3_ranking_stability_features.csv", index=False)
    report(table, stab)
    print("done")


if __name__ == "__main__":
    main()
