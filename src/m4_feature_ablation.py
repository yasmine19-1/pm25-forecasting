"""Member 4: feature-family ablation of the frozen hybrid (Part 3, report section 10).

Every variant is the frozen hybrid (configs/frozen_hybrid.yaml) retrained on the shared folds
with ONE input family removed. SARIMA, the folds, the seed and the settings stay the same.

    without_aod           the AOD value of day t
    without_no2_co_o3     NO2, CO, O3 of day t and their three missing indicators
    without_weather       temperature, pressure, wind u and wind v of day t
    without_calendar      sine and cosine of the day of year
    without_past_values   the BiLSTM window (residual, PM2.5 and "observed" flag of the 3 days
                          before t): the window is set to zeros, so the network gets no past values.
                          The SARIMA forecast still uses past PM2.5, because SARIMA is part of the model.

delta RMSE = RMSE without the family - RMSE of the full model, per fold, then mean over the five
folds with a 95% bootstrap interval. Positive = the family helps. Scores are in ug/m3.

    python -m src.m4_feature_ablation                # temporal and spatial folds, seed 42
    python -m src.m4_feature_ablation --max-folds 1  # quick smoke test

The 2025-2026 test period is never read. Writes, in results/<GROUP_CODE>/parts/:
    ablation_m4_features.csv   rows for ablation.csv (same columns)
    m4_ablation_summary.csv    mean, SD, 95% CI and paired difference per variant
    m4_ablation_folds.csv      every fold score
and the figure results/<GROUP_CODE>/figures/m4_feature_ablation.png.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src import config, data, evaluate
from src.hybrid import SarimaBiLSTM
from src.registry import frozen

SCHEMES = ("temporal", "spatial")
PAST = "past_values"
FAMILIES = {                                    # day-t inputs, by name (see SarimaBiLSTM._arrays)
    "aod": lambda n: n == "aod",
    "no2_co_o3": lambda n: n in ("no2", "co", "o3") or n.endswith("_missing"),
    "weather": lambda n: n in ("temperature_celsius", "pressure_mb", "wind_u", "wind_v"),
    "calendar": lambda n: n in ("doy_sin", "doy_cos"),
}
ABLATION_COLUMNS = ["axis", "variant", "reference", "cv_scheme", "rmse_reference", "rmse_variant",
                    "delta_rmse", "ci95_low", "ci95_high"]


def input_names(imputer) -> list[str]:
    """Names of the day-t inputs, in the order of SarimaBiLSTM._arrays."""
    return ["sarima_forecast", *imputer.get_feature_names_out(), "doy_sin", "doy_cos"]


class FamilyAblatedHybrid(SarimaBiLSTM):
    """The frozen hybrid without the input family named in `drop_family`."""

    drop_family = None

    def _arrays(self, X):
        seq, static, sar, obs = super()._arrays(X)
        if self.drop_family is None:
            return seq, static, sar, obs
        if self.drop_family == PAST:
            return np.zeros_like(seq), static, sar, obs
        names = input_names(self.imputer_)
        assert len(names) == static.shape[1], "the hybrid's day-t inputs have changed"
        gone = FAMILIES[self.drop_family]
        keep = [i for i, n in enumerate(names) if not gone(n)]
        assert len(keep) < len(names), f"no input belongs to the family {self.drop_family!r}"
        return seq, static[:, keep], sar, obs


def _variant(family):
    return type(f"Without_{family}", (FamilyAblatedHybrid,), {"drop_family": family})


VARIANTS = {"reference": SarimaBiLSTM,
            **{f"without_{f}": _variant(f) for f in (*FAMILIES, PAST)}}


# --------------------------------------------------------------------------- runs
def run(dev: pd.DataFrame, folds_by_scheme: dict, params: dict, seed: int = config.SEED) -> pd.DataFrame:
    y = dev[config.TARGET]
    rows = []
    for scheme, folds in folds_by_scheme.items():
        for name, cls in VARIANTS.items():
            scores = []
            for k, (train, val) in enumerate(folds):
                evaluate.set_seed(seed)
                model = cls(history=dev, seed=seed, **params)
                t0 = time.perf_counter()
                model.fit(dev.iloc[train], y.iloc[train])
                fit_s = time.perf_counter() - t0
                m = evaluate.metrics(y.iloc[val].to_numpy(), np.asarray(model.predict(dev.iloc[val]), dtype=float))
                scores.append(m["rmse"])
                rows += [dict(variant=name, cv_scheme=scheme, seed=seed, fold=k, metric=metric, value=m[metric],
                              n_train=len(train), n_samples=len(val), fit_time_sec=round(fit_s, 2))
                         for metric in ("rmse", "mae", "r2", "rmse_high")]
            print(f"{scheme:9s} {name:20s} RMSE {np.mean(scores):.3f} ± {np.std(scores, ddof=1) if len(scores) > 1 else 0:.3f}",
                  flush=True)
    return pd.DataFrame(rows)


def summarise(folds: pd.DataFrame, n_boot: int | None = None) -> pd.DataFrame:
    """Mean, SD and 95% bootstrap CI over the folds; delta = variant - reference, paired by fold."""
    out = []
    for (scheme, metric), g in folds.groupby(["cv_scheme", "metric"], sort=False):
        wide = g.pivot(index="fold", columns="variant", values="value").sort_index()
        for name in VARIANTS:
            v = wide[name].to_numpy()
            lo, hi = evaluate.bootstrap_mean_ci(v, n_boot=n_boot)
            row = dict(variant=name, cv_scheme=scheme, metric=metric, n_folds=len(v), mean=v.mean(),
                       sd=v.std(ddof=1) if len(v) > 1 else np.nan, ci95_low=lo, ci95_high=hi)
            if name != "reference":
                d = v - wide["reference"].to_numpy()
                dlo, dhi = evaluate.bootstrap_mean_ci(d, n_boot=n_boot)
                row |= dict(delta_mean=d.mean(), delta_sd=d.std(ddof=1) if len(d) > 1 else np.nan,
                            delta_ci95_low=dlo, delta_ci95_high=dhi, folds_variant_worse=int((d > 0).sum()))
            out.append(row)
    return pd.DataFrame(out)


def ablation_rows(summary: pd.DataFrame) -> pd.DataFrame:
    """The rows for results/<GROUP_CODE>/ablation.csv, in that file's columns."""
    s = summary[summary["metric"] == "rmse"]
    ref = s[s["variant"] == "reference"].set_index("cv_scheme")["mean"]
    rows = [dict(axis="features", variant=r.variant, reference="sarima_bilstm", cv_scheme=r.cv_scheme,
                 rmse_reference=ref[r.cv_scheme], rmse_variant=r.mean, delta_rmse=r.delta_mean,
                 ci95_low=r.delta_ci95_low, ci95_high=r.delta_ci95_high)
            for r in s[s["variant"] != "reference"].itertuples()]
    return pd.DataFrame(rows, columns=ABLATION_COLUMNS)


def check_against_final(folds: pd.DataFrame) -> None:
    """The reference rerun must give the scores already in results.csv (same code, same seed)."""
    path = config.GROUP_RESULTS / "results.csv"
    if not path.exists():
        return
    saved = pd.read_csv(path)
    saved = saved[(saved["model_id"] == "sarima_bilstm") & (saved["metric"] == "rmse")]
    ref = folds[(folds["variant"] == "reference") & (folds["metric"] == "rmse")]
    for scheme, g in ref.groupby("cv_scheme"):
        s = saved[saved["cv_scheme"] == ("standard" if scheme == "random" else scheme)].set_index("fold")["value"]
        diff = (g.set_index("fold")["value"] - s.reindex(g["fold"]).to_numpy()).abs().max()
        print(f"check {scheme}: largest difference to results.csv = {diff:.4f} ug/m3",
              "(ok)" if diff < 0.05 else "(CHECK: the reference does not reproduce the final result)")


def figure(summary: pd.DataFrame, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = summary[(summary["metric"] == "rmse") & (summary["variant"] != "reference")]
    labels = {"without_aod": "AOD", "without_no2_co_o3": "NO2, CO, O3", "without_weather": "Weather",
              "without_calendar": "Calendar", "without_past_values": "Past values\n(BiLSTM window)"}
    order = [v for v in labels if v in set(s["variant"])]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.38
    for j, (scheme, colour) in enumerate((("temporal", "#4c78a8"), ("spatial", "#f58518"))):
        g = s[s["cv_scheme"] == scheme].set_index("variant").reindex(order)
        if g["delta_mean"].isna().all():
            continue
        x = np.arange(len(order)) + (j - 0.5) * width
        err = np.vstack([g["delta_mean"] - g["delta_ci95_low"], g["delta_ci95_high"] - g["delta_mean"]])
        ax.bar(x, g["delta_mean"], width, yerr=err, capsize=3, color=colour, label=f"{scheme} folds")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(np.arange(len(order)), [labels[v] for v in order])
    ax.set_ylabel("ΔRMSE = without the family − full model (µg/m³)")
    ax.set_title("Feature ablation of the frozen hybrid (mean over 5 folds, 95% bootstrap CI)")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=config.SHARED_SCHEMES)
    parser.add_argument("--max-folds", type=int, default=None, help="only the first N folds (smoke test)")
    args = parser.parse_args(argv)

    dev = data.load_dev().reset_index(drop=True)
    folds = {s: data.load_folds(s, dev)[: args.max_folds] for s in args.schemes}
    scores = run(dev, folds, frozen())
    summary = summarise(scores)
    parts = config.GROUP_PARTS
    parts.mkdir(parents=True, exist_ok=True)
    scores.to_csv(parts / "m4_ablation_folds.csv", index=False, encoding="utf-8")
    summary.to_csv(parts / "m4_ablation_summary.csv", index=False, encoding="utf-8")
    rows = ablation_rows(summary)
    rows.to_csv(parts / "ablation_m4_features.csv", index=False, encoding="utf-8")
    figure(summary, config.GROUP_FIGURES / "m4_feature_ablation.png")
    check_against_final(scores)
    print(rows.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
