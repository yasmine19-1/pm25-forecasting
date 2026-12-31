"""Member 4: one table that compares the five models, for the final recommendation (report 13 and 15).

Reads only saved results in results/<GROUP_CODE>/ (summary.csv, results.csv, optimism_gaps.csv,
ranking_stability.csv, experiments.csv). Nothing is retrained and the test period is not run again;
the final-test column comes from the saved final_test rows.

    python -m src.m4_recommendation

Writes results/<GROUP_CODE>/parts/m4_recommendation_table.csv (and prints it).
Input stability (do the important features stay the same?) comes from Member 3's
feature rows in ranking_stability.csv / feature_importance.csv; if they are present they are
added as extra columns by --feature-stability.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src import config

ORDER = ["sarima_bilstm", "bilstm", "sarima", "persistence", "training_mean"]


def pm(mean, sd, digits=2):
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def build(results_dir=None) -> pd.DataFrame:
    root = results_dir or config.GROUP_RESULTS
    summary = pd.read_csv(root / "summary.csv")
    results = pd.read_csv(root / "results.csv")
    gaps = pd.read_csv(root / "optimism_gaps.csv").set_index("model_id")
    ranks = pd.read_csv(root / "ranking_stability.csv")
    exps = pd.read_csv(root / "experiments.csv")

    def s(model, scheme, metric, col):
        row = summary[(summary.model_id == model) & (summary.cv_scheme == scheme) & (summary.metric == metric)]
        return float(row[col].iloc[0])

    rk = ranks[(ranks.metric == "rank_rmse") & (ranks.cv_scheme != "final_test")]
    final = results[(results.cv_scheme == "final_test") & (results.metric == "rmse")].set_index("model_id")["value"]
    fit = results[(results.metric == "rmse") & (results.cv_scheme != "final_test")]
    size = exps[exps.notes.notna() | exps.model_size_bytes.notna()].groupby("model_id")["model_size_bytes"].median()

    rows = []
    for m in ORDER:
        mine = rk[rk.model_id == m]["value"]
        f = fit[fit.model_id == m]
        rows.append({
            "model": m,
            "RMSE temporal": pm(s(m, "temporal", "rmse", "mean"), s(m, "temporal", "rmse", "sd")),
            "RMSE spatial": pm(s(m, "spatial", "rmse", "mean"), s(m, "spatial", "rmse", "sd")),
            "RMSE random": pm(s(m, "standard", "rmse", "mean"), s(m, "standard", "rmse", "sd")),
            "MAE temporal": pm(s(m, "temporal", "mae", "mean"), s(m, "temporal", "mae", "sd")),
            "RMSE days>25 temporal": pm(s(m, "temporal", "rmse_high", "mean"), s(m, "temporal", "rmse_high", "sd"), 1),
            "RMSE 2025-26 test (saved)": round(float(final[m]), 2),
            "optimism gap random-temporal": round(float(gaps.loc[m, "gap_standard_minus_temporal"]), 2),
            "optimism gap random-spatial": round(float(gaps.loc[m, "gap_standard_minus_spatial"]), 2),
            "fit time per fold (s)": round(float(f["fit_time_sec"].mean()), 2),
            "prediction time per fold (s)": round(float(f["inference_time_sec"].mean()), 3),
            "prediction time per 1000 rows (ms)": round(float((f["inference_time_sec"] / f["n_samples"]).mean() * 1e6), 1),
            "model size (KB)": round(float(size.get(m, np.nan)) / 1024, 1),
            "RMSE variation across folds (CV, temporal)": round(s(m, "temporal", "rmse", "cv_coef"), 3),
            "folds ranked 1st (of 15)": int((mine == 1).sum()),
            "mean rank (15 folds)": round(float(mine.mean()), 2),
        })
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    table = build()
    config.GROUP_PARTS.mkdir(parents=True, exist_ok=True)
    out = config.GROUP_PARTS / "m4_recommendation_table.csv"
    table.to_csv(out, index=False, encoding="utf-8")
    print(table.T.to_string(header=False))
    print("saved", out)


if __name__ == "__main__":
    main()
