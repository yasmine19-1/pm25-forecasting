"""Merge every member's part files into the group's result files (brief 7.4, 9.3).

    python -m src.consolidate

Reads   results/<GROUP_CODE>/parts/results_*.csv and experiments_*.csv
Writes  results/<GROUP_CODE>/results.csv        fold-level metrics of every run
        results/<GROUP_CODE>/summary.csv        mean, SD, 95% bootstrap CI, CV per model/scheme/metric
        results/<GROUP_CODE>/optimism_gaps.csv  random K-fold RMSE minus temporal / spatial RMSE
        results/<GROUP_CODE>/experiments.csv    one row per run: versions, seeds, hardware, config hash
"""
from __future__ import annotations

import pandas as pd

from src import config, evaluate


def consolidate(folder=None) -> dict:
    parts = folder or config.GROUP_PARTS
    files = sorted(parts.glob("results_*.csv"))
    if not files:
        raise SystemExit(f"no results_*.csv in {parts}")
    results = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    evaluate.check_results(results)          # also refuses two runs of the same model/scheme/fold
    results = results.sort_values(["component", "model_id", "cv_scheme", "fold", "metric"])
    summary = evaluate.summarize(results)
    gaps = evaluate.optimism_gaps(summary)
    exp_files = sorted(parts.glob("experiments_*.csv"))
    experiments = pd.concat([pd.read_csv(f) for f in exp_files], ignore_index=True) if exp_files else pd.DataFrame()
    if len(experiments):
        experiments["stage"] = experiments.get("stage", pd.Series(index=experiments.index, dtype=object)).fillna("cv")
    out = config.GROUP_RESULTS
    written = {
        "results.csv": results,
        "summary.csv": summary,
        "optimism_gaps.csv": gaps,
        "experiments.csv": experiments,
    }
    for name, frame in written.items():
        frame.to_csv(out / name, index=False, encoding="utf-8")
    return written


def main():
    written = consolidate()
    summary = written["summary.csv"]
    table = summary[summary["metric"] == "rmse"].pivot_table(
        index=["component", "model_id"], columns="cv_scheme", values="mean").round(3)
    print("Mean RMSE (ug/m3) over folds:\n", table.to_string(), sep="")
    print(f"written to {config.GROUP_RESULTS}: {', '.join(written)}")


if __name__ == "__main__":
    main()
