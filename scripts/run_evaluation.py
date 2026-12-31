"""Consolidate the cross-validation results and write the standard result files.

    python scripts/run_evaluation.py                 # a few minutes, nothing is refitted
    python scripts/run_evaluation.py --list          # print the commands only

Writes results.csv, summary.csv, experiments.csv, comparisons.csv (paired tests),
feature_importance.csv, ranking_stability.csv, the exploration files and the copies in
results/consolidated/, from the saved runs. The one-time final test was run with
    python -m src.final_run --model <model> --final-test --unlock final-test
and must not be repeated without a logged reason (--rerun-reason).
"""
from _launch import run

COMMANDS = (
    ("-m", "src.consolidate"),     # results.csv, summary.csv, optimism_gaps.csv, experiments.csv
    ("-m", "src.fold_report"),     # per-fold CIs, station errors and maps
    ("-m", "src.m2_local_cases"),  # five station-days, three best models
    ("-m", "src.compare"),         # comparisons.csv, ablation.csv, error_analysis.csv, feature_importance.csv
    ("-m", "src.standard_files"),  # Exploratory_*.csv, ranking_stability.csv, consolidated copies, figures
    ("-m", "src.m4_recommendation"),  # comparison table of the five models
)

if __name__ == "__main__":
    run(COMMANDS)
