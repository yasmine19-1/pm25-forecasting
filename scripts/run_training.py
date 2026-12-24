"""Hyperparameter search and cross-validation of every model (shared dataset and folds).

    python scripts/run_training.py          # about 1.5 h on a laptop CPU
    python scripts/run_training.py --list   # print the commands only

The search runs on inner splits of the temporal training folds only; the selected settings
are frozen in configs/frozen_hybrid.yaml. The final test is not run here (see
run_evaluation.py --final-test): it is opened once per model and every access is logged.
"""
from _launch import run

COMMANDS = (
    ("-m", "src.data"),                                   # check the shared files (sha256)
    ("-m", "src.tune", "--scheme", "temporal"),           # Optuna TPE, 50 trials, seed 42
    ("-m", "src.baselines"),                              # training mean and persistence
    ("-m", "src.final_run", "--model", "sarima_bilstm"),  # frozen hybrid, three CV schemes
)

if __name__ == "__main__":
    run(COMMANDS)
