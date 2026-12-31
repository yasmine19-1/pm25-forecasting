"""Ablation and robustness studies of the SARIMA-BiLSTM hybrid, then ablation.csv.

    python scripts/run_ablation.py          # about 1 h on a laptop CPU
    python scripts/run_ablation.py --list   # print the commands only

Components (SARIMA only, BiLSTM only), outlier treatment, preprocessing, lagged predictors,
permutation importance and training-set size; src.compare gathers them in ablation.csv.
"""
from _launch import run

COMMANDS = (
    ("-m", "src.final_run", "--model", "sarima"),           # remove the BiLSTM
    ("-m", "src.final_run", "--model", "bilstm"),           # remove SARIMA
    ("-m", "src.m2_outlier_comparison", "--scheme", "temporal",
     "--params", "results/parts/m2_hyperparameters_temporal.csv"),
    ("-m", "src.m3_inputs_check"),                          # lagged predictors, importance
    ("-m", "src.m4_training_size", "--model", "sarima_bilstm"),
    ("-m", "src.m4_training_size", "--model", "sarima"),
    ("-m", "src.m2_ablation"),                              # missing-value indicators, log target
    ("-m", "src.m4_feature_ablation"),                      # one input family removed at a time
    ("-m", "src.m3_importance"),                            # importance on the three schemes, stability
    ("-m", "src.compare"),                                  # ablation.csv
)

if __name__ == "__main__":
    run(COMMANDS)
