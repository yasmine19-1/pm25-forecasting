# Phase 2 split proposal (draft, to agree with the team)

Model of the group: G23 SARIMA-BiLSTM. Deadline: 12 Dec 2026.

| Member | Phase 2 part |
|---|---|
| 1 (Yasmine) | Evaluation harness: run G23 on temporal, spatial and diagnostic folds, results.csv, experiments.csv, runtimes, bootstrap CIs, consolidation |
| 2 (Hiba) | Preprocessing ablations (`src/m2_ablation.py`, ablation.csv), then the PM2.5 error analysis (by level, season, station) |
| 3 (Hala) | The hybrid model: SARIMA stage, BiLSTM on its residuals, sequence builder that never crosses a multi-day gap |
| 4 (Shahrazed) | SARIMA order and seasonal-period diagnostics (is s = 7 justified?), Optuna-TPE search (50 trials, seed 42), top-3 and robustness, hyperparameters.csv |

Note: the brief (section 8.1) runs ablations on reference models (ElasticNet, SVR-RBF, XGBoost,
SARIMAX, LSTM, CNN-LSTM, Stacking), not on G23. `m2_ablation.py` takes any estimator factory.
