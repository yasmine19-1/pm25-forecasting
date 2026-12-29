# 12. Explainability: global importance and stability

Permutation importance (10 shuffles) was computed for the frozen hybrid and the BiLSTM alone on the validation folds of the temporal, spatial and random schemes (seed 42). SARIMA alone and the baselines do not use the weather and satellite inputs, so they are not included. Table 12 gives the RMSE increase in µg/m³ (mean ± SD over five folds, 95% bootstrap interval).

| Model, input | Temporal | Spatial | Random |
|------------|---------|---------|---------|
| Hybrid: sarima_forecast | 0.73 ± 0.80 [0.13, 1.34] | 0.52 ± 0.12 [0.42, 0.62] | 0.97 ± 0.62 [0.48, 1.49] |
| Hybrid: aod | 0.08 ± 0.03 [0.05, 0.10] | 0.13 ± 0.07 [0.08, 0.18] | 0.10 ± 0.03 [0.08, 0.13] |
| Hybrid: temperature | 0.05 ± 0.03 [0.03, 0.08] | 0.03 ± 0.02 [0.02, 0.04] | 0.05 ± 0.01 [0.04, 0.06] |
| Hybrid: no2 | 0.04 ± 0.04 [0.02, 0.08] | 0.05 ± 0.02 [0.03, 0.07] | 0.04 ± 0.03 [0.03, 0.07] |
| Hybrid: past_pm25 | 0.04 ± 0.02 [0.02, 0.06] | 0.06 ± 0.05 [0.02, 0.10] | 0.18 ± 0.11 [0.11, 0.28] |
| BiLSTM: past_pm25 | 1.69 ± 0.46 [1.36, 2.10] | 1.96 ± 0.49 [1.60, 2.37] | 2.05 ± 0.59 [1.67, 2.56] |
| BiLSTM: past_observed_flag | 0.11 ± 0.10 [0.04, 0.19] | 0.18 ± 0.13 [0.10, 0.28] | 0.16 ± 0.09 [0.10, 0.24] |
| BiLSTM: aod | 0.08 ± 0.05 [0.04, 0.12] | 0.13 ± 0.05 [0.09, 0.17] | 0.12 ± 0.06 [0.08, 0.17] |
| BiLSTM: no2 | 0.08 ± 0.05 [0.04, 0.12] | 0.06 ± 0.02 [0.04, 0.08] | 0.06 ± 0.02 [0.04, 0.07] |

: Table 12. Permutation importance of the main inputs (full list: feature_importance.csv).

The hybrid relies most on the SARIMA forecast, and the BiLSTM alone on past PM2.5. This fits the design: in the hybrid, much of the information from past PM2.5 already enters through SARIMA. AOD is the most important satellite or weather input of the hybrid in all three schemes. CO contributes almost nothing.

**Stability.** Between schemes, the full rankings agree for the BiLSTM (Spearman 0.90–1.00; top-5 Jaccard 0.67–1.00). For the hybrid, Spearman is 0.88 (temporal/spatial), 0.71 (temporal/random) and 0.80 (spatial/random), and the top-5 overlap is 0.67, 0.67 and 0.43. Between folds, the temporal scheme is unstable (mean Spearman 0.50 for the hybrid and 0.55 for the BiLSTM; top-5 Jaccard 0.42 and 0.57), and so is the spatial scheme for the hybrid (0.66 and 0.55). Between the two models, Spearman is only 0.61–0.63, and the top-5 overlap is below 0.60 on spatial and random folds (0.43). Likely reasons for the values below the references are that many inputs have small, similar importances, so their ranks swap easily; temporal folds differ in period and training size; and SARIMA changes what is left for the hybrid network to use. These reasons were not tested separately. Only the dominant input is a robust finding; the order of the weaker inputs should not be over-interpreted, and permutation importance does not show causal effects.

Models were refitted for this analysis: 28 of the 30 fold RMSEs are within 0.05 µg/m³ of the saved results, and two random folds differ by 0.27 and 0.68 µg/m³.
