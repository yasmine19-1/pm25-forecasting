# Member 4, Part 3: short version for the report (about half a page of text plus the table)

## 10. Features

We retrained the frozen hybrid without one input family at a time (AOD; NO₂, CO and O₃ with their missing indicators; weather; calendar; the BiLSTM's window of past values), keeping SARIMA(1,1,2), the shared folds and seed 42. ΔRMSE (µg/m³) is the RMSE without the family minus the RMSE of the full model, averaged over the five folds with a 95% bootstrap interval; positive means the family helps. On the temporal folds only AOD (+0.13 [0.03, 0.31]) and weather (+0.15 [0.01, 0.32]) have an interval that excludes 0; calendar (+0.15) and past values (+0.09) help on average but are not shown to matter. NO₂, CO and O₃ can be removed without loss (-0.03 temporal, -0.01 spatial). On the spatial folds no family clearly matters (|Δ| ≤ 0.05). No family is essential: the largest loss is 0.15 µg/m³, 1.6% of the full model's RMSE of 9.33. The SARIMA forecast carries most of the signal: shuffling it raises the RMSE by 0.5 to 1.1 µg/m³ (Member 3's permutation importance).

## 13. Comparison of the five models

| Model | RMSE temporal | RMSE spatial | RMSE random | 2025-26 test | Fit time per fold | Prediction time per 1000 rows | Folds ranked 1st (of 15) |
|---|---|---|---|---|---|---|---|
| SARIMA-BiLSTM | 9.33 ± 3.74 | 8.96 ± 2.37 | 9.03 ± 2.33 | 5.45 | 10.1 s | 23.8 ms | 8 |
| BiLSTM alone | 9.18 ± 3.32 | 9.03 ± 2.19 | 9.09 ± 2.12 | 5.27 | 10.6 s | 6.9 ms | 7 |
| SARIMA alone | 10.06 ± 4.37 | 9.37 ± 2.41 | 9.77 ± 2.44 | 6.88 | 1.6 s | 96.7 ms | 0 |
| Persistence | 10.66 ± 4.49 | 10.59 ± 2.81 | 10.63 ± 2.59 | 6.21 | 0.0 s | 0.2 ms | 0 |
| Training mean | 10.31 ± 2.91 | 10.23 ± 1.92 | 10.19 ± 2.06 | 6.92 | 0.0 s | 0.0 ms | 0 |

*RMSE in µg/m³, mean ± SD over five folds.*

The hybrid and the BiLSTM alone are the best two and cannot be told apart in cross-validation (paired differences within ±0.15 µg/m³, intervals contain 0); on the 2025-26 test the BiLSTM alone is better by 0.18 µg/m³ [0.05, 0.32]. Random CV is slightly optimistic compared with temporal CV (0.02 to 0.30 µg/m³). All models miss extreme days (RMSE about 52 µg/m³ above 25). The ranking of the important inputs reaches the reference (Spearman 0.8) only on the random folds; the BiLSTM alone is steadier across schemes (Spearman 0.89 to 0.98) than the hybrid (0.76 to 0.89).

## 15. Recommendation

Use the BiLSTM alone by default: it is as accurate as the hybrid in cross-validation, better on the final test, simpler (no per-station SARIMA), faster to predict, has the steadier explanation, and avoids the drift fragility of SARIMA(1,1,2) on short training windows. Keep the hybrid when a per-station statistical baseline is wanted or for new stations, where it is marginally ahead. No model should be used alone to warn about episodes above 50 µg/m³.
