# SARIMA-BiLSTM inputs and size (Member 3)

## Parameter count
Trainable parameters: 171,009 (BiLSTM layer 136,192, dense layers 34,817). SARIMA coefficients are estimated separately per station.

## Weather and satellite lags
Method: frozen model against the same model with t-1 to t-3 weather and satellite values, inner splits of the temporal training folds, seeds 42, 43, 44.
Results:

| fold | frozen RMSE | with lags RMSE |
| --- | ---: | ---: |
| 0 | 4.9704 | 5.0182 |
| 1 | 2.9002 | 3.0414 |
| 2 | 11.9958 | 12.6655 |
| 3 | 11.5522 | 11.4219 |
| 4 | 5.3033 | 5.3433 |

Mean: 7.3444 without, 7.4980 with; gain -2.09%, better in 1 of 5 folds.
Decision (threshold 5.0%): keep the frozen inputs: the gain from lags is below the threshold.

## Usefulness of each input
Method: permutation importance on the temporal validation folds, 10 shuffles.
Results:

| input | mean RMSE increase | sd | folds above 0 |
| --- | ---: | ---: | ---: |
| sarima_forecast | 0.7385 | 0.8009 | 5 |
| aod | 0.0816 | 0.0356 | 5 |
| temperature_celsius | 0.0475 | 0.0349 | 5 |
| no2 | 0.0444 | 0.0435 | 5 |
| past_pm25 | 0.0371 | 0.0239 | 5 |
| wind_u | 0.0303 | 0.0184 | 5 |
| o3 | 0.0215 | 0.0317 | 3 |
| past_observed_flag | 0.0140 | 0.0254 | 3 |
| wind_v | 0.0109 | 0.0214 | 3 |
| day_of_year | 0.0106 | 0.0077 | 5 |
| past_sarima_error | 0.0025 | 0.0305 | 3 |
| pressure_mb | 0.0012 | 0.0049 | 4 |
| co | -0.0057 | 0.0036 | 0 |

Interpretation: a larger increase means the network relies more on that input. Values near or below zero show no measured benefit on these folds. Correlated inputs can share importance, and this is not evidence of a causal effect.
Limit: sarima_forecast here is only its use as a network input; the SARIMA term of the sum is kept.
