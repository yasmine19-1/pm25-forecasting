# SARIMA order choice (Member 4)

- Method: AIC (BIC also reported) on the training rows of each temporal fold; one shared order for all stations, because many stations have few days. Stations with at least 100 training days entered the comparison. Reduced grid: p and q in {0,1,2}, d in {0,1} (18 orders), because of time.
- Result: (2,0,2) with a constant has the lowest total AIC in folds 1 to 4. In fold 0, (1,1,1) wins (16 stations only). No order is best for most stations, so one shared order is a compromise.
- s = 7: the seasonal terms (0,0,1,7), (1,0,0,7) and (1,0,1,7) raised total AIC by 10 to 163 points and total BIC by 115 to 660 points in all 5 folds, so they are rejected. This agrees with Phase 1 (lag-7 correlation median -0.09).
- Top 3 handed to Member 2 for the tuning study: (2,0,2), (1,1,2), (2,0,1). (2,1,1) is tied with (2,0,1).
- Final order used by the hybrid: (1,1,2) with a constant and no seasonal term. Member 2's Optuna search (50 trials, inner splits only) picked it among the three candidates (rank 1, inner RMSE 7.205); see configs/frozen_hybrid.yaml.
- Short stations: stations with fewer than 100 training days use the shared order; stations with fewer than 30 use the median coefficients of the other training stations.
- Limits: d = 2 and p or q = 3 were not tested; the order was chosen on temporal training folds and reused for spatial and random CV; AIC across different d is only approximately comparable. With d = 1 the constant acts as a drift, which can extrapolate badly over long gaps (see the training-size note).
