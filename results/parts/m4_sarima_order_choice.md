# SARIMA order choice (Member 4)

- Method: AIC (BIC also reported) on the training rows of each temporal fold; shared order for stations with at least 100 training days. Reduced grid: p and q in {0,1,2}, d in {0,1} (18 orders), because of time.
- Result: (2,0,2) with a constant has the lowest total AIC in folds 1 to 4. In fold 0, (1,1,1) wins (16 stations only). No order is best for most stations, so one shared order is a compromise.
- Final choice: SARIMA(2,0,2), constant, no seasonal term.
- s = 7: the seasonal terms (0,0,1,7), (1,0,0,7) and (1,0,1,7) raised total AIC by 10 to 163 points and total BIC by 115 to 660 points in all 5 folds, so they are rejected. This agrees with Phase 1 (lag-7 correlation median -0.09).
- Top 3 for the tuning study: (2,0,2), (1,1,2), (2,0,1). (2,1,1) is tied with (2,0,1).
- Short stations: stations with fewer than 100 training days use the shared order; stations with fewer than 30 use the median coefficients of the other training stations.
- Limits: d = 2 and p or q = 3 were not tested; the order was chosen on temporal training folds and reused for spatial and random CV; AIC across different d is only approximately comparable.
