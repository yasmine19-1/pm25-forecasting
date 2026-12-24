# Shared dataset checks (Member 1, recommendation steps 1-4)

Development rows only; the test period was not opened.

## 1. Understanding the data
Methods: shape, types, key duplicates, per-station calendar, coordinate ranges.
Results: 31,172 rows x 18 columns; 71 series, 67 station names; 2016-11-25 to 2024-12-31. Full-row duplicates: 0; station/date duplicates: 0. Coordinates out of range: 0; series with more than one coordinate pair: 0. Median daily coverage 49.0%, longest gap 2382 days.
Interpretation: coverage below 100% means the series are irregular.
Decision: keep a daily calendar per station with missing days left empty; no lag across long gaps.

## 2. Missing values
Methods: count and percentage per variable, per station, month and season.
Results:

| variable | missing | % |
| --- | ---: | ---: |
| pm25 | 0 | 0.0 |
| temperature_celsius | 0 | 0.0 |
| pressure_mb | 0 | 0.0 |
| wind_u | 0 | 0.0 |
| wind_v | 0 | 0.0 |
| no2 | 2407 | 7.72 |
| co | 2407 | 7.72 |
| o3 | 2448 | 7.85 |
| aod | 0 | 0.0 |

- o3: highest in season SON (8.96%); stations FR03030 #72 (56.18%), FR03006 #70 (47.69%), FR03043 #71 (47.21%)
- no2: highest in season MAM (8.93%); stations FR03030 #72 (55.48%), FR03006 #70 (47.31%), FR03043 #71 (46.47%)
- co: highest in season MAM (8.93%); stations FR03030 #72 (55.48%), FR03006 #70 (47.31%), FR03043 #71 (46.47%)

Interpretation: the percentages differ between stations and seasons (tables and figures), so the gaps should not be assumed to be completely random.
Decision: keep rows and stations; never impute PM2.5; impute predictors with training-fold medians plus a missingness flag for NO2/CO/O3; no forward or backward fill across days.

## 3. Outliers
Methods: IQR (1.5 x), |z| > 3, Isolation Forest (1%, seed 42, 28,724 complete rows).
Results:

| variable | IQR | z-score | both |
| --- | ---: | ---: | ---: |
| pm25 | 1112 | 149 | 149 |
| temperature_celsius | 0 | 2 | 0 |
| pressure_mb | 2239 | 17 | 17 |
| wind_u | 1621 | 196 | 196 |
| wind_v | 1766 | 561 | 561 |
| no2 | 1555 | 537 | 537 |
| co | 347 | 153 | 153 |
| o3 | 1001 | 374 | 374 |
| aod | 822 | 230 | 230 |

PM2.5: IQR 1112, z-score 149; Isolation Forest (multivariate) 288 rows; PM2.5 flagged by all three: 23. Each flagged row, with date, station and the share of other stations also high that day, is in m1_pm25_flagged.csv.
Interpretation: a flag is a statistical signal, not proof of a measurement error; high values shared with other stations are consistent with a real episode, isolated ones remain uncertain.
Decision: delete nothing; PM2.5 is already limited to (0, 500).

## 4. Temporal and spatial consistency
Methods: date order and range checks, PM2.5 by station (robust z-score of station medians > 3.5).
Results: station medians range from 2.28 to 18.67 ug/m3. Unusual stations: ALCANTARILLA #106.
Interpretation: stations differ in level, which makes unseen-station prediction a separate question.
Decision: exclude no station or observation; keep station_id for spatial folds and error analysis only.
