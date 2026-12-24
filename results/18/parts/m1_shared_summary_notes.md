# Shared dataset checks (Member 1, recommendation steps 1-4)

Development rows only; the test period was not opened.

## 1. Understanding the data
Methods: shape, types, key duplicates, per-station calendar, coordinate ranges.
Results: 31,172 rows x 18 columns; 71 series, 67 station names; 2016-11-25 to 2024-12-31. Full-row duplicates: 0; station/date duplicates: 0. Coordinates out of range: 0; series with more than one coordinate pair: 0. Median daily coverage 49.0%, longest gap 2382 days.
Interpretation: coverage below 100% means the series are irregular.
Decision: keep a daily calendar per station with missing days left empty; no lag across long gaps.

Variables (also in m1_variables.csv):

| variable | meaning | kind | dtype | n_unique |
| --- | --- | --- | --- | --- |
| row_id | Row position (bookkeeping) | categorical | int64 | 31172 |
| date | Observation day | temporal | datetime64[us] | 1863 |
| fold | Temporal fold number | categorical | int64 | 6 |
| set | Shared split label | categorical | str | 2 |
| gee_id | Earth Engine point id | categorical | int64 | 71 |
| lat | Latitude (degrees) | spatial | float64 | 71 |
| lon | Longitude (degrees) | spatial | float64 | 71 |
| temperature_celsius | Air temperature, C | numerical | float64 | 22549 |
| pressure_mb | Pressure, hPa | numerical | float64 | 22549 |
| wind_u | East-west wind component | numerical | float64 | 22539 |
| wind_v | North-south wind component | numerical | float64 | 22553 |
| no2 | Sentinel-5P NO2 column | numerical | float64 | 20564 |
| co | Sentinel-5P CO column | numerical | float64 | 20553 |
| o3 | Sentinel-5P O3 column | numerical | float64 | 20530 |
| aod | Aerosol optical depth | numerical | float64 | 2042 |
| sensor_name | Station name | categorical | str | 67 |
| pm25 | Daily surface PM2.5, ug/m3 (target) | numerical | float64 | 11956 |
| station_id | Station series (name + id) | spatial | str | 71 |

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

### Environmental variables by station and over time
Methods: station medians and monthly medians; robust z-score > 3.5 between stations, and between the same calendar month of different years (at least 3 years).
Results:

| variable | station_median_min | station_median_max | unusual_stations | unusual_months |
| --- | --- | --- | --- | --- |
| pm25 | 2.275 | 18.673839 | ALCANTARILLA #106 | 1 |
| temperature_celsius | 9.731565 | 23.374804 | ALCANTARILLA #106 | 3 |
| pressure_mb | 948.82955 | 1011.975728 | ALBALAT DELS TARONGERS #102; ALGAR DE PALÀNCIA #101; CARRANQUE #93; ELDA-LACY #0; GRANADA - NORTE #63; ONTINYENT #1; PALACIO CONGRESOS #64; VILLENA PARQUE FERIA #2 | 6 |
| wind_u | -1.043331 | 1.499802 | none | 5 |
| wind_v | -1.471691 | 0.893713 | FR02013 #66; Fos Les Carabins #80 | 5 |
| no2 | 6.8e-05 | 0.000119 | none | 2 |
| co | 0.028275 | 0.034513 | ONTINYENT #1; PALACIO CONGRESOS #64 | 4 |
| o3 | 0.133906 | 0.149283 | none | 3 |
| aod | 0.091667 | 0.2105 | MOLINA DE SEGURA #105 | 2 |

Unusual PM2.5 months: 2017-12.
Graphs: m1_distributions.png, m1_by_station.png, m1_monthly_medians.png.
Interpretation: unusual stations or months differ from the rest; this alone does not show that the measurements are wrong.
Decision: keep them, and look at them again in the error analysis.

### Comparison of the outlier methods on PM2.5
Rows flagged by IQR and Isolation Forest: 81; by z-score and Isolation Forest: 23. The z-score flags are all within the IQR flags: yes.
Context of the 149 z-score extremes with other stations observed that day: 63 had at least half of them also high (consistent with a wider episode), 14 had none (isolated, uncertain).
