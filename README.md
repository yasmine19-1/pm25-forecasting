# PM2.5 Forecasting - Master 1 mini project (2026-2027)

Daily surface PM2.5 forecasting on the Kaggle "Air Quality - Mediterranean Basin (2016-2026)" dataset.

## Part 2 and Part 3 deliverables (shared dataset)

| What you need | Location |
| --- | --- |
| Technical report, current version (statistical tests, preprocessing ablation, feature ablation, importance stability, local cases and model comparison added) | [PDF](reports/PM25_Part3_Report_Group18.pdf), [Word](reports/PM25_Part3_Report_Group18.docx) |
| Technical report, Part 2 version | [PDF](reports/PM25_Part2_Report_Group18.pdf), [Word](reports/PM25_Part2_Report_Group18.docx) |
| Standard CSV files (brief 9.3) | [results/18/](results/18/): `Exploratory_Data.csv`, `Exploratory_temporal.csv`, `results.csv`, `hyperparameters.csv`, `feature_importance.csv`, `comparisons.csv`, `experiments.csv`, `ablation.csv`, `ranking_stability.csv` |
| Consolidated copies | [results/consolidated/](results/consolidated/) |
| Frozen model settings | [configs/frozen_hybrid.yaml](configs/frozen_hybrid.yaml) |

### Where each file of the course repository template is

| Template file | In this repository |
| --- | --- |
| `src/config.py`, `src/preprocessing.py`, `src/features.py`, `src/splits.py` | Same names |
| `src/models.py` (all models) | [`src/registry.py`](src/registry.py) (hybrid, ablations, baselines), with [`src/hybrid.py`](src/hybrid.py), [`src/sarima.py`](src/sarima.py), [`src/baselines.py`](src/baselines.py) |
| `src/test_evaluation.py` (RMSE, MAE, R², Wilcoxon) | [`src/evaluate.py`](src/evaluate.py) (metrics, bootstrap CIs) and [`src/compare.py`](src/compare.py) (Wilcoxon, Holm, effect sizes) |
| `src/explainability.py` (permutation importance, stability) | [`src/m3_importance.py`](src/m3_importance.py) (permutation importance and its stability), [`src/standard_files.py`](src/standard_files.py) (model-ranking stability), [`src/m2_local_cases.py`](src/m2_local_cases.py) (local cases) |
| `src/ablation.py` | [`src/compare.py`](src/compare.py) (`ablation.csv`), studies in `src/m2_outlier_comparison.py`, `src/m2_ablation.py`, `src/m4_feature_ablation.py`, `src/m3_inputs_check.py`, `src/m4_training_size.py` |
| `scripts/run_eda.py`, `run_training.py`, `run_evaluation.py`, `run_ablation.py` | [`scripts/`](scripts/) (add `--list` to print the commands without running them) |
| `folds/folds_*.json` | [`folds/`](folds/) |
| `results/*.csv` | [`results/18/`](results/18/) (shared dataset; Phase 1 files in `results/`) |
| `figures/robustness_plot.png`, `figures/ablation_barplot.png` | [`figures/`](figures/) |
| `reports/technical_report.pdf` | [`reports/PM25_Part3_Report_Group18.pdf`](reports/PM25_Part3_Report_Group18.pdf) |

## Phase 1 results

| What you need | Current location |
| --- | --- |
| Data description, cleaning and exploratory statistics | [Exploratory_Data.csv](results/Exploratory_Data.csv) |
| Temporal profiles and diagnostics | [Exploratory_temporal.csv](results/Exploratory_temporal.csv) |
| Validation folds | [Temporal](folds/folds_temporal.json), [spatial](folds/folds_spatial.json), [shuffled diagnostic](folds/folds_standard.json) |
| Methodology and clipping comparison | [Methodology](results/phase1_methodology.md), [paired clipping results](results/clipping_comparison.csv) |
| Figures and supporting tables | [Figures](figures/), [intermediate tables](results/parts/) |

## Dataset and setup

Download the [Air Quality - Mediterranean Basin dataset](https://www.kaggle.com/datasets/sarahameziane/air-quality-mediterranean-basin-20162026).
The release license is “Other (specified in description); see the upstream
OpenAQ, Copernicus and NASA terms referenced in the Kaggle dataset description”.
Place `combined_gee_pm25.csv`, `pm25.csv`, and `gee_features_daily.csv` directly
in `data/raw/`. Git ignores the datasets and generated clean data.

The analyses use development dates before the cutoff in `src/config.py`.
The cleaner scans dates to report the reserved periods' counts and date ranges.
It writes the cleaned development dataset to `data/processed/`.

Use CPython 3.14.7, the version recorded in
[the Phase 1 methodology](results/phase1_methodology.md). From the project root
on macOS or Linux:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce Phase 1

```bash
python scripts/run_eda.py
python -m nbconvert --to notebook --execute --output-dir data/processed notebooks/01_eda.ipynb notebooks/02_timeseries.ipynb
```

The launcher runs the audit, cleaning, station checks, EDA, temporal diagnostics,
and consolidation against the shared folds. The notebooks in `notebooks/`
include saved outputs. The command writes re-executed copies to
`data/processed/` for comparison. Pipeline smoke-test timings are printed to stdout.
The methodology records previously observed differences in ExtraTrees scores.

## Part 2: model training and evaluation

Part 2 uses the shared dataset and folds distributed to all groups, so every group is compared on
the same rows. Unpack the Classroom archive `PM25_Shared_Dataset_and_Folds` into
`data/shared/` (git ignores it). `src/data.py` checks the four files against the
sha256 values in `src/config.py` before any run.

```bash
python -m src.data                 # check the shared files and print the fold sizes
python -m src.baselines            # training mean and persistence on the three schemes
python -m src.final_run --model <model_id>          # CV of one registered model
python -m src.consolidate          # merge every part into the group's result files
python -m src.fold_report          # CIs per fold, station errors and maps (spatial CV)
python -m src.m2_ablation          # missing-value indicators and log target, 3 seeds
python -m src.m4_feature_ablation  # hybrid without one input family at a time
python -m src.m3_importance        # permutation importance on the three schemes, stability
python -m src.m2_local_cases       # five station-days, three best models
python -m src.compare              # comparisons.csv, ablation.csv, error_analysis.csv, feature_importance.csv
python -m src.standard_files       # Exploratory_*.csv, ranking_stability.csv, results/consolidated/
python -m src.m4_recommendation    # comparison table of the five models
```

| Module | Role |
| --- | --- |
| `src/data.py` | Loads the shared data (`load_dev`, `load_folds`, `daily_timeline`); the test period is locked |
| `src/evaluate.py` | Metrics, bootstrap CIs, timing, run metadata, the shared results format (`run_cv`, `save_run`) |
| `src/registry.py` | Every model the group evaluates; add new models here |
| `src/final_run.py` | Final CV runs and the one final-test run (`--final-test --unlock final-test`, logged) |
| `src/consolidate.py` | Writes `results.csv`, `summary.csv`, `optimism_gaps.csv`, `experiments.csv` (`stage` = cv or search; search rows hold the total tuning time) |
| `src/compare.py` | Paired comparisons of all ten pairs of models on RMSE and MAE (Wilcoxon, Holm over the ten pairs, rank-biserial, bootstrap and permutation), the ablation table, errors by level and season, importance ranking |
| `src/m2_ablation.py` | Preprocessing ablation of the frozen hybrid; its rows go into `ablation.csv` |
| `src/m2_local_cases.py` | Forecasts of the three best models on five station-days chosen by a fixed rule |
| `src/m4_feature_ablation.py` | Hybrid retrained without one input family at a time; its rows go into `ablation.csv` |
| `src/m4_recommendation.py` | Table comparing the five models on error, time and stability, from the saved results |
| `src/m3_importance.py` | Permutation importance of the hybrid and the BiLSTM alone, and its stability across folds, schemes and models; goes into `feature_importance.csv` and `ranking_stability.csv` |
| `src/standard_files.py` | Exploration files of the shared data, model-ranking and importance stability, copies to `results/consolidated/` |
| `src/fold_report.py` | Writes `fold_metrics_ci.csv` (RMSE, MAE, R² per fold with day-cluster bootstrap CIs) and `station_errors.csv` + `figures/station_rmse_map_<model>.png` (spatial CV) |

Outputs go to `results/<GROUP_CODE>/` (set `GROUP_CODE` in `src/config.py`):
fold-level part files in `parts/`, per-row predictions in `predictions/` for the
Part 3 error analysis, and figures in `figures/`.

### The G23 model: SARIMA-BiLSTM (`src/hybrid.py`)

prediction(t) = SARIMA(t) + BiLSTM(t), clipped at 0.

- **SARIMA** (Member 4's `src/sarima.py`, unchanged): order (1,1,2) with a constant, no
  seasonal term. Member 4's AIC selection gave the top 3 orders (2,0,2), (1,1,2) and
  (2,0,1); tuning picked (1,1,2) (`configs/frozen_hybrid.yaml`). Coefficients estimated per station on the training rows; stations with
  fewer than 30 training days, and held-out stations in spatial CV, get the median
  coefficients of the training stations. Missing days stay empty (Kalman filter).
- **BiLSTM**: learns SARIMA's error on the training rows from the past `window` days
  (error, PM2.5, observed flag) and the inputs of day t (SARIMA forecast, weather,
  Sentinel-5P after the Phase 1 clipping and imputation, day of year). Early stopping on
  the last 10% of training dates.
- **No look-ahead**: the forecast for day t uses PM2.5 from days before t only
  (`tests/test_hybrid.py` changes every value from day t on and checks the forecast stays the same).
- **Spatial CV**: a held-out station is new to the model (no coefficients or weights are
  learned from it), but its own past observations are used as inputs once they exist,
  as for a newly installed sensor. Persistence is scored the same way.
- **Ablations**: `sarima` (SARIMA alone) and `bilstm` (BiLSTM alone, no SARIMA) use the same code.

```bash
python -m src.tune --scheme temporal                     # Optuna, 50 trials, inner splits only
python -m src.final_run --model sarima_bilstm            # also: --model sarima, --model bilstm
python -m src.final_run --model sarima_bilstm --final-test --unlock final-test
```

Tuning (Member 2's `src/tune.py`) scores each trial on an inner split of each temporal
training fold (last 20% of its dates, after a 1-day gap), never on the validation folds.
The chosen settings are frozen in `configs/frozen_hybrid.yaml`.

Training-size sensitivity (Member 4's `src/m4_training_size.py`) trains on the first
10, 25, 50, 75 and 100% of the development training pool in time order and scores every
size on the same last 20% of development dates, after a 1-day gap:

```bash
python -m src.m4_training_size --model sarima_bilstm     # the frozen hybrid (needs torch)
python -m src.m4_training_size --model sarima            # SARIMA alone (quick)
python -m src.m2_outlier_comparison --scheme temporal --params results/parts/m2_hyperparameters_temporal.csv
python -m src.m3_inputs_check                            # parameter count, lagged inputs, permutation importance
```

It writes `results/<GROUP_CODE>/parts/m4_training_size_<model>.csv` and a figure in
`results/<GROUP_CODE>/figures/`.

Metric choices: RMSE is the main metric. MAE and R² are reported on all rows,
RMSE separately on days above 25 µg/m³, and MAPE only on days with PM2.5 ≥ 5 µg/m³,
because the observed values go down to 0.007 µg/m³. Confidence intervals are
percentile bootstraps (10,000 resamples, seed 42): over the five fold scores in
cross-validation, and over whole days on the final test.

## Folder layout

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   ├── .gitkeep
│   ├── raw/                             local inputs
│   └── processed/                       local generated files
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_timeseries.ipynb
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── splits.py
│   └── ...                              existing analysis modules
├── scripts/
│   └── run_eda.py
├── folds/
│   ├── folds_temporal.json
│   ├── folds_spatial.json
│   └── folds_standard.json
├── results/
│   ├── Exploratory_Data.csv
│   ├── Exploratory_temporal.csv
│   └── parts/
├── figures/
│   ├── eda_histogrammes.png
│   ├── correlation_matrix.png
│   └── ...                              other analysis plots
├── reports/.gitkeep
├── presentation/.gitkeep
└── tests/
```

## Shared cross-validation folds

From the repository root, with the cleaned development parquet and retained-station list in place:

```bash
python -m src.folds
python -m src.folds --verify
```

The files are under `folds/`. Each contains five `train` and `val`
position lists, the ordered `[station_id, date]` keys, the development parquet's
SHA-256, and the splitter settings. Positions refer to the original parquet order.
Verification checks the split rules and compares the regenerated JSON byte for byte.

- `folds_temporal.json` uses expanding training windows on a daily calendar. Each date stays together and one calendar day is reserved between training and validation.
- `folds_spatial.json` groups by station ID so all GEE IDs of a station stay together.
- `folds_standard.json` uses shuffled K-fold with seed 42 for diagnostic comparison only.

For Pipeline integration, load the positions before sorting, filtering, or removing
the identity columns. Use the same positions to select predictors and targets.

```python
import pandas as pd
from src import config
from src.folds import load_folds

dev = pd.read_parquet(config.PROCESSED / "clean_dev.parquet")
splits = load_folds(config.FOLDS / "folds_temporal.json", dev)
for train, val in splits:
    train_rows, val_rows = dev.iloc[train], dev.iloc[val]
    # Select scenario-appropriate predictors and fit a fresh Pipeline on train_rows.
```

Select the spatial file for the held-out-station experiment. Feature construction
must preserve row alignment and follow the forecast-time rules in
`results/phase1_methodology.md`. Exclude the target and `config.NON_FEATURE_COLS`
from the model input.

### Fold-local preprocessing

Import `OutlierClipper` from `src.outliers` and `S5PImputer` from
`src.imputation`. Put `("outliers", OutlierClipper())` before
`("impute", S5PImputer())`, followed by the model-specific scaling and
selection steps. Fit the Pipeline on each fold's training predictors and target,
then use the fitted Pipeline on its validation predictors. The imputer uses
training medians and adds one missingness indicator per Sentinel-5P predictor.
If a predictor is entirely missing in training, its missing entries use a fixed
zero placeholder with the indicator set to 1. See the methodology for the
first temporal fold's limitation.

## Phase 1 feature comparisons

The rolling check uses `src.features.rolling_forecast_features` on the development
data before applying the shared temporal indices. It is a Phase 1 diagnostic
under the assumption that each previous day's PM2.5 is available at the next
forecast origin. It can use an earlier validation observation under that
assumption. Actual release times and permission for within-fold updates in
scored evaluation still need confirmation. `build_features(data)` returns
`X, y` for the standalone preview. Both use a sorted station/date index.
Use the row-preserving builders in the examples below with positional folds.

For a comparison with the rolling features, keep the same fold positions and
rows, including rows with no prior-day observation. Compare calendar-only
columns with the full rolling frame, which has a missing-lag indicator. For
same-day or cold-start experiments, omit target-history features. For
preprocessing comparisons, `impute__add_indicator=False` disables the Sentinel-5P
indicators, and `outliers__enabled=False` disables clipping while retaining the
AOD zero-to-missing conversion. To train on log1p PM2.5, wrap the pipeline in
`TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)`
and score predictions in the original units. For same-day feature ablations,
remove AOD, the three Sentinel-5P columns, or the four weather columns from
both training and validation inputs before building the pipeline. If using
`TemporalFeatures`, also remove the ablated source columns from its history
so it cannot regenerate derived features from them.

## Forecast history examples

Run these examples from the repository root after generating the shared folds.
Each example fits preprocessing on the training rows and uses the stored
validation positions.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src import config
from src.features import VARIABLES, TemporalFeatures, rolling_forecast_features
from src.folds import load_folds
from src.pipeline import build_pipeline

dev = pd.read_parquet(config.PROCESSED / "clean_dev.parquet")
y = dev[config.TARGET]
X = dev.drop(columns=config.TARGET)
train, val = load_folds(config.FOLDS / "folds_temporal.json", dev)[0]

# Rolling next-day diagnostic. Assume yesterday's observations are released
# Before today's forecast. Earlier validation dates may supply a prior value.
rolling = rolling_forecast_features(dev)
rolling_predictions = (
    build_pipeline(Ridge())
    .fit(rolling.iloc[train], y.iloc[train])
    .predict(rolling.iloc[val])
)

# Fixed origin at the end of the last observed training day.
# Freeze observed values at that cutoff. Keep validation station/date keys
# And static location metadata so features align with the scored rows.
cutoff = dev["date"].iloc[train].max()
history = dev.iloc[train].loc[lambda rows: rows["date"].le(cutoff)]
fixed_inputs = X.iloc[val].copy()
for column in fixed_inputs.columns.intersection(VARIABLES):
    fixed_inputs[column] = np.nan
fixed = build_pipeline(Ridge(), features=TemporalFeatures(history=history))
fixed_predictions = fixed.fit(X.iloc[train], y.iloc[train]).predict(fixed_inputs)

# Cold start at held-out stations. The same-day inputs must be available at
# Prediction time. Keep only training-station history and disable PM2.5 lags.
train, val = load_folds(config.FOLDS / "folds_spatial.json", dev)[0]
cold = build_pipeline(
    Ridge(),
    features=TemporalFeatures(
        scenario="same_day", use_target_lags=False, history=X.iloc[train],
    ),
)
cold_predictions = cold.fit(X.iloc[train], y.iloc[train]).predict(X.iloc[val])
```

The rolling example is a Phase 1 diagnostic. Actual release times are unverified.
Confirm the within-fold observation policy before using rolling scores for model
selection. In the fixed-origin example, later validation rows contribute no observed
targets or weather/satellite values to history.

## Paired predictor clipping comparison

`python -m src.clipping_check` writes `results/clipping_comparison.csv`.
The two default Ridge fits per fold use the same validation rows. Clipping
thresholds are fitted per training fold. The AOD zero-to-missing rule is shared
by both runs. The table reports unweighted means across each scheme's five folds.

| Scheme | Clipping | RMSE | MAE | R² |
| --- | --- | ---: | ---: | ---: |
| Temporal | On | 9.1867 | 4.8137 | 0.0334 |
| Temporal | Off | 9.1965 | 4.8201 | 0.0306 |
| Spatial | On | 9.7219 | 4.8115 | 0.0518 |
| Spatial | Off | 9.7364 | 4.8162 | 0.0486 |
| Standard | On | 9.9630 | 4.7531 | 0.0464 |
| Standard | Off | 9.9740 | 4.7578 | 0.0442 |

## Design decisions and switches

| Decision | Current default | Implementation | How to switch |
| --- | --- | --- | --- |
| Station retention | All 70 stations. The ≥100-observed-day sensitivity cohort contains 63 stations and 30,963 rows. | [Station eligibility](src/station_eligibility.py#L143), [retention decision](src/thursday_evidence.py#L66) | Needs code change. Rebuild the cohort and its folds in a separate experiment. |
| No prior-day PM2.5 value | Keep all 10,786 rows without a usable lag and flag them with `pm25_lag_1_missing`. | [Rolling features](src/features.py#L230) | Argument for the general transformer (`use_target_lags=False`), or use the calendar-only columns for the rolling diagnostic. A different row policy needs code change. |
| Sentinel-5P column entirely missing in training | Fill missing values with zero. Keep observed validation values and add a missingness indicator. | [Fold-local imputer](src/imputation.py#L47) | Changing the placeholder needs code change. The `add_indicator` argument controls the indicators. |
| Predictor clipping | Enabled. Fit thresholds on each training fold before imputation. | [Outlier clipper](src/outliers.py#L46), [Pipeline](src/pipeline.py#L63) | Argument `clip_outliers=False` or `outliers__enabled=False`. |
| Extreme PM2.5 | Flag 268 values above Q3 + 3×IQR and keep them in development. Episode and data-quality labels are provisional, based on corroboration from nearby stations, adjacent days, AOD and repeated readings. | [Extreme screen](src/m2_eda.py#L378), [Corroboration review](src/m2_review.py#L120) | Changing retention of flagged extremes needs code change. |

Upstream terms referenced for the audit are CC BY 4.0 for applicable OpenAQ
records (check provider terms), open access for Copernicus Sentinel data, and
NASA's Earth science open-data policy. [OpenAQ licenses](https://docs.openaq.org/resources/licenses) ·
[Copernicus Sentinel license](https://cds.climate.copernicus.eu/licences/ec-sentinel) ·
[NASA Earthdata policy](https://www.earthdata.nasa.gov/engage/open-data-services-software).

## Conventions

- `SEED = 42` is defined in `src/config.py`.
- Canonical keys and target are `date`, `station_id`, `lat`, `lon`, and `pm25`.
- The cleaning command is `python -m src.clean`. The `src.preprocessing`
  module exposes the development data reader and fold-local transformers.

## Team

Group 18

- Member 1: Boulouaret Yasmine
- Member 2: Dali Hiba
- Member 3:Ferrah hala roufaida 
- Member 4:chioukh chahrazed
