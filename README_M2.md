# Descriptive EDA, missingness, outliers

Brief sections §5.1, §5.3.1, §5.3.3. Seed 42; every output comes from a script.

## Files

| File | What it does | Due |
|---|---|---|
| `src/m2_config.py` | seed, paths, group folder 19 (separate file so it never overwrites the team config) | — |
| `src/m2_eda.py` | descriptive stats, figures, target analysis, missingness, outlier inspection | Thu 18:00 |
| `src/imputation.py` | `S5PImputer`: median + one indicator per S5P column, fitted on the training fold | Fri 12:00 |
| `src/outliers.py` | `OutlierClipper`: Q1−3×IQR / Q3+3×IQR clipping learned on the training fold, `enabled` switch, AOD = 0 → NaN | Fri 12:00 |
| `src/m2_s5p_stability.py` | NO₂/CO/O₃ correlation stability across training folds (KNN gate) | Fri 18:00 |
| `tests/test_m2_transformers.py` | 7 tests: train-only fit, no forward-fill, switch, no row dropped, works in a Pipeline | — |

## Run

```bash
python src/m2_eda.py            # -> results/parts/m2_eda.csv, m2_notes.md, figures/m2_*.png
python src/m2_s5p_stability.py  # rerun once you generate folds_temporal.json
pytest tests/
```

Expects the clean development dataset at `data/processed/clean_dev.parquet`.
Install the pinned dependencies from `requirements.txt`. See the shared methodology at `results/phase1_methodology.md` for the imputation decision and limitations.

## Pipeline integration

```python
from src.outliers import OutlierClipper
from src.imputation import S5PImputer

Pipeline([
    ("outliers", OutlierClipper()),   # first: turns AOD == 0 into NaN
    ("impute",   S5PImputer()),       # then fills NaN + adds no2_missing, co_missing, o3_missing
    # features / scaler / selector / model ...
])
```

Both steps take and return DataFrames with column names. With-vs-without comparison for Phase 2: `pipe.set_params(outliers__enabled=False)`.
Station ID, coordinates and dates must not be in `X` (ground rule 2).

## Second review (revised protocol)

`results/parts/m2_second_review_notes.md` compares the outlier methods and justifies the 3 x IQR choice; `results/parts/m2_station_decisions.csv` lists unusual stations with a keep/exclude decision. No code changed.

## Phase 2: preprocessing ablation

```bash
python -m src.m2_ablation --model elasticnet --scheme temporal   # also: svr, xgboost; spatial
python -m pytest tests/test_m2_ablation.py
```

`src/m2_ablation.py` compares clipping on/off, missingness indicators on/off, raw vs log1p target, and
training with/without the 35 possible data errors, on the shared folds. Output: `results/parts/m2_ablation_<model>_<scheme>.csv`
in the ablation.csv schema. Proposed split of Phase 2: `results/parts/m2_phase2_plan.md`.
