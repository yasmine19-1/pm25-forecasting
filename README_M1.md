# Member 1: shared dataset checks (recommendation steps 1-4)

`src/m1_shared_summary.py` checks the teacher's shared dataset (development rows only):
variables, duplicates, continuity, coordinates, missing values by station and period,
outliers (IQR, z-score, Isolation Forest) and station consistency. It changes no data.

```bash
python -m src.m1_shared_summary     # needs data/shared/ (see README, Part 2)
pytest tests/test_m1_shared_summary.py
```

Outputs in `results/<GROUP_CODE>/`: `parts/m1_*.csv`, `parts/m1_shared_summary_notes.md`
(methods, results, interpretation, decisions) and `figures/m1_*.png`.
