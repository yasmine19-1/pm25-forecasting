"""Shared paths and settings for the project."""
from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FINAL_TEST = ROOT / "data" / "final_test"
RESULTS = ROOT / "results"
PARTS = RESULTS / "parts"
FOLDS = ROOT / "folds"
FIGURES = ROOT / "figures"

# Which CSV in data/raw to use. None = auto (works only if there is exactly one CSV).
RAW_FILE = "combined_gee_pm25.csv"


# If a script picks the wrong raw column, write the real name here,
# e.g. {"pm25": "PM2.5 (ug/m3)"}. Leave None to auto-detect.
COLUMN_OVERRIDES = {"date": "date", "station_id": "sensor_name",
                    "lat": "latitude", "lon": "longitude", "pm25": "pm25"}

# Date parsing. Leave None unless dates parse badly (e.g. "%d/%m/%Y").
DATE_FORMAT = None

# Cleaning rules from the project brief (section 5.1)
PM25_MIN = 0    # remove PM2.5 <= 0
PM25_MAX = 500  # remove PM2.5 >= 500

# Rows with the same date + lat + lon + station_id but DIFFERENT values:
#   "first"    keep the first row
#   "mean"     average the numeric columns, keep the first value of the others
#   "drop_all" remove the whole group
KEY_DUP_RULE = "first"


# Final test period: proposed after the audit; the team confirms.
# Development data = rows BEFORE TEST_START. Rows AFTER TEST_END are locked away too
# (training on them would use data later than the test period).
TEST_START = "2025-01-01"
TEST_END = "2025-12-31"

# Same sensor_name + same date but different GEE id/coordinates (audit: 2 groups):
#   "drop_all" removes every row of the group (no arbitrary pick)   "first" keeps the first row
SENSOR_DAY_DUP_RULE = "drop_all"

# Never model inputs (brief 5.4: station ID defines groups only; coordinates excluded).
# row_id, fold, set and sensor_name come with the teacher's shared dataset (Part 2).
TARGET = "pm25"
NON_FEATURE_COLS = ["date", "datetime_utc", "station_id", "gee_id", "lat", "lon",
                    "row_id", "fold", "set", "sensor_name"]

# ---------------------------------------------------------------------------
# Part 2: the teacher's shared dataset and folds (Classroom archive
# PM25_Shared_Dataset_and_Folds, 3 Dec 2026). Every group uses these files, so
# models are compared on identical rows and folds. Never rebuild them.
SHARED = ROOT / "data" / "shared"
SHARED_FILE = SHARED / "shared_cleaned_dataset.csv"
SHARED_SCHEMES = ("temporal", "spatial", "standard")
# sha256 of the files as received; src.data checks them so everyone runs on the same copy
SHARED_SHA256 = {
    "shared_cleaned_dataset.csv": "fc5cd5cf1235de7bcdcef2ec06ea5513c47761f4b6b22ad2ae9a0c8cca445c58",
    "folds_temporal.json": "648b1b71a9dcf29694c1a93fc01ca30e4fdb68f203f83f9be3e1b16e64401a78",
    "folds_spatial.json": "3fe6ee86452174d731c1aa900f20aefdab7dfda25d9f3cbdb2c55c2db9dd0806",
    "folds_standard.json": "4a996dc14aeeded705ed8d034be977fd92f930db6abec4c3663a5265614df45f",
}

# Brief 9.3: each group's results go to results/BXX-YY/. Replace with our code once confirmed.
GROUP_CODE = "BXX-YY"
GROUP_RESULTS = RESULTS / GROUP_CODE
GROUP_PARTS = GROUP_RESULTS / "parts"
PREDICTIONS = GROUP_RESULTS / "predictions"
GROUP_FIGURES = GROUP_RESULTS / "figures"

# Part 2 metrics: PM2.5 goes down to 0.007 ug/m3, so MAPE is only computed on days at or
# above this level (brief 6.3 asks to explain any use or omission of MAPE).
MAPE_MIN_PM25 = 5.0
HIGH_PM25 = 25.0          # extra RMSE on days above this level (brief 5.1, 6.3)
N_BOOTSTRAP = 10_000      # resamples for every bootstrap CI


def ensure_dirs():
    for d in (RAW, PROCESSED, PARTS):
        d.mkdir(parents=True, exist_ok=True)
    (PARTS / ".gitkeep").touch()


if __name__ == "__main__":
    ensure_dirs()
    print("Folders ready under", ROOT)
