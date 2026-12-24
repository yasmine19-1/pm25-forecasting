"""Member 1: the data checks count correctly and change nothing."""
import numpy as np
import pandas as pd

from src import m1_shared_summary as m1


def frame():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=60)
    df = pd.concat([pd.DataFrame({"date": dates, "station_id": s, "sensor_name": s, "lat": 36.0, "lon": 3.0})
                    for s in ("A", "B", "C")], ignore_index=True)
    for c in m1.VARIABLES:
        df[c] = rng.uniform(1, 20, len(df))
    df.loc[:9, "no2"] = np.nan
    df.loc[20, "pm25"] = 400.0
    df["row_id"] = range(len(df))
    return df


def test_counts_outputs_and_input_unchanged(tmp_path):
    df = frame()
    before = df.copy()
    m1.run(df, tmp_path / "parts", tmp_path / "figures")
    pd.testing.assert_frame_equal(df, before)
    missing = pd.read_csv(tmp_path / "parts/m1_missing_overall.csv").set_index("variable")
    assert missing.loc["no2", "n_missing"] == 10 and missing.loc["pm25", "n_missing"] == 0
    flagged = pd.read_csv(tmp_path / "parts/m1_pm25_flagged.csv")
    assert 400.0 in flagged["pm25"].tolist()
    assert (tmp_path / "figures/m1_missing_by_station.png").exists()
    for name in ("distributions", "by_station", "monthly_medians"):
        assert (tmp_path / f"figures/m1_{name}.png").exists()
    assert len(pd.read_csv(tmp_path / "parts/m1_environment_summary.csv")) == len(m1.VARIABLES)
