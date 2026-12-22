"""Member 4 - SARIMA leakage tests: validation rows never change what was learned."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sarima import forecast_fold, metrics

ORDER = (1, 0, 0)


def make_dev(seed=42, n_days=260, stations=("A", "B", "C")):
    rng = np.random.default_rng(seed)
    rows = []
    for k, s in enumerate(stations):
        y, prev = [], 5.0 + 3 * k
        for _ in range(n_days):
            prev = 5.0 + 3 * k + 0.6 * (prev - 5.0 - 3 * k) + rng.normal(0, 1)
            y.append(prev)
        days = pd.date_range("2020-01-01", periods=n_days)
        keep = rng.random(n_days) > 0.25                       # gaps
        rows.append(pd.DataFrame({"station_id": s, "date": days[keep], "pm25": np.array(y)[keep]}))
    return pd.concat(rows, ignore_index=True)


class TestSarima(unittest.TestCase):

    def setUp(self):
        self.dev = make_dev()
        date = self.dev["date"]
        self.train = np.flatnonzero((date < "2020-07-01").to_numpy())
        self.val = np.flatnonzero((date >= "2020-07-02").to_numpy())

    def test_changing_validation_values_does_not_change_training_residuals(self):
        tr1, va1, _ = forecast_fold(self.dev, self.train, self.val, ORDER)
        changed = self.dev.copy()
        changed.loc[self.val, "pm25"] += 50
        tr2, va2, _ = forecast_fold(changed, self.train, self.val, ORDER)
        pd.testing.assert_frame_equal(tr1[["row_id", "sarima_pred"]], tr2[["row_id", "sarima_pred"]])

    def test_prediction_for_day_t_ignores_day_t_and_later(self):
        _, va1, _ = forecast_fold(self.dev, self.train, self.val, ORDER)
        station = "A"
        rows = va1[va1["station_id"] == station].sort_values("date")
        t_row = rows.iloc[len(rows) // 2]
        changed = self.dev.copy()
        later = (changed["station_id"] == station) & (changed["date"] >= t_row["date"])
        changed.loc[later, "pm25"] += 100
        _, va2, _ = forecast_fold(changed, self.train, self.val, ORDER)
        before = va1[(va1["station_id"] == station) & (va1["date"] <= t_row["date"])]
        after = va2[(va2["station_id"] == station) & (va2["date"] <= t_row["date"])]
        np.testing.assert_allclose(before["sarima_pred"].to_numpy(), after["sarima_pred"].to_numpy())

    def test_held_out_station_uses_coefficients_of_training_stations(self):
        keep = self.dev["station_id"].isin(["A", "B"]).to_numpy()
        train = np.flatnonzero(keep)
        val = np.flatnonzero(~keep)                              # station C never seen in training
        _, va, info = forecast_fold(self.dev, train, val, ORDER)
        self.assertEqual(set(va["station_id"]), {"C"})
        self.assertEqual(info["stations_fitted"], 2)
        self.assertTrue(np.isfinite(va["sarima_pred"]).all())

    def test_sarima_beats_the_training_mean_on_autocorrelated_data(self):
        _, va, _ = forecast_fold(self.dev, self.train, self.val, ORDER)
        mean_pred = np.full(len(va), self.dev.iloc[self.train]["pm25"].mean())
        self.assertLess(metrics(va["pm25"], va["sarima_pred"])["RMSE"], metrics(va["pm25"], mean_pred)["RMSE"])


if __name__ == "__main__":
    unittest.main()
