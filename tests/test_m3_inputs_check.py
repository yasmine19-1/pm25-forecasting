"""Member 3: lag inputs use past days only and the checks write their outputs."""
import numpy as np
import pandas as pd

from src import hybrid
from src import m3_inputs_check as m3
from tests.test_hybrid import SMALL, frame, split


def test_lags_past_only_and_outputs(tmp_path):
    hybrid._SARIMA_CACHE.clear()
    hybrid._TIMELINE_CACHE.clear()
    df = frame()
    train, val = split(df)
    model = m3.fit(m3.LaggedHybrid, df, train, SMALL, 42)
    day = pd.Timestamp("2023-05-10")
    rows = df[df["date"] == day]
    before = model._arrays(rows)[1]
    changed = df.copy()
    changed.loc[changed["date"] > day, m3.EXOG] += 100
    hybrid._TIMELINE_CACHE.clear()
    after = m3.fit(m3.LaggedHybrid, changed, train, SMALL, 42)._arrays(rows)[1]
    np.testing.assert_allclose(after, before, atol=1e-5)

    params = {**SMALL, "order": (1, 1, 2)}
    m3.run(df, [(train, val)], params, tmp_path, tmp_path, seeds=(42,), repeats=2)
    assert pd.read_csv(tmp_path / "m3_inputs_parameters.csv")["total"][0] > 0
    assert "temperature_celsius" in set(pd.read_csv(tmp_path / "m3_inputs_importance.csv")["input"])
