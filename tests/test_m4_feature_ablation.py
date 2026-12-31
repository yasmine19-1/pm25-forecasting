"""Member 4: the feature-family ablation removes exactly the inputs it says it removes."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from src.hybrid import EXOG                                    # noqa: E402
from src.imputation import S5PImputer                          # noqa: E402
from src.m4_feature_ablation import FAMILIES, PAST, VARIANTS, input_names   # noqa: E402


def names():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(50, len(EXOG))), columns=EXOG)
    frame.loc[::5, ["no2", "co", "o3"]] = np.nan
    return input_names(S5PImputer(add_indicator=True).fit(frame))


def test_every_day_t_input_belongs_to_exactly_one_family_or_is_the_sarima_forecast():
    for n in names():
        owners = [f for f, gone in FAMILIES.items() if gone(n)]
        assert len(owners) == (0 if n == "sarima_forecast" else 1), (n, owners)


def test_each_family_removes_something_and_never_the_sarima_forecast():
    all_names = names()
    for family, gone in FAMILIES.items():
        removed = [n for n in all_names if gone(n)]
        assert removed and "sarima_forecast" not in removed, family


def test_the_five_variants_and_the_reference_exist():
    expected = {"reference", "without_aod", "without_no2_co_o3", "without_weather", "without_calendar",
                f"without_{PAST}"}
    assert set(VARIANTS) == expected
