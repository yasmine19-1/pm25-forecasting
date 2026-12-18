"""The teacher's shared dataset and folds, and the Phase 1 Pipeline on them.

Skipped when data/shared/ is missing (unpack the Classroom archive there).
"""
import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Lasso

from src import config, data

pytestmark = pytest.mark.skipif(not config.SHARED_FILE.exists(), reason="data/shared/ not present")


@pytest.fixture(scope="module")
def dev():
    return data.load_dev()


def test_development_rows(dev):
    assert len(dev) == 31_172
    assert dev["sensor_name"].nunique() == 67
    assert dev["date"].max() < np.datetime64(config.TEST_START)
    assert (dev["row_id"].to_numpy() == np.arange(len(dev))).all()
    assert not dev.duplicated(["station_id", "date"]).any()


@pytest.mark.parametrize("scheme", config.SHARED_SCHEMES)
def test_folds_pass_every_check(dev, scheme):
    folds = data.load_folds(scheme, dev)
    assert len(folds) == 5
    for train, val in folds:
        assert max(train.max(), val.max()) < len(dev)        # no test row in any fold


def test_temporal_folds_have_sentinel5p_in_every_training_fold(dev):
    for train, _ in data.load_folds("temporal", dev):
        assert dev["no2"].iloc[train].notna().sum() > 1000


def test_spatial_folds_never_share_a_series(dev):
    for train, val in data.load_folds("spatial", dev):
        assert not set(dev["station_id"].iloc[train]) & set(dev["station_id"].iloc[val])


def test_modified_file_is_refused(tmp_path):
    for name in config.SHARED_SHA256:
        (tmp_path / name).write_bytes((config.SHARED / name).read_bytes())
    path = tmp_path / "shared_cleaned_dataset.csv"
    path.write_bytes(path.read_bytes().replace(b"ONTINYENT", b"ONTINYENX", 1))
    with pytest.raises(data.DataError):
        data.check_files(tmp_path)


class RowSpy(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.fit_index_ = set(X.index)
        return self

    def transform(self, X):
        return X


@pytest.mark.parametrize("scheme", config.SHARED_SCHEMES)
def test_phase1_pipeline_fits_on_training_rows_only(dev, scheme):
    """Phase 1 leakage test, rerun on the teacher's folds (first fold of each scheme)."""
    from src.pipeline import build_pipeline, temporal_step

    train, val = data.load_folds(scheme, dev)[0]
    pipe = build_pipeline(Lasso(alpha=0.1), features=temporal_step(scheme, dev))
    pipe.steps.insert(0, ("spy", RowSpy()))
    X, y = dev.drop(columns=config.TARGET), dev[config.TARGET]
    pipe.fit(X.iloc[train], y.iloc[train])
    pred = pipe.predict(X.iloc[val])
    assert pipe["spy"].fit_index_ == set(X.index[train])
    assert np.isfinite(pred).all()
    banned = set(config.NON_FEATURE_COLS) | {config.TARGET}
    assert not banned & set(pipe["drop_ids"].kept_)
