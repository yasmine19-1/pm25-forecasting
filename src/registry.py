"""Every model the group evaluates, in one place, so the runners treat them all the same way.

To add a model (Members 3 and 4), add an entry to MODELS:

    "sarima_bilstm": ModelSpec(
        make=lambda history: SarimaBiLSTM(**FROZEN, history=history),
        component="hybrid",
        params=FROZEN,                       # the settings written to hyperparameters.csv
    ),

`make(history)` returns a new, unfitted model. `history` holds every observation that
exists at forecast time (development rows in CV; development + test rows for the final
test), for models that look up a station's past days. Use it only for days before the
one being predicted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from src import config
from src.baselines import Persistence, TrainingMean


@dataclass(frozen=True)
class ModelSpec:
    make: Callable
    component: str
    schemes: tuple = config.SHARED_SCHEMES
    params: dict = field(default_factory=dict)
    notes: str = ""


MODELS = {
    "training_mean": ModelSpec(make=lambda history: TrainingMean(), component="baseline"),
    "persistence": ModelSpec(
        make=lambda history: Persistence(history=history), component="baseline",
        schemes=("temporal", "standard"),
        notes="not defined on spatial folds: held-out stations have no PM2.5 history"),
}
