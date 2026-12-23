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

import yaml

from src import config
from src.baselines import Persistence, TrainingMean
from src.hybrid import SarimaBiLSTM

FROZEN_FILE = config.ROOT / "configs" / "frozen_hybrid.yaml"


def frozen() -> dict:
    """The hybrid's settings, frozen after tuning (configs/frozen_hybrid.yaml)."""
    if not FROZEN_FILE.exists():
        return {}
    cfg = yaml.safe_load(FROZEN_FILE.read_text(encoding="utf-8"))
    cfg["order"] = tuple(cfg["order"])
    return cfg


def _hybrid(mode, component, notes):
    params = frozen()
    return ModelSpec(make=lambda history: SarimaBiLSTM(history=history, mode=mode, **params),
                     component=component, params={"mode": mode, **params}, notes=notes)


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
        notes="yesterday's PM2.5 at the same station; on spatial folds the held-out station's "
              "own past days, as the hybrid uses them"),
}
if FROZEN_FILE.exists():
    MODELS.update({
        "sarima_bilstm": _hybrid("hybrid", "hybrid", "G23 hybrid, frozen settings"),
        "sarima": _hybrid("sarima", "sarima", "SARIMA part of the hybrid alone (ablation)"),
        "bilstm": _hybrid("bilstm", "bilstm", "BiLSTM alone on the same inputs, no SARIMA (ablation)"),
    })
