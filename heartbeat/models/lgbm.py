"""M1: gradient-boosted trees on the beat shape, its difference from nearby beats, and timing."""

import lightgbm
import numpy as np
from numpy.typing import NDArray

from heartbeat.data.labels import CLASS_NAMES
from heartbeat.models.features import BeatSet
from heartbeat.settings import Settings


def feature_matrix(beats: BeatSet) -> NDArray[np.float32]:
    return np.hstack([beats.shape, beats.shape - beats.nearby, beats.timing])


def rare_class_weights(labels: NDArray[np.int64], method: str) -> NDArray[np.float64] | None:
    """The tree version of the CNN's sampling: a weight per beat instead of repeats."""
    if method == "plain":
        return None
    if method not in ("balanced", "sqrt_balanced"):
        raise ValueError(f"unknown method: {method}")
    counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    weights = len(labels) / (len(CLASS_NAMES) * np.maximum(counts, 1))
    if method == "sqrt_balanced":
        weights = np.sqrt(weights)
    result: NDArray[np.float64] = weights[labels]
    return result


def train_lgbm(beats: BeatSet, settings: Settings, method: str = "plain") -> lightgbm.Booster:
    params = {
        "objective": "multiclass",
        "num_class": len(CLASS_NAMES),
        "seed": settings.seed,
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
    }
    weight = rare_class_weights(beats.labels, method)
    data = lightgbm.Dataset(feature_matrix(beats), label=beats.labels, weight=weight)
    return lightgbm.train(params, data, num_boost_round=settings.trees)


def predict_lgbm(model: lightgbm.Booster, beats: BeatSet) -> NDArray[np.int64]:
    """The class with the highest score for each beat."""
    scores = np.asarray(model.predict(feature_matrix(beats)))
    predicted: NDArray[np.int64] = scores.argmax(axis=1)
    return predicted
