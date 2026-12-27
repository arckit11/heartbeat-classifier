"""M1: gradient-boosted trees on the beat shape, its difference from nearby beats, and timing."""

import lightgbm
import numpy as np
from numpy.typing import NDArray

from heartbeat.data.labels import CLASS_NAMES
from heartbeat.models.features import BeatSet
from heartbeat.settings import Settings


def feature_matrix(beats: BeatSet) -> NDArray[np.float32]:
    return np.hstack([beats.shape, beats.shape - beats.nearby, beats.timing])


def train_lgbm(beats: BeatSet, settings: Settings) -> lightgbm.Booster:
    params = {
        "objective": "multiclass",
        "num_class": len(CLASS_NAMES),
        "seed": settings.seed,
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
    }
    data = lightgbm.Dataset(feature_matrix(beats), label=beats.labels)
    return lightgbm.train(params, data, num_boost_round=settings.trees)


def predict_lgbm(model: lightgbm.Booster, beats: BeatSet) -> NDArray[np.int64]:
    """The class with the highest score for each beat."""
    scores = np.asarray(model.predict(feature_matrix(beats)))
    predicted: NDArray[np.int64] = scores.argmax(axis=1)
    return predicted
