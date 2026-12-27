import numpy as np

from heartbeat.bootstrap import (
    confusion,
    interval,
    per_patient_confusion,
    resampled_confusions,
)
from heartbeat.evaluate import metrics


def test_patients_are_resampled_not_beats() -> None:
    """One patient always right, one always wrong. Beats would hide how little two people say."""
    true = np.zeros(2000, dtype=np.int64)
    predicted = np.repeat([0, 1], 1000)
    patients = np.repeat(["right", "wrong"], 1000)

    draws = resampled_confusions(per_patient_confusion(true, predicted, patients), 1000, seed=0)
    low, high = interval(metrics(draws)["recall"][:, 0], 0.95)
    assert (low, high) == (0.0, 1.0)


def test_every_draw_takes_as_many_patients_as_there_are() -> None:
    true = np.array([0, 1, 2, 3, 0, 0])
    patients = np.array(["a", "a", "b", "b", "c", "c"])
    per_patient = per_patient_confusion(true, true, patients)
    assert per_patient.shape == (3, 4, 4)
    np.testing.assert_array_equal(per_patient.sum(axis=0), confusion(true, true))
    draws = resampled_confusions(per_patient, 200, seed=0)
    assert (draws.sum(axis=(1, 2)) == 6).all()  # each patient here has two beats


def test_interval_skips_undefined_draws() -> None:
    low, high = interval(np.array([0.5, np.nan, 0.5]), 0.95)
    assert (low, high) == (0.5, 0.5)
