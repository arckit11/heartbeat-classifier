"""95% intervals by resampling patients, not beats.

Beats from one person are alike, so treating each beat as independent would make the results
look far more certain than they are.
"""

import warnings

import numpy as np
from numpy.typing import NDArray

from heartbeat.data.labels import CLASS_NAMES

Counts = NDArray[np.int64]


def confusion(true: Counts, predicted: Counts) -> Counts:
    """Rows are the true class, columns the predicted class."""
    k = len(CLASS_NAMES)
    return np.bincount(true * k + predicted, minlength=k * k).reshape(k, k)


def per_patient_confusion(true: Counts, predicted: Counts, patients: NDArray[np.str_]) -> Counts:
    """One confusion matrix for each patient."""
    return np.stack(
        [confusion(true[patients == p], predicted[patients == p]) for p in np.unique(patients)]
    )


def resampled_confusions(per_patient: Counts, replicates: int, seed: int) -> Counts:
    """Draw as many patients as there are, with repeats, and add up their matrices. Many times."""
    n = len(per_patient)
    draws = np.random.default_rng(seed).integers(0, n, size=(replicates, n))
    times_drawn = np.stack([np.bincount(row, minlength=n) for row in draws])
    totals: Counts = np.tensordot(times_drawn, per_patient, axes=1)
    return totals


def interval(values: NDArray[np.float64], level: float) -> NDArray[np.float64]:
    """Lower and upper ends, over the first axis. Draws where a value is undefined are skipped."""
    tail = 100 * (1 - level) / 2
    with warnings.catch_warnings():
        # A class never predicted has no precision in any draw; its interval is then NaN.
        warnings.filterwarnings("ignore", "All-NaN slice")
        ends: NDArray[np.float64] = np.nanpercentile(values, [tail, 100 - tail], axis=0)
    return ends
