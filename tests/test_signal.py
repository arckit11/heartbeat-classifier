from fractions import Fraction

import numpy as np
import pytest
from scipy.signal import resample_poly

from heartbeat.data import signal as dsp
from tests.synthetic import pulse_train

HALF_HOUR = 30 * 60


def peak_near(x: dsp.Signal, at: int, radius: int) -> int:
    start = max(at - radius, 0)
    return start + int(np.argmax(x[start : at + radius + 1]))


def test_ratio_is_exact() -> None:
    assert dsp.resample_ratio(257, 128) == Fraction(128, 257)
    assert dsp.resample_ratio(360, 128) == Fraction(16, 45)


@pytest.mark.parametrize("fs", [360, 257, 128])
def test_last_beat_stays_on_its_peak_after_resampling(fs: int) -> None:
    x, positions = pulse_train(fs, HALF_HOUR)
    y = dsp.resample(x, fs, 128)
    mapped = int(dsp.map_positions(positions, fs, 128)[-1])
    assert abs(peak_near(y, mapped, 12) - mapped) <= 1


def test_a_rounded_ratio_would_be_caught() -> None:
    """The bug from planning: 128/257 rounded to 1/2 drifts by seconds in half an hour."""
    x, positions = pulse_train(257, HALF_HOUR)
    y = resample_poly(x, 1, 2)
    mapped = int(dsp.map_positions(positions, 257, 128)[-1])
    assert y[mapped - 12 : mapped + 13].max() < 0.5 * y.max()


def test_positions_move_to_the_nearest_sample() -> None:
    positions = np.array([0, 45, 46, 360], dtype=np.int64)
    assert dsp.map_positions(positions, 360, 128).tolist() == [0, 16, 16, 128]


def test_bandpass_removes_drift_without_moving_peaks() -> None:
    x, positions = pulse_train(360, 30)
    drift = 5 + np.sin(2 * np.pi * 0.05 * np.arange(len(x)) / 360)
    y = dsp.bandpass(x + drift, 360, (0.5, 40.0), 3)
    assert abs(float(np.median(y))) < 0.1
    for at in positions[3:-3]:
        assert abs(peak_near(y, int(at), 20) - at) <= 1


def test_gaps_are_filled() -> None:
    x = np.array([np.nan, 1.0, np.nan, 3.0])
    filled, count = dsp.fill_gaps(x)
    assert filled.tolist() == [1.0, 1.0, 2.0, 3.0]
    assert count == 2


def test_median_beat_height() -> None:
    x = np.zeros(100)
    x[[10, 50, 90]] = [1.0, 2.0, 9.0]
    assert dsp.median_beat_height(x, np.array([10, 50, 90], dtype=np.int64), 3) == 2.0
    with pytest.raises(ValueError):
        dsp.median_beat_height(np.zeros(100), np.array([10], dtype=np.int64), 3)
