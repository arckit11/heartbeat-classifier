import numpy as np
import pytest

from heartbeat.data.windows import cut_windows, fits, window_sizes


def test_window_is_90_samples_at_128_hz() -> None:
    assert window_sizes(128, 0.28, 0.42) == (36, 54)


def test_beat_position_is_at_column_before() -> None:
    signal = np.arange(200, dtype=np.float32)
    windows = cut_windows(signal, np.array([36, 100], dtype=np.int64), 36, 54)
    assert windows.shape == (2, 90)
    assert windows[:, 36].tolist() == [36.0, 100.0]


def test_beats_too_close_to_an_end_do_not_fit() -> None:
    peaks = np.array([35, 36, 146, 147], dtype=np.int64)
    assert fits(peaks, 200, 36, 54).tolist() == [False, True, True, False]
    with pytest.raises(ValueError):
        cut_windows(np.zeros(200, dtype=np.float32), peaks, 36, 54)
