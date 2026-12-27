import numpy as np
import pytest

from heartbeat.data.prepare import Record, load_config
from heartbeat.models.features import TIMING_NAMES, nearby_average, record_beats, timing_features


def column(features: np.ndarray, name: str) -> np.ndarray:
    result: np.ndarray = features[:, TIMING_NAMES.index(name)]
    return result


def test_a_steady_rhythm_has_all_ratios_at_one() -> None:
    features = timing_features(np.arange(30) * 100, 100, side=8)
    assert features.shape == (30, 8)
    for name in ("gap_before", "gap_after", "local_gap"):
        np.testing.assert_allclose(column(features, name), 1.0)
    for name in ("gap_before_vs_local", "gap_after_vs_local", "gap_before_vs_previous"):
        np.testing.assert_allclose(column(features, name), 1.0)
    np.testing.assert_allclose(column(features, "local_gap_variation"), 0.0)


def test_an_early_beat_stands_out() -> None:
    peaks = np.arange(30) * 100
    peaks[15] -= 40  # comes early, then the next one is late
    features = timing_features(peaks, 100, side=8)
    assert column(features, "gap_before")[15] == pytest.approx(0.6)
    assert column(features, "gap_after")[15] == pytest.approx(1.4)
    assert column(features, "gap_before_vs_local")[15] == pytest.approx(0.6)
    assert column(features, "gap_before_vs_previous")[15] == pytest.approx(0.6)
    assert column(features, "gap_before_vs_after")[15] == pytest.approx(0.6 / 1.4)


def test_the_first_and_last_gaps_are_filled_with_the_local_average() -> None:
    features = timing_features(np.arange(10) * 100, 100, side=8)
    assert column(features, "gap_before")[0] == 1.0
    assert column(features, "gap_after")[-1] == 1.0
    assert np.isfinite(features).all()
    with pytest.raises(ValueError):
        timing_features(np.array([0, 100, 100]), 100, side=8)


def test_nearby_average_leaves_the_beat_itself_out() -> None:
    windows = np.array([[0.0], [10.0], [20.0], [60.0]], dtype=np.float32)
    assert nearby_average(windows, side=1).ravel().tolist() == [10.0, 10.0, 35.0, 20.0]


def test_dropped_beats_still_count_for_timing() -> None:
    config = load_config()
    record = Record(
        name="101",
        patient="mitdb-101",
        lead="MLII",
        signal=np.zeros(3000, dtype=np.float32),
        peaks=np.arange(1, 21) * 128,
        labels=np.array([0] * 10 + [-1] + [0] * 9, dtype=np.int8),
        symbols=np.array(["N"] * 10 + ["/"] + ["N"] * 9),
    )
    beats = record_beats(config, record, side=8)
    assert len(beats) == 19
    # Without the dropped beat, its neighbours would seem to be two seconds apart.
    np.testing.assert_allclose(column(beats.timing, "gap_after"), 1.0)
