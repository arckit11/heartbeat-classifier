"""What a model is told about each beat: its shape, the shape of nearby beats, and its timing.

Timing and nearby averages are worked out from every beat in the recording, including beats
outside the four classes, and never from labels. Both look at later beats too.
"""

from collections.abc import Sequence
from dataclasses import dataclass, fields

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from heartbeat.data.prepare import Config, Record, load_record, usable
from heartbeat.data.signal import Positions
from heartbeat.data.windows import cut_windows, fits
from heartbeat.settings import Settings

TIMING_NAMES = (
    "gap_before",
    "gap_after",
    "gap_before_vs_local",
    "gap_after_vs_local",
    "gap_before_vs_previous",
    "local_gap",
    "local_gap_variation",
    "gap_before_vs_after",
)


@dataclass(frozen=True)
class BeatSet:
    """One row per beat, in every array."""

    shape: NDArray[np.float32]  # the beat window
    nearby: NDArray[np.float32]  # the average window of the beats around it
    timing: NDArray[np.float32]  # the columns of TIMING_NAMES
    labels: NDArray[np.int64]
    patients: NDArray[np.str_]
    records: NDArray[np.str_]

    def __len__(self) -> int:
        return len(self.labels)

    def take(self, keep: NDArray[np.bool_]) -> "BeatSet":
        return BeatSet(*(getattr(self, f.name)[keep] for f in fields(self)))


def join(sets: Sequence[BeatSet]) -> BeatSet:
    return BeatSet(*(np.concatenate([getattr(s, f.name) for s in sets]) for f in fields(BeatSet)))


def timing_features(peaks: Positions, fs: int, side: int) -> NDArray[np.float32]:
    """Eight numbers per beat about the gaps around it, in seconds or as ratios."""
    n = len(peaks)
    # gaps[i] is the gap before beat i and gaps[i + 1] the gap after it. The ends are unknown.
    gaps = np.full(n + 1, np.nan)
    gaps[1:n] = np.diff(peaks) / fs
    if np.any(gaps[1:n] <= 0):
        raise ValueError("two beats at the same position")

    # For each beat, the `side` gaps up to it and the `side` gaps after it.
    padded = np.pad(gaps, side, constant_values=np.nan)
    around = sliding_window_view(padded, 2 * side)[1 : n + 1]
    local = np.nanmean(around, axis=1)
    variation = np.nanstd(around, axis=1)

    # A gap that does not exist (first or last beat) counts as an ordinary one.
    before = np.where(np.isnan(gaps[:n]), local, gaps[:n])
    after = np.where(np.isnan(gaps[1:]), local, gaps[1:])
    previous = np.concatenate([[np.nan], gaps[: n - 1]])
    previous = np.where(np.isnan(previous), local, previous)

    columns = [
        before,
        after,
        before / local,
        after / local,
        before / previous,
        local,
        variation,
        before / after,
    ]
    return np.column_stack(columns).astype(np.float32)


def nearby_average(windows: NDArray[np.float32], side: int) -> NDArray[np.float32]:
    """For each row, the average of up to `side` rows before and after it, not itself."""
    n = len(windows)
    totals = np.zeros((n + 1, windows.shape[1]))
    totals[1:] = np.cumsum(windows, axis=0, dtype=np.float64)
    at = np.arange(n)
    start = np.maximum(at - side, 0)
    stop = np.minimum(at + side + 1, n)
    others = np.maximum(stop - start - 1, 1)[:, None]
    average: NDArray[np.float32] = ((totals[stop] - totals[start] - windows) / others).astype(
        np.float32
    )
    return average


def record_beats(config: Config, record: Record, side: int) -> BeatSet:
    """The usable beats of one record."""
    before, after = config.window()
    whole = fits(record.peaks, len(record.signal), before, after)
    windows = cut_windows(record.signal, record.peaks[whole], before, after)
    nearby = nearby_average(windows, side)
    timing = timing_features(record.peaks, config.target_fs, side)

    keep = usable(config, record)
    count = int(keep.sum())
    return BeatSet(
        shape=windows[keep[whole]],
        nearby=nearby[keep[whole]],
        timing=timing[keep],
        labels=record.labels[keep].astype(np.int64),
        patients=np.full(count, record.patient),
        records=np.full(count, record.name),
    )


def load_beats(
    config: Config, settings: Settings, records: Sequence[str], db: str = "mitdb"
) -> BeatSet:
    """The usable beats of the named prepared records."""
    folder = config.processed_dir / db
    return join(
        [
            record_beats(config, load_record(folder / f"{name}.npz"), settings.neighbours)
            for name in records
        ]
    )
