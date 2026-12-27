"""Cut a fixed window around each beat."""

import numpy as np
from numpy.typing import NDArray

from heartbeat.data.signal import Positions


def window_sizes(fs: int, before_s: float, after_s: float) -> tuple[int, int]:
    """Samples kept before and after the beat position."""
    return round(before_s * fs), round(after_s * fs)


def fits(peaks: Positions, n_samples: int, before: int, after: int) -> NDArray[np.bool_]:
    """True where the whole window lies inside the recording."""
    return (peaks - before >= 0) & (peaks + after <= n_samples)


def cut_windows(
    signal: NDArray[np.float32], peaks: Positions, before: int, after: int
) -> NDArray[np.float32]:
    """One row per beat. The beat position is at column `before`."""
    if not fits(peaks, len(signal), before, after).all():
        raise ValueError("a window runs off the recording; filter with fits() first")
    index = peaks[:, None] + np.arange(-before, after)
    windows: NDArray[np.float32] = signal[index]
    return windows
