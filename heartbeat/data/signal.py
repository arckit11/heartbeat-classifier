"""Clean one ECG lead: fill gaps, band-pass, resample, scale."""

from fractions import Fraction

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, resample_poly, sosfiltfilt

Signal = NDArray[np.float64]
Positions = NDArray[np.int64]


def fill_gaps(x: Signal) -> tuple[Signal, int]:
    """Replace missing samples by straight lines. One gap would otherwise spread in the filter."""
    missing = ~np.isfinite(x)
    count = int(missing.sum())
    if count == 0:
        return x, 0
    at = np.arange(len(x))
    filled = x.copy()
    filled[missing] = np.interp(at[missing], at[~missing], x[~missing])
    return filled, count


def bandpass(x: Signal, fs: int, band: tuple[float, float], order: int) -> Signal:
    """Remove slow drift and high-frequency noise. Runs both ways, so peaks do not move."""
    sos = butter(order, band, btype="bandpass", fs=fs, output="sos")
    filtered: Signal = sosfiltfilt(sos, x)
    return filtered


def resample_ratio(fs_in: int, fs_out: int) -> Fraction:
    """The exact ratio. 128/257 must not be rounded to something simpler."""
    return Fraction(fs_out, fs_in)


def resample(x: Signal, fs_in: int, fs_out: int) -> Signal:
    """Change the sampling rate. resample_poly filters first, to prevent aliasing."""
    ratio = resample_ratio(fs_in, fs_out)
    if ratio == 1:
        return x
    resampled: Signal = resample_poly(x, ratio.numerator, ratio.denominator)
    return resampled


def map_positions(positions: Positions, fs_in: int, fs_out: int) -> Positions:
    """Move sample positions to the new rate: the nearest sample, using whole numbers only."""
    return (positions * fs_out + fs_in // 2) // fs_in


def median_beat_height(x: Signal, peaks: Positions, half_width: int) -> float:
    """The typical top-to-bottom size of a beat in this recording."""
    heights = [np.ptp(x[max(p - half_width, 0) : p + half_width + 1]) for p in peaks if p < len(x)]
    height = float(np.median(heights))
    if not height > 0:
        raise ValueError("recording is flat at its beats")
    return height
