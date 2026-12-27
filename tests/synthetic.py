"""A made-up ECG with beats in known places, so tests need no download."""

from pathlib import Path

import numpy as np
import wfdb

from heartbeat.data.signal import Positions, Signal


def pulse_train(fs: int, seconds: float, interval_s: float = 0.813) -> tuple[Signal, Positions]:
    """Narrow spikes, one per beat, with the last one close to the end."""
    time = np.arange(int(fs * seconds)) / fs
    beat_times = np.arange(1.0, seconds - 0.5, interval_s)
    positions = np.round(beat_times * fs).astype(np.int64)
    signal = np.zeros_like(time)
    width = 0.015
    for at in positions:
        near = slice(max(at - fs // 10, 0), at + fs // 10)
        signal[near] += np.exp(-0.5 * ((time[near] - time[at]) / width) ** 2)
    return signal, positions


def write_record(
    folder: Path,
    name: str,
    fs: int,
    signal: Signal,
    positions: Positions,
    symbols: list[str],
    comments: list[str] | None = None,
) -> None:
    """Save the made-up ECG in the same file format as the real databases."""
    two_leads = np.column_stack([signal, -signal])
    wfdb.wrsamp(
        name,
        fs=fs,
        units=["mV", "mV"],
        sig_name=["MLII", "II"],
        p_signal=two_leads,
        fmt=["16", "16"],
        comments=comments or [],
        write_dir=str(folder),
    )
    wfdb.wrann(name, "atr", sample=positions, symbol=symbols, write_dir=str(folder))
