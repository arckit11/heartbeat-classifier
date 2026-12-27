"""Checks on the downloaded data. Skipped where there is none, as in CI."""

import json

import numpy as np
import pytest

from heartbeat.data import signal as dsp
from heartbeat.data.prepare import load_config, load_record, read_raw, record_names

config = load_config()
DATABASES = list(config.databases)

pytestmark = pytest.mark.skipif(
    not config.processed_dir.exists(),
    reason="no data: run `heartbeat download` and `heartbeat prepare`",
)


@pytest.mark.parametrize("db", DATABASES)
def test_beat_totals_match_the_published_numbers(db: str) -> None:
    entry = config.databases[db]
    records = [load_record(p) for p in sorted((config.processed_dir / db).glob("*.npz"))]
    assert len(records) == entry.records
    assert sum(len(r.peaks) for r in records) == entry.beats


@pytest.mark.parametrize("db", DATABASES)
def test_last_beat_of_every_recording_still_sits_on_its_peak(db: str) -> None:
    """Find the peak by the last beat in the original, then look for it at the same moment."""
    missed = {}
    for name in record_names(config, db):
        raw = read_raw(config.raw_dir / db, name, config.databases[db].channel)
        record = load_record(config.processed_dir / db / f"{name}.npz")
        filled, _ = dsp.fill_gaps(raw.signal)
        x = dsp.bandpass(filled, raw.fs, config.band_hz, config.filter_order)

        at = int(raw.peaks[-1])
        near = round(0.1 * raw.fs)
        start = max(at - near, 0)
        peak = start + int(np.argmax(np.abs(x[start : at + near + 1])))

        expected = peak * config.target_fs / raw.fs
        near = round(0.1 * config.target_fs)
        start = max(round(expected) - near, 0)
        # The peak may point up or down; look for the same direction.
        y = record.signal * np.sign(x[peak])
        found = start + int(np.argmax(y[start : round(expected) + near + 1]))

        position = dsp.map_positions(raw.peaks[-1:], raw.fs, config.target_fs)
        assert record.peaks[-1] == position[0], name
        if abs(found - expected) > 2:
            missed[name] = found - expected
    assert not missed


def test_counts_report_matches_the_published_numbers() -> None:
    report = json.loads((config.report_dir / "counts.json").read_text())
    for db, summary in report["databases"].items():
        assert summary["beats_in_files"] == summary["published_beats"] == config.databases[db].beats
