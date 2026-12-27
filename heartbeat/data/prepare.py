"""Raw records to prepared files: one cleaned lead, every beat's position and label."""

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import wfdb
import yaml
from numpy.typing import NDArray

from heartbeat.data import signal as dsp
from heartbeat.data.download import parse_records
from heartbeat.data.labels import CLASS_NAMES, class_of, is_beat
from heartbeat.data.splits import SAME_PERSON, patient_id, split_of
from heartbeat.data.windows import fits, window_sizes


@dataclass(frozen=True)
class Database:
    name: str
    channel: int
    beats: int
    records: int
    lead: str | None = None  # if set, the channel must have this name


@dataclass(frozen=True)
class Config:
    raw_dir: Path
    processed_dir: Path
    report_dir: Path
    target_fs: int
    band_hz: tuple[float, float]
    filter_order: int
    window_before_s: float
    window_after_s: float
    height_half_width_s: float
    databases: dict[str, Database]

    def window(self) -> tuple[int, int]:
        return window_sizes(self.target_fs, self.window_before_s, self.window_after_s)


@dataclass(frozen=True)
class RawRecord:
    signal: dsp.Signal
    fs: int
    lead: str
    comments: tuple[str, ...]
    peaks: dsp.Positions  # every beat, at the original rate
    symbols: list[str]


@dataclass(frozen=True)
class Record:
    """A prepared record. Every beat is kept, so timing can be worked out from all of them."""

    name: str
    patient: str
    lead: str
    signal: NDArray[np.float32]
    peaks: dsp.Positions
    labels: NDArray[np.int8]  # class number, or -1 for a beat outside the four classes
    symbols: NDArray[np.str_]


def load_config(path: Path = Path("config/data.yaml")) -> Config:
    raw: dict[str, Any] = yaml.safe_load(path.read_text())
    databases = {name: Database(name=name, **entry) for name, entry in raw.pop("databases").items()}
    for key in ("raw_dir", "processed_dir", "report_dir"):
        raw[key] = Path(raw[key])
    raw["band_hz"] = tuple(raw["band_hz"])
    return Config(databases=databases, **raw)


def record_names(config: Config, db: str) -> list[str]:
    return parse_records((config.raw_dir / db / "RECORDS").read_text())


def read_raw(folder: Path, record: str, channel: int) -> RawRecord:
    """Read one lead and the beat annotations. Rhythm and noise marks are left out."""
    stem = folder / record
    data = wfdb.read_record(str(stem), layout="uniform", channels=[channel])
    fs = data.metadata.fs
    if fs != int(fs):
        raise ValueError(f"{record}: sampling rate {fs} is not a whole number")
    header = wfdb.read_header(str(stem))
    notes = wfdb.read_annotations(f"{stem}.atr")
    beats = [(int(at), s) for at, s in zip(notes.sample, notes.symbol, strict=True) if is_beat(s)]
    peaks = np.array([at for at, _ in beats], dtype=np.int64)
    if np.any(np.diff(peaks) <= 0):
        raise ValueError(f"{record}: beats are not in time order")
    return RawRecord(
        signal=np.asarray(data.signals.values[:, 0], dtype=np.float64),
        fs=int(fs),
        lead=str(header.signals[channel].name),
        comments=tuple(header.comments),
        peaks=peaks,
        symbols=[symbol for _, symbol in beats],
    )


def prepare_record(config: Config, db: str, name: str) -> tuple[Record, int]:
    """Clean, resample and scale one record. Also returns how many samples were missing."""
    entry = config.databases[db]
    raw = read_raw(config.raw_dir / db, name, entry.channel)
    if entry.lead is not None and raw.lead != entry.lead:
        raise ValueError(f"{name}: channel {entry.channel} is {raw.lead}, not {entry.lead}")

    filled, gaps = dsp.fill_gaps(raw.signal)
    filtered = dsp.bandpass(filled, raw.fs, config.band_hz, config.filter_order)
    resampled = dsp.resample(filtered, raw.fs, config.target_fs)
    peaks = dsp.map_positions(raw.peaks, raw.fs, config.target_fs)
    half_width = round(config.height_half_width_s * config.target_fs)
    height = dsp.median_beat_height(resampled, peaks, half_width)

    record = Record(
        name=name,
        patient=patient_id(db, name, raw.comments),
        lead=raw.lead,
        signal=(resampled / height).astype(np.float32),
        peaks=peaks,
        labels=np.array([class_of(s) for s in raw.symbols], dtype=np.int8),
        symbols=np.array(raw.symbols),
    )
    return record, gaps


def usable(config: Config, record: Record) -> NDArray[np.bool_]:
    """Beats a model can be given: one of the four classes, with a whole window."""
    before, after = config.window()
    mask: NDArray[np.bool_] = (record.labels >= 0) & fits(
        record.peaks, len(record.signal), before, after
    )
    return mask


def save_record(path: Path, record: Record) -> None:
    np.savez(
        path,
        patient=record.patient,
        lead=record.lead,
        signal=record.signal,
        peaks=record.peaks,
        labels=record.labels,
        symbols=record.symbols,
    )


def load_record(path: Path) -> Record:
    with np.load(path) as file:
        return Record(
            name=path.stem,
            patient=str(file["patient"]),
            lead=str(file["lead"]),
            signal=file["signal"],
            peaks=file["peaks"],
            labels=file["labels"],
            symbols=file["symbols"],
        )


def class_counts(config: Config, records: Iterable[Record]) -> dict[str, int]:
    total = np.zeros(len(CLASS_NAMES), dtype=np.int64)
    for record in records:
        total += np.bincount(record.labels[usable(config, record)], minlength=len(CLASS_NAMES))
    return dict(zip(CLASS_NAMES, total.tolist(), strict=True))


def database_summary(
    config: Config, db: str, records: list[Record], gaps: int
) -> dict[str, object]:
    before, after = config.window()
    symbols: Counter[str] = Counter()
    for record in records:
        symbols.update(record.symbols.tolist())
    edge = sum(
        int(((r.labels >= 0) & ~fits(r.peaks, len(r.signal), before, after)).sum()) for r in records
    )
    return {
        "records": len(records),
        "patients": len({r.patient for r in records}),
        "beats_in_files": sum(len(r.peaks) for r in records),
        "published_beats": config.databases[db].beats,
        "dropped_symbol_beats": sum(int((r.labels < 0).sum()) for r in records),
        "edge_beats": edge,
        "usable": class_counts(config, records),
        "symbols": dict(sorted(symbols.items())),
        "leads": dict(sorted(Counter(r.lead for r in records).items())),
        "missing_samples_filled": gaps,
    }


def split_summary(config: Config, mitdb: list[Record]) -> dict[str, dict[str, int]]:
    by_split: dict[str, list[Record]] = {"ds1": [], "ds2": [], "paced": []}
    for record in mitdb:
        by_split[split_of("mitdb", record.name)].append(record)
    by_split["ds2_without_202"] = [r for r in by_split["ds2"] if r.name != SAME_PERSON[1]]
    return {name: class_counts(config, records) for name, records in by_split.items()}


def prepare(config: Config) -> dict[str, Any]:
    """Prepare every database and write the counts report."""
    report: dict[str, Any] = {"databases": {}}
    for db in config.databases:
        out = config.processed_dir / db
        out.mkdir(parents=True, exist_ok=True)
        records = []
        gaps = 0
        for name in record_names(config, db):
            record, missing = prepare_record(config, db, name)
            save_record(out / f"{name}.npz", record)
            records.append(record)
            gaps += missing
        report["databases"][db] = database_summary(config, db, records, gaps)
        if db == "mitdb":
            report["splits"] = split_summary(config, records)
            report["mitdb_records_not_lead_II"] = {
                r.name: r.lead for r in records if r.lead != "MLII"
            }
    config.report_dir.mkdir(parents=True, exist_ok=True)
    (config.report_dir / "counts.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
