"""Plot a sample of beats from the training records, to check the data by eye."""

from itertools import zip_longest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from heartbeat.data.labels import CLASS_NAMES
from heartbeat.data.prepare import Config, Record, load_record, usable
from heartbeat.data.splits import DS1
from heartbeat.data.windows import cut_windows

PER_CLASS = 20
COLUMNS = 10
SEED = 0


def sample_beats(config: Config, records: list[Record], label: int) -> list[tuple[Record, int]]:
    """Up to PER_CLASS beats of one class, taking turns between records."""
    rng = np.random.default_rng(SEED)
    queues = []
    for record in records:
        at = np.flatnonzero(usable(config, record) & (record.labels == label))
        queues.append([(record, int(i)) for i in rng.permutation(at)])
    turns = [beat for turn in zip_longest(*queues) for beat in turn if beat is not None]
    return turns[:PER_CLASS]


def plot_ds1_beats(config: Config) -> Path:
    """One block of panels per class. The dotted line marks the annotated beat position."""
    records = [load_record(config.processed_dir / "mitdb" / f"{name}.npz") for name in DS1]
    before, after = config.window()
    time = np.arange(-before, after) / config.target_fs

    rows_per_class = PER_CLASS // COLUMNS
    rows = rows_per_class * len(CLASS_NAMES)
    figure, axes = plt.subplots(rows, COLUMNS, figsize=(20, 2 * rows), sharex=True, sharey=True)
    for label, name in enumerate(CLASS_NAMES):
        block = axes[label * rows_per_class : (label + 1) * rows_per_class].ravel()
        for axis, (record, i) in zip(block, sample_beats(config, records, label), strict=False):
            window = cut_windows(record.signal, record.peaks[i : i + 1], before, after)[0]
            axis.plot(time, window, color="black", linewidth=0.9)
            axis.axvline(0, color="grey", linestyle=":", linewidth=0.8)
            axis.set_title(f"{name}  ({record.symbols[i]})  record {record.name}", fontsize=9)
    figure.supxlabel("seconds from the beat position")
    figure.supylabel("height, in median beat heights")
    figure.suptitle("DS1 training beats, 20 per class. Learning project, not for diagnosis.")
    figure.tight_layout(rect=(0.012, 0, 1, 0.98))

    path = config.report_dir / "beats_ds1.png"
    figure.savefig(path, dpi=90)
    plt.close(figure)
    return path
