"""The two result charts. Static images, so every bar carries its value."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from heartbeat.data.labels import CLASS_NAMES
from heartbeat.models.features import BeatSet

SURFACE, TEXT, SECONDARY, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
SPLITS = (
    ("patient_split", "Unseen patients", BLUE),
    ("random_split_wrong", "Beats shuffled at random (wrong)", ORANGE),
)
EXAMPLES = 8


def plot_recall(path: Path, e1: dict[str, Any]) -> None:
    """Recall for each class, random split against patient split, with patient intervals."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, facecolor=SURFACE)
    height, gap = 0.36, 0.02
    for axis, (key, title) in zip(axes, (("lgbm", "M1 LightGBM"), ("cnn", "M3 CNN")), strict=True):
        for offset, (split, label, colour) in zip((-1, 1), SPLITS, strict=True):
            for row, name in enumerate(CLASS_NAMES):
                cell = e1[f"{key}_{split}"]["classes"][name]
                value = 100 * cell["recall"]
                low, high = (100 * v for v in cell["recall_interval"])
                at = row + offset * (height + gap) / 2
                axis.barh(at, value, height, color=colour, label=label if row == 0 else None)
                axis.plot([low, high], [at, at], color=TEXT, linewidth=1)
                axis.text(110, at, f"{value:.1f}%", va="center", ha="right", color=TEXT, fontsize=9)
        axis.set_title(title, color=TEXT, fontsize=11, loc="left")
        axis.set_xlim(0, 111)
        axis.set_xticks([0, 25, 50, 75, 100])
        axis.set_yticks(range(len(CLASS_NAMES)), [f"class {n}" for n in CLASS_NAMES])
        axis.set_xlabel("recall (%)", color=SECONDARY)
        axis.tick_params(colors=SECONDARY, length=0)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[0].invert_yaxis()
    figure.suptitle("Recall by class: unseen patients against shuffled beats", color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncols=2, frameon=False, labelcolor=TEXT)
    figure.text(
        0.5,
        0.085,
        "Black lines: 95% intervals from resampling patients. Learning project, not for diagnosis.",
        ha="center",
        color=SECONDARY,
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.12, 1, 0.97))
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_worst_patients(
    path: Path, beats: BeatSet, predicted: NDArray[np.int64], records: list[str]
) -> None:
    """For each record: missed and false S and V beats over that patient's usual normal beat."""
    normal, s, v = (CLASS_NAMES.index(name) for name in ("N", "S", "V"))
    true = beats.labels
    kinds = [
        ("missed S", (true == s) & (predicted != s)),
        ("false S", (true != s) & (predicted == s)),
        ("missed V", (true == v) & (predicted != v)),
        ("false V", (true != v) & (predicted == v)),
    ]
    rows = max(len(records), 1)
    figure, axes = plt.subplots(
        rows, len(kinds), figsize=(13, 2.2 * rows), sharex=True, sharey=True, squeeze=False,
        facecolor=SURFACE,
    )  # fmt: skip
    time = np.arange(beats.shape.shape[1]) / 128 - 0.28
    rng = np.random.default_rng(0)
    for row, record in enumerate(records):
        here = beats.records == record
        usual = here & (beats.labels == normal)
        for axis, (kind, wrong) in zip(axes[row], kinds, strict=True):
            at = np.flatnonzero(here & wrong)
            for i in rng.permutation(at)[:EXAMPLES]:
                axis.plot(time, beats.shape[i], color=BLUE, linewidth=0.8, alpha=0.7)
            if usual.any():
                axis.plot(
                    time,
                    np.median(beats.shape[usual], axis=0),
                    color=TEXT,
                    linestyle="--",
                    linewidth=1.2,
                )
            axis.set_title(f"record {record}: {kind} ({len(at):,})", color=TEXT, fontsize=9)
            axis.tick_params(colors=SECONDARY, labelsize=8, length=0)
            axis.grid(color=GRID, linewidth=0.6)
            for spine in axis.spines.values():
                spine.set_visible(False)
    figure.supxlabel("seconds from the beat position", color=SECONDARY, fontsize=9)
    figure.suptitle(
        "Blue: beats M3 got wrong (seed 0). Dashed: this patient's median normal beat. "
        "Learning project, not for diagnosis.",
        color=TEXT,
        fontsize=10,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.98))
    figure.savefig(path, dpi=100)
    plt.close(figure)
