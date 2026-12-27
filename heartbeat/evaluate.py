"""Scores for each class, with intervals, and the tables that show them."""

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from heartbeat.bootstrap import (
    Counts,
    confusion,
    interval,
    per_patient_confusion,
    resampled_confusions,
)
from heartbeat.data.labels import CLASS_NAMES
from heartbeat.settings import Settings

MEASURES = ("recall", "precision", "f1")


def divide(top: NDArray[Any], bottom: NDArray[Any]) -> NDArray[np.float64]:
    """top / bottom, or NaN where bottom is zero."""
    result = np.full(np.broadcast(top, bottom).shape, np.nan)
    np.divide(top, bottom, out=result, where=bottom != 0)
    return result


def metrics(matrix: Counts) -> dict[str, NDArray[np.float64]]:
    """Works on one confusion matrix or a stack of them.

    Recall is undefined (NaN) for a class with no beats, precision for a class never predicted.
    """
    right = np.diagonal(matrix, axis1=-2, axis2=-1)
    true = matrix.sum(axis=-1)
    predicted = matrix.sum(axis=-2)
    f1 = divide(2 * right, true + predicted)
    return {
        "recall": divide(right, true),
        "precision": divide(right, predicted),
        "f1": f1,
        "macro_f1": f1.mean(axis=-1),
        "accuracy": divide(right.sum(axis=-1), true.sum(axis=-1)),
    }


def largest_patient_share(true: Counts, patients: NDArray[np.str_]) -> list[float | None]:
    """For each class, the fraction of its beats that come from its single biggest patient."""
    counts = per_patient_confusion(true, true, patients).sum(axis=2)  # patients by classes
    return [number(v) for v in divide(counts.max(axis=0), counts.sum(axis=0))]


def number(value: float) -> float | None:
    """For JSON, which has no NaN."""
    return None if np.isnan(value) else round(float(value), 4)


def mean_of_runs(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Average over the first axis (one entry per run), skipping undefined values."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Mean of empty slice")
        result: NDArray[np.float64] = np.nanmean(values, axis=0)
    return result


def run_metrics(
    true: Counts, runs: Sequence[Counts], patients: NDArray[np.str_], settings: Settings
) -> tuple[list[dict[str, NDArray[np.float64]]], list[dict[str, NDArray[np.float64]]]]:
    """For each run: its scores, and its scores on every resample of patients.

    The same seed is used throughout, so every run is scored on the same draws.
    """
    points = [metrics(confusion(true, run)) for run in runs]
    draws = [
        metrics(
            resampled_confusions(
                per_patient_confusion(true, run, patients), settings.replicates, settings.seed
            )
        )
        for run in runs
    ]
    return points, draws


def score(
    true: Counts,
    predicted: Counts | Sequence[Counts],
    patients: NDArray[np.str_],
    settings: Settings,
) -> dict[str, Any]:
    """Everything reported about one model's predictions, ready to save.

    Several runs (one per seed) are scored one by one and then averaged.
    """
    runs = [predicted] if isinstance(predicted, np.ndarray) else list(predicted)
    matrix = np.mean([confusion(true, run) for run in runs], axis=0)
    points, draws = run_metrics(true, runs, patients, settings)
    by_run = {name: np.stack([p[name] for p in points]) for name in points[0]}
    point = {name: mean_of_runs(values) for name, values in by_run.items()}
    ends = {
        name: interval(mean_of_runs(np.stack([d[name] for d in draws])), settings.level)
        for name in draws[0]
    }

    shares = largest_patient_share(true, patients)
    classes: dict[str, Any] = {}
    for i, name in enumerate(CLASS_NAMES):
        classes[name] = {"beats": int(round(matrix[i].sum())), "from_one_patient": shares[i]}
        for measure in MEASURES:
            classes[name][measure] = number(point[measure][i])
            classes[name][f"{measure}_interval"] = [number(v) for v in ends[measure][:, i]]
            if len(runs) > 1:
                classes[name][f"{measure}_seeds"] = spread(by_run[measure][:, i])

    percent = 100 * divide(matrix, matrix.sum(axis=1, keepdims=True))
    result = {
        "beats": int(round(matrix.sum())),
        "patients": len(np.unique(patients)),
        "classes": classes,
        "macro_f1": number(float(point["macro_f1"])),
        "macro_f1_interval": [number(v) for v in ends["macro_f1"]],
        "accuracy": number(float(point["accuracy"])),
        "accuracy_interval": [number(v) for v in ends["accuracy"]],
        "confusion": np.rint(matrix).astype(int).tolist(),
        "confusion_row_percent": [[number(v) for v in row] for row in percent],
    }
    if len(runs) > 1:
        result["seeds"] = len(runs)
        result["macro_f1_seeds"] = spread(by_run["macro_f1"])
    return result


def spread(values: NDArray[np.float64]) -> list[float | None]:
    """Lowest and highest value among the runs."""
    defined = values[~np.isnan(values)]
    if not len(defined):
        return [None, None]
    return [number(defined.min()), number(defined.max())]


def difference(
    true: Counts,
    first: Sequence[Counts],
    second: Sequence[Counts],
    patients: NDArray[np.str_],
    settings: Settings,
) -> dict[str, Any]:
    """first minus second, with an interval from scoring both on the same draws of patients."""
    sides = [run_metrics(true, runs, patients, settings) for runs in (first, second)]

    def one(name: str, i: int | None) -> dict[str, Any]:
        at = slice(None) if i is None else i
        values = []
        for points, draws in sides:
            point = mean_of_runs(np.stack([p[name] for p in points]))
            drawn = mean_of_runs(np.stack([d[name] for d in draws]))
            values.append((point, drawn) if i is None else (point[at], drawn[:, at]))
        (point_a, drawn_a), (point_b, drawn_b) = values
        return {
            "value": number(float(point_a - point_b)),
            "interval": [number(v) for v in interval(drawn_a - drawn_b, settings.level)],
        }

    result: dict[str, Any] = {
        name: {measure: one(measure, i) for measure in MEASURES}
        for i, name in enumerate(CLASS_NAMES)
    }
    result["macro_f1"] = one("macro_f1", None)
    return result


def percent(value: float | None) -> str:
    return "undefined" if value is None else f"{100 * value:.1f}%"


def with_interval(value: float | None, ends: list[float | None]) -> str:
    if value is None:
        return percent(value)
    return f"{percent(value)} ({percent(ends[0])} to {percent(ends[1])})"


def markdown(title: str, result: dict[str, Any]) -> str:
    """Recall and precision for each class first, accuracy last."""
    lines = [
        f"## {title}",
        "",
        f"{result['beats']:,} beats from {result['patients']} patients.",
        *(
            [f"Average of {result['seeds']} seeds. Intervals are for that average."]
            if "seeds" in result
            else []
        ),
        "",
        "| Class | Beats | Most from one patient | Recall | Precision | F1 |",
        "|---|---|---|---|---|---|",
    ]
    for name, row in result["classes"].items():
        cells = [with_interval(row[m], row[f"{m}_interval"]) for m in MEASURES]
        start = f"| {name} | {row['beats']:,} | {percent(row['from_one_patient'])} | "
        lines.append(start + " | ".join(cells) + " |")
    if "seeds" in result:
        lines += ["", "Lowest to highest seed:", ""]
        lines += ["| Class | Recall | Precision | F1 |", "|---|---|---|---|"]
        for name, row in result["classes"].items():
            cells = [
                f"{percent(row[f'{m}_seeds'][0])} to {percent(row[f'{m}_seeds'][1])}"
                for m in MEASURES
            ]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lowest, highest = result["macro_f1_seeds"]
        lines += ["", f"Macro F1 across seeds: {lowest:.3f} to {highest:.3f}."]
    low, high = result["macro_f1_interval"]
    lines += [
        "",
        f"Macro F1: {result['macro_f1']:.3f} ({low:.3f} to {high:.3f}). "
        f"Accuracy: {with_interval(result['accuracy'], result['accuracy_interval'])}.",
        "",
        "| True \\ predicted | " + " | ".join(CLASS_NAMES) + " |",
        "|---|" + "---|" * len(CLASS_NAMES),
    ]
    for name, counts, shares in zip(
        CLASS_NAMES, result["confusion"], result["confusion_row_percent"], strict=True
    ):
        cells = [
            f"{n:,} ({'undefined' if s is None else f'{s:.1f}%'})"
            for n, s in zip(counts, shares, strict=True)
        ]
        lines.append(f"| **{name}** | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
