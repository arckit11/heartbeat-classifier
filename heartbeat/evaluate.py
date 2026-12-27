"""Scores for each class, with intervals, and the tables that show them."""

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


def score(
    true: Counts, predicted: Counts, patients: NDArray[np.str_], settings: Settings
) -> dict[str, Any]:
    """Everything reported about one set of predictions, ready to save."""
    matrix = confusion(true, predicted)
    point = metrics(matrix)
    draws = metrics(
        resampled_confusions(
            per_patient_confusion(true, predicted, patients), settings.replicates, settings.seed
        )
    )
    ends = {name: interval(values, settings.level) for name, values in draws.items()}

    shares = largest_patient_share(true, patients)
    classes: dict[str, Any] = {}
    for i, name in enumerate(CLASS_NAMES):
        classes[name] = {"beats": int(matrix[i].sum()), "from_one_patient": shares[i]}
        for measure in MEASURES:
            classes[name][measure] = number(point[measure][i])
            classes[name][f"{measure}_interval"] = [number(v) for v in ends[measure][:, i]]

    percent = 100 * divide(matrix, matrix.sum(axis=1, keepdims=True))
    return {
        "beats": int(matrix.sum()),
        "patients": len(np.unique(patients)),
        "classes": classes,
        "macro_f1": number(float(point["macro_f1"])),
        "macro_f1_interval": [number(v) for v in ends["macro_f1"]],
        "accuracy": number(float(point["accuracy"])),
        "accuracy_interval": [number(v) for v in ends["accuracy"]],
        "confusion": matrix.tolist(),
        "confusion_row_percent": [[number(v) for v in row] for row in percent],
    }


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
        "",
        "| Class | Beats | Most from one patient | Recall | Precision | F1 |",
        "|---|---|---|---|---|---|",
    ]
    for name, row in result["classes"].items():
        cells = [with_interval(row[m], row[f"{m}_interval"]) for m in MEASURES]
        start = f"| {name} | {row['beats']:,} | {percent(row['from_one_patient'])} | "
        lines.append(start + " | ".join(cells) + " |")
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
