"""E3: five-fold cross-validation by patient inside DS1, to choose how to treat rare classes.

Only DS1 is read here. The test sets play no part in any choice.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from heartbeat.bootstrap import confusion, interval, per_patient_confusion, resampled_confusions
from heartbeat.data.labels import CLASS_NAMES
from heartbeat.data.prepare import Config
from heartbeat.data.splits import DS1
from heartbeat.evaluate import metrics, number, percent, score, with_interval
from heartbeat.experiments import load_beats
from heartbeat.models.cnn import BeatNet
from heartbeat.models.features import BeatSet
from heartbeat.settings import Settings
from heartbeat.train import METHODS, default_device, fit, predict

Predictions = NDArray[np.int64]
NAMES = {"plain": "Plain loss", "class_weights": "Class weights", "balanced": "Balanced sampling"}


@dataclass(frozen=True)
class CrossValidation:
    """One model and method, over every seed and fold."""

    best_epochs: list[int]  # one per seed and fold
    epoch: int  # their median, shared by every fold
    pooled: list[Predictions]  # per seed: every DS1 beat, predicted when it was held out
    folds: list[dict[str, Any]]  # what is saved about each run


def fold_masks(beats: BeatSet, settings: Settings) -> list[NDArray[np.bool_]]:
    """True for the beats each fold holds out."""
    held = [np.isin(beats.records, fold) for fold in settings.folds]
    if not (np.sum(held, axis=0) == 1).all():
        raise ValueError("every beat must be held out by exactly one fold")
    return held


def best_epoch(true: Predictions, by_epoch: Predictions) -> tuple[int, list[float]]:
    """The first epoch (counted from 1) with the highest macro F1, and the whole curve."""
    curve = [float(metrics(confusion(true, row))["macro_f1"]) for row in by_epoch]
    return int(np.nanargmax(curve)) + 1, curve


def run_fold(
    beats: BeatSet,
    held: NDArray[np.bool_],
    settings: Settings,
    method: str,
    seed: int,
    use_context: bool,
    device: torch.device,
) -> Predictions:
    """Train on the other folds, and predict the held-out beats after every epoch."""
    test = beats.take(held)
    by_epoch: list[Predictions] = []

    def record(epoch: int, model: BeatNet) -> None:
        by_epoch.append(predict(model, test, device))

    fit(beats.take(~held), settings.cnn, method, seed, use_context, device, after_epoch=record)
    return np.stack(by_epoch)


def cross_validate(
    beats: BeatSet,
    settings: Settings,
    method: str,
    use_context: bool,
    device: torch.device,
    say: Callable[[str], None] = print,
) -> CrossValidation:
    held = fold_masks(beats, settings)
    runs: dict[tuple[int, int], Predictions] = {}
    folds = []
    for seed in settings.cv_seeds:
        for i, mask in enumerate(held):
            by_epoch = run_fold(beats, mask, settings, method, seed, use_context, device)
            epoch, curve = best_epoch(beats.labels[mask], by_epoch)
            runs[seed, i] = by_epoch
            folds.append(
                {
                    "model": "M3" if use_context else "M2",
                    "method": method,
                    "seed": seed,
                    "fold": i + 1,
                    "held_out_records": list(settings.folds[i]),
                    "best_epoch": epoch,
                    "macro_f1_by_epoch": [round(v, 4) for v in curve],
                    "confusion_at_best_epoch": confusion(
                        beats.labels[mask], by_epoch[epoch - 1]
                    ).tolist(),
                }
            )
            say(f"  {method} seed {seed} fold {i + 1}: best epoch {epoch}, {max(curve):.3f}")

    best_epochs = [f["best_epoch"] for f in folds]
    shared = round(float(np.median(best_epochs)))
    for run in folds:
        mask = held[run["fold"] - 1]
        at_shared = runs[run["seed"], run["fold"] - 1][shared - 1]
        run["confusion_at_shared_epoch"] = confusion(beats.labels[mask], at_shared).tolist()

    pooled = []
    for seed in settings.cv_seeds:
        full = np.zeros(len(beats), dtype=np.int64)
        for i, mask in enumerate(held):
            full[mask] = runs[seed, i][shared - 1]
        pooled.append(full)
    return CrossValidation(best_epochs, shared, pooled, folds)


def summarise(beats: BeatSet, result: CrossValidation, settings: Settings) -> dict[str, Any]:
    """Scores over all seeds together. Intervals resample patients."""
    seeds = len(result.pooled)
    pooled = score(
        np.tile(beats.labels, seeds),
        np.concatenate(result.pooled),
        np.tile(beats.patients, seeds),
        settings,
    )
    by_seed = [
        number(float(metrics(confusion(beats.labels, p))["macro_f1"])) for p in result.pooled
    ]
    return {
        "epoch": result.epoch,
        "best_epochs": result.best_epochs,
        "classes": {
            name: {k: v for k, v in row.items() if k not in ("beats", "from_one_patient")}
            for name, row in pooled["classes"].items()
        },
        "macro_f1": pooled["macro_f1"],
        "macro_f1_interval": pooled["macro_f1_interval"],
        "macro_f1_by_seed": by_seed,
        "accuracy": pooled["accuracy"],
        "accuracy_interval": pooled["accuracy_interval"],
        "confusion_all_seeds": pooled["confusion"],
    }


def macro_f1_difference(
    beats: BeatSet, first: CrossValidation, second: CrossValidation, settings: Settings
) -> list[float | None]:
    """Interval for first minus second, scoring both on the same draws of patients."""
    draws = []
    for result in (first, second):
        per_patient = per_patient_confusion(
            np.tile(beats.labels, len(result.pooled)),
            np.concatenate(result.pooled),
            np.tile(beats.patients, len(result.pooled)),
        )
        totals = resampled_confusions(per_patient, settings.replicates, settings.seed)
        draws.append(metrics(totals)["macro_f1"])
    return [number(v) for v in interval(draws[0] - draws[1], settings.level)]


def report(e3: dict[str, Any], settings: Settings) -> str:
    methods = e3["methods"]
    chosen = e3["chosen"]
    header = "| Measure | " + " | ".join(NAMES[m] for m in methods) + " |"
    rule = "|---" * (len(methods) + 1) + "|"
    lines = [
        "# E3: how should rare classes be treated?",
        "",
        "Learning project. Not a medical device. Not for diagnosis.",
        "",
        "Written by `heartbeat train`. Model M3, five folds by patient inside DS1, "
        f"{len(settings.cv_seeds)} seeds. These are training patients, not the test.",
        f"Intervals are {settings.level:.0%}, from {settings.replicates:,} resamples of patients.",
        "",
        header,
        rule,
    ]
    for name in CLASS_NAMES:
        for measure in ("recall", "precision"):
            cells = [
                with_interval(
                    r["classes"][name][measure], r["classes"][name][f"{measure}_interval"]
                )
                for r in methods.values()
            ]
            lines.append(f"| {measure.title()} {name} | " + " | ".join(cells) + " |")
    lines.append(
        "| Macro F1 | "
        + " | ".join(
            f"{r['macro_f1']:.3f} ({r['macro_f1_interval'][0]:.3f} to "
            f"{r['macro_f1_interval'][1]:.3f})"
            for r in methods.values()
        )
        + " |"
    )
    lines.append(
        "| Macro F1 by seed | "
        + " | ".join(", ".join(f"{v:.3f}" for v in r["macro_f1_by_seed"]) for r in methods.values())
        + " |"
    )
    lines.append(
        "| Accuracy | " + " | ".join(percent(r["accuracy"]) for r in methods.values()) + " |"
    )
    lines.append("| Shared epoch | " + " | ".join(str(r["epoch"]) for r in methods.values()) + " |")

    lines += [
        "",
        f"**Chosen: {NAMES[chosen]}**, the highest macro F1. The rule was fixed before the run.",
        "",
        "Difference in macro F1 from the chosen method, on the same draws of patients. An "
        "interval that includes 0 means these folds cannot tell the two apart.",
        "",
        "| Chosen minus | Interval |",
        "|---|---|",
    ]
    for method, ends in e3["chosen_minus"].items():
        lines.append(f"| {NAMES[method]} | {ends[0]:+.3f} to {ends[1]:+.3f} |")

    m2 = e3["m2"]
    lines += [
        "",
        f"## M2 (shape only) with {NAMES[chosen].lower()}, same folds",
        "",
        "| Class | M2 recall | M2 precision | M3 recall | M3 precision |",
        "|---|---|---|---|---|",
    ]
    for name in CLASS_NAMES:
        cells = [
            percent(r["classes"][name][measure])
            for r in (m2, methods[chosen])
            for measure in ("recall", "precision")
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append(
        f"\nMacro F1: M2 {m2['macro_f1']:.3f}, M3 {methods[chosen]['macro_f1']:.3f}. "
        f"M2's shared epoch: {m2['epoch']}."
    )
    return "\n".join(lines) + "\n"


def run_cross_validation(
    config: Config, settings: Settings, final_path: Path = Path("config/final.yaml")
) -> dict[str, Any]:
    """Run E3, then M2 with the chosen method. Writes the reports and the chosen settings."""
    device = default_device()
    beats = load_beats(config, settings, DS1)
    runs = {m: cross_validate(beats, settings, m, True, device) for m in METHODS}
    methods = {m: summarise(beats, run, settings) for m, run in runs.items()}
    chosen = max(METHODS, key=lambda m: methods[m]["macro_f1"])
    m2 = cross_validate(beats, settings, chosen, False, device)

    e3: dict[str, Any] = {
        "device": str(device),
        "beats": len(beats),
        "methods": methods,
        "chosen": chosen,
        "chosen_minus": {
            m: macro_f1_difference(beats, runs[chosen], runs[m], settings)
            for m in METHODS
            if m != chosen
        },
        "m2": summarise(beats, m2, settings),
    }
    out = config.report_dir.parent / "e3"
    out.mkdir(parents=True, exist_ok=True)
    folds = [fold for run in [*runs.values(), m2] for fold in run.folds]
    (out / "folds.json").write_text(json.dumps(folds) + "\n")
    (out / "results.json").write_text(json.dumps(e3, indent=2) + "\n")
    (out / "results.md").write_text(report(e3, settings))
    final_path.write_text(
        "# Written by `heartbeat train` from the DS1 folds. The final models use these.\n"
        "# Each trains on all of DS1, on the same learning-rate curve, and stops at its epoch.\n"
        f"method: {chosen}\n"
        f"m2_epochs: {m2.epoch}\n"
        f"m3_epochs: {runs[chosen].epoch}\n"
    )
    return e3
