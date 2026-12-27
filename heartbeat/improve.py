"""Round two: try to improve on version 1, choosing only on the DS1 folds.

Version 1 had already been scored on the test sets when this was designed, so version 2's test
numbers are less clean than version 1's. Both are reported.
"""

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import torch
import yaml
from numpy.typing import NDArray

from heartbeat.crossval import best_epoch
from heartbeat.data.labels import CLASS_NAMES
from heartbeat.data.prepare import Config
from heartbeat.data.splits import DS1
from heartbeat.evaluate import difference, score
from heartbeat.experiments import (
    DATABASE_NAMES,
    DISCLAIMER,
    git_state,
    judge_targets,
    side_by_side,
)
from heartbeat.final import OUTSIDE, patient_beats
from heartbeat.models.cnn import BeatNet
from heartbeat.models.features import BeatSet, load_beats
from heartbeat.models.lgbm import predict_lgbm, train_lgbm
from heartbeat.settings import Settings
from heartbeat.train import augment, default_device, epoch_order, fit, probabilities, to_tensors

SAMPLINGS = ("balanced", "sqrt_balanced")  # balanced is what version 1 used
STOPPINGS = ("epoch", "average")  # epoch is what version 1 used
TREE_METHODS = ("plain", "balanced", "sqrt_balanced")
SAMPLING_NAMES = {
    "plain": "no balancing",
    "balanced": "balanced",
    "sqrt_balanced": "halfway balanced",
}
STOPPING_NAMES = {"epoch": "shared epoch", "average": "last epochs averaged"}

Probabilities = NDArray[np.float32]
Predictions = NDArray[np.int64]
Say = Callable[[str], None]


@dataclass(frozen=True)
class RoundTwo:
    average_last: int
    members: int
    repeats: int


@dataclass(frozen=True)
class Choice:
    """Chosen on the DS1 folds; written to config/final_v2.yaml."""

    sampling: str
    stopping: str
    members: int
    m2_epochs: int  # used only with "epoch" stopping
    m3_epochs: int


def load_round_two(path: Path = Path("config/improve.yaml")) -> RoundTwo:
    return RoundTwo(**yaml.safe_load(path.read_text()))


def load_choice(path: Path = Path("config/final_v2.yaml")) -> Choice:
    return Choice(**yaml.safe_load(path.read_text()))


def average_states(states: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Element by element mean of several sets of weights. Counters are taken from the last."""
    return {
        name: torch.stack([s[name] for s in states]).mean(dim=0)
        if value.is_floating_point()
        else value
        for name, value in states[-1].items()
    }


def copy_state(model: BeatNet) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


@torch.no_grad()
def refresh_batch_norm(
    model: BeatNet,
    beats: BeatSet,
    settings: Settings,
    sampling: str,
    device: torch.device,
) -> None:
    """Averaged weights need their batch-norm statistics measured again, on training beats."""
    norms = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    model.eval()
    for norm in norms:
        norm.reset_running_stats()
        norm.momentum = None  # plain average over all batches
        norm.train()
    data = to_tensors(beats, device)
    for batch in torch.split(epoch_order(data.labels, sampling), settings.cnn.batch_size):
        beat, nearby = augment(data.beat[batch], data.nearby[batch], settings.cnn)
        model(beat, nearby, data.timing[batch])
    model.eval()


def averaged_model(
    states: list[dict[str, torch.Tensor]],
    model: BeatNet,
    beats: BeatSet,
    settings: Settings,
    sampling: str,
    device: torch.device,
) -> BeatNet:
    model.load_state_dict(average_states(states))
    refresh_batch_norm(model, beats, settings, sampling, device)
    return model


def train_one(
    beats: BeatSet,
    settings: Settings,
    round_two: RoundTwo,
    sampling: str,
    stopping: str,
    epochs: int,
    seed: int,
    use_context: bool,
    device: torch.device,
) -> BeatNet:
    """One final model, stopped the chosen way."""
    if stopping == "epoch":
        return fit(beats, settings.cnn, sampling, seed, use_context, device, epochs=epochs)
    states: list[dict[str, torch.Tensor]] = []

    def keep(epoch: int, model: BeatNet) -> None:
        if epoch > settings.cnn.epochs - round_two.average_last:
            states.append(copy_state(model))

    model = fit(beats, settings.cnn, sampling, seed, use_context, device, after_epoch=keep)
    return averaged_model(states, model, beats, settings, sampling, device)


@dataclass(frozen=True)
class FoldRun:
    by_epoch: Probabilities  # (epochs, held-out beats, classes)
    averaged: Probabilities  # (held-out beats, classes), from the averaged weights


def fold_run(
    beats: BeatSet,
    held: NDArray[np.bool_],
    settings: Settings,
    round_two: RoundTwo,
    sampling: str,
    seed: int,
    use_context: bool,
    device: torch.device,
) -> FoldRun:
    """One training run gives both stopping methods."""
    train, test = beats.take(~held), beats.take(held)
    by_epoch: list[Probabilities] = []
    states: list[dict[str, torch.Tensor]] = []

    def record(epoch: int, model: BeatNet) -> None:
        by_epoch.append(probabilities(model, test, device))
        if epoch > settings.cnn.epochs - round_two.average_last:
            states.append(copy_state(model))

    model = fit(train, settings.cnn, sampling, seed, use_context, device, after_epoch=record)
    model = averaged_model(states, model, train, settings, sampling, device)
    return FoldRun(np.stack(by_epoch), probabilities(model, test, device))


def fold_runs(
    beats: BeatSet,
    settings: Settings,
    round_two: RoundTwo,
    sampling: str,
    use_context: bool,
    device: torch.device,
    say: Say,
) -> dict[tuple[int, int], FoldRun]:
    """Every seed and fold, keyed by (seed, fold number)."""
    runs = {}
    for seed in settings.cv_seeds:
        for i, held in enumerate(fold_masks(beats, settings)):
            runs[seed, i] = fold_run(
                beats, held, settings, round_two, sampling, seed, use_context, device
            )
            say(f"  {'M3' if use_context else 'M2'} {sampling} seed {seed} fold {i + 1}")
    return runs


def fold_masks(beats: BeatSet, settings: Settings) -> list[NDArray[np.bool_]]:
    return [np.isin(beats.records, fold) for fold in settings.folds]


def shared_epoch(beats: BeatSet, settings: Settings, runs: dict[tuple[int, int], FoldRun]) -> int:
    """The median of every run's best epoch, as in version 1."""
    held = fold_masks(beats, settings)
    best = [
        best_epoch(beats.labels[held[fold]], run.by_epoch.argmax(axis=2))[0]
        for (_, fold), run in runs.items()
    ]
    return round(float(np.median(best)))


def held_out_predictions(
    beats: BeatSet,
    settings: Settings,
    runs: dict[tuple[int, int], FoldRun],
    stopping: str,
    members: int,
) -> list[Predictions]:
    """Every DS1 beat, predicted when held out. One array per seed, or one for an ensemble."""
    held = fold_masks(beats, settings)
    epoch = shared_epoch(beats, settings, runs) if stopping == "epoch" else 0
    by_seed = []
    for seed in settings.cv_seeds:
        full = np.zeros((len(beats), len(CLASS_NAMES)), dtype=np.float32)
        for i, mask in enumerate(held):
            run = runs[seed, i]
            full[mask] = run.by_epoch[epoch - 1] if stopping == "epoch" else run.averaged
        by_seed.append(full)
    if members == 1:
        return [p.argmax(axis=1) for p in by_seed]
    if members != len(by_seed):
        raise ValueError("the ensemble on the folds needs one cross-validation seed per member")
    return [np.mean(by_seed, axis=0).argmax(axis=1)]


def tree_predictions(beats: BeatSet, settings: Settings, method: str) -> Predictions:
    full = np.zeros(len(beats), dtype=np.int64)
    for held in fold_masks(beats, settings):
        model = train_lgbm(beats.take(~held), settings, method)
        full[held] = predict_lgbm(model, beats.take(held))
    return full


def variant_name(sampling: str, stopping: str, members: int) -> str:
    models = "1 model" if members == 1 else f"{members} models"
    return f"{SAMPLING_NAMES[sampling]}, {STOPPING_NAMES[stopping]}, {models}"


def write_text(path: Path, parts: list[str]) -> None:
    path.write_text("\n\n".join(part.strip() for part in parts) + "\n")


def run_comparison(
    config: Config,
    settings: Settings,
    round_two: RoundTwo,
    choice_path: Path = Path("config/final_v2.yaml"),
    say: Say = print,
) -> dict[str, Any]:
    """Compare the variants on the DS1 folds and write down the winner. Reads DS1 only."""
    device = default_device()
    beats = load_beats(config, settings, DS1)

    variants: dict[str, dict[str, Any]] = {}
    keys: dict[str, tuple[str, str, int]] = {}
    all_runs = {}
    for sampling in SAMPLINGS:
        all_runs[sampling] = fold_runs(beats, settings, round_two, sampling, True, device, say)
        for stopping in STOPPINGS:
            for members in (1, round_two.members):
                name = variant_name(sampling, stopping, members)
                predicted = held_out_predictions(
                    beats, settings, all_runs[sampling], stopping, members
                )
                variants[name] = score(beats.labels, predicted, beats.patients, settings)
                keys[name] = (sampling, stopping, members)

    chosen = max(variants, key=lambda name: variants[name]["macro_f1"])
    sampling, stopping, members = keys[chosen]
    m2_runs = fold_runs(beats, settings, round_two, sampling, False, device, say)
    m2 = score(
        beats.labels,
        held_out_predictions(beats, settings, m2_runs, stopping, members),
        beats.patients,
        settings,
    )
    choice = Choice(
        sampling,
        stopping,
        members,
        m2_epochs=shared_epoch(beats, settings, m2_runs),
        m3_epochs=shared_epoch(beats, settings, all_runs[sampling]),
    )
    trees = {
        method: score(
            beats.labels, tree_predictions(beats, settings, method), beats.patients, settings
        )
        for method in TREE_METHODS
    }

    result = {"choice": asdict(choice), "chosen": chosen, "m3": variants, "m2": m2, "m1": trees}
    out = config.report_dir.parent / "v2"
    out.mkdir(parents=True, exist_ok=True)
    (out / "cv.json").write_text(json.dumps(result, indent=2) + "\n")
    version_one = variant_name("balanced", "epoch", 1)
    write_text(
        out / "cv.md",
        [
            "# Round two, on the DS1 folds",
            DISCLAIMER,
            "Written by `heartbeat improve compare`. Training patients only. Five folds by "
            f'patient, {len(settings.cv_seeds)} seeds. Version 1 is "{version_one}".',
            "## M3 variants",
            side_by_side(variants),
            f"**Chosen: {chosen}**, the highest macro F1. The rule was fixed before the run.",
            "## M2 with the chosen settings, and M1 with each kind of balancing",
            side_by_side(
                {"M2 CNN, shape only": m2}
                | {f"M1 LightGBM, {SAMPLING_NAMES[m]}": r for m, r in trees.items()}
            ),
            "M1 in version 2 takes the same balancing as the CNN, so the two compare fairly.",
        ],
    )
    choice_path.write_text(
        "# Written by `heartbeat improve compare` from the DS1 folds.\n"
        + yaml.safe_dump(asdict(choice), sort_keys=False)
    )
    return result


def train_version_two(
    config: Config,
    settings: Settings,
    round_two: RoundTwo,
    choice: Choice,
    out: Path,
    say: Say = print,
) -> None:
    device = default_device()
    ds1, _ = patient_beats(config, settings)
    out.mkdir(parents=True, exist_ok=True)
    train_lgbm(ds1, settings, choice.sampling).save_model(str(out / "m1.txt"))
    say("M1 trained")
    for name, use_context, epochs in (
        ("m2", False, choice.m2_epochs),
        ("m3", True, choice.m3_epochs),
    ):
        for seed in range(choice.members * round_two.repeats):
            model = train_one(
                ds1,
                settings,
                round_two,
                choice.sampling,
                choice.stopping,
                epochs,
                seed,
                use_context,
                device,
            )
            torch.save(model.state_dict(), out / f"{name}_seed{seed}.pt")
            say(f"{name} seed {seed}")


def predict_version_two(
    models: Path,
    name: str,
    beats: BeatSet,
    settings: Settings,
    round_two: RoundTwo,
    choice: Choice,
) -> list[Predictions]:
    """One array per repeat. Each repeat averages the probabilities of its own members."""
    if name == "m1":
        return [predict_lgbm(lightgbm.Booster(model_file=str(models / "m1.txt")), beats)]
    device = default_device()
    repeats = []
    for repeat in range(round_two.repeats):
        each = []
        for seed in range(repeat * choice.members, (repeat + 1) * choice.members):
            model = BeatNet(name == "m3", settings.cnn.dropout)
            path = models / f"{name}_seed{seed}.pt"
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            each.append(probabilities(model.to(device), beats, device))
        repeats.append(np.mean(each, axis=0).argmax(axis=1))
    return repeats


def version_one_predictions(folder: Path, key: str, beats: BeatSet) -> dict[str, list[Predictions]]:
    """What version 1 predicted, checked to be about the same beats in the same order."""
    with np.load(folder / f"{key}.npz") as saved:
        if not (
            np.array_equal(saved["labels"], beats.labels)
            and np.array_equal(saved["records"], beats.records)
        ):
            raise ValueError(f"{key}: the saved version 1 predictions are for different beats")
        return {
            name: [run.astype(np.int64) for run in saved[name]]
            for name in ("m1", "m2", "m3")
            if name in saved.files
        }


def difference_table(gaps: dict[str, Any]) -> str:
    lines = ["| Measure | Difference | 95% interval |", "|---|---|---|"]
    for name in CLASS_NAMES:
        for measure in ("recall", "precision"):
            row = gaps[name][measure]
            low, high = row["interval"]
            value = "undefined" if row["value"] is None else f"{100 * row['value']:+.1f} points"
            ends = "undefined" if low is None else f"{100 * low:+.1f} to {100 * high:+.1f}"
            lines.append(f"| {measure.title()} {name} | {value} | {ends} |")
    low, high = gaps["macro_f1"]["interval"]
    lines.append(f"| Macro F1 | {gaps['macro_f1']['value']:+.3f} | {low:+.3f} to {high:+.3f} |")
    return "\n".join(lines)


def evaluate_version_two(
    config: Config,
    settings: Settings,
    round_two: RoundTwo,
    choice: Choice,
    models: Path,
    version_one: Path,
    predictions: Path,
) -> dict[str, Any]:
    """Score version 2 on the test sets and put it beside version 1."""
    _, ds2 = patient_beats(config, settings)
    sets: dict[str, tuple[BeatSet, tuple[str, ...]]] = {"ds2": (ds2, ("m1", "m2", "m3"))}
    for db in OUTSIDE:
        names = sorted(p.stem for p in (config.processed_dir / db).glob("*.npz"))
        sets[db] = (load_beats(config, settings, names, db), ("m1", "m3"))

    titles = {"m1": "M1 LightGBM", "m2": "M2 CNN, shape only", "m3": "M3 CNN"}
    results: dict[str, Any] = {}
    parts = [
        "# Version 1 against version 2",
        DISCLAIMER,
        "Written by `heartbeat improve evaluate`.",
        "**Version 2 was designed after version 1's test results had been seen.** Its choices "
        "were made on the DS1 folds only, but its test numbers are still less clean than "
        "version 1's. Quote them with that said.",
        f"Version 2: {variant_name(choice.sampling, choice.stopping, choice.members)}; M1 with "
        f"{SAMPLING_NAMES[choice.sampling]} weights. Repeated {round_two.repeats} times.",
    ]
    predictions.mkdir(parents=True, exist_ok=True)
    for key, (beats, wanted) in sets.items():
        old = version_one_predictions(version_one, key, beats)
        new = {
            name: predict_version_two(models, name, beats, settings, round_two, choice)
            for name in wanted
        }
        arrays: dict[str, Any] = {
            name: np.stack(runs).astype(np.int8) for name, runs in new.items()
        }
        np.savez_compressed(predictions / f"{key}.npz", **arrays)

        scored = {
            f"{name}_v{version}": score(beats.labels, runs[name], beats.patients, settings)
            for name in wanted
            for version, runs in ((1, old), (2, new))
        }
        results[key] = scored
        label = "DS2 (unseen patients)" if key == "ds2" else DATABASE_NAMES[key]
        parts.append(f"## {label}")
        parts.append(
            side_by_side(
                {
                    f"{titles[name]}, version {v}": scored[f"{name}_v{v}"]
                    for name in wanted
                    for v in (1, 2)
                }
            )
        )
        gaps = {
            "m3_v2_minus_v1": difference(
                beats.labels, new["m3"], old["m3"], beats.patients, settings
            ),
            "m3_v2_minus_m1_v2": difference(
                beats.labels, new["m3"], new["m1"], beats.patients, settings
            ),
        }
        results[key] = scored | gaps
        parts += [
            "### CNN, version 2 minus version 1",
            difference_table(gaps["m3_v2_minus_v1"]),
            "### CNN minus LightGBM, both version 2",
            difference_table(gaps["m3_v2_minus_m1_v2"]),
        ]

    parameters = sum(p.numel() for p in BeatNet(True, settings.cnn.dropout).parameters())
    targets = {
        "version_1": judge_targets(results["ds2"]["m3_v1"], parameters),
        "version_2": judge_targets(results["ds2"]["m3_v2"], parameters * choice.members),
    }
    results["targets"] = targets
    lines = ["| Target | Measure | Goal | Version 1 | Version 2 |", "|---|---|---|---|---|"]
    for one, two in zip(targets["version_1"], targets["version_2"], strict=True):
        cells = [f"{r['measured']} ({'met' if r['met'] else 'MISSED'})" for r in (one, two)]
        lines.append(
            f"| {one['target']} | {one['measure']} | {one['goal']} | " + " | ".join(cells) + " |"
        )
    parts.insert(5, "## Targets (M3 on DS2)\n\n" + "\n".join(lines))

    out = config.report_dir.parent / "v2"
    results["run"] = git_state()
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    write_text(out / "results.md", parts)
    return results
