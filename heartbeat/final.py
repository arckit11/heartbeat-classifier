"""Train the final models and save them, then use them to predict the test sets.

Training reads DS1 (and, for the deliberately wrong random split only, a shuffle of DS1 and DS2).
Predicting loads the saved models, so nothing can be retrained after seeing a score.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import torch
import yaml
from numpy.typing import NDArray

from heartbeat.data.prepare import Config
from heartbeat.data.splits import DS1, DS2
from heartbeat.models.cnn import BeatNet
from heartbeat.models.features import BeatSet, join, load_beats
from heartbeat.models.lgbm import predict_lgbm, train_lgbm
from heartbeat.settings import Settings
from heartbeat.train import default_device, fit, predict

OUTSIDE = ("incartdb", "svdb")


@dataclass(frozen=True)
class FinalSettings:
    """Chosen by cross-validation on DS1; written to config/final.yaml by `heartbeat train`."""

    method: str
    m2_epochs: int
    m3_epochs: int


@dataclass(frozen=True)
class TestSet:
    """One set of test beats and every model's predictions on it, one per seed."""

    beats: BeatSet
    predicted: dict[str, list[NDArray[np.int64]]]


def random_split(total: int, test: int, seed: int) -> NDArray[np.bool_]:
    """True for the beats put in the test set, chosen without looking at patients."""
    chosen = np.zeros(total, dtype=bool)
    chosen[np.random.default_rng(seed).permutation(total)[:test]] = True
    return chosen


def load_final(path: Path = Path("config/final.yaml")) -> FinalSettings:
    return FinalSettings(**yaml.safe_load(path.read_text()))


def patient_beats(config: Config, settings: Settings) -> tuple[BeatSet, BeatSet]:
    return load_beats(config, settings, DS1), load_beats(config, settings, DS2)


def shuffled_beats(ds1: BeatSet, ds2: BeatSet, settings: Settings) -> tuple[BeatSet, BeatSet]:
    """The wrong split: all DS1 and DS2 beats, divided without looking at patients."""
    everything = join([ds1, ds2])
    in_test = random_split(len(everything), len(ds2), settings.seed)
    return everything.take(~in_test), everything.take(in_test)


def train_final(
    config: Config,
    settings: Settings,
    final: FinalSettings,
    out: Path,
    say: Callable[[str], None] = print,
) -> None:
    """M1 and five seeds each of M2 and M3 on DS1; M1 and M3 again on the random split."""
    device = default_device()
    ds1, ds2 = patient_beats(config, settings)
    shuffled, _ = shuffled_beats(ds1, ds2, settings)
    out.mkdir(parents=True, exist_ok=True)

    train_lgbm(ds1, settings).save_model(str(out / "m1.txt"))
    train_lgbm(shuffled, settings).save_model(str(out / "m1_random.txt"))
    say("M1 trained")

    plan = [
        ("m2", ds1, False, final.m2_epochs),
        ("m3", ds1, True, final.m3_epochs),
        ("m3_random", shuffled, True, final.m3_epochs),
    ]
    for name, beats, use_context, epochs in plan:
        for seed in settings.final_seeds:
            model = fit(beats, settings.cnn, final.method, seed, use_context, device, epochs=epochs)
            torch.save(model.state_dict(), out / f"{name}_seed{seed}.pt")
            say(f"{name} seed {seed}: {epochs} epochs")
    (out / "trained.json").write_text(json.dumps({"device": str(device)}) + "\n")


def load_cnn(path: Path, use_context: bool, settings: Settings) -> BeatNet:
    model = BeatNet(use_context, settings.cnn.dropout)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.to(default_device())


def predict_with(
    models: Path, name: str, beats: BeatSet, settings: Settings
) -> list[NDArray[np.int64]]:
    """Predictions of a saved model: one array per seed (LightGBM has only one)."""
    if name.startswith("m1"):
        booster = lightgbm.Booster(model_file=str(models / f"{name}.txt"))
        return [predict_lgbm(booster, beats)]
    use_context = name != "m2"
    return [
        predict(
            load_cnn(models / f"{name}_seed{seed}.pt", use_context, settings),
            beats,
            default_device(),
        )
        for seed in settings.final_seeds
    ]


def predict_test_sets(config: Config, settings: Settings, models: Path) -> dict[str, TestSet]:
    """Every saved model on the test sets it is reported on, and no others."""
    ds1, ds2 = patient_beats(config, settings)
    _, shuffled_test = shuffled_beats(ds1, ds2, settings)
    plan: dict[str, tuple[BeatSet, tuple[str, ...]]] = {
        "ds2": (ds2, ("m1", "m2", "m3")),
        "random": (shuffled_test, ("m1_random", "m3_random")),
    }
    for db in OUTSIDE:
        names = sorted(p.stem for p in (config.processed_dir / db).glob("*.npz"))
        plan[db] = (load_beats(config, settings, names, db), ("m1", "m3"))
    return {
        key: TestSet(beats, {m: predict_with(models, m, beats, settings) for m in wanted})
        for key, (beats, wanted) in plan.items()
    }


def save_predictions(sets: dict[str, TestSet], out: Path) -> None:
    """Kept so reports can be rebuilt or checked beat by beat."""
    out.mkdir(parents=True, exist_ok=True)
    for key, test in sets.items():
        arrays: dict[str, Any] = {
            name: np.stack(runs).astype(np.int8) for name, runs in test.predicted.items()
        }
        arrays.update(
            labels=test.beats.labels, patients=test.beats.patients, records=test.beats.records
        )
        np.savez_compressed(out / f"{key}.npz", **arrays)
