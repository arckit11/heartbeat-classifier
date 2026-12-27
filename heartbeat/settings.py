"""Model and scoring settings, read from config/train.yaml."""

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class CnnSettings:
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    dropout: float
    noise: float
    wander: float
    scale: float
    shift: int


@dataclass(frozen=True)
class Settings:
    seed: int
    neighbours: int
    trees: int
    replicates: int
    level: float
    cnn: CnnSettings
    folds: tuple[tuple[str, ...], ...]
    cv_seeds: tuple[int, ...]
    final_seeds: tuple[int, ...]


def load_settings(path: Path = Path("config/train.yaml")) -> Settings:
    raw = yaml.safe_load(path.read_text())
    cnn = dict(raw["cnn"])
    augment = cnn.pop("augment")
    return Settings(
        seed=raw["seed"],
        neighbours=raw["neighbours"],
        trees=raw["lightgbm"]["trees"],
        replicates=raw["bootstrap"]["replicates"],
        level=raw["bootstrap"]["level"],
        cnn=CnnSettings(**cnn, **augment),
        folds=tuple(tuple(fold) for fold in raw["folds"]),
        cv_seeds=tuple(raw["cv_seeds"]),
        final_seeds=tuple(raw["final_seeds"]),
    )
