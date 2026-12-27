"""Model and scoring settings, read from config/train.yaml."""

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Settings:
    seed: int
    neighbours: int
    trees: int
    replicates: int
    level: float


def load_settings(path: Path = Path("config/train.yaml")) -> Settings:
    raw = yaml.safe_load(path.read_text())
    return Settings(
        seed=raw["seed"],
        neighbours=raw["neighbours"],
        trees=raw["lightgbm"]["trees"],
        replicates=raw["bootstrap"]["replicates"],
        level=raw["bootstrap"]["level"],
    )
