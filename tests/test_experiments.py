import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from heartbeat.data.prepare import Config, Record, load_config, save_record
from heartbeat.data.splits import DS1, DS2, patient_id
from heartbeat.experiments import load_beats, random_split, run_e1
from heartbeat.models.lgbm import predict_lgbm, train_lgbm
from heartbeat.settings import Settings, load_settings


def made_up_record(name: str, rng: np.random.Generator) -> Record:
    """40 beats whose height gives away the class, so a model can learn them."""
    labels = np.tile([0, 0, 0, 0, 1, 2, 3, 0], 5).astype(np.int8)
    peaks = np.arange(1, len(labels) + 1) * 100
    signal = rng.normal(0, 0.01, peaks[-1] + 100).astype(np.float32)
    signal[peaks] += labels + 1
    return Record(
        name, patient_id("mitdb", name, ()), "MLII", signal, peaks, labels, labels.astype(str)
    )


@pytest.fixture(scope="module")
def config(tmp_path_factory: pytest.TempPathFactory) -> Config:
    root: Path = tmp_path_factory.mktemp("data")
    (root / "mitdb").mkdir()
    rng = np.random.default_rng(0)
    for name in (*DS1, *DS2):
        save_record(root / "mitdb" / f"{name}.npz", made_up_record(name, rng))
    return dataclasses.replace(load_config(), processed_dir=root, report_dir=root / "out" / "data")


@pytest.fixture(scope="module")
def settings() -> Settings:
    return dataclasses.replace(load_settings(), trees=10, replicates=50)


def test_random_split_has_the_asked_size_and_is_repeatable() -> None:
    chosen = random_split(100, 40, seed=0)
    assert chosen.sum() == 40
    np.testing.assert_array_equal(chosen, random_split(100, 40, seed=0))


def test_lightgbm_learns_an_easy_problem(config: Config, settings: Settings) -> None:
    train = load_beats(config, settings, DS1[:4])
    model = train_lgbm(train, settings)
    np.testing.assert_array_equal(predict_lgbm(model, train), train.labels)


def test_e1_end_to_end(config: Config, settings: Settings) -> None:
    results = run_e1(config, settings)
    patient = results["lgbm_patient_split"]
    random = results["lgbm_random_split_wrong"]
    assert patient["patients_in_both_sets"] == 1  # the known 201 and 202
    assert random["patients_in_both_sets"] > 20
    assert random["beats"] == patient["beats"] == 22 * 40
    assert random["training_beats"] == patient["training_beats"]
    assert results["lgbm_patient_split_without_202"]["beats"] == 21 * 40
    assert results["always_normal"]["classes"]["S"]["recall"] == 0.0

    out = config.report_dir.parent / "e1"
    assert json.loads((out / "results.json").read_text()) == results
    text = (out / "results.md").read_text()
    assert "WRONG" in text and "Not a medical device" in text
