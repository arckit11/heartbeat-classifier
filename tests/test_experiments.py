import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from heartbeat.data.prepare import Config, Record, load_config, save_record
from heartbeat.data.splits import DS1, DS2, patient_id
from heartbeat.experiments import judge_targets, patient_errors, write_reports
from heartbeat.final import (
    FinalSettings,
    predict_test_sets,
    random_split,
    save_predictions,
    train_final,
)
from heartbeat.models.features import BeatSet, load_beats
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
    rng = np.random.default_rng(0)
    others = {"incartdb": ("I01", "I02", "I03"), "svdb": ("800", "801", "802")}
    for db, names in {"mitdb": (*DS1, *DS2), **others}.items():
        (root / db).mkdir()
        for name in names:
            record = made_up_record(name, rng)
            if db != "mitdb":
                record = dataclasses.replace(record, patient=f"{db}-{name}")
            save_record(root / db / f"{name}.npz", record)
    return dataclasses.replace(load_config(), processed_dir=root, report_dir=root / "out" / "data")


@pytest.fixture(scope="module")
def settings() -> Settings:
    settings = load_settings()
    cnn = dataclasses.replace(settings.cnn, epochs=2, batch_size=256)
    return dataclasses.replace(settings, cnn=cnn, trees=10, replicates=50, final_seeds=(0, 1))


def test_random_split_has_the_asked_size_and_is_repeatable() -> None:
    chosen = random_split(100, 40, seed=0)
    assert chosen.sum() == 40
    np.testing.assert_array_equal(chosen, random_split(100, 40, seed=0))


def test_lightgbm_learns_an_easy_problem(config: Config, settings: Settings) -> None:
    train = load_beats(config, settings, DS1[:4])
    model = train_lgbm(train, settings)
    np.testing.assert_array_equal(predict_lgbm(model, train), train.labels)


def test_final_reports_end_to_end(config: Config, settings: Settings, tmp_path: Path) -> None:
    final = FinalSettings(method="balanced", m2_epochs=1, m3_epochs=2)
    train_final(config, settings, final, tmp_path / "models", say=lambda _: None)
    sets = predict_test_sets(config, settings, tmp_path / "models")
    save_predictions(sets, tmp_path / "predictions")
    written = write_reports(config, settings, final, sets)

    assert set(sets) == {"ds2", "random", "incartdb", "svdb"}
    assert set(sets["ds2"].predicted) == {"m1", "m2", "m3"}
    assert len(sets["ds2"].predicted["m3"]) == 2  # one per seed
    with np.load(tmp_path / "predictions" / "ds2.npz") as saved:
        assert saved["m3"].shape == (2, 22 * 40)

    results = written["e1"]
    for model in ("lgbm", "cnn"):
        patient = results[f"{model}_patient_split"]
        random = results[f"{model}_random_split_wrong"]
        assert patient["patients_in_both_sets"] == 1  # the known 201 and 202
        assert random["patients_in_both_sets"] > 20
        assert random["beats"] == patient["beats"] == 22 * 40
        assert random["training_beats"] == patient["training_beats"]
        assert results[f"{model}_patient_split_without_202"]["beats"] == 21 * 40
    assert results["always_normal"]["classes"]["S"]["recall"] == 0.0
    assert results["cnn_patient_split"]["seeds"] == 2

    out = config.report_dir.parent
    assert json.loads((out / "e1" / "results.json").read_text()) == results
    text = (out / "e1" / "results.md").read_text()
    assert "WRONG" in text and "Not a medical device" in text
    for folder in ("e1", "e2", "e4", "e5"):
        assert "Not a medical device" in (out / folder / "results.md").read_text()
    for chart in ("e1/recall.png", "e5/worst_patients.png"):
        assert (out / chart).stat().st_size > 10_000
    e4 = json.loads((out / "e4" / "results.json").read_text())
    assert e4["svdb"]["m3"]["beats"] == 3 * 40
    assert len(json.loads((out / "e5" / "results.json").read_text())["worst"]) == 5
    assert [r["target"] for r in written["targets"]] == ["T1", "T1", "T2", "T2", "T3", "T4"]
    assert json.loads((out / "run.json").read_text())["seeds"] == [0, 1]


def test_worst_patients_are_ranked_by_missed_and_false_s_and_v() -> None:
    labels = np.array([0, 1, 2, 0, 1, 2])
    blank = np.zeros((6, 1), dtype=np.float32)
    records = np.array(["a", "a", "a", "b", "b", "b"])
    beats = BeatSet(blank, blank, blank, labels, records, records)
    perfect_on_a = np.array([0, 1, 2, 1, 0, 2])  # b: one false S, one missed S
    worse = patient_errors(beats, [perfect_on_a, labels])  # two seeds, one of them perfect
    assert [r["record"] for r in worse] == ["b", "a"]
    assert (worse[0]["missed_s"], worse[0]["false_s"], worse[0]["s_v_errors"]) == (0.5, 0.5, 1.0)
    assert worse[0]["share_wrong"] == pytest.approx(1 / 3, abs=1e-4)


def test_a_target_is_missed_when_below_its_goal() -> None:
    cell: dict[str, Any] = {"recall": 0.9, "precision": 0.39}
    cell |= {"recall_interval": [0.8, 1.0], "precision_interval": [0.2, 0.5]}
    m3 = {"classes": {"S": cell, "V": cell}, "macro_f1": 0.6, "macro_f1_interval": [0.5, 0.7]}
    met = [row["met"] for row in judge_targets(m3, parameters=2_000_000)]
    # V recall, V precision, S recall, S precision, macro F1 (must be above), size
    assert met == [True, False, True, False, False, False]
