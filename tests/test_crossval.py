import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from heartbeat.crossval import best_epoch, fold_masks, run_cross_validation
from heartbeat.data.prepare import load_config, save_record
from heartbeat.data.splits import DS1
from heartbeat.models.features import load_beats
from heartbeat.settings import Settings, load_settings
from tests.test_experiments import made_up_record


def quick_settings() -> Settings:
    settings = load_settings()
    cnn = dataclasses.replace(settings.cnn, epochs=2, batch_size=256)
    return dataclasses.replace(settings, cnn=cnn, cv_seeds=(0,), replicates=50)


def test_folds_cover_every_ds1_record_once() -> None:
    folds = load_settings().folds
    assert len(folds) == 5
    assert sorted(record for fold in folds for record in fold) == sorted(DS1)


@pytest.mark.skipif(not load_config().processed_dir.exists(), reason="no data downloaded")
def test_every_fold_has_s_and_f_beats_to_score() -> None:
    beats = load_beats(load_config(), load_settings(), DS1)
    for held in fold_masks(beats, load_settings()):
        counts = np.bincount(beats.labels[held], minlength=4)
        assert counts[1] > 0 and counts[3] > 0


def test_best_epoch_is_the_first_with_the_highest_macro_f1() -> None:
    true = np.array([0, 1, 2, 3])
    by_epoch = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 1, 2, 3]])
    epoch, curve = best_epoch(true, by_epoch)
    assert epoch == 2
    assert curve[1] == 1.0 and curve[0] < 0.2


def test_cross_validation_end_to_end(tmp_path: Path) -> None:
    (tmp_path / "mitdb").mkdir()
    rng = np.random.default_rng(0)
    for name in DS1:  # only DS1 exists, so reading a test record would fail
        save_record(tmp_path / "mitdb" / f"{name}.npz", made_up_record(name, rng))
    config = dataclasses.replace(
        load_config(), processed_dir=tmp_path, report_dir=tmp_path / "out" / "data"
    )
    final = tmp_path / "final.yaml"

    e3 = run_cross_validation(config, quick_settings(), final)

    assert e3["beats"] == 22 * 40
    assert set(e3["methods"]) == {"plain", "class_weights", "balanced"}
    chosen = yaml.safe_load(final.read_text())
    assert chosen["method"] == e3["chosen"]
    assert chosen["m3_epochs"] == e3["methods"][e3["chosen"]]["epoch"]
    assert chosen["m2_epochs"] == e3["m2"]["epoch"]

    out = tmp_path / "out" / "e3"
    folds = json.loads((out / "folds.json").read_text())
    assert len(folds) == 4 * 5  # three methods for M3, then M2; five folds, one seed
    assert all(len(f["macro_f1_by_epoch"]) == 2 for f in folds)
    assert json.loads((out / "results.json").read_text()) == e3
    assert "training patients" in (out / "results.md").read_text()
