import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from heartbeat.data.prepare import Config
from heartbeat.data.splits import DS1
from heartbeat.final import FinalSettings, predict_test_sets, save_predictions, train_final
from heartbeat.improve import (
    FoldRun,
    RoundTwo,
    average_states,
    evaluate_version_two,
    held_out_predictions,
    load_choice,
    load_round_two,
    run_comparison,
    train_version_two,
)
from heartbeat.models.features import load_beats
from heartbeat.models.lgbm import rare_class_weights
from heartbeat.settings import Settings, load_settings

# pytest finds these fixtures by name.
from tests.test_experiments import config  # noqa: F401


def quick_settings() -> Settings:
    settings = load_settings()
    cnn = dataclasses.replace(settings.cnn, epochs=2, batch_size=256)
    return dataclasses.replace(
        settings, cnn=cnn, trees=10, replicates=50, cv_seeds=(0, 1), final_seeds=(0, 1)
    )


def test_the_round_two_ensemble_fits_the_cross_validation_seeds() -> None:
    assert load_round_two().members == len(load_settings().cv_seeds)


def test_weights_are_averaged_and_counters_kept() -> None:
    first = {"w": torch.tensor([1.0, 3.0]), "count": torch.tensor(5)}
    last = {"w": torch.tensor([3.0, 5.0]), "count": torch.tensor(9)}
    mean = average_states([first, last])
    assert mean["w"].tolist() == [2.0, 4.0]
    assert mean["count"].item() == 9


def test_tree_weights_match_the_kind_of_balancing() -> None:
    labels = np.array([0] * 12 + [1] * 3 + [2])  # 16 beats, no F
    assert rare_class_weights(labels, "plain") is None
    balanced = rare_class_weights(labels, "balanced")
    halfway = rare_class_weights(labels, "sqrt_balanced")
    assert balanced is not None and halfway is not None
    np.testing.assert_allclose(balanced[[0, 12, 15]], [16 / 48, 16 / 12, 4.0])
    np.testing.assert_allclose(halfway, np.sqrt(balanced))


def test_an_ensemble_averages_probabilities_before_choosing() -> None:
    settings = dataclasses.replace(quick_settings(), folds=(("a",),))
    labels = np.array([0, 1])
    blank = np.zeros((2, 1), dtype=np.float32)
    records = np.array(["a", "a"])
    from heartbeat.models.features import BeatSet

    beats = BeatSet(blank, blank, blank, labels, records, records)
    sure = np.array([[0.9, 0.1, 0, 0], [0.1, 0.9, 0, 0]], dtype=np.float32)
    wrong = np.array([[0.4, 0.6, 0, 0], [0.6, 0.4, 0, 0]], dtype=np.float32)
    runs = {(0, 0): FoldRun(sure[None], sure), (1, 0): FoldRun(wrong[None], wrong)}

    one_each = held_out_predictions(beats, settings, runs, "average", members=1)
    assert [p.tolist() for p in one_each] == [[0, 1], [1, 0]]
    together = held_out_predictions(beats, settings, runs, "average", members=2)
    assert [p.tolist() for p in together] == [[0, 1]]


def test_round_two_end_to_end(config: Config, tmp_path: Path) -> None:  # noqa: F811
    settings = quick_settings()
    round_two = RoundTwo(average_last=2, members=2, repeats=2)
    config = dataclasses.replace(config, report_dir=tmp_path / "reports" / "data")

    # Version 1's saved predictions, to compare against.
    final = FinalSettings(method="balanced", m2_epochs=1, m3_epochs=1)
    train_final(config, settings, final, tmp_path / "v1", say=lambda _: None)
    save_predictions(predict_test_sets(config, settings, tmp_path / "v1"), tmp_path / "old")

    choice_path = tmp_path / "final_v2.yaml"
    compared = run_comparison(config, settings, round_two, choice_path, say=lambda _: None)
    assert len(compared["m3"]) == 8
    choice = load_choice(choice_path)
    assert yaml.safe_load(choice_path.read_text()) == compared["choice"]
    best = max(compared["m3"].values(), key=lambda r: r["macro_f1"])
    assert compared["m3"][compared["chosen"]]["macro_f1"] == best["macro_f1"]

    train_version_two(config, settings, round_two, choice, tmp_path / "v2", say=lambda _: None)
    results = evaluate_version_two(
        config,
        settings,
        round_two,
        choice,
        tmp_path / "v2",
        tmp_path / "old",
        tmp_path / "new",
    )
    assert set(results) == {"ds2", "incartdb", "svdb", "targets", "run"}
    assert {"m1_v1", "m1_v2", "m2_v1", "m2_v2", "m3_v1", "m3_v2"} <= set(results["ds2"])
    assert "m2_v2" not in results["svdb"]

    out = tmp_path / "reports" / "v2"
    assert json.loads((out / "results.json").read_text()) == results
    text = (out / "results.md").read_text()
    assert "after version 1's test results had been seen" in text
    assert "Not a medical device" in text and "Targets" in text
    assert "Not a medical device" in (out / "cv.md").read_text()


def test_predictions_for_other_beats_are_refused(config: Config, tmp_path: Path) -> None:  # noqa: F811
    from heartbeat.improve import version_one_predictions

    beats = load_beats(config, quick_settings(), DS1[:2])
    np.savez(tmp_path / "ds2.npz", labels=beats.labels[::-1], records=beats.records)
    with pytest.raises(ValueError, match="different beats"):
        version_one_predictions(tmp_path, "ds2", beats)
