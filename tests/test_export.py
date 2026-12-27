"""The browser gets the same model, and the clips follow their rules."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from heartbeat.data.prepare import load_config
from heartbeat.data.splits import DS2
from heartbeat.export import (
    AGREEMENT_BEATS,
    DEMO_SEED,
    MODELS,
    TOLERANCE,
    Window,
    choose,
    export_onnx,
    inputs_of,
    largest_difference,
    noise_level,
    rules,
    run_onnx,
)
from heartbeat.final import load_cnn
from heartbeat.models.cnn import BeatNet
from heartbeat.models.features import load_beats
from heartbeat.settings import load_settings

PUBLIC = Path("web/public")
CLIPS = ["normal", "ventricular", "supraventricular", "mistakes", "noisy"]


@pytest.mark.parametrize("use_context", [False, True])
def test_onnx_and_pytorch_agree_on_1000_made_up_beats(tmp_path: Path, use_context: bool) -> None:
    torch.manual_seed(0)
    model = BeatNet(use_context, dropout=0.2)
    rng = np.random.default_rng(0)
    inputs = {
        "beat": rng.normal(size=(1000, 90)).astype(np.float32),
        "nearby": rng.normal(size=(1000, 90)).astype(np.float32),
        "timing": rng.uniform(0.3, 2.0, size=(1000, 8)).astype(np.float32),
    }
    path = tmp_path / "model.onnx"
    export_onnx(model, path)
    assert largest_difference(model, path, inputs) < TOLERANCE
    assert np.allclose(run_onnx(path, inputs).sum(axis=1), 1, atol=1e-5)

    # The check must be able to fail: other weights give other answers.
    other = BeatNet(use_context, dropout=0.2)
    assert largest_difference(other, path, inputs) > TOLERANCE


@pytest.mark.skipif(
    not (load_config().processed_dir.exists() and Path("data/models/m3_seed0.pt").exists()),
    reason="no data or trained models",
)
@pytest.mark.parametrize("name", list(MODELS))
def test_the_published_file_matches_the_trained_model_on_1000_real_beats(name: str) -> None:
    config, settings = load_config(), load_settings()
    beats = load_beats(config, settings, DS2)
    pick = np.random.default_rng(1).choice(len(beats), AGREEMENT_BEATS, replace=False)
    sample = {key: values[pick] for key, values in inputs_of(beats).items()}
    model = load_cnn(Path(f"data/models/{name}_seed{DEMO_SEED}.pt"), MODELS[name], settings)
    assert largest_difference(model, PUBLIC / "models" / f"{name}.onnx", sample) < TOLERANCE


def window(
    record: str, start: int, counts: tuple[int, ...], mistakes: int = 0, noise: float = 0
) -> Window:
    return Window(record, start, counts, mistakes, noise)


def test_each_clip_follows_its_rule_and_none_is_used_twice() -> None:
    windows = [
        window("a", 0, (30, 1, 0, 0)),
        window("a", 1, (40, 0, 0, 0)),
        window("a", 2, (41, 0, 0, 0)),
        window("b", 0, (10, 0, 30, 0), noise=9),  # most V, and also the noisiest
        window("b", 1, (20, 0, 5, 0), noise=5),
        window("c", 0, (5, 30, 0, 0), mistakes=8),  # most S, but more than half
        window("c", 1, (25, 12, 0, 0), mistakes=3),
        window("d", 0, (30, 2, 0, 0), mistakes=20),
    ]
    chosen = {rule.key: (w.record, w.start) for rule, w in choose(windows, rules("c"))}
    assert chosen == {
        "normal": ("a", 1),
        "ventricular": ("b", 0),
        "supraventricular": ("c", 1),
        "mistakes": ("c", 0),
        "noisy": ("b", 1),
    }


def test_noise_ignores_the_beats_themselves() -> None:
    signal = np.zeros(200, dtype=np.float32)
    signal[100] = 5
    peaks = np.array([100])
    assert noise_level(signal, peaks, half_width=6) == 0
    signal[20:40:2] = 0.1
    assert noise_level(signal, peaks, half_width=6) > 0


def test_the_published_clips_are_short_extracts_from_test_records() -> None:
    index = json.loads((PUBLIC / "clips" / "index.json").read_text())
    assert [entry["id"] for entry in index] == CLIPS
    for name in CLIPS:
        clip = json.loads((PUBLIC / "clips" / f"{name}.json").read_text())
        assert clip["record"] in DS2
        assert clip["shown_samples"] == 30 * clip["fs"]
        assert len(clip["signal"]) == clip["shown_samples"] + clip["before"] + clip["after"]
        for beat in clip["beats"]:
            assert 0 <= beat["at"] - clip["before"] < clip["shown_samples"]
            assert len(beat["nearby"]) == clip["before"] + clip["after"]
            assert len(beat["timing"]) == 8


def test_the_results_on_the_page_are_the_reported_ones() -> None:
    page = json.loads((PUBLIC / "results.json").read_text())
    e1 = json.loads(Path("reports/e1/results.json").read_text())
    e2 = json.loads(Path("reports/e2/results.json").read_text())
    assert page["lightgbm_macro_f1"] == e1["lgbm_patient_split"]["macro_f1"]
    for name in MODELS:
        assert page["models"][name]["macro_f1"] == e2[name]["macro_f1"]
        for label, row in page["models"][name]["classes"].items():
            assert row["recall"] == e2[name]["classes"][label]["recall"]
            assert row["precision"] == e2[name]["classes"][label]["precision"]
