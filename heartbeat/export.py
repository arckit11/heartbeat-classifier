"""Export the models to ONNX and write the demo's clips.

The demo uses version 1, seed 0, fixed before any test beat was scored.
"""

import json
import logging
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime
import torch
from numpy.typing import NDArray

from heartbeat.data.labels import CLASS_NAMES
from heartbeat.data.prepare import Config, Record, load_record, usable
from heartbeat.data.splits import DS2
from heartbeat.final import load_cnn
from heartbeat.models.cnn import BeatNet
from heartbeat.models.features import BeatSet, load_beats, record_beats
from heartbeat.settings import Settings

DEMO_SEED = 0
MODELS = {"m2": False, "m3": True}  # name: use_context
CLIP_SECONDS = 30
MIN_BEATS = 20
AGREEMENT_BEATS = 1000
TOLERANCE = 0.001

Inputs = dict[str, NDArray[np.float32]]


class Probabilities(torch.nn.Module):
    """The model with a softmax on the end, so the browser gets probabilities."""

    def __init__(self, model: BeatNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, beat: torch.Tensor, nearby: torch.Tensor, timing: torch.Tensor) -> Any:
        return self.model(beat, nearby, timing).softmax(dim=1)


def export_onnx(model: BeatNet, path: Path) -> None:
    """One file, any number of beats at a time."""
    wrapper = Probabilities(model.cpu()).eval()
    example = (torch.zeros(2, 90), torch.zeros(2, 90), torch.ones(2, 8))
    beats = torch.export.Dim("beats")
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.getLogger("torch.onnx").setLevel(logging.ERROR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", FutureWarning)
        warnings.filterwarnings("ignore", message=".*axis name")
        torch.onnx.export(
            wrapper,
            example,
            path,
            input_names=["beat", "nearby", "timing"],
            output_names=["probabilities"],
            dynamic_shapes=({0: beats}, {0: beats}, {0: beats}),
            dynamo=True,
            external_data=False,
            verbose=False,
        )
    onnx.checker.check_model(str(path))


def run_onnx(path: Path, inputs: Inputs) -> NDArray[np.float32]:
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    wanted = {i.name for i in session.get_inputs()}  # M2 may not take every input
    result: NDArray[np.float32] = np.asarray(
        session.run(None, {name: v for name, v in inputs.items() if name in wanted})[0]
    )
    return result


@torch.no_grad()
def largest_difference(model: BeatNet, path: Path, inputs: Inputs) -> float:
    """The furthest any probability is apart between PyTorch and ONNX Runtime."""
    wrapper = Probabilities(model.cpu()).eval()
    expected = wrapper(*(torch.from_numpy(inputs[k]) for k in ("beat", "nearby", "timing")))
    return float(np.abs(run_onnx(path, inputs) - expected.numpy()).max())


def inputs_of(beats: BeatSet) -> Inputs:
    return {"beat": beats.shape, "nearby": beats.nearby, "timing": beats.timing}


@dataclass(frozen=True)
class Window:
    """A 30-second stretch of one record."""

    record: str
    start: int  # sample where the shown part begins
    counts: tuple[int, ...]  # true beats of each class
    mistakes: int  # by M3, seed 0
    noise: float

    @property
    def beats(self) -> int:
        return sum(self.counts)


def noise_level(signal: NDArray[np.float32], peaks: NDArray[np.int64], half_width: int) -> float:
    """How much the trace jitters between beats: sample-to-sample change away from the spikes."""
    quiet = np.ones(len(signal) - 1, dtype=bool)
    for at in peaks:
        quiet[max(at - half_width, 0) : at + half_width] = False
    return float(np.sqrt(np.mean(np.diff(signal)[quiet] ** 2)))


def windows_of(record: Record, config: Config, mistakes: NDArray[np.bool_]) -> list[Window]:
    """Whole windows with enough beats, all in the four classes. `mistakes` is per usable beat."""
    length = CLIP_SECONDS * config.target_fs
    half_width = round(config.height_half_width_s * config.target_fs)
    wrong = np.zeros(len(record.peaks), dtype=bool)
    wrong[usable(config, record)] = mistakes

    found = []
    # The first and last stretches are skipped, so every clip has signal either side.
    for start in range(length, len(record.signal) - 2 * length, length):
        inside = (record.peaks >= start) & (record.peaks < start + length)
        labels = record.labels[inside]
        if len(labels) < MIN_BEATS or (labels < 0).any():
            continue
        found.append(
            Window(
                record=record.name,
                start=start,
                counts=tuple(np.bincount(labels, minlength=len(CLASS_NAMES)).tolist()),
                mistakes=int(wrong[inside].sum()),
                noise=noise_level(
                    record.signal[start : start + length],
                    record.peaks[inside] - start,
                    half_width,
                ),
            )
        )
    return found


@dataclass(frozen=True)
class Rule:
    key: str
    title: str
    chosen_by: str
    allowed: Callable[[Window], bool]
    best: Callable[[Window], float]  # the highest wins; ties go to the earliest


def rules(worst_record: str) -> list[Rule]:
    n, s, v = (CLASS_NAMES.index(c) for c in ("N", "S", "V"))
    return [
        Rule(
            "normal",
            "Mostly normal",
            "The first half minute of the test records in which every beat is normal.",
            lambda w: w.counts[n] == w.beats,
            lambda w: 0,
        ),
        Rule(
            "ventricular",
            "Many V beats",
            "The half minute of the test records with the most V beats.",
            lambda w: True,
            lambda w: w.counts[v],
        ),
        Rule(
            "supraventricular",
            "S beats",
            "The half minute with the most S beats, among those where S beats are fewer than half.",
            lambda w: 2 * w.counts[s] < w.beats,
            lambda w: w.counts[s],
        ),
        Rule(
            "mistakes",
            "Where the model fails",
            f"In record {worst_record}, the worst patient in the error analysis, the half minute "
            "with the most mistakes.",
            lambda w: w.record == worst_record,
            lambda w: w.mistakes,
        ),
        Rule(
            "noisy",
            "A noisy trace",
            "The half minute of the test records that jitters most between beats.",
            lambda w: True,
            lambda w: w.noise,
        ),
    ]


def choose(windows: list[Window], wanted: list[Rule]) -> list[tuple[Rule, Window]]:
    """One window per rule, never the same one twice."""
    taken: list[tuple[Rule, Window]] = []
    for rule in wanted:
        used = {(w.record, w.start) for _, w in taken}
        left = [w for w in windows if rule.allowed(w) and (w.record, w.start) not in used]
        if not left:
            raise ValueError(f"no window satisfies the rule {rule.key!r}")
        taken.append((rule, max(left, key=rule.best)))
    return taken


def rounded(values: NDArray[np.float32], places: int) -> list[Any]:
    result: list[Any] = np.round(values.astype(np.float64), places).tolist()
    return result


def clip_data(
    config: Config, settings: Settings, rule: Rule, window: Window
) -> tuple[dict[str, Any], Inputs]:
    """What the page needs to draw a clip and run the model on it.

    The nearby averages and timing are worked out here from the whole record, as in the tests,
    because they need beats from outside the half minute.
    """
    record = load_record(config.processed_dir / "mitdb" / f"{window.record}.npz")
    beats = record_beats(config, record, settings.neighbours)
    positions = record.peaks[usable(config, record)]
    before, after = config.window()
    length = CLIP_SECONDS * config.target_fs
    keep = (positions >= window.start) & (positions < window.start + length)

    # A little signal either side, so the windows of beats near the ends are complete.
    first = window.start - before
    signal = rounded(record.signal[first : window.start + length + after], 4)
    listed: list[dict[str, Any]] = [
        {
            "at": int(at - first),
            "true": CLASS_NAMES[label],
            "nearby": rounded(nearby, 4),
            "timing": rounded(timing, 4),
        }
        for at, label, nearby, timing in zip(
            positions[keep],
            beats.labels[keep],
            beats.nearby[keep],
            beats.timing[keep],
            strict=True,
        )
    ]
    data = {
        "id": rule.key,
        "title": rule.title,
        "chosen_by": rule.chosen_by,
        "record": window.record,
        "from_seconds": window.start // config.target_fs,
        "fs": config.target_fs,
        "before": before,
        "after": after,
        "shown_samples": length,
        "signal": signal,
        "beats": listed,
    }
    # The inputs exactly as the browser will build them from this file.
    stored = np.array(signal, dtype=np.float32)
    inputs = {
        "beat": np.stack([stored[b["at"] - before : b["at"] + after] for b in listed]),
        "nearby": np.array([b["nearby"] for b in listed], dtype=np.float32),
        "timing": np.array([b["timing"] for b in listed], dtype=np.float32),
    }
    return data, inputs


def page_results(e1: dict[str, Any], e2: dict[str, Any]) -> dict[str, Any]:
    """The overall test results shown under the clips, copied from reports/e1 and e2."""
    models = {
        key: {
            "beats": e2[key]["beats"],
            "patients": e2[key]["patients"],
            "seeds": e2[key]["seeds"],
            "macro_f1": e2[key]["macro_f1"],
            "classes": {
                name: {m: row[m] for m in ("recall", "precision")}
                for name, row in e2[key]["classes"].items()
            },
        }
        for key in MODELS
    }
    return {"models": models, "lightgbm_macro_f1": e1["lgbm_patient_split"]["macro_f1"]}


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")


def export_demo(config: Config, settings: Settings, models: Path, web: Path) -> dict[str, Any]:
    """ONNX files, the agreement check, five clips, and what the browser tests expect."""
    reports = config.report_dir.parent
    beats = load_beats(config, settings, DS2)
    pick = np.random.default_rng(settings.seed).choice(
        len(beats), min(AGREEMENT_BEATS, len(beats)), replace=False
    )
    sample = {name: values[pick] for name, values in inputs_of(beats).items()}

    agreement: dict[str, Any] = {"beats": len(pick), "tolerance": TOLERANCE}
    nets = {}
    for name, use_context in MODELS.items():
        nets[name] = load_cnn(models / f"{name}_seed{DEMO_SEED}.pt", use_context, settings).cpu()
        path = web / "public" / "models" / f"{name}.onnx"
        export_onnx(nets[name], path)
        agreement[name] = largest_difference(nets[name], path, sample)
        if agreement[name] > TOLERANCE:
            raise ValueError(f"{name}: ONNX differs from PyTorch by {agreement[name]}")

    worst = json.loads((reports / "e5" / "results.json").read_text())["worst"][0]["record"]
    windows: list[Window] = []
    for name in DS2:
        record = load_record(config.processed_dir / "mitdb" / f"{name}.npz")
        found = record_beats(config, record, settings.neighbours)
        path = web / "public" / "models" / "m3.onnx"
        wrong = run_onnx(path, inputs_of(found)).argmax(axis=1) != found.labels
        windows += windows_of(record, config, wrong)

    index, expected = [], {}
    for rule, window in choose(windows, rules(worst)):
        data, inputs = clip_data(config, settings, rule, window)
        write_json(web / "public" / "clips" / f"{rule.key}.json", data)
        index.append({"id": rule.key, "title": rule.title, "chosen_by": rule.chosen_by})
        expected[rule.key] = {
            name: rounded(run_onnx(web / "public" / "models" / f"{name}.onnx", inputs), 5)
            for name in MODELS
        }
    write_json(web / "public" / "clips" / "index.json", index)
    write_json(web / "tests" / "expected.json", expected)
    e1, e2 = (json.loads((reports / k / "results.json").read_text()) for k in ("e1", "e2"))
    write_json(web / "public" / "results.json", page_results(e1, e2))

    (reports / "onnx").mkdir(parents=True, exist_ok=True)
    (reports / "onnx" / "agreement.json").write_text(json.dumps(agreement, indent=2) + "\n")
    return agreement
