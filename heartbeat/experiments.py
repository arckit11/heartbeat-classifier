"""E1: how much does shuffling beats at random inflate the scores?"""

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from heartbeat.data.labels import CLASS_NAMES
from heartbeat.data.prepare import Config, load_record
from heartbeat.data.splits import DS1, DS2, SAME_PERSON
from heartbeat.evaluate import largest_patient_share, markdown, percent, score
from heartbeat.models.features import BeatSet, join, record_beats
from heartbeat.models.lgbm import predict_lgbm, train_lgbm
from heartbeat.settings import Settings

NORMAL = CLASS_NAMES.index("N")

# The runs of E1, in the order shown. The random split is the mistake being demonstrated.
TITLES = {
    "lgbm_random_split_wrong": "M1 LightGBM, beats shuffled at random (WRONG: patients leak)",
    "lgbm_patient_split": "M1 LightGBM, unseen patients (DS2)",
    "lgbm_patient_split_without_202": "M1 LightGBM, DS2 without record 202",
    "always_normal": "M0 always answers normal, unseen patients (DS2)",
}


def load_beats(config: Config, settings: Settings, records: Sequence[str]) -> BeatSet:
    folder = config.processed_dir / "mitdb"
    return join(
        [
            record_beats(config, load_record(folder / f"{name}.npz"), settings.neighbours)
            for name in records
        ]
    )


def random_split(total: int, test: int, seed: int) -> NDArray[np.bool_]:
    """True for the beats put in the test set, chosen without looking at patients."""
    chosen = np.zeros(total, dtype=bool)
    chosen[np.random.default_rng(seed).permutation(total)[:test]] = True
    return chosen


def lgbm_run(train: BeatSet, test: BeatSet, settings: Settings) -> dict[str, Any]:
    predicted = predict_lgbm(train_lgbm(train, settings), test)
    result = score(test.labels, predicted, test.patients, settings)
    result["training_beats"] = len(train)
    result["training_from_one_patient"] = dict(
        zip(CLASS_NAMES, largest_patient_share(train.labels, train.patients), strict=True)
    )
    result["patients_in_both_sets"] = len(set(train.patients) & set(test.patients))
    return result


def side_by_side(results: dict[str, dict[str, Any]]) -> str:
    header = ["Run", *(f"{m} {c}" for c in CLASS_NAMES for m in ("Recall", "Precision"))]
    header += ["Macro F1", "Accuracy"]
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    for key, result in results.items():
        cells = [TITLES[key]]
        for name in CLASS_NAMES:
            row = result["classes"][name]
            cells += [percent(row["recall"]), percent(row["precision"])]
        cells += [f"{result['macro_f1']:.3f}", percent(result["accuracy"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def run_e1(config: Config, settings: Settings) -> dict[str, dict[str, Any]]:
    """Same model, same features, same beats; only the way they are split changes."""
    ds1 = load_beats(config, settings, DS1)
    ds2 = load_beats(config, settings, DS2)
    everything = join([ds1, ds2])
    in_test = random_split(len(everything), len(ds2), settings.seed)

    results = {
        "lgbm_random_split_wrong": lgbm_run(
            everything.take(~in_test), everything.take(in_test), settings
        ),
        "lgbm_patient_split": lgbm_run(ds1, ds2, settings),
    }

    # The same trained model as above, scored without the record that shares a person with DS1.
    model = train_lgbm(ds1, settings)
    rest = ds2.take(ds2.records != SAME_PERSON[1])
    results["lgbm_patient_split_without_202"] = score(
        rest.labels, predict_lgbm(model, rest), rest.patients, settings
    )
    results["always_normal"] = score(
        ds2.labels, np.full(len(ds2), NORMAL, dtype=np.int64), ds2.patients, settings
    )

    out = config.report_dir.parent / "e1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    text = [
        "# E1: random split against patient split",
        "",
        "Learning project. Not a medical device. Not for diagnosis.",
        "",
        f"Written by `heartbeat evaluate e1`. Intervals are {settings.level:.0%}, from "
        f"{settings.replicates:,} resamples of patients.",
        "",
        side_by_side(results),
    ]
    for key, result in results.items():
        text.append(markdown(TITLES[key], result))
        if "training_from_one_patient" in result:
            shares = result["training_from_one_patient"].items()
            listed = ", ".join(f"{name} {percent(share)}" for name, share in shares)
            text.append(f"In training, the most from one patient: {listed}.\n")
    (out / "results.md").write_text("\n".join(text))
    return results
