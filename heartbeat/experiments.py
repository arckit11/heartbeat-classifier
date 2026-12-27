"""Write the final reports from the saved models' predictions.

E1: how much does shuffling beats at random inflate the scores?
E2: does timing and context help?
E4: does it work on other hospitals' data?
E5: where does it fail?
"""

import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from heartbeat.data.labels import CLASS_NAMES
from heartbeat.data.prepare import Config
from heartbeat.data.splits import SAME_PERSON
from heartbeat.evaluate import (
    difference,
    largest_patient_share,
    markdown,
    percent,
    score,
)
from heartbeat.final import OUTSIDE, FinalSettings, TestSet, patient_beats, shuffled_beats
from heartbeat.models.cnn import BeatNet
from heartbeat.models.features import BeatSet
from heartbeat.plots import plot_recall, plot_worst_patients
from heartbeat.settings import Settings

N, S, V = (CLASS_NAMES.index(name) for name in ("N", "S", "V"))
DISCLAIMER = "Learning project. Not a medical device. Not for diagnosis."
DATABASE_NAMES = {"incartdb": "INCART", "svdb": "SVDB"}
# Set in the plan, before any test beat was scored.
MAX_PARAMETERS = 1_000_000


def side_by_side(rows: dict[str, dict[str, Any]]) -> str:
    """One line per run: recall and precision for each class, then macro F1, accuracy last."""
    header = ["Run", *(f"{m} {c}" for c in CLASS_NAMES for m in ("Recall", "Precision"))]
    header += ["Macro F1", "Accuracy"]
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    for title, result in rows.items():
        cells = [title]
        for name in CLASS_NAMES:
            row = result["classes"][name]
            cells += [percent(row["recall"]), percent(row["precision"])]
        cells += [f"{result['macro_f1']:.3f}", percent(result["accuracy"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_report(folder: Path, data: dict[str, Any], title: str, parts: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.json").write_text(json.dumps(data, indent=2) + "\n")
    text = [f"# {title}", DISCLAIMER, "Written by `heartbeat evaluate`.", *parts]
    (folder / "results.md").write_text("\n\n".join(part.strip() for part in text) + "\n")


def training_facts(train: BeatSet, test: BeatSet) -> dict[str, Any]:
    shares = largest_patient_share(train.labels, train.patients)
    return {
        "training_beats": len(train),
        "training_from_one_patient": dict(zip(CLASS_NAMES, shares, strict=True)),
        "patients_in_both_sets": len(set(train.patients) & set(test.patients)),
    }


def write_e1(
    out: Path, settings: Settings, sets: dict[str, TestSet], ds1: BeatSet, shuffled: BeatSet
) -> dict[str, Any]:
    ds2, mixed = sets["ds2"], sets["random"]
    keep = ds2.beats.records != SAME_PERSON[1]
    models = {"M1 LightGBM": ("lgbm", "m1", "m1_random"), "M3 CNN": ("cnn", "m3", "m3_random")}

    results: dict[str, Any] = {}
    titles: dict[str, str] = {}
    for label, (key, name, random_name) in models.items():
        wrong = f"{key}_random_split_wrong"
        titles[wrong] = f"{label}, beats shuffled at random (WRONG: patients leak)"
        results[wrong] = score(
            mixed.beats.labels, mixed.predicted[random_name], mixed.beats.patients, settings
        ) | training_facts(shuffled, mixed.beats)

        titles[f"{key}_patient_split"] = f"{label}, unseen patients (DS2)"
        results[f"{key}_patient_split"] = score(
            ds2.beats.labels, ds2.predicted[name], ds2.beats.patients, settings
        ) | training_facts(ds1, ds2.beats)

        titles[f"{key}_patient_split_without_202"] = f"{label}, DS2 without record 202"
        results[f"{key}_patient_split_without_202"] = score(
            ds2.beats.labels[keep],
            [run[keep] for run in ds2.predicted[name]],
            ds2.beats.patients[keep],
            settings,
        )
    titles["always_normal"] = "M0 always answers normal, unseen patients (DS2)"
    results["always_normal"] = score(
        ds2.beats.labels,
        np.full(len(ds2.beats), N, dtype=np.int64),
        ds2.beats.patients,
        settings,
    )

    parts = [side_by_side({titles[k]: r for k, r in results.items()})]
    parts.append("![Recall by class, both splits](recall.png)")
    parts += [markdown(titles[key], result) for key, result in results.items()]
    write_report(out, results, "E1: random split against patient split", parts)
    plot_recall(out / "recall.png", results)
    return results


def write_e2(out: Path, settings: Settings, ds2: TestSet) -> dict[str, Any]:
    labels, patients = ds2.beats.labels, ds2.beats.patients
    results = {
        "m2": score(labels, ds2.predicted["m2"], patients, settings),
        "m3": score(labels, ds2.predicted["m3"], patients, settings),
        "m3_minus_m2": difference(
            labels, ds2.predicted["m3"], ds2.predicted["m2"], patients, settings
        ),
    }
    titles = {"m2": "M2, beat shape only", "m3": "M3, with nearby beats and timing"}
    lines = ["| Measure | M3 minus M2 | Interval |", "|---|---|---|"]
    gaps = results["m3_minus_m2"]
    for name in CLASS_NAMES:
        for measure in ("recall", "precision"):
            row = gaps[name][measure]
            low, high = row["interval"]
            value = "undefined" if row["value"] is None else f"{100 * row['value']:+.1f} points"
            ends = "undefined" if low is None else f"{100 * low:+.1f} to {100 * high:+.1f}"
            lines.append(f"| {measure.title()} {name} | {value} | {ends} |")
    row = gaps["macro_f1"]
    low, high = row["interval"]
    lines.append(f"| Macro F1 | {row['value']:+.3f} | {low:+.3f} to {high:+.3f} |")

    parts = [
        "Unseen patients (DS2). M3 differs from M2 in three ways, so no one of them gets the "
        "credit alone: it sees how the beat differs from nearby beats, it sees the timing, and "
        "it trained for a different number of epochs (each chosen on DS1).",
        side_by_side({titles[k]: results[k] for k in titles}),
        "## Difference",
        "Both are scored on the same draws of patients. An interval that includes 0 means "
        "this test cannot tell them apart.",
        "\n".join(lines),
        *(markdown(titles[k], results[k]) for k in titles),
    ]
    write_report(out, results, "E2: does context and timing help?", parts)
    return results


def write_e4(out: Path, settings: Settings, sets: dict[str, TestSet]) -> dict[str, Any]:
    titles = {"m1": "M1 LightGBM", "m3": "M3 CNN"}
    results: dict[str, Any] = {}
    parts = ["Trained on MIT-BIH DS1 only, with no retraining or adjusting."]
    for db in OUTSIDE:
        test = sets[db]
        results[db] = {
            name: score(test.beats.labels, test.predicted[name], test.beats.patients, settings)
            for name in titles
        }
    summary = {
        f"{titles[name]}, {DATABASE_NAMES[db]}": results[db][name]
        for db in OUTSIDE
        for name in titles
    }
    parts.append(side_by_side(summary))
    parts += [markdown(title, result) for title, result in summary.items()]
    write_report(out, results, "E4: other hospitals' data", parts)
    return results


def patient_errors(beats: BeatSet, runs: list[NDArray[np.int64]]) -> list[dict[str, Any]]:
    """Missed and false S and V beats for each record, averaged over seeds; worst first."""
    rows = []
    for record in np.unique(beats.records):
        at = beats.records == record
        true = beats.labels[at]
        row: dict[str, Any] = {
            "record": str(record),
            "beats": int(at.sum()),
            "s_beats": int((true == S).sum()),
            "v_beats": int((true == V).sum()),
        }
        for name, label in (("s", S), ("v", V)):
            missed = [((true == label) & (run[at] != label)).sum() for run in runs]
            false = [((true != label) & (run[at] == label)).sum() for run in runs]
            row[f"missed_{name}"] = round(float(np.mean(missed)), 1)
            row[f"false_{name}"] = round(float(np.mean(false)), 1)
        row["s_v_errors"] = round(
            row["missed_s"] + row["false_s"] + row["missed_v"] + row["false_v"], 1
        )
        row["share_wrong"] = round(float(np.mean([(run[at] != true).mean() for run in runs])), 4)
        rows.append(row)
    return sorted(rows, key=lambda r: (-r["s_v_errors"], r["record"]))


def write_e5(out: Path, ds2: TestSet, worst: int = 5) -> dict[str, Any]:
    rows = patient_errors(ds2.beats, ds2.predicted["m3"])
    total = sum(r["s_v_errors"] for r in rows)
    top = rows[:worst]
    share = round(sum(r["s_v_errors"] for r in top) / total, 4) if total else None
    results = {
        "worst": top,
        "s_v_errors_all_records": round(total, 1),
        "s_v_errors_share_of_worst": share,
    }
    header = [
        "Record", "Beats", "S beats", "Missed S", "False S",
        "V beats", "Missed V", "False V", "All beats wrong",
    ]  # fmt: skip
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    for r in top:
        cells = [
            r["record"], f"{r['beats']:,}", f"{r['s_beats']:,}", f"{r['missed_s']:,}",
            f"{r['false_s']:,}", f"{r['v_beats']:,}", f"{r['missed_v']:,}", f"{r['false_v']:,}",
            percent(r["share_wrong"]),
        ]  # fmt: skip
        lines.append("| " + " | ".join(cells) + " |")
    parts = [
        f"M3 on unseen patients (DS2): the {len(top)} records with the most missed and false "
        "S and V beats. Counts are averages over the seeds.",
        "\n".join(lines),
        f"These records hold {percent(share)} of all such errors.",
        "![Beats the model got wrong](worst_patients.png)",
        "The plot shows seed 0 only, up to 8 beats in each panel.",
    ]
    write_report(out, results, "E5: where does it fail?", parts)
    plot_worst_patients(
        out / "worst_patients.png", ds2.beats, ds2.predicted["m3"][0], [r["record"] for r in top]
    )
    return results


def judge_targets(m3: dict[str, Any], parameters: int) -> list[dict[str, Any]]:
    """The four targets from the plan, on M3's average over seeds."""
    rows = []
    for target, what, name, measure, goal in (
        ("T1", "V recall", "V", "recall", 0.88),
        ("T1", "V precision", "V", "precision", 0.88),
        ("T2", "S recall", "S", "recall", 0.50),
        ("T2", "S precision", "S", "precision", 0.40),
    ):
        value = m3["classes"][name][measure]
        rows.append(
            {
                "target": target,
                "measure": what,
                "goal": f"at least {goal:.0%}",
                "measured": percent(value),
                "interval": [percent(v) for v in m3["classes"][name][f"{measure}_interval"]],
                "met": value is not None and value >= goal,
            }
        )
    rows.append(
        {
            "target": "T3",
            "measure": "Macro F1",
            "goal": "above 0.60",
            "measured": f"{m3['macro_f1']:.3f}",
            "interval": [f"{v:.3f}" for v in m3["macro_f1_interval"]],
            "met": m3["macro_f1"] > 0.60,
        }
    )
    rows.append(
        {
            "target": "T4",
            "measure": "M3 parameters",
            "goal": f"under {MAX_PARAMETERS:,}",
            "measured": f"{parameters:,}",
            "interval": [],
            "met": parameters < MAX_PARAMETERS,
        }
    )
    return rows


def write_targets(out: Path, rows: list[dict[str, Any]]) -> None:
    (out / "targets.json").write_text(json.dumps(rows, indent=2) + "\n")
    lines = [
        "# Targets on unseen patients (DS2), model M3",
        "",
        DISCLAIMER,
        "",
        "| Target | Measure | Goal | Measured | 95% interval | Result |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        ends = " to ".join(row["interval"])
        verdict = "met" if row["met"] else "**MISSED**"
        lines.append(
            f"| {row['target']} | {row['measure']} | {row['goal']} | {row['measured']} | "
            f"{ends} | {verdict} |"
        )
    (out / "targets.md").write_text("\n".join(lines) + "\n")


def git_state() -> dict[str, Any]:
    """Which commit was checked out, and whether any code or setting differed from it."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        changed = subprocess.run(
            ["git", "status", "--porcelain", "--", "heartbeat", "config"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "code_and_settings_committed": False}
    return {"commit": commit, "code_and_settings_committed": not changed}


def write_reports(
    config: Config, settings: Settings, final: FinalSettings, sets: dict[str, TestSet]
) -> dict[str, Any]:
    out = config.report_dir.parent
    ds1, ds2 = patient_beats(config, settings)
    shuffled, _ = shuffled_beats(ds1, ds2, settings)

    e1 = write_e1(out / "e1", settings, sets, ds1, shuffled)
    write_e2(out / "e2", settings, sets["ds2"])
    write_e4(out / "e4", settings, sets)
    write_e5(out / "e5", sets["ds2"])
    parameters = sum(p.numel() for p in BeatNet(True, settings.cnn.dropout).parameters())
    targets = judge_targets(e1["cnn_patient_split"], parameters)
    write_targets(out, targets)
    run = git_state() | {"final": asdict(final), "seeds": list(settings.final_seeds)}
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    return {"e1": e1, "targets": targets}
