"""Check that every number in README.md comes from a file in reports/.

A number in the README is allowed in one of three places:

1. A table between `<!-- table: name -->` and `<!-- end table -->`. The table is built again from
   the reports and must be the same, character for character.
2. In the text, followed by its source: `0.534<!--e1/results#cnn_patient_split.macro_f1-->`.
   That means reports/e1/results.json, then the keys to follow. The value there, written with the
   same number of decimals, must give the same text.
3. In ALLOWED below: names and setup facts that are not results.

Numbers in code blocks and link addresses are not checked. Numbers written as words are not either.

`--write` puts the values from the reports into the README.
"""

import argparse
import json
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

# Not results. Each is a phrase, so that the bare number is still refused elsewhere.
ALLOWED = (
    "0.5 to 40 Hz",  # the filter, config/data.yaml
    "128 Hz",  # config/data.yaml
    "95% interval",  # config/train.yaml
    "about 0.9 GB",  # disk needed for the downloads
    "Node 24",
    "Python 3.12",
    "5 MB",  # the limit a browser test enforces
    "records 201 and 202",  # record names, heartbeat/data/splits.py
    "record 202",
)

CLASSES = ("N", "S", "V", "F")
CITED = re.compile(
    r"(?P<written>(?<![\w.,])[+-]?\d+(?:[.,]\d+)*(?:%| points)?)"
    r"<!--(?P<file>[\w/]+)#(?P<key>\w+(?:\.\w+)*)-->"
)
TABLE = re.compile(r"(<!-- table: (?P<name>\w+) -->\n)(?P<body>.*?)(<!-- end table -->)", re.DOTALL)
# A number that is not part of a name such as DS1, M3 or 1D.
BARE_NUMBER = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)*(?![\w])")


def load(reports: Path, name: str) -> Any:
    return json.loads((reports / f"{name}.json").read_text())


def look_up(data: Any, key: str) -> Any:
    for part in key.split("."):
        data = data[int(part)] if isinstance(data, list) else data[part]
    return data


def written_as(value: float | int | str, like: str) -> str:
    """Write `value` the way `like` is written: percent or points, sign, commas and decimals."""
    if isinstance(value, str):
        return value
    unit = "%" if like.endswith("%") else " points" if like.endswith(" points") else ""
    digits = like.removesuffix(unit).lstrip("+-")
    decimals = len(digits.partition(".")[2])
    sign = "+" if like.startswith("+") else ""
    comma = "," if "," in digits else ""
    number = value * 100 if unit else value
    return f"{number:{sign}{comma}.{decimals}f}{unit}"


def percent(value: float | None) -> str:
    return "none" if value is None else f"{100 * value:.1f}%"


def markdown_table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "".join(f"| {' | '.join(line)} |\n" for line in lines)


def score_table(first: str, rows: Sequence[tuple[str, dict[str, Any]]]) -> str:
    """One row per model: recall / precision for each class, then macro F1 and accuracy last."""
    head = [first, *(f"{c} recall / precision" for c in CLASSES), "Macro F1", "Accuracy"]
    body = []
    for label, result in rows:
        cells = [result["classes"][c] for c in CLASSES]
        body.append(
            [
                label,
                *(f"{percent(c['recall'])} / {percent(c['precision'])}" for c in cells),
                f"{result['macro_f1']:.3f}",
                percent(result["accuracy"]),
            ]
        )
    return markdown_table(head, body)


def split_table(reports: Path) -> str:
    e1 = load(reports, "e1/results")
    return score_table(
        "Model and test",
        [
            ("LightGBM, beats shuffled (**wrong**)", e1["lgbm_random_split_wrong"]),
            ("LightGBM, unseen patients", e1["lgbm_patient_split"]),
            ("CNN, beats shuffled (**wrong**)", e1["cnn_random_split_wrong"]),
            ("CNN, unseen patients", e1["cnn_patient_split"]),
            ("Always answers normal, unseen patients", e1["always_normal"]),
        ],
    )


def class_table(reports: Path) -> str:
    result = load(reports, "e1/results")["cnn_patient_split"]
    rows = []
    for name in CLASSES:
        c = result["classes"][name]

        def with_interval(measure: str, c: dict[str, Any] = c) -> str:
            low, high = c[f"{measure}_interval"]
            return f"{percent(c[measure])} ({percent(low)} to {percent(high)})"

        rows.append(
            [
                name,
                f"{c['beats']:,}",
                with_interval("recall"),
                with_interval("precision"),
                percent(c["f1"]),
            ]
        )
    return markdown_table(
        ["Class", "Beats", "Recall (95% interval)", "Precision (95% interval)", "F1"], rows
    )


def target_table(reports: Path) -> str:
    rows = [
        [t["measure"], t["goal"], t["measured"], "met" if t["met"] else "**missed**"]
        for t in load(reports, "targets")
    ]
    return markdown_table(["Measure", "Goal", "Measured", "Result"], rows)


def context_table(reports: Path) -> str:
    e2 = load(reports, "e2/results")
    return score_table(
        "CNN",
        [
            ("Beat shape only", e2["m2"]),
            ("Shape, nearby beats and timing", e2["m3"]),
        ],
    )


def outside_table(reports: Path) -> str:
    e4 = load(reports, "e4/results")
    return score_table(
        "Model and database",
        [
            (f"{model}, {database}", e4[folder][key])
            for folder, database in (("incartdb", "INCART"), ("svdb", "SVDB"))
            for key, model in (("m1", "LightGBM"), ("m3", "CNN"))
        ],
    )


def worst_table(reports: Path) -> str:
    rows = [
        [
            r["record"],
            f"{r['beats']:,}",
            f"{r['missed_s']:,.0f}",
            f"{r['false_s']:,.0f}",
            f"{r['missed_v']:,.0f}",
            f"{r['false_v']:,.0f}",
        ]
        for r in load(reports, "e5/results")["worst"]
    ]
    return markdown_table(["Record", "Beats", "Missed S", "False S", "Missed V", "False V"], rows)


def data_table(reports: Path) -> str:
    splits = load(reports, "data/counts")["splits"]
    rows = [
        [label, *(f"{splits[key][c]:,}" for c in CLASSES)]
        for key, label in (("ds1", "DS1, training"), ("ds2", "DS2, test"))
    ]
    return markdown_table(["Set", *CLASSES], rows)


TABLES: dict[str, Callable[[Path], str]] = {
    "split": split_table,
    "classes": class_table,
    "targets": target_table,
    "context": context_table,
    "outside": outside_table,
    "worst": worst_table,
    "data": data_table,
}


def filled(text: str, reports: Path) -> str:
    """The README with every table and cited number taken from the reports."""

    def table(match: re.Match[str]) -> str:
        return match[1] + TABLES[match["name"]](reports) + match[4]

    def number(match: re.Match[str]) -> str:
        value = look_up(load(reports, match["file"]), match["key"])
        return f"{written_as(value, match['written'])}<!--{match['file']}#{match['key']}-->"

    return CITED.sub(number, TABLE.sub(table, text))


def unsourced(text: str) -> list[str]:
    """Numbers with no table and no source, each with the line it is on."""
    # Blank out what is allowed, keeping the line breaks so the line numbers stay right.
    for pattern in (TABLE, re.compile(r"```.*?```", re.DOTALL), CITED):
        text = pattern.sub(lambda m: "\n" * m[0].count("\n"), text)
    text = re.sub(r"\]\([^)]*\)", "]", text)  # link and image addresses
    text = re.sub(r"<!--.*?-->|`[^`\n]*`", "", text)
    for phrase in ALLOWED:
        text = text.replace(phrase, "")
    return [
        f"line {line}: {found} has no source"
        for line, content in enumerate(text.splitlines(), start=1)
        for found in BARE_NUMBER.findall(content)
    ]


def check(text: str, reports: Path) -> list[str]:
    """Everything wrong with the README. An empty list means it passes."""
    problems = []
    names = [m["name"] for m in TABLE.finditer(text)]
    if text.count("<!-- table:") != len(names):
        problems.append("a table marker has no matching end")
    try:
        for match in TABLE.finditer(text):
            if match["body"] != TABLES[match["name"]](reports):
                problems.append(f"table '{match['name']}' differs from the reports")
        for match in CITED.finditer(text):
            value = look_up(load(reports, match["file"]), match["key"])
            right = written_as(value, match["written"])
            if right != match["written"]:
                source = f"{match['file']}#{match['key']}"
                problems.append(f"README says {match['written']}, {source} says {right}")
    except (OSError, KeyError, IndexError, ValueError) as error:
        problems.append(f"a source cannot be read: {error!r}")
    return problems + unsourced(text)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--write", action="store_true", help="fill the README from the reports")
    args = parser.parse_args(argv)
    readme, reports = ROOT / "README.md", ROOT / "reports"
    if args.write:
        readme.write_text(filled(readme.read_text(), reports))
    text = readme.read_text()
    problems = check(text, reports)
    for problem in problems:
        print(problem)
    if problems:
        return 1
    tables, numbers = len(TABLE.findall(text)), len(CITED.findall(text))
    print(f"check-claims: OK, {tables} tables and {numbers} numbers match reports/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
