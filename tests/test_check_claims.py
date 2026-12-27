"""The README checker must pass the real README and fail when a number is wrong."""

import json
from pathlib import Path

import pytest

from scripts.check_claims import ROOT, check, filled, written_as

README = (ROOT / "README.md").read_text()
REPORTS = ROOT / "reports"


@pytest.fixture
def reports(tmp_path: Path) -> Path:
    splits = {"ds1": {"N": 1200, "S": 2, "V": 3, "F": 4}, "ds2": {"N": 5, "S": 6, "V": 7, "F": 8}}
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "counts.json").write_text(json.dumps({"splits": splits}))
    (tmp_path / "a.json").write_text(json.dumps({"recall": 0.5388, "rows": [{"beats": 49684}]}))
    return tmp_path


def test_the_readme_matches_the_reports() -> None:
    assert check(README, REPORTS) == []


@pytest.mark.parametrize(
    ("value", "like", "written"),
    [
        (0.5388, "1.0%", "53.9%"),
        (0.4277, "+1.0 points", "+42.8 points"),
        (49684, "1,000", "49,684"),
        (0.5343, "0.000", "0.534"),
        (5, "1", "5"),
        ("253,860", "1", "253,860"),
    ],
)
def test_a_value_is_written_like_the_number_it_replaces(
    value: float | str, like: str, written: str
) -> None:
    assert written_as(value, like) == written


def test_a_right_number_passes_and_a_wrong_one_fails(reports: Path) -> None:
    assert check("Recall 53.9%<!--a#recall--> of 49,684<!--a#rows.0.beats--> beats.", reports) == []
    assert check("Recall 54.0%<!--a#recall-->.", reports) == [
        "README says 54.0%, a#recall says 53.9%"
    ]


def test_a_number_with_no_source_fails(reports: Path) -> None:
    text = "Two lines.\nRecall was 53.9% that day."
    assert check(text, reports) == ["line 2: 53.9 has no source"]


def test_names_code_links_and_allowed_phrases_are_not_claims(reports: Path) -> None:
    text = "M3 is a 1D CNN, tested on DS2 at 128 Hz.\n```\nport 4173\n```\n[file](e1/v2.md) `v2`"
    assert check(text, reports) == []


def test_a_source_that_does_not_exist_fails(reports: Path) -> None:
    for text in (
        "1<!--a#missing-->",
        "1<!--b#recall-->",
        "<!-- table: none -->\n<!-- end table -->",
    ):
        assert any("cannot be read" in p for p in check(text, reports)), text


def test_a_changed_table_cell_fails_and_write_repairs_it(reports: Path) -> None:
    empty = "<!-- table: data -->\n<!-- end table -->\nRecall 1.0%<!--a#recall-->.\n"
    right = filled(empty, reports)
    assert "| DS1, training | 1,200 | 2 | 3 | 4 |" in right
    assert "53.9%" in right
    assert check(right, reports) == []

    wrong = right.replace("| 1,200 |", "| 1,201 |")
    assert check(wrong, reports) == ["table 'data' differs from the reports"]
    assert filled(wrong, reports) == right


def test_a_table_without_an_end_fails(reports: Path) -> None:
    assert "a table marker has no matching end" in check("<!-- table: data -->\n", reports)
