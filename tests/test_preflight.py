import sys

import pytest

from scripts.preflight import Check, command_works, format_check, report


def test_ok_line() -> None:
    assert format_check(Check("git", True, "install git")) == "OK       git"


def test_missing_line_shows_the_fix() -> None:
    line = format_check(Check("git", False, "install git"))
    assert line == "MISSING  git  ->  fix: install git"


def test_report_passes_when_everything_is_ok() -> None:
    assert report([Check("a", True, ""), Check("b", True, "")]) == 0


def test_report_fails_and_still_lists_every_check(capsys: pytest.CaptureFixture[str]) -> None:
    assert report([Check("a", False, "do x"), Check("b", True, "")]) == 1
    assert capsys.readouterr().out.splitlines() == ["MISSING  a  ->  fix: do x", "OK       b"]


def test_command_works() -> None:
    assert command_works([sys.executable, "-c", "pass"])
    assert not command_works([sys.executable, "-c", "raise SystemExit(1)"])
    assert not command_works(["no-such-program-here"])
