import pytest

from heartbeat.data.labels import CLASS_NAMES, DROPPED, class_of, is_beat


def test_symbols_map_to_the_planned_classes() -> None:
    expected = {"N": "NLRejnB", "S": "AaJS", "V": "VE", "F": "F"}
    for name, symbols in expected.items():
        for symbol in symbols:
            assert CLASS_NAMES[class_of(symbol)] == name


def test_unwanted_beats_are_dropped_but_still_beats() -> None:
    for symbol in "/fQ?":
        assert is_beat(symbol)
        assert class_of(symbol) == DROPPED


def test_notes_are_not_beats() -> None:
    for symbol in '+~|x![]"':
        assert not is_beat(symbol)
    with pytest.raises(ValueError):
        class_of("+")
