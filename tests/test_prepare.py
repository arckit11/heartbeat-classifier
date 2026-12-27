import dataclasses
from pathlib import Path

import numpy as np
import pytest

from heartbeat.data.prepare import (
    Config,
    class_counts,
    load_config,
    load_record,
    prepare_record,
    save_record,
    usable,
)
from tests.synthetic import pulse_train, write_record


@pytest.fixture
def config(tmp_path: Path) -> Config:
    """The real settings, pointed at a folder holding one made-up record."""
    signal, positions = pulse_train(360, 20)
    symbols = ["N"] * len(positions)
    symbols[2], symbols[3], symbols[4], symbols[5] = "A", "V", "/", "F"
    symbols[6] = "+"  # a rhythm mark, not a beat
    (tmp_path / "mitdb").mkdir()
    write_record(tmp_path / "mitdb", "101", 360, signal, positions, symbols)
    return dataclasses.replace(load_config(), raw_dir=tmp_path, processed_dir=tmp_path)


def test_prepare_keeps_every_beat_and_labels_it(config: Config) -> None:
    record, gaps = prepare_record(config, "mitdb", "101")
    _, positions = pulse_train(360, 20)
    assert gaps == 0
    assert len(record.peaks) == len(positions) - 1  # only the rhythm mark is left out
    # The paced beat stays, marked -1, so the gaps around it are still right.
    assert record.labels[:6].tolist() == [0, 0, 1, 2, -1, 3]
    assert record.lead == "MLII"
    assert record.patient == "mitdb-101"


def test_usable_beats_have_a_class_and_a_window(config: Config) -> None:
    record, _ = prepare_record(config, "mitdb", "101")
    mask = usable(config, record)
    assert not mask[4]
    assert class_counts(config, [record]) == {
        "N": int(mask.sum()) - 3,
        "S": 1,
        "V": 1,
        "F": 1,
    }


def test_saved_record_loads_unchanged(config: Config, tmp_path: Path) -> None:
    record, _ = prepare_record(config, "mitdb", "101")
    save_record(tmp_path / "101.npz", record)
    loaded = load_record(tmp_path / "101.npz")
    assert (loaded.name, loaded.patient, loaded.lead) == ("101", "mitdb-101", "MLII")
    for field in ("signal", "peaks", "labels", "symbols"):
        np.testing.assert_array_equal(getattr(loaded, field), getattr(record, field))


def test_wrong_lead_name_is_refused(config: Config) -> None:
    wrong = dataclasses.replace(config.databases["mitdb"], lead="II")
    with pytest.raises(ValueError, match="not II"):
        prepare_record(dataclasses.replace(config, databases={"mitdb": wrong}), "mitdb", "101")
