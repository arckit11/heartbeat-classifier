import pytest

from heartbeat.data.splits import DS1, DS2, PACED, SAME_PERSON, patient_id, split_of

# The 48 records of MIT-BIH.
MITDB = [*range(100, 110), 111, 112, 113, 114, 115, 116, 117, 118, 119, 121, 122, 123, 124]
MITDB += [200, 201, 202, 203, 205, 207, 208, 209, 210, 212, 213, 214, 215, 217, 219]
MITDB += [220, 221, 222, 223, 228, 230, 231, 232, 233, 234]


def test_no_record_is_in_both_ds1_and_ds2() -> None:
    assert set(DS1).isdisjoint(DS2)
    assert len(DS1) == len(set(DS1)) == 22
    assert len(DS2) == len(set(DS2)) == 22


def test_every_record_has_exactly_one_split() -> None:
    assert sorted([*DS1, *DS2, *PACED]) == [str(n) for n in MITDB]


def test_only_the_known_person_is_on_both_sides() -> None:
    ds1 = {patient_id("mitdb", record, ()) for record in DS1}
    ds2 = {patient_id("mitdb", record, ()) for record in DS2}
    assert ds1 & ds2 == {f"mitdb-{SAME_PERSON[0]}"}
    assert SAME_PERSON[0] in DS1 and SAME_PERSON[1] in DS2


def test_split_of() -> None:
    assert split_of("mitdb", "101") == "ds1"
    assert split_of("mitdb", "202") == "ds2"
    assert split_of("mitdb", "102") == "paced"
    assert split_of("svdb", "800") == "svdb"
    with pytest.raises(ValueError):
        split_of("mitdb", "999")


def test_incart_patient_comes_from_the_header() -> None:
    comments = ("<age>: 65 <sex>: F", " patient 1", " PVCs, noise")
    assert patient_id("incartdb", "I01", comments) == "incartdb-1"
    with pytest.raises(ValueError):
        patient_id("incartdb", "I01", ())
