"""Which MIT-BIH records train the model and which test it. Split by patient, always."""

# The standard patient split (DS1 trains, DS2 tests).
_DS1 = "101 106 108 109 112 114 115 116 118 119 122 124 201 203 205 207 208 209 215 220 223 230"
_DS2 = "100 103 105 111 113 117 121 123 200 202 210 212 213 214 219 221 222 228 231 232 233 234"
DS1 = tuple(_DS1.split())
DS2 = tuple(_DS2.split())
# Patients with pacemakers, left out.
PACED = ("102", "104", "107", "217")

# A known flaw in the standard split: these two records are one person, on opposite sides.
# The split is kept so results can be compared; DS2 is also reported without 202.
SAME_PERSON = ("201", "202")


def split_of(db: str, record: str) -> str:
    """ "ds1", "ds2" or "paced" for MIT-BIH; other databases are their own test set."""
    if db != "mitdb":
        return db
    for name, records in (("ds1", DS1), ("ds2", DS2), ("paced", PACED)):
        if record in records:
            return name
    raise ValueError(f"MIT-BIH record {record} is in no split")


def patient_id(db: str, record: str, comments: tuple[str, ...]) -> str:
    """An ID shared by records from the same person, for grouping folds and intervals."""
    if db == "mitdb":
        return f"mitdb-{SAME_PERSON[0] if record in SAME_PERSON else record}"
    if db == "incartdb":
        for comment in comments:
            words = comment.split()
            if len(words) == 2 and words[0] == "patient":
                return f"incartdb-{words[1]}"
        raise ValueError(f"INCART record {record} has no patient number")
    # SVDB publishes no patient list, so each record is treated as one person.
    return f"{db}-{record}"
