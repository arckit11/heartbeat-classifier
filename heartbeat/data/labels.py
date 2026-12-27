"""Turn the beat symbols in the annotation files into four classes."""

CLASS_NAMES = ("N", "S", "V", "F")
# Label for a real beat that belongs to none of the four classes.
DROPPED = -1

SYMBOLS = {
    "N": ("N", "L", "R", "e", "j", "n", "B"),
    "S": ("A", "a", "J", "S"),
    "V": ("V", "E"),
    "F": ("F",),
}
# Paced, paced fusion, unclassifiable, and R-on-T. Still beats, so they count for timing.
DROPPED_SYMBOLS = ("/", "f", "Q", "?", "r")

SYMBOL_TO_CLASS = {
    symbol: CLASS_NAMES.index(name) for name, symbols in SYMBOLS.items() for symbol in symbols
}


def is_beat(symbol: str) -> bool:
    """False for notes in the file that are not beats, such as rhythm or noise marks."""
    return symbol in SYMBOL_TO_CLASS or symbol in DROPPED_SYMBOLS


def class_of(symbol: str) -> int:
    """Class number of a beat symbol, or DROPPED."""
    if not is_beat(symbol):
        raise ValueError(f"not a beat symbol: {symbol!r}")
    return SYMBOL_TO_CLASS.get(symbol, DROPPED)
