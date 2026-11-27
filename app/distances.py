"""Distances in the IMR in one clean form, "<number> <unit>" (NLP5).

The model writes distances as the user said them: "50 feet", "2 kilometres", "1,5 km", "1,100 m",
"25'". The query API reads them with one parser (`parse_length` in its `lib/utils.py`); this module
reads them by the same rules and writes them back in the form every version of the query API and
the benchmark read: the number with "." as the decimal point and no thousands separators, and the
unit's short symbol (m, km, cm, mm, ft, in, yd, mi, nmi). The user's unit is kept, so the editor
still shows "2 km", not "2000 m". A bare number is metres. What does not read as a distance (a
travel time such as "5 minutes", a negative distance, words around the number) is left as the
model wrote it: the query API's check refuses it with the reason.
"""

import re

# The unit's short symbol, by the unit as written (lower case); the same units as the query API.
UNIT_SYMBOLS = {
    "m": "m", "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "km": "km", "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "cm": "cm", "centimeter": "cm", "centimeters": "cm", "centimetre": "cm", "centimetres": "cm",
    "mm": "mm", "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "ft": "ft", "foot": "ft", "feet": "ft", "'": "ft", "′": "ft",
    "in": "in", "inch": "in", "inches": "in", '"': "in", "″": "in",
    "yd": "yd", "yard": "yd", "yards": "yd",
    "mi": "mi", "mile": "mi", "miles": "mi",
    "nmi": "nmi", "nautical mile": "nmi", "nautical miles": "nmi",
}

_QUANTITY = re.compile(r"\s*(?P<number>\d+(?:[.,]\d+)*|[.,]\d+)\s*(?P<unit>\D.*?)?\s*")
_FEET_INCHES = re.compile(r"\s*(?P<feet>\d+)\s*['′]\s*(?P<inches>\d+(?:\.\d+)?)\s*[\"″]\s*")


def _thousands_groups(groups) -> bool:
    return 1 <= len(groups[0]) <= 3 and all(len(g) == 3 for g in groups[1:])


def read_number(text: str):
    """The number in "1,5", "1,100", "1.000,5", "12,345,678" or ".5", else None.

    A comma is a decimal comma unless every group after it has three digits and the first group
    is not "0" ("1,100" = 1100, "1,5" = 1.5, "0,500" = 0.5). With both marks, the last one is the
    decimal mark. A single "." is always a decimal point ("1.000" = 1); several are thousands
    separators ("1.000.000").
    """
    if "," in text and "." in text:
        decimal = "," if text.rfind(",") > text.rfind(".") else "."
        thousands = "." if decimal == "," else ","
        whole, _, fraction = text.rpartition(decimal)
        groups = whole.split(thousands)
        if decimal in whole or not _thousands_groups(groups):
            return None
        return float("".join(groups) + "." + fraction)
    for mark in (",", "."):
        if mark in text:
            groups = text.split(mark)
            if len(groups) == 2 and not (mark == "," and _thousands_groups(groups) and groups[0] != "0"):
                return float(groups[0] + "." + groups[1])
            if _thousands_groups(groups) and groups[0] != "0":
                return float("".join(groups))
            return None
    return float(text)


def _number_text(number: float) -> str:
    """1100.0 -> "1100", 1.5 -> "1.5", 0.25 -> "0.25" (no exponent, at most six decimals)."""
    text = f"{round(number, 6):.6f}".rstrip("0").rstrip(".")
    return text or "0"


def clean_distance(value):
    """The distance as "<number> <unit>" ("1,5 km" -> "1.5 km", 50 -> "50 m", "50 feet" -> "50 ft").

    A value that does not read as a distance (and anything that is not text or a number) is
    returned unchanged.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return f"{_number_text(value)} m" if value >= 0 and value == value and value != float("inf") else value
    if not isinstance(value, str):
        return value
    feet_inches = _FEET_INCHES.fullmatch(value)
    if feet_inches:
        feet = float(feet_inches.group("feet")) + float(feet_inches.group("inches")) / 12
        return f"{_number_text(feet)} ft"
    match = _QUANTITY.fullmatch(value)
    if not match:
        return value
    number = read_number(match.group("number"))
    unit = " ".join((match.group("unit") or "").lower().split())
    unit = unit.rstrip(".") if unit not in ("'", '"') else unit
    if number is None or (unit and unit not in UNIT_SYMBOLS):
        return value
    return f"{_number_text(number)} {UNIT_SYMBOLS.get(unit, 'm')}"
