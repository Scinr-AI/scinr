"""tabular/cell_format.py — The text a spreadsheet user sees in a cell.

``openpyxl`` hands over the typed value of a cell (``0.075``, ``datetime(2020, 1, 2)``,
``123``) and, apart from it, the cell's number format (``0.0%``, ``yyyy-mm-dd``, ``00000``).
:func:`format_cell` turns both into the text of the cell, for the formats that change what
the value means to a reader. Everything else is the ``str`` of the value, as before.

What cannot be recovered is documented, not guessed: a number with more than 15 digits that
Excel stored as a number was rounded by Excel when it was typed.
"""

from __future__ import annotations

import math
import re
from datetime import date, datetime, time

_GENERAL = frozenset({"General", "", None})
# A zero-fill format: ``00000`` (optionally a further section after ``;``).
_ZERO_FILL = re.compile(r"^(0+)(?:;.*)?$")
# Decimals of the first section of a percentage format: ``0.0%`` -> 1.
_PERCENT_DECIMALS = re.compile(r"0*\.(0+)%|(0)%")
# Quoted text and ``[...]`` blocks (colours, conditions, locales) of a format.
_QUOTED = re.compile(r'"[^"]*"|\[[^\]]*\]|\\.')
# Time tokens of a date format (outside quotes and brackets).
_TIME_TOKENS = re.compile(r"[hHsS]|AM/PM|A/P", re.IGNORECASE)

_EXACT_INT_LIMIT = 1e21


def _first_section(number_format: str) -> str:
    return _QUOTED.sub("", number_format.split(";")[0])


def _plain_number(value: int | float) -> str:
    """``str`` of a number, without ``.0`` for whole floats and without exponent notation."""
    if isinstance(value, int):
        return str(value)
    if value == value and abs(value) < _EXACT_INT_LIMIT and value == int(value):
        return str(int(value))
    return str(value)


def _percent(value: int | float, number_format: str) -> str | None:
    """``7.5%`` for ``0.075`` formatted ``0.0%``; ``None`` when the format is not a percentage."""
    section = _first_section(number_format)
    if "%" not in section:
        return None
    match = _PERCENT_DECIMALS.search(section)
    decimals = len(match.group(1)) if match and match.group(1) else 0
    scaled = value * 100
    text = f"{scaled:.{decimals}f}"
    if float(text) != round(scaled, 10):
        # The format shows fewer decimals than the value has: keep every digit.
        text = repr(round(scaled, 10))
        if text.endswith(".0"):
            text = text[:-2]
    return f"{text}%"


def _format_number(value: int | float, number_format: str | None) -> str:
    if number_format in _GENERAL or number_format == "@":
        return _plain_number(value)
    if number_format is not None:
        percent = _percent(value, number_format)
        if percent is not None:
            return percent
        fill = _ZERO_FILL.match(number_format)
        if fill and math.isfinite(value) and value == int(value) and value >= 0:
            return str(int(value)).zfill(len(fill.group(1)))
    return _plain_number(value)


def _is_date_only(number_format: str | None) -> bool:
    """Whether a date format shows no time of the day (so a midnight time is not data)."""
    if not number_format or number_format in _GENERAL:
        return False
    return _TIME_TOKENS.search(_QUOTED.sub("", number_format)) is None


def format_cell(value: object, number_format: str | None = None) -> str:
    """The text of one cell: *value* as the user sees it with *number_format*, stripped.

    * ``None`` is ``""``; text is stripped, as is.
    * Dates: ISO (``2020-01-02``); the time stays (``2020-01-02 13:45:00``) unless it is
      midnight and the format shows no time.
    * Percentages: ``7.5%`` for ``0.075`` with ``0.0%`` (every digit of the value is kept).
    * Zero-fill formats: ``00123`` for ``123`` with ``00000``.
    * A whole float is written without ``.0`` and never in exponent notation (``1e+16``).
    * Anything else is ``str(value)``.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return _format_number(value, number_format)
    if isinstance(value, datetime):
        if value.time() == time(0) and _is_date_only(number_format):
            return value.date().isoformat()
        return str(value)
    if isinstance(value, date):
        return value.isoformat()
    return str(value).strip()
