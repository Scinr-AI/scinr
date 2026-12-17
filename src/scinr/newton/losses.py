"""
losses.py -- counters of what an ingestion could not keep.

The ingestion does not drop anything silently: whatever cannot be preserved is
counted and returned in ``DocumentResult.losses`` (``dict[str, int] | None``),
never left only in the log.

A :class:`LossCounter` is the accumulator. A stage that processes one file
creates one, hands it to the code that can lose something and, at the end,
copies :meth:`LossCounter.as_dict` into the ``DocumentResult``.

How to increment it
-------------------
* Explicit (preferred): the code receives the counter and calls
  ``losses.add(LOSS_KEY)`` or ``losses.add(LOSS_KEY, n)``. The tabular pipeline
  does it this way (``SheetWriteOutcome.losses`` travels with the write; the
  normalization engine holds ``engine.losses``; the row helpers take a
  ``losses=`` argument).
* Implicit, for deep code shared with other paths (e.g. the extraction graph
  mapper): the caller wraps the work in ``with collecting(counter):`` and the
  deep code calls ``record_loss(LOSS_KEY)``, a no-op when nobody collects. The
  counter is carried in a ``ContextVar``, so asyncio tasks created inside the
  ``with`` block (``gather``, ``create_task``) increment the same counter.

Add a new key as a module constant below (and document it in the plan that
creates it) instead of writing the string where it is counted.
"""

from __future__ import annotations

import contextlib
from collections import Counter
from collections.abc import Iterator, Mapping
from contextvars import ContextVar

# -- Keys (plan 02: tabular normalization) -----------------------------------------------------
# Normalization keys the LLM did not answer, even after the one-by-one retry.
NORMALIZATION_UNANSWERED = "normalization_unanswered"
# A normalization result that did not validate against the field it was meant for.
NORMALIZATION_REJECTED = "normalization_rejected"
# A row instance that did not pass ``model_validate`` and whose fallback plan left a submodel
# unconverted or dropped items (an instance the fallback plan fully converts is not counted).
ROW_REVALIDATION_FAILED = "row_revalidation_failed"
# A submodel item (a ``dict`` inside a list field) that could not be converted and was dropped.
SUBMODEL_ITEMS_DROPPED = "submodel_items_dropped"
# A ``dict`` that reached the graph mapper for a submodel field and was stored as text.
SUBMODELS_STRINGIFIED = "submodels_stringified"

# -- Keys (plan 03: CSV / XLSX reader) ---------------------------------------------------------
# Columns of a sheet (with a matched model) that no model field takes: their values stay in the
# row description only.
UNMAPPED_COLUMNS = "unmapped_columns"
# Columns of a sheet beyond the width of its header (kept, named ``col_N`` / their letter).
EXTRA_COLUMNS = "extra_columns"
# CSV records with a different number of cells than the header (padded with "").
RAGGED_ROWS = "ragged_rows"
# Rows above the header of a sheet: kept as context of the table, not written as data rows.
PREAMBLE_ROWS = "preamble_rows"
# XLSX formula cells with no cached value (the file was never calculated by Excel): the value
# is empty and only the formula is kept.
FORMULAS_WITHOUT_VALUE = "formulas_without_value"

# -- Keys (plan 05: DOCX converter; they travel in ``IntermediateDocument.losses``) ------------
# Elements with text that no DOCX rule covers, written anyway by the generic branch.
DOCX_UNKNOWN_ELEMENTS = "docx_unknown_elements"
# Paragraphs whose automatic number (``numbering.xml``) could not be resolved.
DOCX_NUMBERING_UNRESOLVED = "docx_numbering_unresolved"


class LossCounter:
    """Accumulator of loss counts by key. Counts are positive integers; zero is never stored."""

    def __init__(self, initial: Mapping[str, int] | None = None) -> None:
        self._counts: Counter[str] = Counter()
        if initial:
            self.merge(initial)

    def add(self, key: str, n: int = 1) -> None:
        """Add *n* (> 0) to *key*."""
        if n > 0:
            self._counts[key] += n

    def merge(self, other: Mapping[str, int] | LossCounter | None) -> None:
        """Add every count of *other* (a counter or a plain ``dict``) to this one."""
        if other is None:
            return
        items = other.items() if isinstance(other, (Mapping, LossCounter)) else ()
        for key, n in items:
            self.add(key, n)

    def items(self) -> Iterator[tuple[str, int]]:
        return iter(self._counts.items())

    def get(self, key: str) -> int:
        return self._counts.get(key, 0)

    def __getitem__(self, key: str) -> int:
        return self.get(key)

    def __bool__(self) -> bool:
        return bool(self._counts)

    def as_dict(self) -> dict[str, int] | None:
        """The counts for ``DocumentResult.losses``; ``None`` when nothing was lost."""
        return dict(self._counts) if self._counts else None

    def __repr__(self) -> str:
        return f"LossCounter({dict(self._counts)!r})"


_current: ContextVar[LossCounter | None] = ContextVar("scinr_loss_counter", default=None)


@contextlib.contextmanager
def collecting(counter: LossCounter) -> Iterator[LossCounter]:
    """Make *counter* the target of :func:`record_loss` inside the ``with`` block."""
    token = _current.set(counter)
    try:
        yield counter
    finally:
        _current.reset(token)


def record_loss(key: str, n: int = 1) -> None:
    """Count a loss in the counter set by :func:`collecting`; a no-op when there is none."""
    counter = _current.get()
    if counter is not None:
        counter.add(key, n)
