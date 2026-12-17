"""tabular/xlsx_meta.py — What ``openpyxl`` read-only worksheets do not expose, read from the zip.

A read-only ``openpyxl`` worksheet has no merged ranges, comments, hyperlinks, hidden rows /
columns or data validations. They are in the XML of the sheet (and its relationships), which
this module reads with ``lxml.etree.iterparse``, clearing every element it has handled:
memory is proportional to the number of merged ranges, comments, hyperlinks and hidden rows,
never to the number of rows or cells.

:class:`WorkbookMeta` opens the file once (``with``) and answers per sheet name:

* ``state(name)`` — ``visible`` / ``hidden`` / ``veryHidden`` (``xl/workbook.xml``).
* ``sheet(name)`` — a :class:`SheetMeta` (one pass over the sheet's XML, cached).

* ``iter_formulas(name)`` — the formulas of the sheet, row by row, in the order of the rows
  (a stream: nothing but the current row is held), for a reader that walks the rows in step.

A part that cannot be read is logged and treated as absent: the cells are still read by
``openpyxl``, only the extra information is missing.
"""

from __future__ import annotations

import logging
import posixpath
import re
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from lxml import etree

log = logging.getLogger(__name__)

_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_COMMENTS_REL = "/comments"
_HYPERLINK_REL = "/hyperlink"

# Largest range of cells a hyperlink / comment reference is expanded to (a hyperlink over an
# entire column is not a link per cell).
_MAX_RANGE_CELLS = 1000
# Largest number of columns a data validation is applied to.
_MAX_VALIDATION_COLUMNS = 1024

_CELL_REF = re.compile(r"^\$?([A-Za-z]{1,3})\$?(\d+)$")
_COLUMN_REF = re.compile(r"^\$?([A-Za-z]{1,3})$")

#: 1-based ``(row, col)`` of a cell.
Cell = tuple[int, int]
#: 1-based ``(first_row, first_col, last_row, last_col)`` of a merged range.
MergeRange = tuple[int, int, int, int]


@dataclass
class SheetMeta:
    """What the XML of one sheet says about its cells. Rows and columns are 1-based."""

    merges: list[MergeRange] = field(default_factory=list)
    hyperlinks: dict[Cell, str] = field(default_factory=dict)
    comments: dict[Cell, tuple[str | None, str]] = field(default_factory=dict)  # (author, text)
    hidden_rows: set[int] = field(default_factory=set)
    hidden_col_ranges: list[tuple[int, int]] = field(default_factory=list)
    validations: dict[int, list[str]] = field(default_factory=dict)  # column -> allowed values
    has_formulas: bool = False

    def hidden_columns(self, up_to: int) -> set[int]:
        """The hidden columns (1-based) up to column *up_to*."""
        hidden: set[int] = set()
        for first, last in self.hidden_col_ranges:
            hidden.update(range(first, min(last, up_to) + 1))
        return hidden


def column_index(letters: str) -> int:
    """``A`` -> 1, ``AA`` -> 27."""
    index = 0
    for ch in letters.upper():
        index = index * 26 + (ord(ch) - 64)
    return index


def _cell(ref: str) -> Cell | None:
    match = _CELL_REF.match(ref.strip())
    if match is None:
        return None
    return int(match.group(2)), column_index(match.group(1))


def _range(ref: str) -> MergeRange | None:
    """``A1:B2`` (or one cell) as ``(row0, col0, row1, col1)``; ``None`` when not a cell range."""
    first, _, last = ref.strip().partition(":")
    start = _cell(first)
    end = _cell(last) if last else start
    if start is None or end is None:
        return None
    return start[0], start[1], max(start[0], end[0]), max(start[1], end[1])


def _cells_of(ref: str) -> list[Cell]:
    """The cells of a reference (``A1`` or ``A1:B2``), none when the range is too large."""
    rng = _range(ref)
    if rng is None:
        return []
    r0, c0, r1, c1 = rng
    if (r1 - r0 + 1) * (c1 - c0 + 1) > _MAX_RANGE_CELLS:
        return [(r0, c0)]
    return [(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]


def _column_of(ref: str) -> int | None:
    """The column of a cell (``C2``) or column (``C``) reference."""
    cell = _cell(ref)
    if cell is not None:
        return cell[1]
    match = _COLUMN_REF.match(ref.strip())
    return column_index(match.group(1)) if match else None


def _columns_of(sqref: str) -> list[int]:
    """The columns covered by a ``sqref`` (``C2:C100 E5``), at most ``_MAX_VALIDATION_COLUMNS``."""
    columns: list[int] = []
    for part in sqref.split():
        first, _, last = part.partition(":")
        start = _column_of(first)
        end = _column_of(last) if last else start
        if start is None or end is None:
            continue
        columns.extend(range(start, min(end, start + _MAX_VALIDATION_COLUMNS) + 1))
    return columns


def _normalize_target(base: str, target: str) -> str:
    """Zip path of a relationship *target* of the part at *base* (``xl/worksheets/s1.xml``)."""
    if target.startswith("/"):
        return target.lstrip("/")
    return posixpath.normpath(posixpath.join(posixpath.dirname(base), target))


def _rels_path(part: str) -> str:
    return posixpath.join(posixpath.dirname(part), "_rels", posixpath.basename(part) + ".rels")


def _iterparse(source: IO[bytes], tags: str | tuple[str, ...]):
    return etree.iterparse(source, events=("end",), tag=tags, huge_tree=True)


def _clear(elem: Any) -> None:
    """Free *elem* and the siblings before it (what iterparse would otherwise keep)."""
    elem.clear()
    parent = elem.getparent()
    if parent is not None:
        while elem.getprevious() is not None:
            del parent[0]


class WorkbookMeta:
    """Metadata of the sheets of one XLSX file, read lazily from the zip. Use as a context manager."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._zip: zipfile.ZipFile | None = None
        self._sheets: dict[str, tuple[str, str]] = {}  # name -> (state, zip path of the sheet)
        self._cache: dict[str, SheetMeta] = {}
        try:
            self._zip = zipfile.ZipFile(path)
            self._read_workbook()
        except Exception as exc:
            log.warning(
                "tabular '%s': could not read the sheet list of the workbook: %s", path.name, exc
            )

    def __enter__(self) -> WorkbookMeta:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()

    # -- workbook ---------------------------------------------------------------------------

    def _relationships(self, part: str) -> dict[str, tuple[str, str, bool]]:
        """``{rId: (type, target path, external)}`` of the relationships of *part* (may be empty)."""
        rels_name = _rels_path(part)
        if rels_name not in self._zip.namelist():
            return {}
        result: dict[str, tuple[str, str, bool]] = {}
        with self._zip.open(rels_name) as handle:
            for _, rel in etree.iterparse(
                handle, events=("end",), tag=f"{{{_PKG_REL_NS}}}Relationship"
            ):
                external = rel.get("TargetMode") == "External"
                target = rel.get("Target", "")
                result[rel.get("Id", "")] = (
                    rel.get("Type", ""),
                    target if external else _normalize_target(part, target),
                    external,
                )
        return result

    def _read_workbook(self) -> None:
        workbook = "xl/workbook.xml"
        rels = self._relationships(workbook)
        with self._zip.open(workbook) as handle:
            for _, sheet in etree.iterparse(handle, events=("end",), tag="{*}sheet"):
                rid = sheet.get(f"{{{_REL_NS}}}id") or ""
                if rid in rels:
                    self._sheets[sheet.get("name", "")] = (
                        sheet.get("state", "visible"),
                        rels[rid][1],
                    )

    def state(self, name: str) -> str:
        """``visible``, ``hidden`` or ``veryHidden``."""
        return self._sheets.get(name, ("visible", ""))[0]

    # -- one sheet --------------------------------------------------------------------------

    def sheet(self, name: str) -> SheetMeta:
        """The metadata of sheet *name* (one pass over its XML, then cached)."""
        if name not in self._cache:
            meta = SheetMeta()
            part = self._sheets.get(name, ("", ""))[1]
            if part:
                try:
                    self._read_sheet(part, meta)
                except Exception as exc:
                    log.warning(
                        "tabular '%s': could not read the merged cells, comments and links of "
                        "sheet '%s': %s",
                        self._path.name,
                        name,
                        exc,
                    )
            self._cache[name] = meta
        return self._cache[name]

    def iter_formulas(self, name: str) -> Iterator[tuple[int, dict[int, str]]]:
        """``(row, {0-based column: "=formula"})`` for every row of sheet *name* that has formulas.

        Shared formulas are expanded for each cell (``openpyxl``'s translator). One pass over the
        sheet's XML, one row alive at a time; the rows come in file order. A sheet that cannot
        be read yields nothing (logged).
        """
        from openpyxl.formula.translate import Translator

        part = self._sheets.get(name, ("", ""))[1]
        if not part or self._zip is None:
            return
        shared: dict[
            str, tuple[str, str]
        ] = {}  # shared formula id -> (master formula, master cell)
        found: dict[int, str] = {}
        last_row = 0
        try:
            with self._zip.open(part) as handle:
                for _, elem in _iterparse(handle, ("{*}f", "{*}row")):
                    if etree.QName(elem).localname == "f":
                        cell = elem.getparent()
                        ref = cell.get("r", "")
                        column = _cell(ref)
                        text = elem.text
                        if elem.get("t") == "shared":
                            sid = elem.get("si", "")
                            if text:
                                shared[sid] = (text, ref)
                            elif sid in shared and column is not None:
                                master, origin = shared[sid]
                                text = Translator(f"={master}", origin=origin).translate_formula(
                                    ref
                                )[1:]
                        if text and column is not None:
                            found[column[1] - 1] = f"={text}"
                        continue
                    last_row = int(elem.get("r") or last_row + 1)
                    if found:
                        yield last_row, found
                        found = {}
                    _clear(elem)
        except Exception as exc:
            log.warning(
                "tabular '%s': could not read the formulas of sheet '%s': %s",
                self._path.name,
                name,
                exc,
            )

    def _read_sheet(self, part: str, meta: SheetMeta) -> None:
        rels = self._relationships(part)
        hyperlink_targets = {
            rid: target
            for rid, (kind, target, ext) in rels.items()
            if kind.endswith(_HYPERLINK_REL) and ext
        }
        tags = (
            "{*}row",
            "{*}f",
            "{*}col",
            "{*}mergeCell",
            "{*}hyperlink",
            "{*}dataValidation",
        )
        with self._zip.open(part) as handle:
            for _, elem in _iterparse(handle, tags):
                tag = etree.QName(elem).localname
                if tag == "row":
                    if elem.get("hidden") in ("1", "true"):
                        meta.hidden_rows.add(int(elem.get("r", "0")))
                    _clear(elem)
                elif tag == "f":
                    meta.has_formulas = True
                elif tag == "col":
                    if elem.get("hidden") in ("1", "true"):
                        meta.hidden_col_ranges.append(
                            (int(elem.get("min", "0")), int(elem.get("max", "0")))
                        )
                elif tag == "mergeCell":
                    rng = _range(elem.get("ref", ""))
                    if rng is not None and rng[:2] != rng[2:]:
                        meta.merges.append(rng)
                elif tag == "hyperlink":
                    self._add_hyperlink(elem, hyperlink_targets, meta)
                elif tag == "dataValidation":
                    self._add_validation(elem, meta)
        for kind_target in (t for k, t, _ in rels.values() if k.endswith(_COMMENTS_REL)):
            self._read_comments(kind_target, meta)

    @staticmethod
    def _add_hyperlink(elem: Any, targets: dict[str, str], meta: SheetMeta) -> None:
        target = targets.get(elem.get(f"{{{_REL_NS}}}id") or "")
        location = elem.get("location")
        if target is not None and location:
            target = f"{target}#{location}"
        elif target is None and location:
            target = f"#{location}"
        if target is None:
            return
        for cell in _cells_of(elem.get("ref", "")):
            meta.hyperlinks.setdefault(cell, target)

    @staticmethod
    def _add_validation(elem: Any, meta: SheetMeta) -> None:
        if elem.get("type") != "list":
            return
        formula = elem.find("{*}formula1")
        text = (formula.text or "").strip() if formula is not None else ""
        if len(text) < 2 or text[0] != '"' or text[-1] != '"':
            return  # a reference to a range of cells: not resolved here
        allowed = [v.strip() for v in text[1:-1].split(",") if v.strip()]
        if not allowed:
            return
        for column in _columns_of(elem.get("sqref", "")):
            meta.validations.setdefault(column, allowed)

    def _read_comments(self, part: str, meta: SheetMeta) -> None:
        if part not in self._zip.namelist():
            return
        authors: list[str] = []
        with self._zip.open(part) as handle:
            for _, elem in _iterparse(handle, ("{*}author", "{*}comment")):
                if etree.QName(elem).localname == "author":
                    authors.append((elem.text or "").strip())
                    continue
                index = elem.get("authorId")
                author = (
                    authors[int(index)] if index is not None and int(index) < len(authors) else None
                )
                text = "".join(t.text or "" for t in elem.iter("{*}t")).strip()
                cell = _cell(elem.get("ref", ""))
                if cell is not None and text:
                    meta.comments[cell] = (author or None, text)
                _clear(elem)
