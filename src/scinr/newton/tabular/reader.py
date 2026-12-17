"""tabular/reader.py — Read CSV and XLSX files, either whole or as a stream of row batches.

The reader keeps what is in the file and says where it came from: no cell is dropped, a cell
is the text the user sees, and what cannot be kept is counted (``SheetScan.losses``).

Two APIs share the same rules:

* ``read_csv`` / ``read_xlsx`` / ``read_tabular_file`` materialise every row in
  ``all_rows`` (kept for callers that need the whole sheet in memory).
* ``scan_tabular_file`` + ``iter_sheet_batches`` never hold more than one batch:
  the scan collects headers, the row count, a 5-row preview and the width of the sheet; the
  batches are then streamed on demand. The file must not change between those passes.

Rules
-----
* **Header.** The header is the first row that is not sparse compared with the rows below it
  (see :func:`_detect_header_index`); the rows above it are the *preamble* (a title, report
  metadata): kept as context of the table, not as data rows. ``header_row`` (the 1-based row
  of the file) and ``header_rows`` (how many rows make up the header, joined with `` / ``)
  override the detection. An XLSX whose top header row has horizontally merged cells above a
  second row is read as a two-row header.
* **Width.** The width of a sheet is that of its widest row: nothing is cut. Columns beyond the
  header are named ``col_N`` (CSV) or by their letter (XLSX); a header cell with no text, too.
  A short CSV record is padded with ``""`` (counted as ``ragged_rows``).
* **Rows.** Empty rows are skipped; every row keeps the number of the line / row of the file
  it came from (:attr:`TabularRow.source_row`). Cells are stripped.
* **CSV.** The encoding is read from the BOM, else UTF-8 when the start of the file is valid
  UTF-8, else detected with ``charset-normalizer``; a byte that does not decode later on is an
  error, never a replacement character. The delimiter is the one that splits the first rows
  into a stable number of fields; if none does, the file has one column.
* **XLSX.** Values are what Excel shows (dates in ISO, ``7.5%``, ``00123``); a formula with a
  cached value keeps both; merged ranges, comments, hyperlinks, hidden rows / columns and
  list validations become notes of the cell (:attr:`TabularRow.notes`), rendered by
  :func:`row_to_markdown`. Hidden sheets are marked.
"""

from __future__ import annotations

import codecs
import csv as csv_module
import io
import logging
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from itertools import chain, islice
from pathlib import Path
from typing import Any, NamedTuple, NotRequired, TypedDict

from scinr.newton.losses import (
    EXTRA_COLUMNS,
    FORMULAS_WITHOUT_VALUE,
    PREAMBLE_ROWS,
    RAGGED_ROWS,
    LossCounter,
)
from scinr.newton.tabular.cell_format import format_cell

log = logging.getLogger(__name__)


class TabularRow(list):
    """The cells of one row (a ``list[str]``, so every consumer of plain rows works) plus its origin.

    Attributes:
        source_row: 1-based line (CSV) or row (XLSX) of the file; ``None`` for a row that
            was not read from a file.
        notes: Extra information of cells by 0-based column index (a merged range, a comment,
            a hyperlink, a formula, ``<hidden>``); ``None`` when there is none. It is not
            part of the values: only :func:`row_to_markdown` uses it.
        copied: Columns whose text was copied from the top-left cell of a merged range.
            They are not content of their own (an otherwise empty row stays empty).
    """

    __slots__ = ("copied", "notes", "source_row")

    def __init__(
        self,
        values: Iterable[str] = (),
        source_row: int | None = None,
        notes: dict[int, list[str]] | None = None,
        copied: frozenset[int] = frozenset(),
    ) -> None:
        super().__init__(values)
        self.source_row = source_row
        self.notes = notes
        self.copied = copied


class TabularSheet(TypedDict):
    sheet_name: str  # "Sheet1" for CSV; actual sheet name for XLSX
    headers: list[str]  # Column headers
    all_rows: list[TabularRow]  # All data rows, each a list[str] with its origin
    total_rows: int  # len(all_rows)
    preamble: NotRequired[list[list[str]]]  # rows above the header (non-empty ones)
    losses: NotRequired[dict[str, int]]  # see scinr.newton.losses


class TabularPreview(TypedDict):
    sheet_name: str
    headers: list[str]
    preview_rows: list[TabularRow]  # Up to 5 selected rows
    row_indices: list[int]  # 0-based indices of selected rows within all_rows
    total_rows: int


class SheetScan(TypedDict):
    """Result of :func:`scan_tabular_file` for one sheet — no data rows attached."""

    sheet_name: str
    headers: list[str]
    total_rows: int  # number of data rows (headers and empty rows excluded)
    preview: TabularPreview  # up to 5 representative rows, see select_preview_rows()
    # Read by every consumer with ``.get`` (a scan built by hand may lack them).
    preamble: NotRequired[list[list[str]]]  # non-empty rows above the header (at most 200)
    preamble_rows: NotRequired[int]  # how many rows there are above the header
    header_row: NotRequired[int]  # 1-based row of the file where the header starts
    header_rows: NotRequired[int]  # how many rows make up the header
    extra_columns: NotRequired[int]  # columns beyond the width of the header
    encoding: NotRequired[str | None]  # CSV: encoding read; XLSX: None
    delimiter: NotRequired[str | None]  # CSV: delimiter used, "" for a one-column file
    hidden: NotRequired[bool]  # XLSX: the sheet is hidden
    column_context: NotRequired[
        dict[str, str]
    ]  # header -> "allowed: a, b", cell notes of the header
    losses: NotRequired[dict[str, int]]  # see scinr.newton.losses


_PREVIEW_MAX_ROWS = 5
# Non-empty rows searched for the header, and rows below it that give the typical width.
_HEADER_SEARCH_ROWS = 20
_HEADER_LOOKAHEAD_ROWS = 10
# A row is sparse (not the header) when it has fewer cells than this share of the typical width.
_HEADER_MIN_WIDTH_SHARE = 0.5
# Preamble rows kept as text (the rest are only counted).
_PREAMBLE_MAX_ROWS = 200
# Rows used to choose the CSV delimiter, and the text read for it.
_DELIMITER_SAMPLE_ROWS = 50
_DELIMITER_SAMPLE_CHARS = 65536
# Share of the sampled rows with several fields that must agree on their number, and share of
# all the sampled rows that must have several fields, for a delimiter to be accepted.
_DELIMITER_STABLE_SHARE = 0.8
_DELIMITER_MULTI_FIELD_SHARE = 0.5
_DELIMITER_FALLBACK_SHARE = 0.75  # rows with several fields that make an unstable candidate usable
_DELIMITER_CANDIDATES = ",;\t|"
# Delimiter of a one-column CSV: a character that does not occur in text.
_SINGLE_COLUMN_DELIMITER = "\x1f"
# Bytes inspected to tell a text CSV from binary content, and to detect its encoding.
_BINARY_PROBE_BYTES = 8192
_ENCODING_PROBE_BYTES = 1024 * 1024
# Columns a merged range is copied to at most (a title merged over the whole sheet).
_MERGE_COPY_MAX_COLUMNS = 1024
_MARKDOWN_SEPARATOR = " / "


def _check_header_params(header_row: int | None, header_rows: int | None) -> None:
    for name, value in (("header_row", header_row), ("header_rows", header_rows)):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise ValueError(f"{name} must be a positive integer or None, got {value!r}")


def _cell_to_str(value: object) -> str:
    """Convert a spreadsheet cell value to a clean string."""
    if value is None:
        return ""
    return str(value).strip()


def _row_width(row: TabularRow) -> int:
    """Number of cells up to the last one with content (text or a note); merged copies don't count."""
    copied = row.copied
    notes = row.notes
    for i in range(len(row) - 1, -1, -1):
        if i in copied:
            continue
        if row[i] or (notes is not None and i in notes):
            return i + 1
    return 0


def _content_count(row: TabularRow) -> int:
    """Cells with text of their own (not copied from a merged range)."""
    return sum(1 for i, c in enumerate(row) if c and i not in row.copied)


def _deduplicate_headers(
    headers: list[str],
    source_name: str,
    column_name: Callable[[int], str] | None = None,
) -> list[str]:
    """Return *headers* with empty names filled and duplicates made unique.

    An empty name becomes ``column_name(index)`` (when given). The first occurrence of a name
    is kept as is; the next ones get an incrementing suffix (``col``, ``col_2``, ``col_3``).
    A generated name never equals one that is in the headers, so no two columns share a name.
    """
    taken = {h for h in headers if h}
    seen: set[str] = set()
    result: list[str] = []
    duplicates: set[str] = set()
    for i, name in enumerate(headers):
        base = name or (column_name(i) if column_name is not None else "")
        if not base:
            result.append("")
            continue
        candidate = base
        if candidate in seen or (not name and candidate in taken):
            duplicates.add(candidate)
            n = 2
            while candidate in seen or candidate in taken:
                candidate = f"{base}_{n}"
                n += 1
        seen.add(candidate)
        result.append(candidate)
    named_duplicates = sorted(d for d in duplicates if d in headers)
    if named_duplicates:
        log.warning(
            "tabular '%s': duplicate headers detected: %s. Suffixes added to distinguish them.",
            source_name,
            named_duplicates,
        )
    return result


# ── Sheet sources ─────────────────────────────────────────────────────────────


@dataclass
class _SheetSource:
    """One sheet of a file: a factory of passes over its rows plus what is known about it.

    ``rows(stats, light=False)`` starts a NEW pass and yields the sheet's rows (including the
    empty ones) as :class:`TabularRow` with stripped cells. *stats* (a counter, or ``None``)
    receives what the pass could not keep (``formulas_without_value``); ``light`` skips what
    costs a pass over the whole sheet (merged ranges, comments, formulas): it is for reading
    the first rows only.
    """

    name: str
    rows: Callable[..., Iterator[TabularRow]]
    column_name: Callable[[int], str]  # name of the 0-based column when the header has none
    ragged_by_length: bool = (
        False  # a row with a different number of cells than the header is ragged
    )
    encoding: str | None = None
    delimiter: str | None = None
    hidden: bool = False
    # Row -> 0-based (first, last) columns of the horizontal merged ranges of that row.
    horizontal_merges: Callable[[], dict[int, list[tuple[int, int]]]] = field(default=dict)
    # 0-based column -> text for the model ("allowed: a, b, c").
    column_notes: Callable[[], dict[int, str]] = field(default=dict)


# ·· CSV ··


def _raise_csv_field_limit() -> None:
    """Allow CSV fields of any size (the default limit is 128 KB)."""
    limit = sys.maxsize
    while True:
        try:
            csv_module.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 2


_BOMS = (
    codecs.BOM_UTF8,
    codecs.BOM_UTF32_LE,
    codecs.BOM_UTF32_BE,
    codecs.BOM_UTF16_LE,
    codecs.BOM_UTF16_BE,
)


#: Latin code pages that charset-normalizer ranks above Windows-1252 on short Western text.
_CP1252_LOOKALIKES = frozenset({"cp1250", "cp1257", "iso8859_10"})


def _detect_encoding(path: Path, head: bytes) -> str:
    """Encoding of a CSV from the start of the file: BOM, strict UTF-8, else charset-normalizer."""
    from scinr.newton.exceptions import ConversionError

    if head.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    if head.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return "utf-32"
    if head.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    # The probe may end inside a multi-byte character: only a real error rejects UTF-8.
    decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
    try:
        decoder.decode(head, final=len(head) < _ENCODING_PROBE_BYTES)
        return "utf-8"
    except UnicodeDecodeError:
        pass
    from charset_normalizer import from_bytes

    matches = from_bytes(head)
    best = matches.best()
    if best is None:
        raise ConversionError(
            f"'{path.name}': could not detect the encoding of the file; "
            f"re-save it as UTF-8 and retry."
        )
    # On a short Western text the detector often ranks a look-alike Latin code page first
    # (``ñ`` read as ``ń`` in cp1250): when Windows-1252 is also a plausible reading, take it.
    if best.encoding in _CP1252_LOOKALIKES and any(m.encoding == "cp1252" for m in matches):
        log.info(
            "CSV '%s': encoding %s changed to cp1252 (Western default)", path.name, best.encoding
        )
        return "cp1252"
    log.info("CSV '%s': encoding detected as %s", path.name, best.encoding)
    return best.encoding


def _field_counts(sample: str, delimiter: str) -> list[int]:
    """Number of fields of each of the first non-empty records of *sample* split by *delimiter*."""
    counts: list[int] = []
    try:
        for record in csv_module.reader(io.StringIO(sample), delimiter=delimiter):
            if any(c.strip() for c in record):
                counts.append(len(record))
                if len(counts) == _DELIMITER_SAMPLE_ROWS:
                    break
    except csv_module.Error:
        return []
    return counts


def _detect_delimiter(sample: str, name: str) -> str:
    """The delimiter that splits the first rows into a stable number of fields; ``""`` for one column.

    For each of ``, ; TAB |`` the fields of the first 50 rows are counted. A candidate is
    accepted when at least 80 % of the rows with several fields have the same number of them
    and those rows are at least half of the sample. The one with the most fields wins
    (``csv.Sniffer`` breaks a tie). When none is that stable (a tiny or ragged file, or a title
    above the header) the one that splits the most rows is used, if it splits the first row or
    at least 75 % of the rows; if there is none either, the file has one column and is not split.
    """
    try:
        sniffed: str | None = (
            csv_module.Sniffer().sniff(sample[:4096], delimiters=_DELIMITER_CANDIDATES).delimiter
        )
    except csv_module.Error:
        sniffed = None
    stable: list[tuple[int, bool, str]] = []
    by_header: list[tuple[int, bool, str]] = []
    for candidate in _DELIMITER_CANDIDATES:
        counts = _field_counts(sample, candidate)
        multi = [n for n in counts if n > 1]
        if not multi or len(multi) < _DELIMITER_MULTI_FIELD_SHARE * len(counts):
            continue
        modal, frequency = max(Counter(multi).items(), key=lambda kv: (kv[1], kv[0]))
        if frequency >= _DELIMITER_STABLE_SHARE * len(multi):
            stable.append((modal, candidate == sniffed, candidate))
        elif counts[0] > 1 or len(multi) >= _DELIMITER_FALLBACK_SHARE * len(counts):
            by_header.append((len(multi), candidate == sniffed, candidate))
    # No delimiter gives a stable count (a tiny or ragged file): the one that splits the
    # header and most of the rows. None at all: a one-column file.
    ranked = stable or by_header
    chosen = max(ranked)[2] if ranked else ""
    log.debug("CSV '%s': delimiter=%r", name, chosen)
    return chosen


def _open_csv_source(path: Path, delimiter: str | None) -> _SheetSource:
    """Single-sheet source for a CSV file.

    Raises ``ValueError`` when the start of the file is binary content (a NUL byte and no
    UTF-16/32 BOM; e.g. an AppleDouble ``._name.csv`` resource fork), and ``ConversionError``
    when the encoding cannot be detected or a later byte does not decode in it.
    """
    from scinr.newton.exceptions import ConversionError

    _raise_csv_field_limit()
    with path.open("rb") as raw:
        head = raw.read(_ENCODING_PROBE_BYTES)
    if not head.startswith(_BOMS) and b"\x00" in head[:_BINARY_PROBE_BYTES]:
        raise ValueError(f"'{path.name}' is not a text CSV file (binary content)")
    encoding = _detect_encoding(path, head)

    def open_text():
        try:
            return path.open(encoding=encoding, errors="strict", newline="")
        except LookupError as exc:
            raise ConversionError(f"'{path.name}': unsupported encoding {encoding!r}") from exc

    if delimiter is not None:
        chosen = delimiter
    else:
        with open_text() as f:
            try:
                sample = f.read(_DELIMITER_SAMPLE_CHARS)
            except UnicodeDecodeError as exc:
                raise ConversionError(
                    f"'{path.name}': the file is not valid {encoding} (byte {exc.start}): {exc.reason}"
                ) from exc
        if len(sample) == _DELIMITER_SAMPLE_CHARS and "\n" in sample:
            sample = sample[: sample.rindex("\n")]  # the last record may be cut
        chosen = _detect_delimiter(sample, path.name)
    log.debug("CSV '%s': encoding=%s delimiter=%r", path.name, encoding, chosen)

    def rows(stats: LossCounter | None = None, light: bool = False) -> Iterator[TabularRow]:
        line = 0
        with open_text() as f:
            reader = csv_module.reader(f, delimiter=chosen or _SINGLE_COLUMN_DELIMITER)
            try:
                for record in reader:
                    first_line = line + 1
                    line = reader.line_num
                    if record:
                        yield TabularRow((_cell_to_str(c) for c in record), source_row=first_line)
            except UnicodeDecodeError as exc:
                raise ConversionError(
                    f"'{path.name}': the file is not valid {encoding} near line {line + 1}: "
                    f"{exc.reason}. Re-save it in UTF-8 and retry."
                ) from exc

    return _SheetSource(
        name=path.stem,
        rows=rows,
        column_name=lambda i: f"col_{i + 1}",
        ragged_by_length=True,
        encoding=encoding,
        delimiter=chosen,
    )


# ·· XLSX ··


class _XlsxRowState:
    """Per-pass state of the merged ranges that cover the rows being read."""

    def __init__(self, merges: list[tuple[int, int, int, int]]) -> None:
        self.starts: dict[int, list[tuple[int, int, int, int]]] = {}
        for merge in merges:
            self.starts.setdefault(merge[0], []).append(merge)
        self.active: list[tuple[tuple[int, int, int, int], str]] = []


def _column_letter(column: int) -> str:
    """1 -> ``A``, 27 -> ``AA``."""
    from openpyxl.utils import get_column_letter

    return get_column_letter(column)


def _iter_xlsx_rows(
    ws: Any,
    formulas: Iterator[tuple[int, dict[int, str]]] | None,
    meta: Any | None,
    stats: LossCounter | None,
) -> Iterator[TabularRow]:
    """Rows of a worksheet as :class:`TabularRow`: displayed values plus notes of the cells.

    *formulas* is the stream of ``(row, {column: formula})`` of the sheet (see
    ``WorkbookMeta.iter_formulas``), walked in step with the rows; ``None`` when the sheet has no
    formulas.
    """
    ws.reset_dimensions()  # a wrong <dimension> would hide rows
    next_formulas = next(formulas, None) if formulas is not None else None

    comment_notes: dict[int, dict[int, str]] = {}
    links: dict[int, dict[int, str]] = {}
    hidden_rows: set[int] = set()
    hidden_cols: set[int] = set()
    merge_state: _XlsxRowState | None = None
    if meta is not None:
        for (r, c), (author, text) in meta.comments.items():
            tag = f'<comment author="{author}">' if author else "<comment>"
            comment_notes.setdefault(r, {})[c - 1] = f"{tag}{text}</comment>"
        for (r, c), url in meta.hyperlinks.items():
            links.setdefault(r, {})[c - 1] = url
        hidden_rows = meta.hidden_rows
        hidden_cols = {c - 1 for c in meta.hidden_columns(16384)}
        if meta.merges:
            merge_state = _XlsxRowState(meta.merges)

    for r, row in enumerate(ws.iter_rows(), start=1):
        row_formulas: dict[int, str] = {}
        while next_formulas is not None and next_formulas[0] <= r:
            if next_formulas[0] == r:
                row_formulas = next_formulas[1]
            next_formulas = next(formulas, None)
        cells: list[str] = []
        notes: dict[int, list[str]] = {}
        for cell in row:
            value = cell.value
            if value is None:
                text = ""
            elif type(value) is str:
                text = value.strip()
            else:
                text = format_cell(value, cell.number_format)
            cells.append(text)
        for c, formula in row_formulas.items():
            _extend(cells, c)
            notes.setdefault(c, []).append(f"<formula>{formula}</formula>")
            if not cells[c] and stats is not None:
                stats.add(FORMULAS_WITHOUT_VALUE)

        for c, note in comment_notes.get(r, {}).items():
            _extend(cells, c)
            notes.setdefault(c, []).append(note)
        for c, url in links.get(r, {}).items():
            _extend(cells, c)
            label = cells[c]
            notes.setdefault(c, []).append(f"[{label}]({url})" if label else f"<link>{url}</link>")

        copied: set[int] = set()
        if merge_state is not None:
            _apply_merges(merge_state, r, cells, notes, copied)

        if r in hidden_rows or hidden_cols:
            for c, text in enumerate(cells):
                if text and c not in copied and (r in hidden_rows or c in hidden_cols):
                    notes.setdefault(c, []).append("<hidden>")

        yield TabularRow(cells, source_row=r, notes=notes or None, copied=frozenset(copied))


def _extend(cells: list[str], index: int) -> None:
    if index >= len(cells):
        cells.extend([""] * (index + 1 - len(cells)))


def _apply_merges(
    state: _XlsxRowState,
    r: int,
    cells: list[str],
    notes: dict[int, list[str]],
    copied: set[int],
) -> None:
    """Copy the top-left text of every merged range over the cells of *r* it covers."""
    for merge in state.starts.get(r, ()):
        _, c0, _, _ = merge
        origin = cells[c0 - 1] if c0 - 1 < len(cells) else ""
        if origin:
            state.active.append((merge, origin))
    if not state.active:
        return
    still_active = []
    for merge, origin in state.active:
        r0, c0, r1, c1 = merge
        if r > r1:
            continue
        still_active.append((merge, origin))
        reference = f"{_column_letter(c0)}{r0}"
        for c in range(c0, min(c1, c0 + _MERGE_COPY_MAX_COLUMNS - 1) + 1):
            if r == r0 and c == c0:
                continue
            _extend(cells, c - 1)
            if cells[c - 1]:
                continue
            cells[c - 1] = origin
            copied.add(c - 1)
            notes.setdefault(c - 1, []).append(f'<merged from="{reference}">')
    state.active = still_active


@contextmanager
def _open_xlsx(path: Path) -> Iterator[list[_SheetSource]]:
    """Open the workbook (read-only) for the duration of the ``with`` block; always closed."""
    if path.suffix.lower() == ".xls":
        from scinr.newton.exceptions import ConversionError

        raise ConversionError(
            f"'{path.name}' is in Excel 97-2003 format (.xls), which is not supported. "
            f"Open the file in Excel or LibreOffice and save as .xlsx, then retry."
        )
    import openpyxl

    from scinr.newton.tabular.xlsx_meta import WorkbookMeta

    with ExitStack() as stack:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        stack.callback(wb.close)
        workbook_meta = stack.enter_context(WorkbookMeta(path))

        def source(ws: Any) -> _SheetSource:
            title = ws.title

            def rows(stats: LossCounter | None = None, light: bool = False) -> Iterator[TabularRow]:
                if light:
                    yield from _iter_xlsx_rows(ws, None, None, None)
                    return
                meta = workbook_meta.sheet(title)
                formulas = workbook_meta.iter_formulas(title) if meta.has_formulas else None
                yield from _iter_xlsx_rows(ws, formulas, meta, stats)

            def column_notes() -> dict[int, str]:
                return {
                    column - 1: "allowed: " + ", ".join(values)
                    for column, values in workbook_meta.sheet(title).validations.items()
                }

            def merges() -> dict[int, list[tuple[int, int]]]:
                spans: dict[int, list[tuple[int, int]]] = {}
                for r0, c0, r1, c1 in workbook_meta.sheet(title).merges:
                    if r0 == r1 and c1 > c0:
                        spans.setdefault(r0, []).append((c0 - 1, c1 - 1))
                return spans

            return _SheetSource(
                name=title,
                rows=rows,
                column_name=lambda i: _column_letter(i + 1),
                hidden=workbook_meta.state(title) != "visible",
                horizontal_merges=merges,
                column_notes=column_notes,
            )

        yield [source(ws) for ws in wb.worksheets]


def _open_sheets(path: Path, delimiter: str | None = None):
    """Dispatch on the file extension (same rules as :func:`read_tabular_file`)."""
    ext = path.suffix.lower()
    if ext == ".csv":
        return _open_csv(path, delimiter)
    if ext in (".xlsx", ".xls"):
        return _open_xlsx(path)
    raise ValueError(f"Unsupported tabular file extension: {ext!r}")


@contextmanager
def _open_csv(path: Path, delimiter: str | None = None) -> Iterator[list[_SheetSource]]:
    yield [_open_csv_source(path, delimiter)]


def _empty_sheet_name(path: Path) -> str:
    """Name of the placeholder sheet returned when a file has no rows at all."""
    return path.stem if path.suffix.lower() == ".csv" else "Sheet1"


# ── Header, preamble and rows of a sheet ──────────────────────────────────────


def _nonempty(rows: Iterable[TabularRow]) -> Iterator[TabularRow]:
    for row in rows:
        if _row_width(row):
            yield row


def _modal_width(rows: list[TabularRow]) -> int:
    counts = Counter(_row_width(r) for r in rows)
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


def _detect_header_index(rows: list[TabularRow]) -> int:
    """Index in *rows* (the first non-empty rows of a sheet) of the header row.

    The header is the first row that is not sparse: it has at least half as many cells with
    text as the typical width of the (up to 10) rows below it. A title or a report line above
    the table has far fewer cells and is preamble. With no such row, or when the row is the
    last one, the first row is the header (the behaviour of every earlier version).
    """
    for i, row in enumerate(rows[:_HEADER_SEARCH_ROWS]):
        following = rows[i + 1 : i + 1 + _HEADER_LOOKAHEAD_ROWS]
        if not following:
            return i
        if _content_count(row) >= _HEADER_MIN_WIDTH_SHARE * _modal_width(following):
            return i
    return 0


def _auto_header_rows(first: TabularRow, second: TabularRow | None, src: _SheetSource) -> int:
    """2 when *first* has horizontally merged cells and *second* fills every column under one."""
    if second is None or first.source_row is None or second.source_row != first.source_row + 1:
        return 1
    for start, end in src.horizontal_merges().get(first.source_row, ()):
        if all(i < len(second) and second[i] for i in range(start, end + 1)):
            return 2
    return 1


class _Split(NamedTuple):
    preamble: list[list[str]]  # the first rows above the header (at most ``_PREAMBLE_MAX_ROWS``)
    preamble_rows: int  # how many rows there are above the header
    block: list[TabularRow]  # the header rows ([] when the sheet has no non-empty row)
    data: Iterator[TabularRow]  # the non-empty rows below the header


def _preamble_cells(row: TabularRow) -> list[str]:
    return [c for i, c in enumerate(row[: _row_width(row)]) if i not in row.copied]


def _split_header(
    rows: Iterator[TabularRow],
    header_row: int | None,
    header_rows: int | None,
    src: _SheetSource,
    light: bool = False,
) -> _Split:
    """Separate the preamble, the header rows and the data rows of a sheet.

    *header_row* (1-based row of the file) and *header_rows* force the header; ``None`` detects
    them. The non-empty row at or after *header_row* starts the header. With *light* nothing
    that needs a pass over the whole sheet is consulted.
    """
    nonempty = _nonempty(rows)
    preamble: list[list[str]] = []
    preamble_rows = 0

    def to_preamble(row: TabularRow) -> None:
        nonlocal preamble_rows
        preamble_rows += 1
        if len(preamble) < _PREAMBLE_MAX_ROWS:
            preamble.append(_preamble_cells(row))

    head: list[TabularRow]
    if header_row is not None:
        head = []
        for row in nonempty:
            if row.source_row is not None and row.source_row < header_row:
                to_preamble(row)
            else:
                head.append(row)
                break
    else:
        head = list(islice(nonempty, _HEADER_SEARCH_ROWS + _HEADER_LOOKAHEAD_ROWS))
        index = _detect_header_index(head) if head else 0
        for row in head[:index]:
            to_preamble(row)
        head = head[index:]
    if not head:
        return _Split(preamble, preamble_rows, [], iter(()))

    count = header_rows
    if count is None:
        if light:
            count = 1
        else:
            if len(head) < 2:
                head.extend(islice(nonempty, 1))
            count = _auto_header_rows(head[0], head[1] if len(head) > 1 else None, src)
    if len(head) < count:
        head.extend(islice(nonempty, count - len(head)))
    return _Split(preamble, preamble_rows, head[:count], chain(head[count:], nonempty))


def _combined_names(block: list[TabularRow], ncols: int) -> list[str]:
    """Header names of *ncols* columns: the cells of every header row joined with `` / ``."""
    names: list[str] = []
    for i in range(ncols):
        parts: list[str] = []
        for row in block:
            text = row[i] if i < len(row) else ""
            if text and (not parts or parts[-1] != text):
                parts.append(text)
        names.append(_MARKDOWN_SEPARATOR.join(parts))
    return names


def _fit(row: TabularRow, ncols: int) -> TabularRow:
    """*row* padded with ``""`` to *ncols* cells (the cells beyond it are empty), in place."""
    if len(row) > ncols:
        del row[ncols:]
    elif len(row) < ncols:
        row.extend([""] * (ncols - len(row)))
    return row


def _batched(rows: Iterable[TabularRow], size: int) -> Iterator[list[TabularRow]]:
    batch: list[TabularRow] = []
    for row in rows:
        batch.append(row)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def _column_context(
    src: _SheetSource, block: list[TabularRow], headers: list[str]
) -> dict[str, str]:
    """Per header: allowed values (data validation) and the notes of its header cells."""
    context: dict[str, list[str]] = {}
    for column, text in src.column_notes().items():
        if column < len(headers):
            context.setdefault(headers[column], []).append(text)
    for row in block:
        for column, header_notes in (row.notes or {}).items():
            if column < len(headers) and column not in row.copied:
                context.setdefault(headers[column], []).extend(header_notes)
    return {header: "; ".join(parts) for header, parts in context.items()}


class _SheetPass(NamedTuple):
    """Everything the first pass over a sheet learns."""

    split: _Split
    ncols: int
    header_width: int
    total: int
    ragged: int
    head: list[TabularRow]  # the first rows (the preview when the sheet has up to 5)


def _first_pass(
    src: _SheetSource, header_row: int | None, header_rows: int | None, losses: LossCounter
) -> _SheetPass | None:
    """Pass A over one sheet: header, width, number of rows and the first rows; ``None`` if empty."""
    it = src.rows(losses)
    try:
        split = _split_header(it, header_row, header_rows, src)
        if not split.block:
            return None
        raw_header_length = max(len(r) for r in split.block)
        header_width = max(_row_width(r) for r in split.block)
        ncols = header_width
        total = ragged = 0
        head: list[TabularRow] = []
        for row in split.data:
            ncols = max(ncols, _row_width(row))
            if src.ragged_by_length and len(row) != raw_header_length:
                ragged += 1
            if total < _PREVIEW_MAX_ROWS:
                head.append(row)
            total += 1
    finally:
        it.close()
    return _SheetPass(split, ncols, header_width, total, ragged, head)


def _scan_sheet(
    src: _SheetSource, header_row: int | None, header_rows: int | None
) -> SheetScan | None:
    """Scan one sheet (``None`` when it has no non-empty row)."""
    losses = LossCounter()
    scanned = _first_pass(src, header_row, header_rows, losses)
    if scanned is None:
        return None
    split, ncols = scanned.split, scanned.ncols
    headers = _deduplicate_headers(_combined_names(split.block, ncols), src.name, src.column_name)
    first_row = split.block[0].source_row or 1
    block_rows = len(split.block)
    context = _column_context(src, split.block, headers)
    total = scanned.total

    indices = preview_indices(total)
    if total <= _PREVIEW_MAX_ROWS:
        preview_rows = scanned.head
    else:
        wanted = set(indices)
        preview_rows = []
        it = src.rows(None)
        try:
            data = _split_header(it, first_row, block_rows, src).data
            for i, row in enumerate(data):
                if i in wanted:
                    preview_rows.append(row)
                    if len(preview_rows) == len(indices):
                        break
        finally:
            it.close()
    preview_rows = [_fit(r, ncols) for r in preview_rows]

    extra = max(0, ncols - scanned.header_width)
    losses.add(PREAMBLE_ROWS, split.preamble_rows)
    losses.add(EXTRA_COLUMNS, extra)
    losses.add(RAGGED_ROWS, scanned.ragged)
    return {
        "sheet_name": src.name,
        "headers": headers,
        "total_rows": total,
        "preview": _make_preview(src.name, headers, preview_rows, indices, total),
        "preamble": split.preamble,
        "preamble_rows": split.preamble_rows,
        "header_row": first_row,
        "header_rows": block_rows,
        "extra_columns": extra,
        "encoding": src.encoding,
        "delimiter": src.delimiter,
        "hidden": src.hidden,
        "column_context": context,
        "losses": dict(losses.items()),
    }


# ── Materialised API ──────────────────────────────────────────────────────────


def _collect_sheet(
    src: _SheetSource, header_row: int | None, header_rows: int | None
) -> TabularSheet | None:
    """Single pass over *src*: pick the headers and collect all the data rows.

    Returns ``None`` when there is no non-empty row at all.
    """
    losses = LossCounter()
    it = src.rows(losses)
    try:
        split = _split_header(it, header_row, header_rows, src)
        if not split.block:
            return None
        raw_header_length = max(len(r) for r in split.block)
        data = list(split.data)
    finally:
        it.close()
    ncols = max([_row_width(r) for r in (*split.block, *data)])
    header_width = max(_row_width(r) for r in split.block)
    headers = _deduplicate_headers(_combined_names(split.block, ncols), src.name, src.column_name)
    if src.ragged_by_length:
        losses.add(RAGGED_ROWS, sum(1 for r in data if len(r) != raw_header_length))
    losses.add(PREAMBLE_ROWS, split.preamble_rows)
    losses.add(EXTRA_COLUMNS, max(0, ncols - header_width))
    for row in data:
        _fit(row, ncols)
    return {
        "sheet_name": src.name,
        "headers": headers,
        "all_rows": data,
        "total_rows": len(data),
        "preamble": split.preamble,
        "losses": dict(losses.items()),
    }


def read_csv(
    path: Path,
    delimiter: str | None = None,
    header_row: int | None = None,
    header_rows: int | None = None,
) -> list[TabularSheet]:
    """Read a CSV file and return a single-element list.

    Encoding, delimiter and header follow the rules in the module docstring. The file is read
    in a single streaming pass (no full-text copy, no intermediate row lists), so peak memory
    is essentially the returned ``all_rows`` itself.

    Headers: empty names are ``col_N`` and duplicates get numeric suffixes. Empty rows are
    skipped; every row is a :class:`TabularRow`.
    """
    with _open_csv(path, delimiter) as sources:
        collected = _collect_sheet(sources[0], header_row, header_rows)
    if collected is None:
        return [{"sheet_name": path.stem, "headers": [], "all_rows": [], "total_rows": 0}]
    return [collected]


def read_xlsx(
    path: Path, header_row: int | None = None, header_rows: int | None = None
) -> list[TabularSheet]:
    """Read an XLSX file (openpyxl, read_only=True).

    Returns one TabularSheet per worksheet. Empty worksheets are skipped.
    The workbook is always closed, even if reading a sheet fails.

    Raises
    ------
    ConversionError
        If the file has a ``.xls`` extension (Excel 97-2003 format), which is
        not supported by openpyxl.  The caller must convert it to ``.xlsx`` first.
    """
    sheets: list[TabularSheet] = []
    with _open_xlsx(path) as sources:
        for src in sources:
            collected = _collect_sheet(src, header_row, header_rows)
            if collected is not None:
                sheets.append(collected)
    return sheets or [{"sheet_name": "Sheet1", "headers": [], "all_rows": [], "total_rows": 0}]


def read_tabular_file(
    path: Path,
    delimiter: str | None = None,
    header_row: int | None = None,
    header_rows: int | None = None,
) -> list[TabularSheet]:
    """Dispatch to read_csv or read_xlsx based on file extension."""
    ext = path.suffix.lower()
    if ext == ".csv":
        return read_csv(path, delimiter, header_row, header_rows)
    elif ext in (".xlsx", ".xls"):
        return read_xlsx(path, header_row, header_rows)
    raise ValueError(f"Unsupported tabular file extension: {ext!r}")


# ── Streaming API ─────────────────────────────────────────────────────────────


def preview_indices(n: int) -> list[int]:
    """Indices (0-based, within the data rows) of the preview rows for a sheet of *n* rows.

    - n <= 5: all rows
    - n > 5: row 0, ~25 %, ~50 %, ~75 % and the last row (deduplicated, sorted)
    """
    if n == 0:
        return []
    if n <= _PREVIEW_MAX_ROWS:
        return list(range(n))
    return sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1})


def _make_preview(
    sheet_name: str, headers: list[str], rows: list[TabularRow], indices: list[int], total_rows: int
) -> TabularPreview:
    return {
        "sheet_name": sheet_name,
        "headers": headers,
        "preview_rows": rows,
        "row_indices": indices,
        "total_rows": total_rows,
    }


def list_tabular_sheet_headers(
    path: Path,
    delimiter: str | None = None,
    header_row: int | None = None,
    header_rows: int | None = None,
) -> list[tuple[str, list[str]]]:
    """``(sheet_name, header_row)`` of every non-empty sheet, in file order.

    Each sheet is read only up to its header (the header as read: cells stripped, duplicates
    **not** renamed, empty names left empty; an XLSX header over merged cells is read as one
    row unless *header_rows* says otherwise). A sheet with no non-empty row is left out, so
    the position of a sheet in this list is its number in the tabular pipeline (the
    ``table_<n>`` it is written to). A CSV is one sheet named after the file stem.

    Raises the same errors as :func:`scan_tabular_file` (``ConversionError`` for ``.xls``,
    ``ValueError`` for a binary CSV or an unsupported extension, the reader's own errors
    for a broken workbook).
    """
    _check_header_params(header_row, header_rows)
    found: list[tuple[str, list[str]]] = []
    with _open_sheets(path, delimiter) as sources:
        for src in sources:
            it = src.rows(None, True)
            try:
                block = _split_header(it, header_row, header_rows, src, light=True).block
            finally:
                it.close()
            if block:
                found.append((src.name, _combined_names(block, max(_row_width(r) for r in block))))
    return found


def list_tabular_sheets(
    path: Path,
    delimiter: str | None = None,
    header_row: int | None = None,
    header_rows: int | None = None,
) -> list[str]:
    """Names of the non-empty sheets of *path*, in file order (see :func:`list_tabular_sheet_headers`)."""
    return [
        name for name, _ in list_tabular_sheet_headers(path, delimiter, header_row, header_rows)
    ]


def scan_tabular_file(
    path: Path,
    delimiter: str | None = None,
    sheet_names: Iterable[str] | None = None,
    header_row: int | None = None,
    header_rows: int | None = None,
) -> list[SheetScan]:
    """Pass A: headers, row count and preview of every sheet, without keeping the data rows.

    The row count and the widest row have to be known before the headers and the preview rows
    (``n // 4``, ``n // 2``, ...) can be set, so a sheet with more than 5 rows is read twice:
    once to measure, once to fetch the preview rows. Memory stays O(1) in the number of rows
    (plus the merged ranges, comments and hyperlinks of an XLSX sheet).

    Same sheets and rules as :func:`read_tabular_file` (empty sheets are skipped; a file with
    no rows at all yields a single empty placeholder sheet). What the scan could not keep is
    counted in each scan's ``losses`` (``preamble_rows``, ``extra_columns``, ``ragged_rows``,
    ``formulas_without_value``).

    *sheet_names* scans only those sheets (in file order) and does not read the others;
    with a filter, an empty result is ``[]`` (no placeholder sheet). ``None`` scans them all.
    *header_row* / *header_rows* force the header of every sheet (see the module docstring).
    """
    _check_header_params(header_row, header_rows)
    wanted_sheets = None if sheet_names is None else set(sheet_names)
    scans: list[SheetScan] = []
    with _open_sheets(path, delimiter) as sources:
        for src in sources:
            if wanted_sheets is not None and src.name not in wanted_sheets:
                continue
            scan = _scan_sheet(src, header_row, header_rows)
            if scan is not None:
                scans.append(scan)

    if scans or wanted_sheets is not None:
        return scans
    empty_name = _empty_sheet_name(path)
    return [
        {
            "sheet_name": empty_name,
            "headers": [],
            "total_rows": 0,
            "preview": _make_preview(empty_name, [], [], [], 0),
        }
    ]


def iter_sheet_batches(
    path: Path,
    sheet_name: str,
    batch_size: int = 500,
    delimiter: str | None = None,
    *,
    header_row: int | None = None,
    header_rows: int | None = None,
    layout: Mapping[str, Any] | None = None,
) -> Iterator[list[TabularRow]]:
    """Stream the data rows of *sheet_name* in batches of at most *batch_size* rows.

    Same rows, order and rules as ``read_tabular_file(path)[...]["all_rows"]``, but only one
    batch is alive at a time. Every call starts a new pass over the file, so the file must
    not be modified between passes. The file/workbook is closed when the iterator is
    exhausted or closed.

    The rows need the width and the header position of the sheet: pass the sheet's
    ``SheetScan`` (or anything with its ``headers``, ``header_row`` and ``header_rows``) as
    *layout* to reuse them; without it the sheet is measured first (one more pass).

    Yields nothing when the sheet is empty; raises ``KeyError`` for an unknown sheet.
    """
    _check_header_params(header_row, header_rows)
    with _open_sheets(path, delimiter) as sources:
        by_name = {src.name: src for src in sources}
        if sheet_name not in by_name:
            raise KeyError(f"{path.name}: no sheet named {sheet_name!r}")
        src = by_name[sheet_name]
        if layout is None or "header_row" not in layout:
            layout = _scan_sheet(src, header_row, header_rows)
            if layout is None:
                return
        ncols = len(layout["headers"])
        it = src.rows(None)
        try:
            data = _split_header(it, layout["header_row"], layout["header_rows"], src).data
            yield from _batched((_fit(row, ncols) for row in data), batch_size)
        finally:
            it.close()


def select_preview_rows(sheet: TabularSheet) -> TabularPreview:
    """Select up to 5 representative rows from sheet.all_rows.

    - total_rows <= 5: use all rows (indices 0..total_rows-1)
    - total_rows > 5: row[0], rows at ~25%, ~50%, ~75%, and row[-1]
    Deduplicate and sort indices.
    """
    n = sheet["total_rows"]
    indices = preview_indices(n)
    return _make_preview(
        sheet["sheet_name"], sheet["headers"], [sheet["all_rows"][i] for i in indices], indices, n
    )


# ── Markdown ──────────────────────────────────────────────────────────────────

_PREAMBLE_SEPARATOR = " | "


def preamble_text(preamble: list[list[str]] | None) -> str:
    """The rows above the header, one per line, their cells joined with `` | ``."""
    return "\n".join(_PREAMBLE_SEPARATOR.join(cells) for cells in preamble or [] if cells)


def _md_text(text: str) -> str:
    """*text* safe inside a GFM table cell: ``|`` escaped, line breaks as ``<br>``."""
    return (
        text.replace("|", "\\|").replace("\r\n", "<br>").replace("\n", "<br>").replace("\r", "<br>")
    )


def _md_row(row: list[str]) -> str:
    """One table row: each value followed by the notes of its cell (``<comment>``, ``<formula>``...)."""
    notes = getattr(row, "notes", None) or {}
    cells = []
    for i, value in enumerate(row):
        parts = [_md_text(value)] if value else []
        parts.extend(_md_text(n) for n in notes.get(i, ()))
        cells.append(" ".join(parts))
    return "| " + " | ".join(cells) + " |"


def row_to_markdown(headers: list[str], row: list[str]) -> str:
    """Render a single row as a 2-row GFM Markdown table (headers + separator + values).

    Used as InfoUnit.description for each Row node. ``|`` and line breaks inside a value are
    escaped, and the notes of a :class:`TabularRow` follow the value of their cell.
    """
    header_line = "| " + " | ".join(_md_text(h) for h in headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    return "\n".join([header_line, sep_line, _md_row(row)])


def preview_to_markdown(preview: TabularPreview) -> str:
    """Render the full preview as a GFM Markdown table (headers + selected rows).

    Used as LLM context in prompts.
    """
    if not preview["headers"]:
        return "(empty table)"
    header_line = "| " + " | ".join(_md_text(h) for h in preview["headers"]) + " |"
    sep_line = "| " + " | ".join("---" for _ in preview["headers"]) + " |"
    data_lines = [_md_row(r) for r in preview["preview_rows"]]
    lines = [header_line, sep_line] + data_lines
    if preview["total_rows"] > len(preview["preview_rows"]):
        lines.append(f"*(showing {len(preview['preview_rows'])} of {preview['total_rows']} rows)*")
    return "\n".join(lines)
