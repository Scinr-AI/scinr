"""
tests/unit/test_tabular_reader_sheets.py — list the sheets of a tabular file and scan only some.

``list_tabular_sheets`` reads each sheet only up to its header; ``scan_tabular_file`` with
``sheet_names`` scans only those sheets. Without the filter ``scan_tabular_file`` behaves as
before (same sheets, same placeholder for a file without rows).
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from scinr.newton.exceptions import ConversionError
from scinr.newton.tabular import reader
from scinr.newton.tabular.reader import list_tabular_sheets, scan_tabular_file


def _write_csv(path: Path, n_rows: int, delimiter: str = ",") -> Path:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=delimiter)
        w.writerow(["a", "b"])
        for r in range(n_rows):
            w.writerow([f"x{r}", f"y{r}"])
    return path


def _book(path: Path) -> Path:
    import openpyxl

    wb = openpyxl.Workbook()
    first = wb.active
    first.title = "First"
    first.append(["name", "age"])
    for i in range(8):
        first.append([f"p{i}", i])
    wb.create_sheet("Empty")
    blank = wb.create_sheet("Blank rows")
    blank.append([None, None])
    blank.append(["", " "])
    third = wb.create_sheet("Third")
    third.append(["code"])
    third.append(["c1"])
    only_header = wb.create_sheet("Only header")
    only_header.append(["h1", "h2"])
    wb.save(path)
    return path


def test_csv_is_one_sheet_named_after_the_file(tmp_path):
    p = _write_csv(tmp_path / "ventas.csv", 3, delimiter=";")
    assert list_tabular_sheets(p) == ["ventas"]


def test_empty_csv_has_no_sheets(tmp_path):
    p = tmp_path / "empty.csv"
    p.write_text("\n\n", encoding="utf-8")
    assert list_tabular_sheets(p) == []


def test_xlsx_lists_non_empty_sheets_in_order(tmp_path):
    p = _book(tmp_path / "book.xlsx")
    # "Empty" and "Blank rows" have no non-empty row; a sheet with only a header counts.
    assert list_tabular_sheets(p) == ["First", "Third", "Only header"]
    assert list_tabular_sheets(p) == [s["sheet_name"] for s in scan_tabular_file(p)]


def test_listing_reads_each_sheet_only_up_to_its_header(tmp_path, monkeypatch):
    p = _write_csv(tmp_path / "big.csv", 1000)
    consumed = []
    real_open = reader._open_csv_source

    def counting_open(path, delimiter):
        source = real_open(path, delimiter)
        real_rows = source.rows

        def rows(*args, **kwargs):
            for row in real_rows(*args, **kwargs):
                consumed.append(row)
                yield row

        source.rows = rows
        return source

    monkeypatch.setattr(reader, "_open_csv_source", counting_open)
    assert list_tabular_sheets(p) == ["big"]
    # The header, plus the rows below it that tell the header from a title (a bounded lookahead).
    assert len(consumed) <= 30


def test_scan_filtered_by_name_scans_only_those_sheets(tmp_path):
    p = _book(tmp_path / "book.xlsx")
    (scan,) = scan_tabular_file(p, sheet_names=["Third"])
    assert scan["sheet_name"] == "Third"
    assert scan["headers"] == ["code"]
    assert scan["total_rows"] == 1
    scans = scan_tabular_file(p, sheet_names=["Only header", "First"])
    assert [s["sheet_name"] for s in scans] == ["First", "Only header"]  # file order
    assert [s["total_rows"] for s in scans] == [8, 0]


def test_scan_filter_without_a_match_is_empty_not_a_placeholder(tmp_path):
    p = _book(tmp_path / "book.xlsx")
    assert scan_tabular_file(p, sheet_names=["Empty", "Missing"]) == []
    assert scan_tabular_file(p, sheet_names=[]) == []


def test_sheets_left_out_by_the_filter_are_not_read(tmp_path, monkeypatch):
    p = _book(tmp_path / "book.xlsx")
    read: list[str] = []
    real = reader._iter_xlsx_rows

    def spy(ws, *args):
        read.append(ws.title)
        return real(ws, *args)

    monkeypatch.setattr(reader, "_iter_xlsx_rows", spy)
    scan_tabular_file(p, sheet_names=["Third"])
    assert read == ["Third"]


def test_scan_without_filter_is_unchanged(tmp_path):
    p = _book(tmp_path / "book.xlsx")
    assert scan_tabular_file(p) == scan_tabular_file(p, sheet_names=None)
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    (placeholder,) = scan_tabular_file(empty)
    assert placeholder["sheet_name"] == "empty"
    assert placeholder["total_rows"] == 0


def test_xls_is_still_a_conversion_error(tmp_path):
    p = tmp_path / "old.xls"
    p.write_bytes(b"\xd0\xcf\x11\xe0 not really")
    with pytest.raises(ConversionError, match="xls"):
        list_tabular_sheets(p)
    with pytest.raises(ConversionError, match="xls"):
        scan_tabular_file(p, sheet_names=["Sheet1"])


def test_binary_csv_is_still_a_value_error(tmp_path):
    p = tmp_path / "._data.csv"
    p.write_bytes(b"\x00\x05\x16\x07" + b"\x00" * 40 + b"a,b\n1,2\n")
    with pytest.raises(ValueError, match="binary content"):
        list_tabular_sheets(p)
    with pytest.raises(ValueError, match="binary content"):
        scan_tabular_file(p, sheet_names=["._data"])


def test_raw_headers_keep_duplicates(tmp_path):
    p = tmp_path / "dup.csv"
    p.write_text("a,a,b\n1,2,3\n", encoding="utf-8")
    assert reader.list_tabular_sheet_headers(p) == [("dup", ["a", "a", "b"])]
    (scan,) = scan_tabular_file(p)
    assert scan["headers"] == ["a", "a_2", "b"]
