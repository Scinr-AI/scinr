"""
tests/unit/test_tabular_reader_fidelity.py - the CSV/XLSX reader keeps what the file says.

Plan ingesta-fiel/03: no trimming, header and preamble detection, encodings, delimiters,
displayed values of XLSX cells, formulas, merged cells, comments, hyperlinks, hidden content,
list validations, the loss counters and the escaped Markdown of a row.
"""

from __future__ import annotations

import datetime
import zipfile
from pathlib import Path

import openpyxl
import pytest
from openpyxl.comments import Comment
from openpyxl.worksheet.datavalidation import DataValidation

from scinr.newton.exceptions import ConversionError
from scinr.newton.tabular.cell_format import format_cell
from scinr.newton.tabular.reader import (
    iter_sheet_batches,
    list_tabular_sheet_headers,
    preamble_text,
    read_csv,
    read_xlsx,
    row_to_markdown,
    scan_tabular_file,
)


def _rows(path: Path, scan: dict) -> list:
    return [
        row for batch in iter_sheet_batches(path, scan["sheet_name"], layout=scan) for row in batch
    ]


def _scan_one(path: Path, **kwargs) -> dict:
    (scan,) = scan_tabular_file(path, **kwargs)
    return scan


def _csv(tmp_path: Path, text: str | bytes, name: str = "f.csv", encoding: str = "utf-8") -> Path:
    path = tmp_path / name
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding=encoding, newline="")
    return path


# -- CSV: header, preamble, no trimming ---------------------------------------------------------


class TestCsvStructure:
    def test_title_above_the_header_is_a_preamble_not_the_header(self, tmp_path):
        path = _csv(tmp_path, "Informe 2024\n\nid;name;city\n1;Ann;Rome\n2;Bob;Paris\n")
        scan = _scan_one(path)

        assert scan["headers"] == ["id", "name", "city"]
        assert scan["preamble"] == [["Informe 2024"]]
        assert scan["header_row"] == 3
        assert scan["total_rows"] == 2
        assert scan["delimiter"] == ";"
        assert scan["losses"] == {"preamble_rows": 1}
        assert [list(r) for r in _rows(path, scan)] == [["1", "Ann", "Rome"], ["2", "Bob", "Paris"]]
        assert preamble_text(scan["preamble"]) == "Informe 2024"

    def test_source_row_is_the_line_of_the_file(self, tmp_path):
        path = _csv(tmp_path, 'id,name\n1,"a\nb"\n2,c\n')
        rows = _rows(path, _scan_one(path))

        assert [r.source_row for r in rows] == [2, 4]
        assert rows[0][1] == "a\nb"

    def test_a_row_longer_than_the_header_is_not_trimmed(self, tmp_path):
        path = _csv(tmp_path, "a,b\n1,2\n3,4,5,6\n7\n")
        scan = _scan_one(path)
        rows = _rows(path, scan)

        assert scan["headers"] == ["a", "b", "col_3", "col_4"]
        assert [list(r) for r in rows] == [
            ["1", "2", "", ""],
            ["3", "4", "5", "6"],
            ["7", "", "", ""],
        ]
        assert scan["losses"] == {"extra_columns": 2, "ragged_rows": 2}

    def test_empty_and_duplicate_headers_never_collide(self, tmp_path):
        path = _csv(tmp_path, "id,,id,id_2,\n1,2,3,4,5\n")
        scan = _scan_one(path)

        assert scan["headers"] == ["id", "col_2", "id_3", "id_2", "col_5"]
        assert len(set(scan["headers"])) == 5

    def test_a_field_over_128_kib_is_read(self, tmp_path):
        path = _csv(tmp_path, "a,b\n1," + "x" * 200_000 + "\n")
        rows = _rows(path, _scan_one(path))

        assert len(rows[0][1]) == 200_000

    def test_explicit_header_row_and_header_rows(self, tmp_path):
        path = _csv(tmp_path, "Title\nid,name\n1,a\n2,b\n")

        by_row = _scan_one(path, header_row=2)
        assert by_row["headers"] == ["id", "name"]
        assert by_row["preamble"] == [["Title"]]
        assert by_row["total_rows"] == 2

        two = _scan_one(path, header_rows=2)
        assert two["headers"] == ["Title / id", "name"]
        assert two["total_rows"] == 2
        assert not two["losses"]

    def test_invalid_header_parameters_are_rejected(self, tmp_path):
        path = _csv(tmp_path, "a,b\n1,2\n")
        for bad in (0, -1, True, "2"):
            with pytest.raises(ValueError):
                scan_tabular_file(path, header_row=bad)  # type: ignore[arg-type]

    def test_listing_the_headers_is_light_and_matches_the_scan(self, tmp_path):
        path = _csv(tmp_path, "Title\n\nid;name;qty\n1;a;5\n")

        assert list_tabular_sheet_headers(path) == [("f", ["id", "name", "qty"])]


# -- CSV: encoding and delimiter ----------------------------------------------------------------


class TestCsvEncodingAndDelimiter:
    def test_latin1_is_decoded_not_replaced(self, tmp_path):
        path = _csv(tmp_path, "id;nombre\n1;Peña\n2;Muñoz\n".encode("latin-1"))
        scan = _scan_one(path)

        assert [list(r) for r in _rows(path, scan)] == [["1", "Peña"], ["2", "Muñoz"]]
        assert "�" not in "".join(c for r in _rows(path, scan) for c in r)

    def test_utf16_with_bom_is_read(self, tmp_path):
        path = _csv(tmp_path, "id,nombre\n1,Peña\n".encode("utf-16"))
        scan = _scan_one(path)

        assert scan["encoding"] == "utf-16"
        assert [list(r) for r in _rows(path, scan)] == [["1", "Peña"]]

    def test_utf8_bom_is_dropped(self, tmp_path):
        path = _csv(tmp_path, "id,name\n1,a\n", encoding="utf-8-sig")
        scan = _scan_one(path)

        assert scan["encoding"] == "utf-8-sig"
        assert scan["headers"] == ["id", "name"]

    def test_a_bad_byte_late_in_the_file_is_an_error_naming_the_file(self, tmp_path):
        good = "id,name\n" + "1,ok\n" * 400_000
        path = _csv(tmp_path, good.encode() + b"2,\xff\xfe broken\n")

        with pytest.raises(ConversionError, match="f.csv"):
            scan_tabular_file(path)

    def test_binary_content_is_still_rejected(self, tmp_path):
        path = _csv(tmp_path, b"\x00\x05\x16\x07\x00\x02\x00\x00binary")

        with pytest.raises(ValueError, match="binary content"):
            scan_tabular_file(path)

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("a|b|c\n1|2|3\n4|5|6\n", "|"),
            ("a\tb\n1\tx,y\n2\tz,w\n", "\t"),
            ("a;b\n1;x,y\n2;z,w\n", ";"),
        ],
    )
    def test_the_delimiter_with_a_stable_field_count_wins(self, tmp_path, text, expected):
        scan = _scan_one(_csv(tmp_path, text))

        assert scan["delimiter"] == expected
        assert scan["headers"] == text.split("\n")[0].split(expected)

    def test_a_file_without_a_stable_delimiter_is_one_column(self, tmp_path):
        path = _csv(tmp_path, "comment\nhello world\nanother line\n")
        scan = _scan_one(path)

        assert scan["delimiter"] == ""
        assert scan["headers"] == ["comment"]
        assert [list(r) for r in _rows(path, scan)] == [["hello world"], ["another line"]]

    def test_an_explicit_delimiter_wins(self, tmp_path):
        path = _csv(tmp_path, "a;b,c\n1;2,3\n")

        assert _scan_one(path, delimiter=",")["headers"] == ["a;b", "c"]


# -- XLSX ----------------------------------------------------------------------------------------


def _book(tmp_path: Path, build, name: str = "f.xlsx") -> Path:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "S"
    build(ws, wb)
    path = tmp_path / name
    wb.save(path)
    return path


class TestXlsxValues:
    def test_displayed_values_formats_and_dates(self, tmp_path):
        def build(ws, _wb):
            ws.append(["code", "pct", "when", "at", "big", "n"])
            ws.append(
                [
                    "00123",
                    0.075,
                    datetime.date(2024, 3, 1),
                    datetime.datetime(2024, 3, 1, 10, 30),
                    1e16,
                    5.0,
                ]
            )
            ws["A2"].number_format = "00000"
            ws["B2"].number_format = "0.0%"
            ws["C2"].number_format = "yyyy-mm-dd"
            ws["E2"].number_format = "0.00E+00"

        path = _book(tmp_path, build)
        (row,) = _rows(path, _scan_one(path))

        assert list(row) == [
            "00123",
            "7.5%",
            "2024-03-01",
            "2024-03-01 10:30:00",
            "10000000000000000",
            "5",
        ]

    def test_a_wrong_dimension_does_not_hide_rows(self, tmp_path):
        path = _book(
            tmp_path,
            lambda ws, _wb: (
                [ws.append([f"h{i}", "x"]) for i in range(1)]
                + [ws.append([i, "v"]) for i in range(30)]
            ),
        )
        broken = tmp_path / "broken.xlsx"
        with (
            zipfile.ZipFile(path) as src,
            zipfile.ZipFile(broken, "w", zipfile.ZIP_DEFLATED) as dst,
        ):
            for item in src.namelist():
                data = src.read(item)
                if item == "xl/worksheets/sheet1.xml":
                    text = data.decode()
                    import re

                    text = re.sub(r'<dimension ref="[^"]*"/>', '<dimension ref="A1:B3"/>', text)
                    data = text.encode()
                dst.writestr(item, data)

        scan = _scan_one(broken)

        assert scan["total_rows"] == 30

    def test_formulas_are_noted_and_those_without_a_cached_value_counted(self, tmp_path):
        def build(ws, _wb):
            ws.append(["a", "b", "total"])
            ws.append([2, 3, "=A2+B2"])

        path = _book(tmp_path, build)  # openpyxl writes no cached value
        scan = _scan_one(path)
        (row,) = _rows(path, scan)

        assert list(row) == ["2", "3", ""]
        assert row.notes == {2: ["<formula>=A2+B2</formula>"]}
        assert scan["losses"] == {"formulas_without_value": 1}

    def test_a_formula_with_a_cached_value_shows_the_value_and_notes_the_formula(self, tmp_path):
        def build(ws, _wb):
            ws.append(["a", "total"])
            ws.append([2, "=A2*2"])

        path = _book(tmp_path, build)
        cached = tmp_path / "cached.xlsx"
        with (
            zipfile.ZipFile(path) as src,
            zipfile.ZipFile(cached, "w", zipfile.ZIP_DEFLATED) as dst,
        ):
            for item in src.namelist():
                data = src.read(item)
                if item == "xl/worksheets/sheet1.xml":
                    data = data.replace(b"<f>A2*2</f><v></v>", b"<f>A2*2</f><v>4</v>").replace(
                        b"<f>A2*2</f><v />", b"<f>A2*2</f><v>4</v>"
                    )
                dst.writestr(item, data)

        scan = _scan_one(cached)
        (row,) = _rows(cached, scan)

        assert list(row) == ["2", "4"]
        assert row.notes == {1: ["<formula>=A2*2</formula>"]}
        assert not scan.get("losses")

    def test_a_title_above_the_header_is_a_preamble(self, tmp_path):
        def build(ws, _wb):
            ws.append(["Sales report"])
            ws.append([])
            ws.append(["id", "name", "qty"])
            ws.append([1, "a", 5])
            ws.append([2, "b", 6])

        path = _book(tmp_path, build)
        scan = _scan_one(path)

        assert scan["headers"] == ["id", "name", "qty"]
        assert scan["preamble"] == [["Sales report"]]
        assert scan["losses"] == {"preamble_rows": 1}
        assert [r.source_row for r in _rows(path, scan)] == [4, 5]

    def test_read_helpers_return_the_same_rows(self, tmp_path):
        path = _book(tmp_path, lambda ws, _wb: [ws.append(r) for r in (["a", "b"], [1, 2])])

        assert read_xlsx(path)[0]["all_rows"] == [["1", "2"]]


class TestXlsxSheetMetadata:
    def test_comments_and_hyperlinks_are_noted(self, tmp_path):
        def build(ws, _wb):
            ws.append(["id", "name"])
            ws.append([1, "Ann"])
            ws.append([2, "Bob"])
            ws["B2"].comment = Comment("check this", "Eve")
            ws["B2"].hyperlink = "http://example.org/ann"
            ws["A3"].hyperlink = "http://example.org/2"

        path = _book(tmp_path, build)
        first, second = _rows(path, _scan_one(path))

        assert first.notes == {
            1: ['<comment author="Eve">check this</comment>', "[Ann](http://example.org/ann)"]
        }
        assert second.notes == {0: ["[2](http://example.org/2)"]}

    def test_vertical_merge_copies_the_value_and_marks_the_copy(self, tmp_path):
        def build(ws, _wb):
            ws.append(["group", "item"])
            ws.append(["G1", "a"])
            ws.append([None, "b"])
            ws.merge_cells("A2:A3")

        path = _book(tmp_path, build)
        first, second = _rows(path, _scan_one(path))

        assert list(first) == ["G1", "a"] and first.notes is None
        assert list(second) == ["G1", "b"]
        assert second.notes == {0: ['<merged from="A2">']}

    def test_two_row_header_with_horizontal_merge_is_combined(self, tmp_path):
        def build(ws, _wb):
            ws.append(["Sales", None, "Costs", None])
            ws.append(["Q1", "Q2", "Q1", "Q2"])
            ws.append([1, 2, 3, 4])
            ws.merge_cells("A1:B1")
            ws.merge_cells("C1:D1")

        path = _book(tmp_path, build)
        scan = _scan_one(path)

        assert scan["headers"] == ["Sales / Q1", "Sales / Q2", "Costs / Q1", "Costs / Q2"]
        assert scan["header_rows"] == 2
        assert scan["total_rows"] == 1

    def test_hidden_rows_columns_and_sheets_are_marked(self, tmp_path):
        def build(ws, wb):
            ws.append(["id", "secret", "name"])
            ws.append([1, "s1", "a"])
            ws.append([2, "s2", "b"])
            ws.row_dimensions[3].hidden = True
            ws.column_dimensions["B"].hidden = True
            wb.create_sheet("H").sheet_state = "hidden"
            wb["H"].append(["x"])
            wb["H"].append([1])

        path = _book(tmp_path, build)
        scans = scan_tabular_file(path)
        visible, hidden = scans

        assert visible["hidden"] is False and hidden["hidden"] is True
        first, second = _rows(path, visible)
        assert first.notes == {1: ["<hidden>"]}
        assert second.notes == {0: ["<hidden>"], 1: ["<hidden>"], 2: ["<hidden>"]}

    def test_list_validations_become_column_context(self, tmp_path):
        def build(ws, _wb):
            ws.append(["id", "status"])
            ws.append([1, "open"])
            dv = DataValidation(type="list", formula1='"open,closed,pending"')
            ws.add_data_validation(dv)
            dv.add("B2:B20")

        path = _book(tmp_path, build)

        assert _scan_one(path)["column_context"] == {"status": "allowed: open, closed, pending"}


# -- format_cell ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "number_format", "expected"),
    [
        (123, "00000", "00123"),
        (0.075, "0.0%", "7.5%"),
        (0.0755, "0%", "7.55%"),
        (5.0, "General", "5"),
        (1e16, "General", "10000000000000000"),
        (1.5, "General", "1.5"),
        (datetime.datetime(2024, 3, 1), "yyyy-mm-dd", "2024-03-01"),
        (datetime.datetime(2024, 3, 1), "yyyy-mm-dd hh:mm", "2024-03-01 00:00:00"),
        (datetime.datetime(2024, 3, 1, 10, 30), "General", "2024-03-01 10:30:00"),
        (float("inf"), "General", "inf"),
        (True, "General", "True"),
    ],
)
def test_format_cell(value, number_format, expected):
    assert format_cell(value, number_format) == expected


# -- Markdown ------------------------------------------------------------------------------------


class TestRowToMarkdown:
    def test_pipes_and_newlines_are_escaped(self):
        text = row_to_markdown(["a|b", "c"], ["x|y", "l1\nl2"])

        assert text == "| a\\|b | c |\n| --- | --- |\n| x\\|y | l1<br>l2 |"

    def test_notes_follow_the_cell_they_belong_to(self, tmp_path):
        def build(ws, _wb):
            ws.append(["id", "name"])
            ws.append([1, "Ann"])
            ws["B2"].comment = Comment("hi", "Eve")

        path = _book(tmp_path, build)
        scan = _scan_one(path)
        (row,) = _rows(path, scan)

        assert row_to_markdown(scan["headers"], row) == (
            '| id | name |\n| --- | --- |\n| 1 | Ann <comment author="Eve">hi</comment> |'
        )

    def test_a_plain_list_still_renders(self):
        assert row_to_markdown(["a"], ["1"]) == "| a |\n| --- |\n| 1 |"


def test_read_csv_still_returns_the_sheet_dict(tmp_path):
    path = _csv(tmp_path, "a,b\n1,2\n")

    (sheet,) = read_csv(path)

    assert sheet["headers"] == ["a", "b"]
    assert sheet["all_rows"] == [["1", "2"]]


# -- what the pipeline receives -------------------------------------------------------------------


class TestPipelineContext:
    def test_the_state_entry_carries_preamble_hidden_and_losses(self, tmp_path):
        from scinr.newton.tabular.nodes import _context_blocks, tabular_file_data

        path = _csv(tmp_path, "Informe 2024\n\nid;name;city\n1;Ann;Rome\n")
        scan = _scan_one(path)

        sheet = tabular_file_data(scan, path)
        blocks = _context_blocks(sheet)

        assert sheet["preamble"] == [["Informe 2024"]]
        assert sheet["losses"] == {"preamble_rows": 1}
        assert "<preamble>" in blocks and "Informe 2024" in blocks
        assert "<column_context>" not in blocks

    def test_cell_notes_add_the_legend_and_validations_the_column_context(self, tmp_path):
        from scinr.newton.tabular.nodes import _context_blocks, tabular_file_data

        def build(ws, _wb):
            ws.append(["id", "status"])
            ws.append([1, "open"])
            ws["B2"].comment = Comment("hi", "Eve")
            dv = DataValidation(type="list", formula1='"open,closed"')
            ws.add_data_validation(dv)
            dv.add("B2:B9")

        path = _book(tmp_path, build)
        blocks = _context_blocks(tabular_file_data(_scan_one(path), path))

        assert "- status: allowed: open, closed" in blocks
        assert "<comment" in blocks.split("</column_context>")[-1]
