"""Faithful DOCX conversion (plan 05): every element of a synthetic document keeps its text.

The reference document holds one mark per element. Each mark must appear in the
Markdown with its label, exactly once, and in reading order.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import docx_builder as b  # noqa: E402

docx = pytest.importorskip("docx")

from docx.opc.constants import RELATIONSHIP_TYPE as RT  # noqa: E402

from scinr.newton.config import configure  # noqa: E402
from scinr.newton.converters.docx import DocxConverter  # noqa: E402

_NEO = {"neo4j_user": "neo4j", "neo4j_password": "pw", "neo4j_database": "neo4j"}
_XMLNS = f'xmlns:w="{b.W_NS}"'
_PART_PREFIX = "application/vnd.openxmlformats-officedocument.wordprocessingml."


@pytest.fixture(autouse=True)
def _no_vision():
    configure(**_NEO)


def _convert(path: Path):
    return DocxConverter().convert(path)


def _markdown(path: Path) -> str:
    return "\n\n".join(page.markdown for page in _convert(path).pages)


def _cell(text: str, extra: str = "") -> str:
    return f"<w:tc><w:tcPr>{extra}</w:tcPr><w:p>{b.run(text) if text else ''}</w:p></w:tc>"


# ---------------------------------------------------------------------------
# The reference document
# ---------------------------------------------------------------------------

# Marks in reading order. Footnote and endnote definitions go to the end of the
# page and are checked on their own.
READING_ORDER = [
    "MARK-HEADER-1",
    "MARK-PARA",
    "MARK-HEADING",
    "MARK-LINK",
    "MARK-SDT-BLOCK",
    "MARK-SDT-INLINE",
    "MARK-INS",
    "MARK-DEL",
    "MARK-FLDSIMPLE",
    "MARK-FLDCOMPLEX",
    "MERGEFIELD MARK_CODE",
    "MARK-OMML",
    "MARK-TEXTBOX",
    "MARK-HIDDEN",
    "MARK-FN-P",
    "MARK-EN-P",
    "MARK-COMMENTED",
    "MARK-COMMENT-TEXT",
    "MARK-RUBY",
    "MARK-HMERGE",
    "MARK-VMERGE",
    "MARK-CELL-SDT",
    "MARK-LINE1",
    "MARK-LINE2",
    "MARK-NESTED",
    "MARK-AFTER-TABLE",
    "MARK-FOOTER-1",
    "MARK-HEADER-2",
    "MARK-HEADER-FIRST",
    "MARK-S2-BODY",
    "MARK-S3-BODY",
]


def build_reference(tmp_path: Path) -> Path:
    document = docx.Document()
    url_rid = document.part.relate_to("https://example.org/doc", RT.HYPERLINK, is_external=True)

    document.add_paragraph("MARK-PARA")
    document.add_heading("MARK-HEADING", level=1)
    b.add_xml(document, b.para(f'<w:hyperlink r:id="{url_rid}">{b.run("MARK-LINK")}</w:hyperlink>'))
    b.add_xml(
        document,
        "<w:sdt><w:sdtPr/><w:sdtContent>"
        + b.para(b.run("MARK-SDT-BLOCK"))
        + "</w:sdtContent></w:sdt>",
    )
    b.add_xml(
        document,
        b.para(
            b.run("inline: ")
            + "<w:sdt><w:sdtPr/><w:sdtContent>"
            + b.run("MARK-SDT-INLINE")
            + "</w:sdtContent></w:sdt>"
        ),
    )
    b.add_xml(
        document,
        b.para(
            b.run("before ")
            + '<w:ins w:id="1" w:author="x" w:date="2026-01-01T00:00:00Z">'
            + b.run("MARK-INS")
            + "</w:ins>"
            + '<w:del w:id="2" w:author="x" w:date="2026-01-01T00:00:00Z">'
            + '<w:r><w:delText xml:space="preserve"> MARK-DEL</w:delText></w:r></w:del>'
        ),
    )
    b.add_xml(
        document,
        b.para('<w:fldSimple w:instr=" DATE ">' + b.run("MARK-FLDSIMPLE") + "</w:fldSimple>"),
    )
    complex_field = (
        '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
        '<w:r><w:instrText xml:space="preserve"> REF target </w:instrText></w:r>'
        '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
        + b.run("MARK-FLDCOMPLEX")
        + '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
    )
    no_result = (
        '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
        '<w:r><w:instrText xml:space="preserve"> MERGEFIELD MARK_CODE </w:instrText></w:r>'
        '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
    )
    b.add_xml(document, b.para(complex_field + b.run(" ") + no_result))
    b.add_xml(
        document,
        b.para("<m:oMath><m:r><m:t>MARK-OMML</m:t></m:r></m:oMath>"),
    )
    textbox = (
        "<w:r><mc:AlternateContent>"
        '<mc:Choice Requires="wps"><w:drawing><wps:wsp><wps:txbx><w:txbxContent>'
        + b.para(b.run("MARK-TEXTBOX"))
        + "</w:txbxContent></wps:txbx></wps:wsp></w:drawing></mc:Choice>"
        "<mc:Fallback><w:pict><v:shape><v:textbox><w:txbxContent>"
        + b.para(b.run("MARK-TEXTBOX"))
        + "</w:txbxContent></v:textbox></v:shape></w:pict></mc:Fallback>"
        "</mc:AlternateContent></w:r>"
    )
    b.add_xml(document, b.para(b.run("box: ") + textbox))
    b.add_xml(
        document,
        b.para("<w:r><w:rPr><w:vanish/></w:rPr><w:t>MARK-HIDDEN</w:t></w:r>"),
    )
    b.add_xml(
        document,
        b.para(b.run("MARK-FN-P") + '<w:r><w:footnoteReference w:id="1"/></w:r>'),
    )
    b.add_xml(
        document,
        b.para(b.run("MARK-EN-P") + '<w:r><w:endnoteReference w:id="1"/></w:r>'),
    )
    b.add_xml(
        document,
        b.para(
            '<w:commentRangeStart w:id="0"/>'
            + b.run("MARK-COMMENTED")
            + '<w:commentRangeEnd w:id="0"/>'
            + '<w:r><w:commentReference w:id="0"/></w:r>'
        ),
    )
    b.add_xml(
        document,
        b.para("<w:r><w:ruby><w:rubyBase>" + b.run("MARK-RUBY") + "</w:rubyBase></w:ruby></w:r>"),
    )

    grid = '<w:tblGrid><w:gridCol w:w="1000"/><w:gridCol w:w="1000"/><w:gridCol w:w="1000"/></w:tblGrid>'
    nested = (
        '<w:tbl><w:tblGrid><w:gridCol w:w="1000"/></w:tblGrid>'
        f"<w:tr>{_cell('MARK-NESTED')}</w:tr></w:tbl>"
    )
    sdt_cell = (
        "<w:tc><w:tcPr/><w:sdt><w:sdtPr/><w:sdtContent>"
        + b.para(b.run("MARK-CELL-SDT"))
        + "</w:sdtContent></w:sdt></w:tc>"
    )
    line_cell = (
        "<w:tc><w:tcPr/>"
        + b.para(b.run("MARK-LINE1") + "<w:r><w:br/></w:r>" + b.run("MARK-LINE2 | pipe"))
        + "</w:tc>"
    )
    nested_cell = f"<w:tc><w:tcPr/><w:p/>{nested}<w:p/></w:tc>"
    b.add_xml(
        document,
        "<w:tbl><w:tblPr/>"
        + grid
        + "<w:tr>"
        + _cell("MARK-HMERGE", '<w:gridSpan w:val="2"/>')
        + _cell("h3")
        + "</w:tr><w:tr>"
        + _cell("MARK-VMERGE", '<w:vMerge w:val="restart"/>')
        + _cell("b2")
        + _cell("b3")
        + "</w:tr><w:tr>"
        + _cell("", "<w:vMerge/>")
        + _cell("c2")
        + _cell("c3")
        + "</w:tr><w:tr>"
        + sdt_cell
        + line_cell
        + nested_cell
        + "</w:tr></w:tbl>",
    )
    b.add_xml(document, b.para(b.run("MARK-AFTER-TABLE")))

    document.add_section()
    document.add_paragraph("MARK-S2-BODY")
    document.add_section()
    document.add_paragraph("MARK-S3-BODY")

    first, second, third = document.sections
    first.header.paragraphs[0].text = "MARK-HEADER-1"
    first.footer.paragraphs[0].text = "MARK-FOOTER-1"
    second.header.is_linked_to_previous = False
    second.header.paragraphs[0].text = "MARK-HEADER-2"
    second.different_first_page_header_footer = True
    second.first_page_header.is_linked_to_previous = False
    second.first_page_header.paragraphs[0].text = "MARK-HEADER-FIRST"
    second.footer.is_linked_to_previous = False
    second.footer.paragraphs[0]._p.append(
        b.el('<w:fldSimple w:instr=" PAGE "><w:r><w:t>7</w:t></w:r></w:fldSimple>')
    )
    assert third.header.is_linked_to_previous

    b.add_part(
        document,
        "/word/footnotes.xml",
        _PART_PREFIX + "footnotes+xml",
        RT.FOOTNOTES,
        f'<w:footnotes {_XMLNS}><w:footnote w:id="1"><w:p>{b.run("MARK-FOOTNOTE-TEXT")}</w:p>'
        "</w:footnote></w:footnotes>",
    )
    b.add_part(
        document,
        "/word/endnotes.xml",
        _PART_PREFIX + "endnotes+xml",
        RT.ENDNOTES,
        f'<w:endnotes {_XMLNS}><w:endnote w:id="1"><w:p>{b.run("MARK-ENDNOTE-TEXT")}</w:p>'
        "</w:endnote></w:endnotes>",
    )
    b.add_part(
        document,
        "/word/comments.xml",
        _PART_PREFIX + "comments+xml",
        RT.COMMENTS,
        f'<w:comments {_XMLNS}><w:comment w:id="0" w:author="Ana Perez" w:initials="AP">'
        f"<w:p>{b.run('MARK-COMMENT-TEXT')}</w:p></w:comment></w:comments>",
    )
    return b.save(document, tmp_path / "reference.docx")


class TestReferenceDocument:
    @pytest.fixture
    def markdown(self, tmp_path) -> str:
        return _markdown(build_reference(tmp_path))

    def test_every_mark_appears_once_in_reading_order(self, markdown):
        positions = []
        for mark in READING_ORDER:
            assert markdown.count(mark) == 1, f"{mark!r} appears {markdown.count(mark)} times"
            positions.append(markdown.index(mark))
        assert positions == sorted(positions), markdown

    def test_labels(self, markdown):
        assert "# MARK-HEADING" in markdown
        assert "[MARK-LINK](https://example.org/doc)" in markdown
        assert "<hidden>MARK-HIDDEN</hidden>" in markdown
        assert "~~MARK-DEL~~" in markdown
        assert "<textbox>MARK-TEXTBOX</textbox>" in markdown
        assert "{MERGEFIELD MARK_CODE}" in markdown
        assert '<comment author="Ana Perez">MARK-COMMENT-TEXT</comment>' in markdown
        assert "<page-header>\nMARK-HEADER-1\n</page-header>" in markdown
        assert '<page-header variant="first">\nMARK-HEADER-FIRST\n</page-header>' in markdown
        assert "<page-footer>\nMARK-FOOTER-1\n</page-footer>" in markdown
        # inserted text is current text: no mark
        assert "~~MARK-INS" not in markdown

    def test_notes_are_defined_on_the_page_of_their_reference(self, tmp_path):
        pages = _convert(build_reference(tmp_path)).pages
        (fn_page,) = [p for p in pages if "MARK-FN-P" in p.markdown]
        (en_page,) = [p for p in pages if "MARK-EN-P" in p.markdown]
        assert "MARK-FN-P[^1]" in fn_page.markdown
        assert "[^1]: MARK-FOOTNOTE-TEXT" in fn_page.markdown
        assert "MARK-EN-P[^2]" in en_page.markdown
        assert "[^2]: MARK-ENDNOTE-TEXT" in en_page.markdown
        assert fn_page.markdown.count("MARK-FOOTNOTE-TEXT") == 1

    def test_page_number_only_footer_is_omitted_and_linked_header_not_repeated(self, markdown):
        assert "{PAGE}" not in markdown
        assert markdown.count("<page-footer") == 1
        assert markdown.count("<page-header") == 3  # section 1, section 2, section 2 first

    def test_unknown_element_is_counted(self, tmp_path):
        losses = _convert(build_reference(tmp_path)).losses
        assert losses == {"docx_unknown_elements": 1}  # the w:ruby, once

    def test_tables(self, markdown):
        assert "| MARK-HMERGE |  | h3 |" in markdown
        assert "| MARK-VMERGE | b2 | b3 |" in markdown
        assert "|  | c2 | c3 |" in markdown
        assert "MARK-LINE1<br>MARK-LINE2 \\| pipe" in markdown
        assert "<table><tr><td>MARK-NESTED</td></tr></table>" in markdown


class TestPagination:
    def test_text_around_a_page_break_stays_in_its_page(self, tmp_path):
        document = docx.Document()
        b.add_xml(
            document,
            b.para(b.run("BEFORE") + '<w:r><w:br w:type="page"/></w:r>' + b.run("AFTER")),
        )
        path = b.save(document, tmp_path / "pb.docx")
        pages = _convert(path).pages
        assert [p.markdown for p in pages] == ["BEFORE", "AFTER"]

    def test_simple_document_is_unchanged(self, tmp_path):
        document = docx.Document()
        document.add_heading("Title", level=1)
        document.add_paragraph("one")
        document.add_paragraph("two")
        table = document.add_table(rows=2, cols=2)
        for i, cell in enumerate(table._cells):
            cell.text = f"c{i}"
        path = b.save(document, tmp_path / "plain.docx")
        (page,) = _convert(path).pages
        assert page.markdown == ("# Title\n\none\n\ntwo\n\n| c0 | c1 |\n| --- | --- |\n| c2 | c3 |")
        assert _convert(path).losses is None


# ---------------------------------------------------------------------------
# Numbering
# ---------------------------------------------------------------------------


def _abstract(abstract_id: int, levels: str, extra: str = "") -> str:
    return (
        f'<w:abstractNum w:abstractNumId="{abstract_id}"><w:multiLevelType w:val="multilevel"/>'
        f"{extra}{levels}</w:abstractNum>"
    )


def _num(num_id: int, abstract_id: int, overrides: str = "") -> str:
    return f'<w:num w:numId="{num_id}"><w:abstractNumId w:val="{abstract_id}"/>{overrides}</w:num>'


class TestNumbering:
    def test_three_level_list_with_restart(self, tmp_path):
        document = docx.Document()
        b.add_numbering(
            document,
            _abstract(
                80,
                b.lvl(0, "decimal", "%1.")
                + b.lvl(1, "decimal", "%1.%2.")
                + b.lvl(2, "lowerLetter", "%3)"),
            ),
            _num(80, 80),
        )
        for text, level in [
            ("A", 0),
            ("B", 1),
            ("C", 2),
            ("D", 2),
            ("E", 1),
            ("F", 2),
            ("G", 0),
            ("H", 1),
        ]:
            b.add_xml(document, b.numbered(text, 80, level))
        lines = _flatten(_convert(b.save(document, tmp_path / "list.docx")))
        assert lines == ["1. A", "1.1. B", "a) C", "b) D", "1.2. E", "a) F", "2. G", "2.1. H"]

    def test_numbered_headings_by_style(self, tmp_path):
        document = docx.Document()
        b.add_numbering(
            document,
            _abstract(
                81,
                b.lvl(0, "decimal", "%1", extra='<w:pStyle w:val="Heading1"/>')
                + b.lvl(1, "decimal", "%1.%2", extra='<w:pStyle w:val="Heading2"/>'),
            ),
            _num(81, 81),
        )
        for name, ilvl in (("Heading 1", None), ("Heading 2", 1)):
            ppr = document.styles[name].element.get_or_add_pPr()
            ilvl_xml = f'<w:ilvl w:val="{ilvl}"/>' if ilvl is not None else ""
            ppr.append(b.el(f'<w:numPr>{ilvl_xml}<w:numId w:val="81"/></w:numPr>'))
        for text, level in [("Intro", 1), ("Sub", 2), ("Sub2", 2), ("Next", 1), ("Sub3", 2)]:
            document.add_heading(text, level=level)
        result = _flatten(_convert(b.save(document, tmp_path / "headings.docx")))
        assert result == [
            "# 1 Intro",
            "## 1.1 Sub",
            "## 1.2 Sub2",
            "# 2 Next",
            "## 2.1 Sub3",
        ]

    def test_roman_letter_bullet_and_start(self, tmp_path):
        document = docx.Document()
        b.add_numbering(
            document, _abstract(82, b.lvl(0, "lowerRoman", "%1)", start=3)), _num(82, 82)
        )
        b.add_numbering(document, _abstract(83, b.lvl(0, "upperLetter", "%1.")), _num(83, 83))
        b.add_numbering(document, _abstract(84, b.lvl(0, "bullet", "")), _num(84, 84))
        b.add_numbering(
            document,
            _abstract(85, b.lvl(0, "decimal", "%1.")),
            _num(85, 85, '<w:lvlOverride w:ilvl="0"><w:startOverride w:val="5"/></w:lvlOverride>'),
        )
        for text, num_id in [
            ("r1", 82),
            ("r2", 82),
            ("r3", 82),
            ("r4", 82),
            ("l1", 83),
            ("l2", 83),
            ("pt", 84),
            ("s1", 85),
            ("s2", 85),
        ]:
            b.add_xml(document, b.numbered(text, num_id))
        result = _flatten(_convert(b.save(document, tmp_path / "formats.docx")))
        assert result == [
            "iii) r1",
            "iv) r2",
            "v) r3",
            "vi) r4",
            "A. l1",
            "B. l2",
            "- pt",
            "5. s1",
            "6. s2",
        ]

    def test_unresolved_numbering_is_counted(self, tmp_path):
        document = docx.Document()
        b.add_numbering(document, _abstract(86, b.lvl(0, "japaneseCounting", "%1.")), _num(86, 86))
        b.add_xml(document, b.numbered("ghost", 999))
        b.add_xml(document, b.numbered("foreign", 86))
        b.add_xml(document, b.para(b.run("plain")))
        converted = _convert(b.save(document, tmp_path / "unresolved.docx"))
        assert _flatten(converted) == ["ghost", "1. foreign", "plain"]
        assert converted.losses == {"docx_numbering_unresolved": 2}

    def test_empty_numbered_paragraph_still_advances_the_counter(self, tmp_path):
        document = docx.Document()
        b.add_numbering(document, _abstract(87, b.lvl(0, "decimal", "%1.")), _num(87, 87))
        b.add_xml(document, b.numbered("first", 87))
        b.add_xml(
            document,
            b.para(
                "", '<w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="87"/></w:numPr></w:pPr>'
            ),
        )
        b.add_xml(document, b.numbered("third", 87))
        assert _flatten(_convert(b.save(document, tmp_path / "empty.docx"))) == [
            "1. first",
            "3. third",
        ]


def _flatten(converted) -> list[str]:
    return [part for page in converted.pages for part in page.markdown.split("\n\n") if part]


class TestFields:
    @staticmethod
    def _field(instr: str, result: str) -> str:
        return (
            '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
            f"<w:r><w:instrText> {instr} </w:instrText></w:r>"
            '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            f"{b.run(result)}"
            '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
        )

    def test_hyperlink_field_keeps_its_url_and_page_fields_are_codes(self, tmp_path):
        document = docx.Document()
        b.add_xml(
            document,
            b.para(
                self._field('HYPERLINK "https://example.org/a"', "Go here")
                + b.run(" on page ")
                + self._field("PAGE", "3")
            ),
        )
        header = document.sections[0].header
        header.is_linked_to_previous = False
        header.paragraphs[0].text = "Page "
        header.paragraphs[0]._p.append(
            b.el('<w:fldSimple w:instr=" PAGE "><w:r><w:t>1</w:t></w:r></w:fldSimple>')
        )
        markdown = _markdown(b.save(document, tmp_path / "fields.docx"))
        assert "[Go here](https://example.org/a) on page {PAGE}" in markdown
        assert "<page-header>\nPage {PAGE}\n</page-header>" in markdown

    def test_hidden_text_inside_a_deletion_keeps_both_labels(self, tmp_path):
        document = docx.Document()
        b.add_xml(
            document,
            b.para(
                '<w:del w:id="3" w:author="x"><w:r><w:rPr><w:vanish/></w:rPr>'
                "<w:delText>both</w:delText></w:r></w:del>"
            ),
        )
        assert "~~<hidden>both</hidden>~~" in _markdown(b.save(document, tmp_path / "both.docx"))
