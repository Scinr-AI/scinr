"""WP6 (0.5.0): embedded images of DOCX and PPTX.

Enabled: lazy ``PageImage`` objects (no base64 until described), described in
place by the enrichment step. Disabled: no ``PageImage`` at all and no access
to any image blob.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

import docx_builder as builder  # noqa: E402
from test_converters_enrichment import GREEN, FakeVision  # noqa: E402

from scinr.newton.config import configure  # noqa: E402
from scinr.newton.converters import main as converters_main  # noqa: E402
from scinr.newton.converters.docx import DocxConverter  # noqa: E402
from scinr.newton.converters.enrichment import render_image_block  # noqa: E402
from scinr.newton.converters.pptx import PptxConverter  # noqa: E402

docx = pytest.importorskip("docx")
pptx = pytest.importorskip("pptx")

_NEO = {"neo4j_user": "neo4j", "neo4j_password": "pw", "neo4j_database": "neo4j"}
BLUE = (0, 0, 255)


def _png_file(tmp_path: Path, name: str, colour) -> Path:
    path = tmp_path / name
    Image.new("RGB", (240, 160), colour).save(path, format="PNG")
    return path


def _docx(tmp_path: Path) -> Path:
    document = docx.Document()
    document.add_paragraph("Antes de la figura")
    document.add_picture(str(_png_file(tmp_path, "g.png", GREEN)))
    document.add_paragraph("Después de la figura")
    path = tmp_path / "informe.docx"
    document.save(path)
    return path


def _pptx(tmp_path: Path) -> Path:
    from pptx.util import Inches

    presentation = pptx.Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[5])
    slide.shapes.title.text = "Resultados"
    slide.shapes.add_picture(str(_png_file(tmp_path, "g.png", GREEN)), Inches(1), Inches(2))
    slide.shapes.add_picture(str(_png_file(tmp_path, "b.png", BLUE)), Inches(5), Inches(2))
    path = tmp_path / "deck.pptx"
    presentation.save(path)
    return path


@pytest.fixture
def vision():
    model = FakeVision()
    model.calls = []
    return model


@pytest.fixture
def no_blob_access(monkeypatch):
    """Fail the test if the converters build an image or touch a picture's blob."""
    from pptx.shapes.picture import Picture

    from scinr.newton.converters import docx as docx_module
    from scinr.newton.converters.base import PageImage

    def _boom(*args, **kwargs):
        raise AssertionError("image extracted while images are disabled")

    monkeypatch.setattr(Picture, "image", property(_boom))
    monkeypatch.setattr(docx_module, "_lazy_image", _boom)
    monkeypatch.setattr(PageImage, "with_loader", classmethod(_boom))


class TestDocx:
    def test_enabled_gives_lazy_images_with_reference(self, tmp_path, vision):
        configure(**_NEO, vision_llm=vision)
        doc = DocxConverter().convert(_docx(tmp_path))
        (page,) = doc.pages
        (image,) = page.images
        assert image.ref == "docx-img-0" and image.index == 0
        assert image.base64 == "" and image.has_content
        assert image.media_type == "image/png"
        assert "![docx-img-0](docx-img-0)" in page.markdown
        assert image.load_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    async def test_block_lands_between_the_two_paragraphs(self, tmp_path, vision):
        configure(**_NEO, vision_llm=vision)
        written, failures = await converters_main.convert_one(_docx(tmp_path), None)
        assert failures == []
        markdown = written[0][2].pages[0].markdown
        block = render_image_block(0, "desc 0,3,0")
        assert markdown == f"Antes de la figura\n\n{block}\n\nDespués de la figura"
        assert not written[0][2].pages[0].images[0].has_content

    def test_disabled_extracts_nothing(self, tmp_path, no_blob_access):
        configure(**_NEO)  # no vision_llm
        doc = DocxConverter().convert(_docx(tmp_path))
        assert all(page.images == [] for page in doc.pages)
        assert "docx-img" not in doc.pages[0].markdown


def _docx_with_images_everywhere(tmp_path: Path) -> Path:
    """A body picture, one in a table cell and one in the header (alt text on the last two)."""
    picture = _png_file(tmp_path, "g.png", GREEN)
    document = docx.Document()
    document.add_paragraph("Body text")
    rid = document.part.get_or_add_image(str(picture))[0]
    builder.add_xml(document, builder.para(builder.drawing(rid, "body alt")))
    builder.add_xml(
        document,
        '<w:tbl><w:tblPr/><w:tblGrid><w:gridCol w:w="1000"/></w:tblGrid><w:tr><w:tc><w:tcPr/>'
        + builder.para(builder.run("cell text") + builder.drawing(rid, "cell alt"))
        + "</w:tc></w:tr></w:tbl>",
    )
    header = document.sections[0].header
    header.is_linked_to_previous = False
    header.paragraphs[0].text = "header text"
    header_rid = header.part.get_or_add_image(str(picture))[0]
    header.paragraphs[0]._p.append(builder.el(builder.drawing(header_rid, "header alt")))
    path = tmp_path / "everywhere.docx"
    document.save(path)
    return path


class TestDocxImagesOutsideTheBody:
    def test_enabled_lazy_images_in_cell_and_header(self, tmp_path, vision):
        configure(**_NEO, vision_llm=vision)
        converted = DocxConverter().convert(_docx_with_images_everywhere(tmp_path))
        images = [image for page in converted.pages for image in page.images]
        # reading order: the header first, then the body, then the table
        assert [i.ref for i in images] == ["docx-img-0", "docx-img-1", "docx-img-2"]
        assert all(i.has_content and i.base64 == "" for i in images)
        markdown = "\n\n".join(page.markdown for page in converted.pages)
        for image in images:
            assert markdown.count(f"![{image.ref}]({image.ref})") == 1
        # the header picture is referenced inside the header block
        header_block = markdown[markdown.index("<page-header>") : markdown.index("</page-header>")]
        assert "header text" in header_block and "![docx-img-" in header_block
        # the table picture is referenced after the table, never inside a row
        table_rows = [line for line in markdown.splitlines() if line.startswith("|")]
        assert all("![docx-img" not in line for line in table_rows)
        assert all(
            [i.index for i in p.images] == list(range(len(p.images))) for p in converted.pages
        )

    def test_disabled_writes_image_tags_with_the_document_alt_text(self, tmp_path, no_blob_access):
        configure(**_NEO)  # no vision_llm
        converted = DocxConverter().convert(_docx_with_images_everywhere(tmp_path))
        markdown = "\n\n".join(page.markdown for page in converted.pages)
        assert all(page.images == [] for page in converted.pages)
        assert '<image index="0" alt="header alt"/>' in markdown
        assert '<image index="1" alt="body alt"/>' in markdown
        assert "| cell text" in markdown and '<image index="2" alt="cell alt"/>' in markdown


class TestPptx:
    @pytest.mark.usefixtures("legacy_converters")
    async def test_two_images_described_at_the_end_of_the_slide(self, tmp_path, vision):
        configure(**_NEO, vision_llm=vision)
        written, failures = await converters_main.convert_one(_pptx(tmp_path), None)
        assert failures == []
        page = written[0][2].pages[0]
        assert page.markdown.startswith("# Resultados")
        assert page.markdown.endswith(
            render_image_block(0, "desc 0,3,0")
            + "\n\n"
            + render_image_block(1, "desc 0,0,5")
            + "\n"
        )
        assert all(not img.has_content for img in page.images)
        assert len(vision.calls) == 2

    def test_pictures_inside_groups_are_extracted(self, tmp_path, vision):
        from pptx.util import Inches

        configure(**_NEO, vision_llm=vision)
        presentation = pptx.Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        slide.shapes.add_picture(str(_png_file(tmp_path, "g.png", GREEN)), Inches(1), Inches(1))
        outer = slide.shapes.add_group_shape()
        outer.shapes.add_picture(str(_png_file(tmp_path, "b.png", BLUE)), Inches(4), Inches(1))
        inner = outer.shapes.add_group_shape()
        inner.shapes.add_picture(
            str(_png_file(tmp_path, "r.png", (200, 0, 200))), Inches(6), Inches(1)
        )
        path = tmp_path / "grupos.pptx"
        presentation.save(path)

        images = PptxConverter().convert(path).pages[0].images
        assert [i.index for i in images] == [0, 1, 2]
        assert all(i.has_content for i in images)

    def test_enabled_images_are_lazy(self, tmp_path, vision):
        configure(**_NEO, vision_llm=vision)
        page = PptxConverter().convert(_pptx(tmp_path)).pages[0]
        assert [i.index for i in page.images] == [0, 1]
        assert all(i.base64 == "" and i.has_content and i.ref is None for i in page.images)

    def test_disabled_extracts_nothing(self, tmp_path, no_blob_access):
        configure(**_NEO, describe_embedded_images=False)
        doc = PptxConverter().convert(_pptx(tmp_path))
        assert doc.pages[0].images == []
        assert '"base64"' not in doc.to_json()


def test_png_helper_is_a_png():
    out = io.BytesIO()
    Image.new("RGB", (1, 1)).save(out, format="PNG")
    assert out.getvalue()[:4] == b"\x89PNG"
