"""Helpers that build synthetic DOCX files with python-docx plus raw XML.

One mark per element, so a test can assert that each piece of text survives the
conversion with its label, once, and in reading order.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

docx = pytest.importorskip("docx")

from docx.opc.packuri import PackURI  # noqa: E402
from docx.opc.part import Part  # noqa: E402
from docx.oxml import parse_xml  # noqa: E402

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS = (
    f'xmlns:w="{W_NS}" '
    'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
    'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
    'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
    'xmlns:v="urn:schemas-microsoft-com:vml" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"'
)


def el(xml: str):
    """Parse a fragment whose root declares no namespaces (all the ones above are added)."""
    head, sep, tail = xml.partition(">")
    if head.endswith("/"):
        return parse_xml(f"{head[:-1]} {NS}/>")
    return parse_xml(f"{head} {NS}>{tail}")


def run(text: str) -> str:
    return f'<w:r><w:t xml:space="preserve">{text}</w:t></w:r>'


def para(inner: str, ppr: str = "") -> str:
    return f"<w:p>{ppr}{inner}</w:p>"


def add_xml(document, xml: str):
    """Insert a raw body element before the final sectPr."""
    body = document.element.body
    node = el(xml)
    body.insert(len(body) - 1, node)
    return node


def add_part(document, name: str, content_type: str, reltype: str, xml: str) -> None:
    blob = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n{xml}'.encode()
    part = Part(PackURI(name), content_type, blob, document.part.package)
    document.part.relate_to(part, reltype)


def add_numbering(document, abstract_xml: str, num_xml: str) -> None:
    """Add an ``abstractNum`` (before the first ``num``) and a ``num`` to numbering.xml."""
    root = document.part.numbering_part.element
    first_num = root.find(f"{{{W_NS}}}num")
    abstract = el(abstract_xml)
    if first_num is not None:
        first_num.addprevious(abstract)
    else:
        root.append(abstract)
    root.append(el(num_xml))


def lvl(ilvl: int, fmt: str, text: str, *, start: int = 1, extra: str = "") -> str:
    return (
        f'<w:lvl w:ilvl="{ilvl}"><w:start w:val="{start}"/><w:numFmt w:val="{fmt}"/>'
        f'{extra}<w:lvlText w:val="{text}"/></w:lvl>'
    )


def numbered(text: str, num_id: int, ilvl: int = 0) -> str:
    return para(
        run(text),
        f'<w:pPr><w:numPr><w:ilvl w:val="{ilvl}"/><w:numId w:val="{num_id}"/></w:numPr></w:pPr>',
    )


def drawing(rid: str, alt: str = "") -> str:
    """A run with an inline picture that embeds the image part *rid*."""
    return (
        "<w:r><w:drawing><wp:inline>"
        f'<wp:docPr id="1" name="Picture" descr="{alt}"/>'
        "<a:graphic><a:graphicData><pic:pic>"
        '<pic:nvPicPr><pic:cNvPr id="1" name="p"/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rid}"/></pic:blipFill>'
        "</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>"
    )


def png_bytes(colour=(0, 128, 0)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (40, 30), colour).save(out, format="PNG")
    return out.getvalue()


def png_file(path: Path, colour=(0, 128, 0)) -> Path:
    path.write_bytes(png_bytes(colour))
    return path


def save(document, path: Path) -> Path:
    document.save(path)
    return path
