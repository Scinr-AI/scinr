"""
converters/docx.py — Microsoft Word DOCX to Markdown converter.

The converter keeps **all the text of the document**, in reading order, and
labels where each piece comes from (the vocabulary is in
:mod:`scinr.newton.converters.base`). It does not decide what is relevant.
The XML of the body is walked recursively with ``lxml`` instead of using
``paragraph.text``, so what ``python-docx`` does not expose is not lost.

What is written, and how:

* Paragraphs, headings (``# ``) and tables (GFM; merged cells appear once,
  the covered cells are empty; a nested table goes inside its cell as an HTML
  ``<table>``; line breaks in a cell are ``<br>``).
* Automatic numbering (``numbering.xml`` and numbered styles) is written in
  front of the paragraph: ``# 5.2 Line clearance``, ``1. Step``, ``a)``, and
  ``-`` for bullets (see :mod:`scinr.newton.converters.docx_numbering`).
* Hyperlinks as ``[text](url)``. Content controls (``w:sdt``), smart tags,
  inserted revisions and moved text are transparent: their text is written.
* Text deleted under track changes as ``~~text~~``; hidden text
  (``w:vanish``) as ``<hidden>text</hidden>``.
* Fields: the result shown; if there is none, ``{FIELD CODE}``. ``PAGE``,
  ``NUMPAGES`` and ``SECTIONPAGES`` are always ``{PAGE}`` etc.: their cached
  value depends on the rendering, not on the document.
* Equations (OMML) as the linear text of their ``m:t``.
* Text boxes as ``<textbox>...</textbox>`` at their anchor position (only the
  ``mc:Choice`` of an ``mc:AlternateContent``, never its ``mc:Fallback``).
* Headers and footers of every section as ``<page-header>`` / ``<page-footer>``
  (``variant="first"`` / ``"even"`` for the other variants): the header where
  the section starts, the footer where it ends. Not written if they are linked
  to the previous section, or identical to the last one written, or empty
  (for instance only the page number).
* Footnotes and endnotes as ``[^n]`` plus ``[^n]: text`` at the end of the page
  of the reference (one sequence ``n`` for both kinds, in reading order).
  Comments as ``<comment author="...">text</comment>`` after the commented text.
* Any other element that holds text (``w:t``) is walked and written too, and
  counted in ``IntermediateDocument.losses["docx_unknown_elements"]`` to
  detect gaps. Numbers that could not be resolved are counted in
  ``losses["docx_numbering_unresolved"]``.

Not represented (text that lives outside ``w:t``): charts, SmartArt and
``w:altChunk`` content.

Images (``a:blip`` and VML ``v:imagedata`` anywhere the walk reaches: body,
tables, text boxes, headers and footers) become lazy ``PageImage`` objects
(``ref="docx-img-N"``, referenced as ``![docx-img-N](docx-img-N)`` after the
paragraph, table or header block that holds them) only when embedded images
are described (``describe_embedded_images`` with a ``vision_llm``); no image
blob is read otherwise, and each picture is written as
``<image index="N" alt="..."/>`` with the alt text of the document.

Pagination: a page is flushed at each explicit page break (``w:br
w:type="page"``; the text before and after it stays in its page), at each
body-level ``w:sectPr``, and every ``_PARAGRAPHS_PER_PAGE`` paragraphs or
tables with text. Header, footer and note-definition lines, and paragraphs
that only hold pictures, do not count.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scinr.newton.converters.base import (
    TAG_COMMENT,
    TAG_HIDDEN,
    TAG_PAGE_FOOTER,
    TAG_PAGE_HEADER,
    TAG_TEXTBOX,
    BaseConverter,
    ConversionError,
    IntermediateDocument,
    PageImage,
    footnote_definition,
    footnote_ref,
    image_tag,
    wrap_tag,
)
from scinr.newton.converters.docx_numbering import (
    BULLET_LABEL,
    NumberingResolver,
    StyleIndex,
)
from scinr.newton.losses import DOCX_NUMBERING_UNRESOLVED, DOCX_UNKNOWN_ELEMENTS

logger = logging.getLogger(__name__)

_PARAGRAPHS_PER_PAGE = 4

LOSS_UNKNOWN_ELEMENTS = DOCX_UNKNOWN_ELEMENTS
LOSS_NUMBERING_UNRESOLVED = DOCX_NUMBERING_UNRESOLVED

_MAX_HEADING_LEVEL = 6

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
_PIC = "{http://schemas.openxmlformats.org/drawingml/2006/picture}"
_V = "{urn:schemas-microsoft-com:vml}"
_O = "{urn:schemas-microsoft-com:office:office}"

# Containers whose children are walked as if they were in their parent.
_TRANSPARENT_INLINE = frozenset(
    {"ins", "moveTo", "smartTag", "customXml", "dir", "bdo", "sdtContent"}
)
_TRANSPARENT_BLOCK = frozenset({"sdtContent", "customXml", "ins", "moveTo"})
# Deleted text: written between ``~~``.
_DELETED = frozenset({"del", "moveFrom"})
# Elements with no text of their own that a walk meets and skips.
_IGNORED = frozenset(
    {
        "pPr",
        "rPr",
        "sdtPr",
        "sdtEndPr",
        "tblPr",
        "tblGrid",
        "tblPrEx",
        "trPr",
        "tcPr",
        "sectPr",
        "bookmarkStart",
        "bookmarkEnd",
        "proofErr",
        "permStart",
        "permEnd",
        "commentRangeStart",
        "moveFromRangeStart",
        "moveFromRangeEnd",
        "moveToRangeStart",
        "moveToRangeEnd",
        "lastRenderedPageBreak",
        "footnoteRef",
        "endnoteRef",
        "annotationRef",
        "separator",
        "continuationSeparator",
        "softHyphen",
        "fldData",
        "customXmlPr",
        "smartTagPr",
        "rPrChange",
        "pPrChange",
        "sectPrChange",
        "tblPrChange",
        "trPrChange",
        "tcPrChange",
        "numberingChange",
        "cellIns",
        "cellDel",
        "cellMerge",
    }
)
_PAGE_FIELDS = frozenset({"PAGE", "NUMPAGES", "SECTIONPAGES"})
_PAGE_FIELD_TOKEN = re.compile(r"\{(?:PAGE|NUMPAGES|SECTIONPAGES)\}")
_HYPERLINK_FIELD = re.compile(r'HYPERLINK\s+(?:\\[a-z]\s+)*"([^"]*)"(?:.*?\\l\s+"([^"]*)")?', re.I)

_HEADER_VARIANTS = (("", "header"), ("first", "first_page_header"), ("even", "even_page_header"))
_FOOTER_VARIANTS = (("", "footer"), ("first", "first_page_footer"), ("even", "even_page_footer"))


def _heading_level(style_name: str) -> int | None:
    """Markdown heading level (1-6) of a paragraph style name, or ``None``."""
    lower = style_name.lower().strip()
    if lower == "title":
        return 1
    if lower.startswith("heading "):
        try:
            level = int(lower[len("heading ") :].strip())
        except ValueError:
            return None
        if 1 <= level <= _MAX_HEADING_LEVEL:
            return level
    return None


# ---------------------------------------------------------------------------
# Inline segments
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Break:
    """An explicit page break inside a paragraph, with the notes seen so far."""

    notes_seen: int


# (deleted, hidden, text)
_Seg = tuple[bool, bool, str]
_Flags = tuple[bool, bool]
_PLAIN: _Flags = (False, False)


def _wrap_keeping_space(text: str, wrap: Callable[[str], str]) -> str:
    """Wrap the text in a mark, leaving its edge spaces outside (``~~ x ~~`` is not valid)."""
    core = text.strip()
    if not core:
        return text
    start = len(text) - len(text.lstrip())
    end = len(text.rstrip())
    return text[:start] + wrap(core) + text[end:]


def _render(segments: list[Any]) -> str:
    """Join the segments, merging neighbours with the same marks."""
    groups: list[tuple[_Flags, list[str]]] = []
    for seg in segments:
        if isinstance(seg, _Break):
            continue
        flags = (seg[0], seg[1])
        if groups and groups[-1][0] == flags:
            groups[-1][1].append(seg[2])
        else:
            groups.append((flags, [seg[2]]))
    out: list[str] = []
    for (deleted, hidden), parts in groups:
        text = "".join(parts)
        if hidden:
            text = _wrap_keeping_space(text, lambda s: wrap_tag(TAG_HIDDEN, s))
        if deleted:
            text = _wrap_keeping_space(text, lambda s: f"~~{s}~~")
        out.append(text)
    return "".join(out)


def _has_text(element) -> bool:  # type: ignore[no-untyped-def]
    """``True`` if the element has a ``w:t`` or ``w:delText`` descendant."""
    return next(element.iter(f"{_W}t", f"{_W}delText"), None) is not None


def _flag_on(element) -> bool:  # type: ignore[no-untyped-def]
    """Value of a boolean property element (``w:vanish``): present and not ``0/false/off``."""
    if element is None:
        return False
    return element.get(f"{_W}val") not in ("0", "false", "off")


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|")


# ---------------------------------------------------------------------------
# Shared state of one conversion
# ---------------------------------------------------------------------------


@dataclass
class _Shared:
    """State shared by every walker of one document."""

    doc: Any
    with_images: bool
    numbering: NumberingResolver
    styles: StyleIndex
    footnotes: dict[str, Any] = field(default_factory=dict)
    endnotes: dict[str, Any] = field(default_factory=dict)
    footnotes_part: Any = None
    endnotes_part: Any = None
    comments: dict[str, tuple[str, Any]] = field(default_factory=dict)
    comments_part: Any = None
    comments_done: set[str] = field(default_factory=set)
    note_counter: int = 0
    image_counter: int = 0
    unknown_elements: int = 0


def _related_root(part, suffix: str):  # type: ignore[no-untyped-def]
    """Parsed root and part of the first related part whose type ends in *suffix*."""
    from lxml import etree

    for rel in part.rels.values():
        if rel.is_external or not rel.reltype.endswith(suffix):
            continue
        parser = etree.XMLParser(resolve_entities=False, no_network=True)
        return etree.fromstring(rel.target_part.blob, parser), rel.target_part
    return None, None


def _build_shared(doc, with_images: bool) -> _Shared:  # type: ignore[no-untyped-def]
    styles_root, _ = _related_root(doc.part, "/styles")
    numbering_root, _ = _related_root(doc.part, "/numbering")
    styles = StyleIndex(styles_root)
    shared = _Shared(
        doc=doc,
        with_images=with_images,
        styles=styles,
        numbering=NumberingResolver(numbering_root, styles),
    )
    root, shared.footnotes_part = _related_root(doc.part, "/footnotes")
    if root is not None:
        shared.footnotes = {n.get(f"{_W}id"): n for n in root.iterfind(f"{_W}footnote")}
    root, shared.endnotes_part = _related_root(doc.part, "/endnotes")
    if root is not None:
        shared.endnotes = {n.get(f"{_W}id"): n for n in root.iterfind(f"{_W}endnote")}
    root, shared.comments_part = _related_root(doc.part, "/comments")
    if root is not None:
        shared.comments = {
            c.get(f"{_W}id"): (c.get(f"{_W}author") or "", c) for c in root.iterfind(f"{_W}comment")
        }
    return shared


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------


def _lazy_image(part, rid: str | None, *, index: int, ref: str) -> PageImage | None:  # type: ignore[no-untyped-def]
    """Lazy image of the picture whose relationship id is *rid*, or ``None`` if not embedded.

    The loader returns the part's blob, already in memory with the opened
    document: no copy and no base64 until the image is described.
    """
    image_part = part.related_parts.get(rid) if rid else None
    if image_part is None or not hasattr(image_part, "blob"):
        return None
    return PageImage.with_loader(
        lambda image_part=image_part: image_part.blob,
        index=index,
        ref=ref,
        media_type=getattr(image_part, "content_type", None) or "image/png",
    )


def _graphic_events(element) -> Iterator[tuple[str, Any, str]]:  # type: ignore[no-untyped-def]
    """Pictures and text boxes of a drawing, in document order.

    Yields ``("image", rid, alt)`` and ``("textbox", txbxContent, "")``. The
    contents of a text box are not entered (the box is walked as a whole) and
    ``mc:Fallback`` is skipped (it repeats the ``mc:Choice``).
    """
    tag = element.tag
    if not isinstance(tag, str):
        return
    if tag == f"{_W}txbxContent":
        yield ("textbox", element, "")
        return
    if tag == f"{_MC}Fallback":
        return
    if tag == f"{_A}blip":
        pic = element.getparent().getparent() if element.getparent() is not None else None
        props = pic.find(f"{_PIC}nvPicPr/{_PIC}cNvPr") if pic is not None else None
        alt = (props.get("descr") if props is not None else None) or ""
        yield ("image", element.get(f"{_R}embed"), alt)
        return
    if tag == f"{_V}imagedata":
        parent = element.getparent()
        alt = (parent.get("alt") if parent is not None else None) or element.get(f"{_O}title") or ""
        yield ("image", element.get(f"{_R}id") or element.get(f"{_O}relid"), alt)
        return
    for child in element:
        yield from _graphic_events(child)


# ---------------------------------------------------------------------------
# Walker
# ---------------------------------------------------------------------------


@dataclass
class _Field:
    phase: str = "instr"  # "instr" while the code is read, "result" after the separator
    instr: list[str] = field(default_factory=list)
    emitted_at: int = 0
    out: list | None = None
    out_index: int = 0

    @property
    def code(self) -> str:
        return " ".join("".join(self.instr).split())

    @property
    def is_page_field(self) -> bool:
        code = self.code
        return bool(code) and code.split()[0].upper() in _PAGE_FIELDS


class _Walker:
    """Recursive reader of the XML of one story (body, header, footnote...).

    ``images`` and ``notes`` are the lists the story fills while it is walked:
    the lazy pictures and the footnote definitions of the element being built.
    """

    def __init__(
        self,
        shared: _Shared,
        part,  # type: ignore[no-untyped-def]
        *,
        lazy_images: bool,
        images: list[PageImage],
        notes: list[str],
    ) -> None:
        self.s = shared
        self.part = part
        self.lazy_images = lazy_images
        self.images = images
        self.notes = notes
        self.split_breaks = False
        self._fields: list[_Field] = []
        self._emitted = 0
        self._generic_depth = 0

    # -- helpers ---------------------------------------------------------

    def _child(self) -> _Walker:
        """Walker for a story nested in this one (text box); shares the output lists."""
        return _Walker(
            self.s, self.part, lazy_images=self.lazy_images, images=self.images, notes=self.notes
        )

    def _isolated(self, part) -> _Walker:  # type: ignore[no-untyped-def]
        """Walker for a separate story (footnote, comment): its images and notes are not kept."""
        return _Walker(self.s, part, lazy_images=False, images=[], notes=[])

    def _suppressed(self) -> bool:
        return any(f.phase == "instr" or (f.is_page_field) for f in self._fields)

    def _emit(self, out: list, flags: _Flags, text: str) -> None:
        if text and not self._suppressed():
            out.append((flags[0], flags[1], text))
            self._emitted += len(text)

    def _generic(self, element, flags: _Flags, out: list) -> None:  # type: ignore[no-untyped-def]
        """Generic branch: walk an element with text no rule covers, and count it.

        Only the outermost element is counted: what it holds is walked as part of it.
        """
        if self._generic_depth == 0:
            self.s.unknown_elements += 1
            logger.debug("DOCX: element with text walked by the generic branch: %s", element.tag)
        self._generic_depth += 1
        try:
            self._inline_children(element, flags, out)
        finally:
            self._generic_depth -= 1

    # -- inline content --------------------------------------------------

    def _inline_children(self, parent, flags: _Flags, out: list) -> None:  # type: ignore[no-untyped-def]
        for child in parent:
            self._inline_node(child, flags, out)

    def _inline_node(self, node, flags: _Flags, out: list) -> None:  # type: ignore[no-untyped-def]
        tag = node.tag
        if not isinstance(tag, str):
            return  # comment or processing instruction
        if tag.startswith(_W):
            name = tag[len(_W) :]
            if name == "r":
                self._run(node, flags, out)
            elif name in _TRANSPARENT_INLINE:
                self._inline_children(node, flags, out)
            elif name == "sdt":
                content = node.find(f"{_W}sdtContent")
                if content is not None:
                    self._inline_children(content, flags, out)
            elif name in _DELETED:
                self._inline_children(node, (True, flags[1]), out)
            elif name == "hyperlink":
                self._hyperlink(node, flags, out)
            elif name == "fldSimple":
                self._simple_field(node, flags, out)
            elif name == "commentRangeEnd":
                self._comment(node.get(f"{_W}id"), flags, out)
            elif name in _IGNORED:
                return
            elif _has_text(node):
                self._generic(node, flags, out)
        elif tag == f"{_M}oMathPara":
            self._emit(out, flags, " ".join(self._math(m) for m in node.iter(f"{_M}oMath")))
        elif tag == f"{_M}oMath":
            self._emit(out, flags, self._math(node))
        elif tag == f"{_MC}AlternateContent":
            for child in self._alternate(node):
                self._inline_node(child, flags, out)
        # Elements of other namespaces carry no w:t text of their own.

    @staticmethod
    def _alternate(node):  # type: ignore[no-untyped-def]
        """Children of the branch of an ``mc:AlternateContent`` that is read: Choice, else Fallback."""
        branch = node.find(f"{_MC}Choice")
        if branch is None:
            branch = node.find(f"{_MC}Fallback")
        return list(branch) if branch is not None else []

    @staticmethod
    def _math(node) -> str:  # type: ignore[no-untyped-def]
        return "".join(t.text or "" for t in node.iter(f"{_M}t"))

    def _run(self, run, flags: _Flags, out: list) -> None:  # type: ignore[no-untyped-def]
        properties = run.find(f"{_W}rPr")
        if properties is not None and _flag_on(properties.find(f"{_W}vanish")):
            flags = (flags[0], True)
        for child in run:
            self._run_child(child, flags, out)

    def _run_child(self, child, flags: _Flags, out: list) -> None:  # type: ignore[no-untyped-def]
        tag = child.tag
        if not isinstance(tag, str):
            return
        if tag == f"{_MC}AlternateContent":
            for inner in self._alternate(child):
                self._run_child(inner, flags, out)
            return
        if not tag.startswith(_W):
            return
        name = tag[len(_W) :]
        if name in ("t", "delText"):
            self._emit(out, flags, child.text or "")
        elif name in ("tab", "ptab"):
            self._emit(out, flags, "\t")
        elif name == "br":
            if child.get(f"{_W}type") == "page":
                if self.split_breaks:
                    out.append(_Break(len(self.notes)))
            else:
                self._emit(out, flags, "\n")
        elif name == "cr":
            self._emit(out, flags, "\n")
        elif name == "noBreakHyphen":
            self._emit(out, flags, "-")
        elif name == "sym":
            code = child.get(f"{_W}char")
            try:
                self._emit(out, flags, chr(int(code, 16)) if code else "")
            except ValueError:
                logger.debug("DOCX: w:sym with a non-hex char %r", code)
        elif name == "fldChar":
            self._field_char(child, out)
        elif name == "instrText":
            if self._fields and self._fields[-1].phase == "instr":
                self._fields[-1].instr.append(child.text or "")
        elif name == "footnoteReference":
            self._note(child, self.s.footnotes, self.s.footnotes_part, flags, out)
        elif name == "endnoteReference":
            self._note(child, self.s.endnotes, self.s.endnotes_part, flags, out)
        elif name == "commentReference":
            self._comment(child.get(f"{_W}id"), flags, out)
        elif name in ("drawing", "pict", "object"):
            self._graphic(child, flags, out)
        elif name in _IGNORED:
            return
        elif _has_text(child):
            self._generic(child, flags, out)

    # -- fields ----------------------------------------------------------

    def _field_char(self, element, out: list) -> None:  # type: ignore[no-untyped-def]
        kind = element.get(f"{_W}fldCharType")
        if kind == "begin":
            self._fields.append(_Field())
        elif kind == "separate" and self._fields:
            current = self._fields[-1]
            current.phase = "result"
            current.emitted_at = self._emitted
            current.out = out
            current.out_index = len(out)
        elif kind == "end" and self._fields:
            current = self._fields.pop()
            self._close_field(current, out)

    def _close_field(self, current: _Field, out: list) -> None:
        code = current.code
        if not code:
            return
        if current.is_page_field:
            self._emit(out, _PLAIN, "{" + code.split()[0].upper() + "}")
            return
        if current.phase == "instr" or self._emitted == current.emitted_at:
            self._emit(out, _PLAIN, "{" + code + "}")
            return
        match = _HYPERLINK_FIELD.match(code)
        if match and current.out is out and not self._suppressed():
            url = (match.group(1) or "") + (f"#{match.group(2)}" if match.group(2) else "")
            shown = out[current.out_index :]
            text = _render(shown).strip()
            if url and text:
                del out[current.out_index :]
                out.append((False, False, f"[{text}]({_link_target(url)})"))

    def _simple_field(self, node, flags: _Flags, out: list) -> None:  # type: ignore[no-untyped-def]
        code = " ".join((node.get(f"{_W}instr") or "").split())
        if code and code.split()[0].upper() in _PAGE_FIELDS:
            self._emit(out, flags, "{" + code.split()[0].upper() + "}")
            return
        before = self._emitted
        self._inline_children(node, flags, out)
        if code and self._emitted == before:
            self._emit(out, flags, "{" + code + "}")

    # -- links, notes, comments -----------------------------------------

    def _hyperlink(self, node, flags: _Flags, out: list) -> None:  # type: ignore[no-untyped-def]
        inner: list[Any] = []
        self._inline_children(node, _PLAIN, inner)
        text = _render(inner).strip()
        target = ""
        rid = node.get(f"{_R}id")
        if rid:
            rel = self.part.rels.get(rid)
            target = rel.target_ref if rel is not None else ""
        anchor = node.get(f"{_W}anchor")
        if anchor:
            target = f"{target}#{anchor}"
        if not target:
            self._emit(out, flags, text)
        elif text:
            self._emit(out, flags, f"[{text}]({_link_target(target)})")

    def _note(self, reference, notes: dict, part, flags: _Flags, out: list) -> None:  # type: ignore[no-untyped-def]
        self.s.note_counter += 1
        label = self.s.note_counter
        self._emit(out, flags, footnote_ref(label))
        source = notes.get(reference.get(f"{_W}id"))
        if source is None or self._suppressed():
            return
        texts = self._isolated(part).block_texts(source)
        text = "\n".join(texts).replace("\n", "\n    ")
        self.notes.append(footnote_definition(label, text))

    def _comment(self, comment_id: str | None, flags: _Flags, out: list) -> None:
        if comment_id is None or comment_id in self.s.comments_done:
            return
        entry = self.s.comments.get(comment_id)
        if entry is None:
            return
        author, element = entry
        self.s.comments_done.add(comment_id)
        texts = self._isolated(self.s.comments_part).block_texts(element)
        text = " ".join(" ".join(texts).split())
        attrs = {"author": author} if author else {}
        self._emit(out, flags, wrap_tag(TAG_COMMENT, text, **attrs))

    # -- drawings --------------------------------------------------------

    def _graphic(self, element, flags: _Flags, out: list) -> None:  # type: ignore[no-untyped-def]
        doc_props = element.find(f".//{_WP}docPr")
        default_alt = ""
        if doc_props is not None:
            default_alt = doc_props.get("descr") or doc_props.get("title") or ""
        for kind, payload, alt in _graphic_events(element):
            if kind == "textbox":
                texts = self._child().block_texts(payload)
                body = "\n".join(texts)
                if body:
                    self._emit(out, flags, wrap_tag(TAG_TEXTBOX, body))
            else:
                self._image(payload, alt or default_alt, flags, out)

    def _image(self, rid: str | None, alt: str, flags: _Flags, out: list) -> None:
        if self._suppressed():
            return
        index = self.s.image_counter
        self.s.image_counter += 1
        if self.lazy_images:
            image = _lazy_image(self.part, rid, index=len(self.images), ref=f"docx-img-{index}")
            if image is not None:
                self.images.append(image)
                return
        self._emit(out, flags, image_tag(index, alt))

    # -- blocks ----------------------------------------------------------

    def blocks(self, container, *, top: bool = False) -> Iterator[tuple[str, Any]]:  # type: ignore[no-untyped-def]
        """Paragraphs and tables of a container, through the transparent wrappers.

        Yields ``("p", el)``, ``("tbl", el)``, ``("unknown", el)`` (an element
        with text that no rule covers) and, only when *top*, ``("sectPr", el)``.
        """
        for child in container:
            tag = child.tag
            if not isinstance(tag, str):
                continue
            if tag == f"{_MC}AlternateContent":
                branch = self._alternate(child)
                holder = _Group(branch)
                yield from self.blocks(holder, top=top)
                continue
            if not tag.startswith(_W):
                continue
            name = tag[len(_W) :]
            if name == "p":
                yield ("p", child)
            elif name == "tbl":
                yield ("tbl", child)
            elif name == "sdt":
                content = child.find(f"{_W}sdtContent")
                if content is not None:
                    yield from self.blocks(content, top=top)
            elif name in _TRANSPARENT_BLOCK:
                yield from self.blocks(child, top=top)
            elif name == "sectPr":
                if top:
                    yield ("sectPr", child)
            elif name in _IGNORED:
                continue
            elif _has_text(child):
                self.s.unknown_elements += 1
                logger.debug("DOCX: block element with text and no rule: %s", tag)
                yield ("unknown", child)

    def block_texts(self, container) -> list[str]:  # type: ignore[no-untyped-def]
        """Text of each paragraph and table of a container (no headings; GFM tables)."""
        texts: list[str] = []
        for kind, element in self.blocks(container):
            if kind == "p":
                text = self.paragraph(element, split=False, heading=False)[0][0]
            elif kind == "tbl":
                text = self.table_gfm(element)
            else:
                text = self.unknown_text(element)
            if text:
                texts.append(text)
        return texts

    def unknown_text(self, element) -> str:  # type: ignore[no-untyped-def]
        segments: list[Any] = []
        self._generic_depth += 1  # already counted by blocks()
        try:
            self._inline_children(element, _PLAIN, segments)
        finally:
            self._generic_depth -= 1
        return _render(segments).strip()

    def paragraph(
        self, element, *, split: bool, heading: bool
    ) -> tuple[list[str], list[list[str]]]:  # type: ignore[no-untyped-def]
        """Markdown of a paragraph, split at its explicit page breaks.

        Returns ``(texts, notes)``: one text per page piece and, aligned with
        it, the footnote definitions whose reference is in that piece. With
        *split* the definitions are taken out of ``self.notes``; otherwise
        (cells, text boxes) they stay there for the enclosing block.
        """
        label = self.s.numbering.label(element)
        properties = element.find(f"{_W}pPr")
        style_id = None
        if properties is not None:
            style = properties.find(f"{_W}pStyle")
            style_id = style.get(f"{_W}val") if style is not None else None
        level = _heading_level(self.s.styles.name(style_id)) if heading else None

        notes_before = len(self.notes)
        previous, self.split_breaks = self.split_breaks, split
        segments: list[Any] = []
        try:
            self._inline_children(element, _PLAIN, segments)
        finally:
            self.split_breaks = previous

        pieces: list[list[Any]] = [[]]
        cuts: list[int] = []
        for seg in segments:
            if isinstance(seg, _Break):
                pieces.append([])
                cuts.append(seg.notes_seen)
            else:
                pieces[-1].append(seg)
        new_notes = self.notes[notes_before:]
        bounds = [0, *[max(0, cut - notes_before) for cut in cuts], len(new_notes)]
        groups = [new_notes[bounds[i] : bounds[i + 1]] for i in range(len(pieces))]
        if split:
            del self.notes[notes_before:]

        texts = [_render(piece).strip() for piece in pieces]
        for position, text in enumerate(texts):
            if not text:
                continue
            texts[position] = _decorate(text, label, level)
            break
        return texts, groups

    # -- tables ----------------------------------------------------------

    @staticmethod
    def _descend(parent, name: str) -> Iterator[Any]:  # type: ignore[no-untyped-def]
        """Children *name* of *parent*, also through ``w:sdt`` and other wrappers."""
        for child in parent:
            tag = child.tag
            if not isinstance(tag, str) or not tag.startswith(_W):
                continue
            local = tag[len(_W) :]
            if local == name:
                yield child
            elif local == "sdt":
                content = child.find(f"{_W}sdtContent")
                if content is not None:
                    yield from _Walker._descend(content, name)
            elif local in _TRANSPARENT_BLOCK:
                yield from _Walker._descend(child, name)

    def _cell_text(self, cell) -> str:  # type: ignore[no-untyped-def]
        parts: list[str] = []
        for kind, element in self.blocks(cell):
            if kind == "p":
                text = self.paragraph(element, split=False, heading=False)[0][0]
                text = text.replace("\n", "<br>")
            elif kind == "tbl":
                text = self.table_html(element)
            else:
                text = self.unknown_text(element).replace("\n", "<br>")
            if text:
                parts.append(text)
        return "<br>".join(parts)

    def _table_rows(self, table) -> list[tuple[int, list[tuple[str, int]]]]:  # type: ignore[no-untyped-def]
        """Rows as ``(columns skipped before the first cell, [(text, grid span)])``."""
        rows = []
        for row in self._descend(table, "tr"):
            skipped = 0
            properties = row.find(f"{_W}trPr")
            if properties is not None:
                before = properties.find(f"{_W}gridBefore")
                skipped = _to_int(before.get(f"{_W}val")) if before is not None else 0
            cells = []
            for cell in self._descend(row, "tc"):
                span = 1
                cell_props = cell.find(f"{_W}tcPr")
                if cell_props is not None:
                    grid_span = cell_props.find(f"{_W}gridSpan")
                    if grid_span is not None:
                        span = max(1, _to_int(grid_span.get(f"{_W}val")))
                cells.append((self._cell_text(cell), span))
            rows.append((skipped, cells))
        return rows

    def table_gfm(self, table) -> str:  # type: ignore[no-untyped-def]
        """GFM table. Merged cells appear once; the cells they cover are empty."""
        grid: list[list[str]] = []
        for skipped, cells in self._table_rows(table):
            line = [""] * skipped
            for text, span in cells:
                line.append(_escape_cell(text))
                line.extend([""] * (span - 1))
            grid.append(line)
        if not grid:
            return ""
        columns = max(len(line) for line in grid)
        if columns == 0:
            return ""
        padded = [line + [""] * (columns - len(line)) for line in grid]
        lines = ["| " + " | ".join(padded[0]) + " |"]
        lines.append("| " + " | ".join("---" for _ in range(columns)) + " |")
        lines.extend("| " + " | ".join(line) + " |" for line in padded[1:])
        return "\n".join(lines)

    def table_html(self, table) -> str:  # type: ignore[no-untyped-def]
        """HTML table, for a table inside a cell (GFM has no nested tables)."""
        rows = []
        for skipped, cells in self._table_rows(table):
            tds = ["<td></td>"] * skipped
            for text, span in cells:
                attr = f' colspan="{span}"' if span > 1 else ""
                tds.append(f"<td{attr}>{text}</td>")
            rows.append("<tr>" + "".join(tds) + "</tr>")
        return "<table>" + "".join(rows) + "</table>" if rows else ""


class _Group:
    """Iterable of elements that stands in for an ``mc:Choice`` as a container."""

    def __init__(self, children: list) -> None:
        self._children = children

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self._children)


def _to_int(value: str | None) -> int:
    try:
        return int(value) if value is not None else 0
    except ValueError:
        return 0


def _link_target(url: str) -> str:
    return url.replace(" ", "%20").replace(")", "%29")


def _decorate(text: str, label: str | None, level: int | None) -> str:
    """Put the heading marks and the automatic number in front of the paragraph text."""
    prefix = ""
    if label == BULLET_LABEL and level is None:
        return f"{BULLET_LABEL} {text}"
    if label:
        prefix = f"{label} "
    if level is not None:
        return f"{'#' * level} {prefix}{text}"
    return f"{prefix}{text}"


# ---------------------------------------------------------------------------
# Elements and pages
# ---------------------------------------------------------------------------


@dataclass
class _Element:
    """A block of the reading flow, ready to be placed in a page.

    ``chunks`` is the text of the block split at its explicit page breaks
    (one chunk when there are none); ``chunk_notes`` aligns with it.
    """

    chunks: list[str]
    chunk_notes: list[list[str]]
    images: list[PageImage] = field(default_factory=list)
    image_only: bool = False
    counted: bool = True


def _append_refs(chunks: list[str], images: list[PageImage]) -> bool:
    """Reference the lazy images after the last chunk. ``True`` if the block has only pictures."""
    if not images:
        return False
    refs = " ".join(f"![{i.ref}]({i.ref})" for i in images)
    image_only = not any(chunks)
    chunks[-1] = f"{chunks[-1]}\n\n{refs}" if chunks[-1] else refs
    return image_only


class _BodyReader:
    """Streams the elements of the body, with the headers and footers of the sections."""

    def __init__(self, doc, shared: _Shared) -> None:  # type: ignore[no-untyped-def]
        from docx.section import Section  # type: ignore[import-untyped]

        self.doc = doc
        self.shared = shared
        self.walker = _Walker(shared, doc.part, lazy_images=shared.with_images, images=[], notes=[])
        body = doc.element.body
        sect_prs = body.xpath("./w:sectPr | ./w:p/w:pPr/w:sectPr | ./w:sdt//w:p/w:pPr/w:sectPr")
        self.sections = [Section(sect_pr, doc.part) for sect_pr in sect_prs]
        self.body = body
        self.section_index = 0
        self.even_headers = bool(doc.settings.odd_and_even_pages_header_footer)
        self.last_written: dict[tuple[str, str], str] = {}

    def __iter__(self) -> Iterator[_Element]:
        yield from self._section_start()
        for kind, element in self.walker.blocks(self.body, top=True):
            if kind == "p":
                yield self._paragraph(element)
                if element.find(f"{_W}pPr/{_W}sectPr") is not None:
                    yield from self._section_end()
            elif kind == "tbl":
                text = self.walker.table_gfm(element)
                yield self._block([text])
            elif kind == "unknown":
                yield self._block([self.walker.unknown_text(element)])
            else:  # a body-level sectPr: explicit break, then the section changes
                yield _Element(chunks=["", ""], chunk_notes=[[], []], counted=False)
                yield from self._section_end()

    def _paragraph(self, element) -> _Element:  # type: ignore[no-untyped-def]
        texts, groups = self.walker.paragraph(element, split=True, heading=True)
        return self._finish(texts, groups)

    def _block(self, texts: list[str]) -> _Element:
        groups = [list(self.walker.notes)] + [[] for _ in texts[1:]]
        self.walker.notes.clear()
        return self._finish(texts, groups)

    def _finish(self, texts: list[str], groups: list[list[str]]) -> _Element:
        images = self.walker.images
        self.walker.images = []
        image_only = _append_refs(texts, images)
        return _Element(chunks=texts, chunk_notes=groups, images=images, image_only=image_only)

    # -- sections --------------------------------------------------------

    def _section_start(self) -> Iterator[_Element]:
        if self.section_index < len(self.sections):
            yield from self._header_footer(self.sections[self.section_index], "header")

    def _section_end(self) -> Iterator[_Element]:
        if self.section_index < len(self.sections):
            yield from self._header_footer(self.sections[self.section_index], "footer")
        self.section_index += 1
        yield from self._section_start()

    def _header_footer(self, section, kind: str) -> Iterator[_Element]:  # type: ignore[no-untyped-def]
        header = kind == "header"
        tag = TAG_PAGE_HEADER if header else TAG_PAGE_FOOTER
        for variant, attribute in _HEADER_VARIANTS if header else _FOOTER_VARIANTS:
            if variant == "first" and not section.different_first_page_header_footer:
                continue
            if variant == "even" and not self.even_headers:
                continue
            story = getattr(section, attribute)
            if story.is_linked_to_previous:
                continue
            images: list[PageImage] = []
            walker = _Walker(
                self.shared,
                story.part,
                lazy_images=self.shared.with_images,
                images=images,
                notes=[],
            )
            text = "\n\n".join(walker.block_texts(story.part.element))
            if not _PAGE_FIELD_TOKEN.sub("", text).strip():
                continue
            if self.last_written.get((kind, variant)) == text:
                continue
            self.last_written[(kind, variant)] = text
            chunks = [text]
            _append_refs(chunks, images)
            attrs = {"variant": variant} if variant else {}
            labelled = wrap_tag(tag, f"\n{chunks[0]}\n", **attrs)
            yield _Element(chunks=[labelled], chunk_notes=[[]], images=images, counted=False)


# ---------------------------------------------------------------------------
# Converter
# ---------------------------------------------------------------------------


class DocxConverter(BaseConverter):
    """Convert ``.docx`` files to a paginated Markdown document.

    Uses ``python-docx`` to open the package and ``lxml`` to walk the XML in
    reading order (see the module docstring for what is written and how).

    Pagination: a page is flushed at each explicit page break and at each
    body-level ``w:sectPr``; a page also closes after ``_PARAGRAPHS_PER_PAGE``
    paragraphs or tables with text.
    """

    supported_extensions: frozenset[str] = frozenset({"docx"})

    def convert(self, source: Path) -> IntermediateDocument:
        """Convert a DOCX file to the intermediate format.

        Args:
            source: Path to the ``.docx`` file.

        Returns:
            Multi-page document. ``losses`` holds ``docx_unknown_elements`` (text
            elements written by the generic branch) and
            ``docx_numbering_unresolved`` when they are not zero.

        Raises:
            ConversionError: If ``python-docx`` is not installed or the file cannot be parsed.
            FileNotFoundError: If *source* does not exist.
        """
        try:
            import docx  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ConversionError(
                "python-docx is required for DOCX conversion. Install it with: uv add python-docx"
            ) from exc

        if not source.exists():
            raise FileNotFoundError(f"File not found: {source}")

        try:
            doc = docx.Document(str(source))
        except Exception as exc:
            raise ConversionError(f"Cannot open DOCX file {source}: {exc}") from exc

        try:
            from scinr.newton.config import embedded_images_enabled

            shared = _build_shared(doc, embedded_images_enabled())
            pages = self._paginate(_BodyReader(doc, shared))
        except ConversionError:
            raise
        except Exception as exc:
            raise ConversionError(f"Failed to convert DOCX {source}: {exc}") from exc

        losses = {
            key: count
            for key, count in (
                (LOSS_UNKNOWN_ELEMENTS, shared.unknown_elements),
                (LOSS_NUMBERING_UNRESOLVED, shared.numbering.unresolved),
            )
            if count
        }
        if losses:
            logger.warning("DOCX %s: %s", source.name, losses)
        logger.info("DOCX %s: %d page(s) produced.", source.name, len(pages))
        return IntermediateDocument(pages=pages, losses=losses or None)

    def _paginate(self, elements: Iterator[_Element] | _BodyReader) -> list:
        pages: list = []
        parts: list[str] = []
        notes: list[str] = []
        page_images: list[PageImage] = []
        counted = 0  # parts that count for pagination

        def flush_page() -> None:
            nonlocal counted
            if not parts:
                return
            markdown = "\n\n".join(parts)
            if notes:
                markdown = f"{markdown}\n\n" + "\n".join(notes)
            # Image indexes restart at 0 on every page.
            for position, image in enumerate(page_images):
                image.index = position
            pages.append(
                self._make_page(index=len(pages), markdown=markdown, images=list(page_images))
            )
            parts.clear()
            notes.clear()
            page_images.clear()
            counted = 0

        for element in elements:
            last = len(element.chunks) - 1
            for position, chunk in enumerate(element.chunks):
                if position:
                    flush_page()
                if not chunk:
                    continue
                parts.append(chunk)
                notes.extend(element.chunk_notes[position])
                if position == last:
                    page_images.extend(element.images)
                if element.counted and not (element.image_only and position == last):
                    counted += 1
                if counted >= _PARAGRAPHS_PER_PAGE:
                    flush_page()
        flush_page()

        if not pages:
            pages.append(self._make_page(index=0, markdown=""))
        return pages


__all__ = ["DocxConverter", "LOSS_NUMBERING_UNRESOLVED", "LOSS_UNKNOWN_ELEMENTS"]
