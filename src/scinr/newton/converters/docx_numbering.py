"""
converters/docx_numbering.py — automatic numbering of DOCX paragraphs.

Word does not store the number of a list item or of a numbered heading in the
text: it is computed from ``numbering.xml`` (``w:num`` → ``w:abstractNum`` →
``w:lvl``) and from the ``w:numPr`` of the paragraph or of its style. The
prompt of the structure stage uses the section numbers (``2.1``) for the
hierarchy, so the converter writes them back in front of the paragraph.

:class:`StyleIndex` reads ``styles.xml`` (names, inheritance, numbering of a
style). :class:`NumberingResolver` keeps the counters in document order:
call :meth:`NumberingResolver.label` once per paragraph, in reading order.

Covered: ``w:start``, ``w:numFmt`` (decimal, decimalZero, letters, roman
numerals, bullet, none), ``w:lvlText`` (``%1.%2.``), ``w:lvlRestart``,
``w:isLgl``, ``w:lvlOverride`` (``w:startOverride`` and ``w:lvl``), numbering
taken from the paragraph style (with ``w:basedOn`` inheritance and levels bound
with ``w:pStyle``) and ``w:numStyleLink``. What cannot be resolved (missing
``w:num``/``w:abstractNum``/``w:lvl``) is counted in
:attr:`NumberingResolver.unresolved` and the paragraph gets no number. A
number format without a Latin equivalent (``japaneseCounting``...) is also
counted, and the number is written in decimal.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

BULLET_LABEL = "-"
_LEVELS = 9
_LINK_DEPTH = 4
_PLACEHOLDER = re.compile(r"%(\d)")

_ROMAN = (
    (1000, "m"),
    (900, "cm"),
    (500, "d"),
    (400, "cd"),
    (100, "c"),
    (90, "xc"),
    (50, "l"),
    (40, "xl"),
    (10, "x"),
    (9, "ix"),
    (5, "v"),
    (4, "iv"),
    (1, "i"),
)


def _w(name: str) -> str:
    return f"{{{W_NS}}}{name}"


def _val(element) -> str | None:  # type: ignore[no-untyped-def]
    return None if element is None else element.get(_w("val"))


def _int(value: str | None) -> int | None:
    try:
        return None if value is None else int(value)
    except ValueError:
        return None


@dataclass
class _Style:
    name: str = ""
    based_on: str | None = None
    num_id: str | None = None
    ilvl: int | None = None


class StyleIndex:
    """Paragraph styles of ``styles.xml``: names and numbering, with inheritance."""

    def __init__(self, styles_root) -> None:  # type: ignore[no-untyped-def]
        self._styles: dict[str, _Style] = {}
        self.default_paragraph_style: str | None = None
        if styles_root is None:
            return
        for style in styles_root.iterfind(_w("style")):
            if style.get(_w("type")) != "paragraph":
                continue
            style_id = style.get(_w("styleId"))
            if style_id is None:
                continue
            ppr = style.find(_w("pPr"))
            num_pr = ppr.find(_w("numPr")) if ppr is not None else None
            self._styles[style_id] = _Style(
                name=_val(style.find(_w("name"))) or "",
                based_on=_val(style.find(_w("basedOn"))),
                num_id=_val(num_pr.find(_w("numId"))) if num_pr is not None else None,
                ilvl=_int(_val(num_pr.find(_w("ilvl")))) if num_pr is not None else None,
            )
            if style.get(_w("default")) in ("1", "true", "on"):
                self.default_paragraph_style = style_id

    def name(self, style_id: str | None) -> str:
        """Style name (``heading 1``); empty when the style is unknown."""
        style = self._styles.get(style_id or self.default_paragraph_style or "")
        return style.name if style else ""

    def numbering(self, style_id: str | None) -> tuple[str | None, int | None]:
        """``(numId, ilvl)`` of a style, looking through ``w:basedOn``."""
        current = style_id or self.default_paragraph_style
        num_id: str | None = None
        ilvl: int | None = None
        seen: set[str] = set()
        while current and current not in seen:
            seen.add(current)
            style = self._styles.get(current)
            if style is None:
                break
            if num_id is None and style.num_id is not None:
                num_id = style.num_id
            if ilvl is None and style.ilvl is not None:
                ilvl = style.ilvl
            current = style.based_on
        return num_id, ilvl


@dataclass
class _Level:
    start: int = 1
    fmt: str = "decimal"
    text: str = ""
    restart: int | None = None
    is_legal: bool = False
    style_id: str | None = None


@dataclass
class _List:
    """One resolved ``w:num``: its level definitions and the key of its counters."""

    levels: dict[int, _Level] = field(default_factory=dict)
    state_key: str = ""


def _parse_level(lvl) -> _Level:  # type: ignore[no-untyped-def]
    start = _int(_val(lvl.find(_w("start"))))
    is_legal = lvl.find(_w("isLgl"))
    return _Level(
        start=1 if start is None else start,
        fmt=_val(lvl.find(_w("numFmt"))) or "decimal",
        text=_val(lvl.find(_w("lvlText"))) or "",
        restart=_int(_val(lvl.find(_w("lvlRestart")))),
        is_legal=is_legal is not None and is_legal.get(_w("val")) not in ("0", "false", "off"),
        style_id=_val(lvl.find(_w("pStyle"))),
    )


def _letters(value: int) -> str:
    """Word letter sequence: a..z, aa, bb, cc, ... (the letter repeats)."""
    if value < 1:
        return str(value)
    return chr(ord("a") + (value - 1) % 26) * ((value - 1) // 26 + 1)


def _roman(value: int) -> str:
    if value < 1:
        return str(value)
    out = []
    for number, symbol in _ROMAN:
        while value >= number:
            out.append(symbol)
            value -= number
    return "".join(out)


class NumberingResolver:
    """Counters of the lists of a document, in reading order."""

    def __init__(self, numbering_root, styles: StyleIndex) -> None:  # type: ignore[no-untyped-def]
        self._styles = styles
        self._abstracts: dict[str, object] = {}
        self._nums: dict[str, object] = {}
        self._lists: dict[str, _List | None] = {}
        self._counters: dict[str, list[int | None]] = {}
        self.unresolved = 0
        if numbering_root is not None:
            for abstract in numbering_root.iterfind(_w("abstractNum")):
                key = abstract.get(_w("abstractNumId"))
                if key is not None:
                    self._abstracts[key] = abstract
            for num in numbering_root.iterfind(_w("num")):
                key = num.get(_w("numId"))
                if key is not None:
                    self._nums[key] = num

    # -- public ----------------------------------------------------------

    def label(self, paragraph) -> str | None:  # type: ignore[no-untyped-def]
        """Advance the counters for *paragraph* and return its number.

        ``None``: the paragraph is not numbered (or could not be resolved, and
        :attr:`unresolved` grew). ``""``: numbered without a visible number
        (``numFmt`` none). ``"-"``: bullet.
        """
        ppr = paragraph.find(_w("pPr"))
        style_id = _val(ppr.find(_w("pStyle"))) if ppr is not None else None
        num_pr = ppr.find(_w("numPr")) if ppr is not None else None
        direct_num = _val(num_pr.find(_w("numId"))) if num_pr is not None else None
        direct_lvl = _int(_val(num_pr.find(_w("ilvl")))) if num_pr is not None else None
        style_num, style_lvl = self._styles.numbering(style_id)

        num_id = direct_num if direct_num is not None else style_num
        if num_id is None or num_id == "0":
            return None
        resolved = self._list(num_id)
        if resolved is None:
            self._unresolved(f"numId {num_id} has no usable definition")
            return None

        ilvl = direct_lvl if direct_lvl is not None else style_lvl
        if ilvl is None:
            effective_style = style_id or self._styles.default_paragraph_style
            ilvl = next(
                (n for n, lvl in resolved.levels.items() if lvl.style_id == effective_style),
                0,
            )
        if ilvl not in resolved.levels:
            self._unresolved(f"numId {num_id} has no level {ilvl}")
            return None
        return self._advance(resolved, ilvl)

    # -- internals -------------------------------------------------------

    def _unresolved(self, reason: str) -> None:
        self.unresolved += 1
        logger.debug("DOCX numbering not resolved: %s", reason)

    def _list(self, num_id: str, depth: int = 0) -> _List | None:
        if num_id in self._lists:
            return self._lists[num_id]
        resolved = self._build_list(num_id, depth)
        self._lists[num_id] = resolved
        return resolved

    def _build_list(self, num_id: str, depth: int) -> _List | None:
        num = self._nums.get(num_id)
        if num is None or depth > _LINK_DEPTH:
            return None
        abstract_id = _val(num.find(_w("abstractNumId")))  # type: ignore[attr-defined]
        abstract = self._abstracts.get(abstract_id or "")
        if abstract is None:
            return None
        lvls = list(abstract.iterfind(_w("lvl")))  # type: ignore[attr-defined]
        if not lvls:
            # A list defined by a style: follow the style to the real w:num.
            link = _val(abstract.find(_w("numStyleLink")))  # type: ignore[attr-defined]
            if link is None:
                return None
            linked_num, _ = self._styles.numbering(link)
            if linked_num is None or linked_num == num_id:
                return None
            return self._list(linked_num, depth + 1)

        levels: dict[int, _Level] = {}
        for lvl in lvls:
            ilvl = _int(lvl.get(_w("ilvl")))
            if ilvl is not None:
                levels[ilvl] = _parse_level(lvl)

        has_override = False
        for override in num.iterfind(_w("lvlOverride")):  # type: ignore[attr-defined]
            ilvl = _int(override.get(_w("ilvl")))
            if ilvl is None:
                continue
            has_override = True
            replacement = override.find(_w("lvl"))
            if replacement is not None:
                levels[ilvl] = _parse_level(replacement)
            start = _int(_val(override.find(_w("startOverride"))))
            if start is not None and ilvl in levels:
                levels[ilvl].start = start
        # Lists that share an abstractNum share their counters, unless this
        # one restarts a level on its own.
        state_key = f"num:{num_id}" if has_override else f"abstract:{abstract_id}"
        return _List(levels=levels, state_key=state_key)

    def _advance(self, resolved: _List, ilvl: int) -> str | None:
        counters = self._counters.setdefault(resolved.state_key, [None] * _LEVELS)
        levels = resolved.levels
        for deeper in range(ilvl + 1, _LEVELS):
            definition = levels.get(deeper)
            threshold = (
                definition.restart if definition and definition.restart is not None else deeper
            )
            if ilvl + 1 <= threshold:
                counters[deeper] = None
        current = levels[ilvl]
        counters[ilvl] = current.start if counters[ilvl] is None else counters[ilvl] + 1  # type: ignore[operator]

        if current.fmt == "bullet":
            return BULLET_LABEL
        if current.fmt == "none":
            return ""

        failed = False

        def render(match: re.Match[str]) -> str:
            nonlocal failed
            level = int(match.group(1)) - 1
            definition = levels.get(level)
            if definition is None:
                failed = True
                return ""
            value = counters[level] if counters[level] is not None else definition.start
            fmt = "decimal" if current.is_legal else definition.fmt
            text = self._format(value, fmt)  # type: ignore[arg-type]
            if text is None:
                failed = True
                return str(value)
            return text

        label = _PLACEHOLDER.sub(render, current.text or f"%{ilvl + 1}.")
        if failed:
            self._unresolved(f"number format of level {ilvl} is not supported")
        return label.strip()

    @staticmethod
    def _format(value: int, fmt: str) -> str | None:
        if fmt == "decimal":
            return str(value)
        if fmt == "decimalZero":
            return f"{value:02d}"
        if fmt == "lowerLetter":
            return _letters(value)
        if fmt == "upperLetter":
            return _letters(value).upper()
        if fmt == "lowerRoman":
            return _roman(value)
        if fmt == "upperRoman":
            return _roman(value).upper()
        if fmt in ("bullet", "none"):
            return ""
        return None
