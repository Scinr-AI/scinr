"""
Grammar of the ``type`` strings of a theme specification.

The strings are parsed by hand (recursive descent) and never evaluated. Supported:
``str``, ``int``, ``float``, ``bool``, ``date``, ``datetime``, a name (an enum or a model),
``list[T]``, ``T | None`` (or ``None | T``) and ``Literal["a", 1, True]``.
"""

import re
from dataclasses import dataclass

PRIMITIVES = ("str", "int", "float", "bool", "date", "datetime")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class Prim:
    name: str


@dataclass(frozen=True)
class Named:
    name: str


@dataclass(frozen=True)
class ListOf:
    item: "TypeExpr"


@dataclass(frozen=True)
class Optional_:
    inner: "TypeExpr"


@dataclass(frozen=True)
class LiteralOf:
    values: tuple[str | int | bool, ...]


TypeExpr = Prim | Named | ListOf | Optional_ | LiteralOf


class TypeSyntaxError(ValueError):
    """A type string that does not fit the grammar; ``position`` is the character index."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} (at position {position})")
        self.position = position


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0

    def _skip(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos].isspace():
            self.pos += 1

    def _peek(self) -> str:
        self._skip()
        return self.text[self.pos] if self.pos < len(self.text) else ""

    def _expect(self, char: str) -> None:
        if self._peek() != char:
            found = self._peek() or "end of text"
            raise TypeSyntaxError(f"Expected '{char}' but found {found!r}", self.pos)
        self.pos += 1

    def _ident(self) -> str:
        self._skip()
        match = _IDENT.match(self.text, self.pos)
        if not match:
            found = self.text[self.pos] if self.pos < len(self.text) else "end of text"
            raise TypeSyntaxError(f"Expected a type name but found {found!r}", self.pos)
        self.pos = match.end()
        return match.group()

    def parse(self) -> TypeExpr:
        expr = self._union()
        if self._peek():
            raise TypeSyntaxError(f"Unexpected {self._peek()!r}", self.pos)
        return expr

    def _union(self) -> TypeExpr:
        first = self._operand()
        if self._peek() != "|":
            if first is None:
                raise TypeSyntaxError("'None' is only valid in a union with a type", self.pos)
            return first
        self.pos += 1
        self._skip()
        second_start = self.pos
        second = self._operand()
        if self._peek() == "|":
            raise TypeSyntaxError("Only one '| None' is allowed in a union", self.pos)
        if (first is None) == (second is None):
            raise TypeSyntaxError(
                "A union must be a type and None; use one_of for a union of models", second_start
            )
        return Optional_(second if first is None else first)  # type: ignore[arg-type]

    def _operand(self) -> TypeExpr | None:
        """One operand of a union; ``None`` stands for the keyword ``None``."""
        name = self._ident()
        if name == "None":
            return None
        if name in PRIMITIVES:
            return Prim(name)
        if name == "list":
            self._expect("[")
            item = self._union()
            self._expect("]")
            return ListOf(item)
        if name == "Literal":
            self._expect("[")
            values = [self._literal_value()]
            while self._peek() == ",":
                self.pos += 1
                values.append(self._literal_value())
            self._expect("]")
            return LiteralOf(tuple(values))
        if self._peek() == "[":
            raise TypeSyntaxError(f"{name!r} does not take type parameters", self.pos)
        return Named(name)

    def _literal_value(self) -> str | int | bool:
        char = self._peek()
        if char in ('"', "'"):
            end = self.text.find(char, self.pos + 1)
            if end == -1:
                raise TypeSyntaxError("Unterminated string", self.pos)
            value = self.text[self.pos + 1 : end]
            self.pos = end + 1
            return value
        match = re.compile(r"-?\d+").match(self.text, self.pos)
        if match:
            self.pos = match.end()
            return int(match.group())
        for word, value in (("True", True), ("False", False)):
            if self.text.startswith(word, self.pos):
                after = self.pos + len(word)
                if not (
                    after < len(self.text)
                    and (self.text[after].isalnum() or self.text[after] == "_")
                ):
                    self.pos = after
                    return value
        found = char or "end of text"
        raise TypeSyntaxError(
            f"Expected a string, an integer, True or False but found {found!r}", self.pos
        )


def parse_type(text: str) -> TypeExpr:
    """
    Parse a type string.

    Raises:
        TypeSyntaxError: The text does not fit the grammar (``position`` is the character index).
    """
    return _Parser(text).parse()


def format_type(expr: TypeExpr) -> str:
    """The canonical text of a type: ``list[X] | None``, ``Literal["a", "b"]``."""
    if isinstance(expr, (Prim, Named)):
        return expr.name
    if isinstance(expr, ListOf):
        return f"list[{format_type(expr.item)}]"
    if isinstance(expr, Optional_):
        return f"{format_type(expr.inner)} | None"
    values = ", ".join(f'"{v}"' if isinstance(v, str) else str(v) for v in expr.values)
    return f"Literal[{values}]"


def referenced_names(expr: TypeExpr) -> set[str]:
    """The enum or model names that the type mentions."""
    if isinstance(expr, Named):
        return {expr.name}
    if isinstance(expr, ListOf):
        return referenced_names(expr.item)
    if isinstance(expr, Optional_):
        return referenced_names(expr.inner)
    return set()
