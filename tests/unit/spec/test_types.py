"""Type grammar parser."""

import pytest

from scinr.newton.spec.types import (
    ListOf,
    LiteralOf,
    Named,
    Optional_,
    Prim,
    TypeSyntaxError,
    format_type,
    parse_type,
    referenced_names,
)

VALID = [
    ("str", "str"),
    ("  int  ", "int"),
    ("str | None", "str | None"),
    ("None | int", "int | None"),
    ("list[str]", "list[str]"),
    ("list[Foo] | None", "list[Foo] | None"),
    ("list[list[int]]", "list[list[int]]"),
    ('Literal["a", "b"]', 'Literal["a", "b"]'),
    ("Literal['a','b']", 'Literal["a", "b"]'),
    ("Literal[1, 2] | None", "Literal[1, 2] | None"),
    ("Literal[True, False]", "Literal[True, False]"),
    ("list [ Foo ]|None", "list[Foo] | None"),
    ("datetime", "datetime"),
]

INVALID = [
    ("list[", 5),
    ("str | int", 6),
    ("Foo[", 3),
    ("Literal[]", 8),
    ("1abc", 0),
    ("__import__('os')", 10),
    ("", 0),
    ("str |", 5),
    ("str | None | None", 11),
]


@pytest.mark.parametrize(("text", "canonical"), VALID)
def test_valid(text, canonical):
    assert format_type(parse_type(text)) == canonical


@pytest.mark.parametrize(("text", "position"), INVALID)
def test_invalid_reports_position(text, position):
    with pytest.raises(TypeSyntaxError) as exc:
        parse_type(text)
    assert isinstance(exc.value, ValueError)
    assert exc.value.position == position


def test_structure():
    expr = parse_type("list[Foo] | None")
    assert expr == Optional_(ListOf(Named("Foo")))
    assert parse_type("int") == Prim("int")
    assert parse_type('Literal["a", 1, True]') == LiteralOf(("a", 1, True))


def test_referenced_names():
    assert referenced_names(parse_type("list[Foo] | None")) == {"Foo"}
    assert referenced_names(parse_type("str")) == set()
    assert referenced_names(parse_type("Literal['a']")) == set()
