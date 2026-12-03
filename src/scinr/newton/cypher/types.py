"""Static types of the translated expressions (00-maestro 4.1).

Every compiled expression carries one :class:`StaticType` (``compile/expressions.py``
``Typed.type``). The type of a parameter comes from the Python type of its value
(:func:`param_type`) and is part of the cache key (:func:`param_signature`, WP10): the SQL
depends on these types, never on the values (D21).

This module does not import SQLAlchemy (00-maestro 3.1).
"""

from __future__ import annotations

import enum
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from ..exceptions import CypherUnsupportedError

__all__ = [
    "ANY",
    "BOOLEAN_ARG",
    "ENTITY_TYPES",
    "INTEGER_ARG",
    "JSON_TYPES",
    "LIST_ARG",
    "NUMBER_ARG",
    "NUMERIC_TYPES",
    "SCALAR_TYPES",
    "TEXT_ARG",
    "TYPE_TEST_TYPES",
    "ResultRule",
    "StaticType",
    "literal_type",
    "param_signature",
    "param_type",
    "param_types",
    "same_as_first",
    "unify",
]

_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


class StaticType(enum.Enum):
    """Static type of a compiled expression (00-maestro 4.1)."""

    STRING = "string"
    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    #: A JSON array (``jsonb`` / JSON text).
    LIST = "list"
    #: A JSON object.
    MAP = "map"
    #: A JSON value whose kind is only known at run time (``props`` property, list element...).
    DYNAMIC = "dynamic"
    NODE = "node"
    RELATIONSHIP = "relationship"
    PATH = "path"
    #: The literal ``null`` (or a ``None`` parameter).
    NULL = "null"


S = StaticType

#: Native SQL values (``text``, ``bigint``, ``double precision``, ``boolean``).
SCALAR_TYPES: frozenset[StaticType] = frozenset({S.STRING, S.INTEGER, S.FLOAT, S.BOOLEAN})
NUMERIC_TYPES: frozenset[StaticType] = frozenset({S.INTEGER, S.FLOAT})
#: Represented as JSON in SQL.
JSON_TYPES: frozenset[StaticType] = frozenset({S.LIST, S.MAP, S.DYNAMIC})
#: Represented by a reference (00-maestro 4.6).
ENTITY_TYPES: frozenset[StaticType] = frozenset({S.NODE, S.RELATIONSHIP, S.PATH})

#: Accepted argument types of the functions (``functions.py``). ``DYNAMIC`` is checked at run
#: time (a value of another kind gives ``NULL``) and ``NULL`` always passes.
ANY: frozenset[StaticType] = frozenset(StaticType)
TEXT_ARG: frozenset[StaticType] = frozenset({S.STRING, S.DYNAMIC, S.NULL})
NUMBER_ARG: frozenset[StaticType] = frozenset({S.INTEGER, S.FLOAT, S.DYNAMIC, S.NULL})
INTEGER_ARG: frozenset[StaticType] = frozenset({S.INTEGER, S.DYNAMIC, S.NULL})
BOOLEAN_ARG: frozenset[StaticType] = frozenset({S.BOOLEAN, S.DYNAMIC, S.NULL})
LIST_ARG: frozenset[StaticType] = frozenset({S.LIST, S.DYNAMIC, S.NULL})

#: ``x IS :: <name>`` (``ir.TypeTest.type_name``) -> the static type it tests.
TYPE_TEST_TYPES: dict[str, StaticType] = {
    "BOOLEAN": S.BOOLEAN,
    "STRING": S.STRING,
    "INTEGER": S.INTEGER,
    "FLOAT": S.FLOAT,
    "MAP": S.MAP,
    "NODE": S.NODE,
    "RELATIONSHIP": S.RELATIONSHIP,
    "PATH": S.PATH,
    "NULL": S.NULL,
}

#: Result type of a function: a fixed type or a rule over the argument types.
ResultRule = StaticType | Callable[[Sequence[StaticType]], StaticType]


def param_type(value: Any) -> StaticType:
    """Static type of a parameter value (by its Python type, 00-maestro 4.1).

    Raises:
        CypherUnsupportedError: For a value Cypher has no type for here (``datetime``,
            ``bytes``, an integer outside 64 bits, a map with a non-string key...).
    """
    if value is None:
        return S.NULL
    if isinstance(value, bool):
        return S.BOOLEAN
    if isinstance(value, int):
        if not _INT64_MIN <= value <= _INT64_MAX:
            raise CypherUnsupportedError(
                "integer parameter outside the 64-bit range", reason="unsupported"
            )
        return S.INTEGER
    if isinstance(value, float):
        return S.FLOAT
    if isinstance(value, str):
        return S.STRING
    if isinstance(value, list | tuple):
        return S.LIST
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise CypherUnsupportedError(
                "map parameters must have string keys", reason="unsupported"
            )
        return S.MAP
    raise CypherUnsupportedError(
        f"parameters of type {type(value).__name__} are not supported", reason="unsupported"
    )


#: The literals of the IR (``ir.Lit``) have the same types as parameters.
literal_type = param_type


def param_types(params: Mapping[str, Any] | None) -> dict[str, StaticType]:
    """:func:`param_type` of every parameter."""
    return {name: param_type(value) for name, value in (params or {}).items()}


def param_signature(params: Mapping[str, Any] | None) -> tuple[tuple[str, StaticType], ...]:
    """The parameter types, sorted by name: what the compiled SQL may depend on (D21)."""
    return tuple(sorted(param_types(params).items(), key=lambda item: item[0]))


def unify(types: Iterable[StaticType]) -> StaticType:
    """Type of a value that can be any of *types* (``CASE`` branches, ``coalesce``).

    ``NULL`` is absorbed; one type left -> that type; none -> ``NULL``; anything else ->
    ``DYNAMIC`` (each value keeps its own type at run time, e.g. ``INTEGER`` and ``FLOAT``).
    """
    found = {t for t in types if t is not S.NULL}
    if not found:
        return S.NULL
    if len(found) == 1:
        return next(iter(found))
    return S.DYNAMIC


def same_as_first(args: Sequence[StaticType]) -> StaticType:
    """Result rule: the type of the first argument (``abs``, ``reverse``...)."""
    return args[0]
