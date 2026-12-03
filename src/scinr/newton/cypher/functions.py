"""The explicit table of the Cypher functions the translator accepts (00-maestro 4.4, 5.1.5).

``FUNCTIONS`` maps the lowercase Cypher name to a :class:`FunctionSpec`: arity, accepted
argument types, result type, whether it aggregates and what it needs from the engine. A name
that is not here is rejected; no SQL function name is ever taken from the query text. The SQL
of each function is written in ``compile/expressions.py`` (``FUNCTION_COMPILERS``, same keys:
a test checks it), so that this module does not import SQLAlchemy (00-maestro 3.1).

``phase="B"`` entries are known Cypher functions that are rejected with ``reason="phase_b"``
(they are here so that :data:`ir.AGGREGATE_FUNCTIONS` and the aggregates of this table are the
same set).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from ..exceptions import CypherSyntaxError, CypherUnsupportedError
from .types import (
    ANY,
    INTEGER_ARG,
    LIST_ARG,
    NUMBER_ARG,
    TEXT_ARG,
    ResultRule,
    StaticType,
    same_as_first,
    unify,
)

__all__ = [
    "FORBIDDEN_SQL_FUNCTIONS",
    "FUNCTIONS",
    "MIN_SQLITE_REDUCE_VERSION",
    "FunctionSpec",
    "lookup",
]

#: Oldest SQLite that compiles ``reduce()`` (a correlated recursive CTE, WP12). The SQL runs
#: from 3.38, but the nesting of the statements of real queries (the ``subgraph`` library
#: queries) overflows the parser stack of SQLite 3.45 and older (``parser stack overflow``);
#: 3.46.0, the first with a growing parser stack, ran all of them (verified 2026-12-02 with
#: 3.38.5, 3.40.1, 3.42.0, 3.44.2, 3.45.3, 3.46.0 and 3.46.1, built from the amalgamations).
MIN_SQLITE_REDUCE_VERSION = (3, 46)

S = StaticType

#: SQL functions no compiler may ever emit (00-maestro 5.1.6). Prefixes end with ``*``.
FORBIDDEN_SQL_FUNCTIONS: tuple[str, ...] = (
    "pg_sleep",
    "set_config",
    "current_setting",
    "pg_read_file",
    "pg_read_binary_file",
    "pg_ls_dir",
    "lo_*",
    "dblink*",
    "pg_terminate_backend",
    "pg_cancel_backend",
    "nextval",
    "setval",
    "txid_*",
    "load_extension",
)


@dataclass(frozen=True)
class FunctionSpec:
    """One Cypher function.

    Attributes:
        name: Lowercase Cypher name.
        min_args / max_args: Arity (``max_args`` ``None``: variadic).
        arg_types: Accepted static types per position; the last entry applies to the rest.
        result: Result type, or a rule over the argument types.
        aggregate: Whether it aggregates (``DISTINCT`` is only allowed then).
        min_sqlite: Oldest SQLite version it needs, if newer than the translator minimum.
        postgres_only: Rejected on SQLite (``reason="unsupported"``).
        phase: ``"A"`` compiled; ``"B"`` rejected with ``reason="phase_b"``.
        entity: Works on nodes, relationships or paths (compiled by the clause scope, WP6).
    """

    name: str
    min_args: int
    max_args: int | None
    arg_types: tuple[frozenset[StaticType], ...]
    result: ResultRule
    aggregate: bool = False
    min_sqlite: tuple[int, int] | None = None
    postgres_only: bool = False
    phase: Literal["A", "B"] = "A"
    entity: bool = False

    def accepts(self, position: int, static_type: StaticType) -> bool:
        """Whether *static_type* is accepted at argument *position*."""
        allowed = self.arg_types[min(position, len(self.arg_types) - 1)]
        return static_type in allowed

    def result_type(self, args: Sequence[StaticType]) -> StaticType:
        """The result type for these argument types."""
        return self.result if isinstance(self.result, StaticType) else self.result(args)


def _f(
    name: str,
    arity: int | tuple[int, int | None],
    arg_types: Sequence[frozenset[StaticType]],
    result: ResultRule,
    **options: object,
) -> FunctionSpec:
    low, high = (arity, arity) if isinstance(arity, int) else arity
    return FunctionSpec(name, low, high, tuple(arg_types), result, **options)  # type: ignore[arg-type]


def _numeric_sum(args: Sequence[StaticType]) -> StaticType:
    return S.INTEGER if args[0] is S.NULL else args[0]


def _coalesce(args: Sequence[StaticType]) -> StaticType:
    found = unify(args)
    return S.DYNAMIC if found in (S.NODE, S.RELATIONSHIP, S.PATH) else found


_NODE = frozenset({S.NODE, S.DYNAMIC, S.NULL})
_REL = frozenset({S.RELATIONSHIP, S.DYNAMIC, S.NULL})
_PATH = frozenset({S.PATH, S.DYNAMIC, S.NULL})
_ENTITY = frozenset({S.NODE, S.RELATIONSHIP, S.DYNAMIC, S.NULL})
_KEYED = frozenset({S.NODE, S.RELATIONSHIP, S.MAP, S.DYNAMIC, S.NULL})
_ORDERABLE = frozenset({S.STRING, S.INTEGER, S.FLOAT, S.BOOLEAN, S.DYNAMIC, S.NULL})
_SIZED = frozenset({S.STRING, S.LIST, S.DYNAMIC, S.NULL})
_EMPTIABLE = frozenset({S.STRING, S.LIST, S.MAP, S.DYNAMIC, S.NULL})
_TO_STRING = frozenset({S.STRING, S.INTEGER, S.FLOAT, S.BOOLEAN, S.DYNAMIC, S.NULL})
_TO_INTEGER = frozenset({S.STRING, S.INTEGER, S.FLOAT, S.BOOLEAN, S.DYNAMIC, S.NULL})
_TO_FLOAT = frozenset({S.STRING, S.INTEGER, S.FLOAT, S.DYNAMIC, S.NULL})
_TO_BOOLEAN = frozenset({S.STRING, S.INTEGER, S.BOOLEAN, S.DYNAMIC, S.NULL})

_SPECS: tuple[FunctionSpec, ...] = (
    # Aggregates.
    _f("count", 1, [ANY], S.INTEGER, aggregate=True),
    _f("sum", 1, [NUMBER_ARG], _numeric_sum, aggregate=True),
    _f("avg", 1, [NUMBER_ARG], S.FLOAT, aggregate=True),
    _f("min", 1, [_ORDERABLE], same_as_first, aggregate=True),
    _f("max", 1, [_ORDERABLE], same_as_first, aggregate=True),
    _f("collect", 1, [ANY], S.LIST, aggregate=True),
    _f("percentilecont", 2, [NUMBER_ARG], S.FLOAT, aggregate=True, phase="B"),
    _f("percentiledisc", 2, [NUMBER_ARG], same_as_first, aggregate=True, phase="B"),
    _f("stdev", 1, [NUMBER_ARG], S.FLOAT, aggregate=True, phase="B"),
    _f("stdevp", 1, [NUMBER_ARG], S.FLOAT, aggregate=True, phase="B"),
    # Scalars.
    _f("coalesce", (1, None), [ANY], _coalesce),
    _f("size", 1, [_SIZED], S.INTEGER),
    _f("length", 1, [_PATH], S.INTEGER, entity=True),
    _f("type", 1, [_REL], S.STRING, entity=True),
    _f("labels", 1, [_NODE], S.LIST, entity=True),
    _f("keys", 1, [_KEYED], S.LIST),
    _f("properties", 1, [_KEYED], S.MAP),
    _f("startnode", 1, [_REL], S.NODE, entity=True),
    _f("endnode", 1, [_REL], S.NODE, entity=True),
    _f("nodes", 1, [_PATH], S.LIST, entity=True),
    _f("relationships", 1, [_PATH], S.LIST, entity=True),
    _f("elementid", 1, [_ENTITY], S.STRING, entity=True),
    _f("head", 1, [LIST_ARG], S.DYNAMIC),
    _f("last", 1, [LIST_ARG], S.DYNAMIC),
    _f("tail", 1, [LIST_ARG], S.LIST),
    _f("isempty", 1, [_EMPTIABLE], S.BOOLEAN),
    _f("range", (2, 3), [INTEGER_ARG], S.LIST),
    # Text.
    _f("tolower", 1, [TEXT_ARG], S.STRING),
    _f("toupper", 1, [TEXT_ARG], S.STRING),
    _f("trim", 1, [TEXT_ARG], S.STRING),
    _f("ltrim", (1, 2), [TEXT_ARG], S.STRING),
    _f("rtrim", (1, 2), [TEXT_ARG], S.STRING),
    _f("btrim", (1, 2), [TEXT_ARG], S.STRING),
    _f("replace", 3, [TEXT_ARG], S.STRING),
    _f("substring", (2, 3), [TEXT_ARG, INTEGER_ARG], S.STRING),
    _f("left", 2, [TEXT_ARG, INTEGER_ARG], S.STRING),
    _f("right", 2, [TEXT_ARG, INTEGER_ARG], S.STRING),
    _f("split", 2, [TEXT_ARG], S.LIST),
    _f("reverse", 1, [_SIZED], same_as_first),
    _f("tostring", 1, [_TO_STRING], S.STRING),
    _f("tostringornull", 1, [ANY], S.STRING),
    # Conversion.
    _f("tointeger", 1, [_TO_INTEGER], S.INTEGER),
    _f("tointegerornull", 1, [ANY], S.INTEGER),
    _f("tofloat", 1, [_TO_FLOAT], S.FLOAT),
    _f("tofloatornull", 1, [ANY], S.FLOAT),
    _f("toboolean", 1, [_TO_BOOLEAN], S.BOOLEAN),
    _f("tobooleanornull", 1, [ANY], S.BOOLEAN),
    # Numeric.
    _f("abs", 1, [NUMBER_ARG], same_as_first),
    _f("ceil", 1, [NUMBER_ARG], S.FLOAT),
    _f("floor", 1, [NUMBER_ARG], S.FLOAT),
    _f("round", (1, 3), [NUMBER_ARG, INTEGER_ARG, TEXT_ARG], S.FLOAT),
    _f("sign", 1, [NUMBER_ARG], S.INTEGER),
    _f("sqrt", 1, [NUMBER_ARG], S.FLOAT),
)

#: Lowercase Cypher name -> spec. The only functions the translator compiles.
FUNCTIONS: dict[str, FunctionSpec] = {spec.name: spec for spec in _SPECS}

#: Argument types that Neo4j accepts when it plans a call but rejects when it evaluates it
#: ("Invalid input for function ..."), checked against Neo4j in WP12: ``toInteger([1])``,
#: ``reverse(1)``. A run-time type error, so the call gives ``NULL`` (00-maestro 4.1 rule 8),
#: not a compile-time type error that would reject a query Neo4j runs (when the call is in a
#: branch it never takes).
RUNTIME_TYPE_ERRORS: dict[str, frozenset[StaticType]] = {
    "tointeger": frozenset({S.LIST}),
    "reverse": frozenset({S.INTEGER, S.FLOAT, S.BOOLEAN, S.MAP, S.NODE, S.RELATIONSHIP}),
}


def lookup(name: str, n_args: int, *, distinct: bool) -> FunctionSpec:
    """The spec of a call, after checking name, phase, arity and ``DISTINCT``.

    Raises:
        CypherUnsupportedError: Unknown function (``unsupported``) or a Fase B one.
        CypherSyntaxError: Wrong number of arguments, or ``DISTINCT`` in a non-aggregate.
    """
    spec = FUNCTIONS.get(name)
    if spec is None:
        raise CypherUnsupportedError(
            f"function {name}() is not supported by the SQL translator.", reason="unsupported"
        )
    if spec.phase == "B":
        raise CypherUnsupportedError(f"{name}() is not supported yet.", reason="phase_b")
    if n_args < spec.min_args or (spec.max_args is not None and n_args > spec.max_args):
        raise CypherSyntaxError(f"Wrong number of arguments for {name}(): {n_args}.")
    if distinct and not spec.aggregate:
        raise CypherSyntaxError(f"DISTINCT is only allowed in aggregating functions ({name}).")
    return spec
