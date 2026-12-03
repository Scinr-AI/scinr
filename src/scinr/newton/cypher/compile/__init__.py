"""Compiler of the Cypher IR to SQLAlchemy Core (00-maestro 3.1, 3.2).

WP5 provides the expression compiler (:mod:`.expressions`) and the result types of 3.2;
:func:`compile_query` (the ``compile(ir, dialect, params)`` of 3.1) chains the clauses
(:mod:`.clauses`, :mod:`.patterns`, :mod:`.scope`; WP6).
"""

from __future__ import annotations

import dataclasses
import enum
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import sqlalchemy as sa

from ...exceptions import CypherSyntaxError
from ..types import ENTITY_TYPES, JSON_TYPES, StaticType, param_types

if TYPE_CHECKING:
    from ...sql.dialect import Dialect
    from .. import ir

__all__ = [
    "STATEMENT_TYPES",
    "ColumnKind",
    "CompiledQuery",
    "check_bounds",
    "column_kind",
    "compile_query",
]

#: The only statement types a translation may produce (00-maestro 5.1.2): read-only queries.
STATEMENT_TYPES: tuple[type, ...] = (sa.Select, sa.CompoundSelect)


class ColumnKind(enum.Enum):
    """How to hydrate a result column (00-maestro 4.6)."""

    SCALAR = "scalar"  # native SQL value (STRING, INTEGER, FLOAT, BOOLEAN); not hydrated
    JSON = "json"  # LIST/MAP/DYNAMIC: decoded and searched for "$n"/"$r"/"$p"
    NODE = "node"  # {"$n": [label, key]}
    RELATIONSHIP = "relationship"  # {"$r": [tbl, id]}
    PATH = "path"  # {"$p": [...]}


def column_kind(static_type: StaticType) -> ColumnKind:
    """The :class:`ColumnKind` of a column whose expression has *static_type*."""
    if static_type in JSON_TYPES:
        return ColumnKind.JSON
    if static_type in ENTITY_TYPES:
        return ColumnKind(static_type.value)
    return ColumnKind.SCALAR


@dataclass(frozen=True)
class CompiledQuery:
    """A translated query (00-maestro 3.2)."""

    statement: sa.Select | sa.CompoundSelect  # read only, never text
    params: dict[str, Any]  # bound parameters (Cypher + literals)
    columns: tuple[str, ...]  # column names, as in Neo4j
    hydration: tuple[ColumnKind, ...]  # how to hydrate each column (4.6)
    #: ``paths.ShortestPlan`` of a ``SHORTEST`` pattern (WP8; run by ``cypher/run.py``, WP10:
    #: its ``find_paths`` value goes to the parameter ``shortest.param`` of ``statement``);
    #: ``None`` when the query has none.
    shortest: Any | None
    #: For each column, whether its values may hold entity references (an entity, or a value
    #: the compiler marks ``Typed.refs``: ``collect(n)``, ``[n]``, ``nodes(p)``...). The
    #: hydration searches only those (``cypher/hydrate.py``, WP9): a ``JSON`` column that
    #: cannot hold one is returned as it is, so a map that only looks like a reference (from a
    #: parameter or from stored data) is never read as one. Empty: every column may.
    references: tuple[bool, ...] = ()
    #: ``pN`` of each parameter that is a whole ``SKIP``/``LIMIT`` -> the clause name.
    bounds: tuple[tuple[str, str], ...] = ()
    #: ``pN`` of the parameters bound as an expanding ``IN`` list (the runner counts their
    #: elements against the limit of 5.4).
    expanding: frozenset[str] = frozenset()
    #: ``params -> bound values``: how :meth:`bind` fills :attr:`params` for new Cypher values.
    values_of: Callable[[Mapping[str, Any] | None], dict[str, Any]] | None = field(
        default=None, repr=False, compare=False
    )

    @property
    def nonce(self) -> str | None:
        """The nonce of the entity references of these parameters (every :meth:`bind` and
        every translation draws a new one; ``cypher/run.py`` draws one per execution)."""
        from ...sql.dialect import reference_nonce

        return reference_nonce(self.params)

    def bind(self, params: Mapping[str, Any] | None) -> CompiledQuery:
        """The same translation with the values of *params* (same names and types, D21).

        This is how a cached translation (``cypher/cache.py``) serves a new call. The values
        are checked as ``translate`` checks them (a hit of the cache raises what a miss
        would): reserved ``$`` keys, values without a Cypher type (an integer outside 64
        bits, a map with a key that is not a string...), negative ``SKIP``/``LIMIT``.

        Raises:
            CypherSyntaxError: A ``SKIP``/``LIMIT`` parameter is negative (Neo4j rejects it;
                SQLite would read ``LIMIT -1`` as "no limit") or a parameter is missing.
            CypherUnsupportedError: A parameter ``check_parameters`` or ``param_type``
                rejects.
        """
        from .. import check_parameters

        if self.values_of is None:
            raise ValueError("this CompiledQuery was not built by compile_query")
        check_parameters(params)
        param_types(params)
        try:
            values = self.values_of(params)
        except KeyError as exc:
            raise CypherSyntaxError(f"Expected parameter(s): {exc.args[0]}") from None
        check_bounds(values, self.bounds)
        return dataclasses.replace(self, params=values)


def check_bounds(values: Mapping[str, Any], bounds: tuple[tuple[str, str], ...]) -> None:
    """Reject a negative ``SKIP``/``LIMIT`` parameter (*bounds*: ``(pN, clause)``).

    Raises:
        CypherSyntaxError: As Neo4j does, instead of the engine's silent reading of it.
    """
    for name, clause in bounds:
        value = values[name]
        if isinstance(value, int) and not isinstance(value, bool) and value < 0:
            raise CypherSyntaxError(f"{clause} must be a non-negative integer, got {value}.")


def compile_query(
    plan: ir.Query | ir.UnionQuery, dialect: Dialect, params: Mapping[str, Any] | None
) -> CompiledQuery:
    """Compile a bound plan for *dialect* (the ``compile(ir, dialect, params)`` of 3.1).

    Only the *types* of *params* shape the SQL (D21); their values go to
    :attr:`CompiledQuery.params`, with the literals of the query.
    """
    from .. import ir as ir_
    from ..limits import current_limits
    from .clauses import compile_plan
    from .expressions import Parameters
    from .paths import push_group_predicates, var_counts
    from .scope import Context, DocumentsNeeded, document_variables

    plan = push_group_predicates(plan)
    counts = var_counts(plan)
    documents: frozenset[str] | None = document_variables(plan)
    while True:
        parameters = Parameters(dialect, param_types(params))
        ctx = Context(dialect, parameters, current_limits(), var_counts=counts)
        ctx.documents = documents
        if isinstance(plan, ir_.Query):
            first = plan.parts[0]
            if isinstance(first, ir_.Match) and not first.optional:
                ctx.shortest_match = id(first)
        try:
            plan_sql = compile_plan(plan, ctx)
        except DocumentsNeeded:
            if documents is None:  # every any_node has _doc: cannot happen
                raise
            documents = None  # a reader under another name: _doc everywhere (WP14)
            continue
        break
    bounds = tuple(parameters.bounds.items())
    values = parameters.values(params)
    check_bounds(values, bounds)
    return CompiledQuery(
        statement=plan_sql.statement,
        params=values,
        columns=plan_sql.columns,
        hydration=tuple(column_kind(t) for t in plan_sql.types),
        shortest=ctx.shortest,
        references=plan_sql.refs,
        bounds=bounds,
        expanding=frozenset(parameters.expanding),
        values_of=parameters.values,
    )
