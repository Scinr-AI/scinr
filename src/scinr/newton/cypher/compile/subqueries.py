"""Subqueries (00-maestro 4.3; WP7): ``EXISTS {}``, ``COUNT {}``, ``COLLECT {}``, pattern
comprehensions and ``CALL () {}`` / ``CALL (x) {}`` (``OPTIONAL CALL`` too).

A subquery compiles its body with the clause compiler (``clauses._body``) over a first layer
that already holds the variables it sees, so that its SQL reads them from the outer query
(correlated; every ``SELECT`` of a layer correlates, ``clauses._select``):

* an expression subquery sees every variable of the outer query (and the projection aliases
  and comprehension variables in scope); a ``CALL`` only its imported variables;
* when the body **aggregates**, its variables are first re-based onto a correlated one-row
  derived table (``(SELECT outer.k AS v) AS i``): an aggregate whose arguments are only outer
  columns belongs to the outer query in SQL (Postgres rejects it, SQLite computes it over the
  outer rows), while in Cypher it aggregates the rows of the subquery. Their properties are
  then read through the joins of rule 3 (4.3.1). Without aggregates the variables are copies
  of the outer bindings (rule 1 still reads the outer table), as ``OPTIONAL MATCH`` does.

The rows of the body are those of its last layer: a ``RETURN`` is compiled as a ``WITH`` of the
same items (``clauses._with``: grouping, ``DISTINCT``, ``ORDER BY``/``SKIP``/``LIMIT``), a
``UNION`` as a derived table of its compound ``SELECT``, and ``EXISTS``/``COUNT`` may end with
any clause. Then (4.3):

* ``EXISTS { ... }`` -> ``EXISTS (SELECT 1 ...)``;
* ``COUNT { ... }`` -> ``(SELECT count(*) ...)``;
* ``COLLECT { ... RETURN x }`` -> ``(SELECT coalesce(jsonb_agg(x), '[]') ...)`` /
  ``json_group_array``, in the order of the body when it has one (a ``RETURN ... ORDER BY``:
  4.3.2, D13); nulls are kept. A list of entities keeps their template (``Typed.element``:
  ``UNWIND`` gives the entities back) and is marked ``Typed.refs``;
* ``[(a)-->(b) WHERE c | e]`` is ``COLLECT { MATCH (a)-->(b) WHERE c RETURN e }``.

``CALL`` (4.3, D17):

* a unit subquery (it ends with ``FINISH``) never changes the rows: compiled for its errors
  and left out;
* no imported variable: ``CROSS JOIN (subquery)`` (``LEFT JOIN ... ON true`` for ``OPTIONAL
  CALL``), both engines;
* imported variables, Postgres: ``JOIN LATERAL (subquery) ON true`` (``LEFT JOIN LATERAL`` for
  ``OPTIONAL CALL``; its variables may then be ``NULL``);
* imported variables, SQLite (no ``LATERAL``): only a **pure aggregate** (its final ``RETURN``
  only has aggregates, no grouping key, no ``SKIP``/``LIMIT``/``UNION``: always one row),
  compiled as one correlated scalar subquery per returned column; anything else is rejected
  with ``reason="unsupported"``.

The ``UNION`` branches of a subquery count towards the limit of 5.4 (``clauses.union_parts``).
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import sqlalchemy as sa

from ...exceptions import CypherUnsupportedError
from .. import catalog, ir
from ..types import StaticType
from .clauses import (
    _INTERNAL,
    _body,
    _grouped_variables,
    _has_aggregate,
    _select,
    _with,
    union_parts,
)
from .expressions import ExpressionCompiler, Typed, _holds_entities, sa_type
from .patterns import one_row
from .scope import (
    Binding,
    Context,
    Layer,
    LayerResolver,
    Scope,
    binding_of,
    entity_of_reference,
    merge_templates,
    path_of_reference,
    typed_of,
)

__all__ = ["compile_call", "expression_subquery"]

S = StaticType

#: The name of the value of a pattern comprehension (never a Cypher variable, ``clauses``).
_PROJECTED = f"{_INTERNAL}collect"


# --------------------------------------------------------------------------------------------
# The rows of a subquery body
# --------------------------------------------------------------------------------------------


@dataclass
class _Rows:
    """The rows of a subquery body: its last layer and, when it returns columns, their
    bindings over that layer (``names`` in ``RETURN`` order)."""

    layer: Layer
    names: tuple[str, ...]
    scope: Scope | None


Start = Callable[[], Layer]


def _referenced(query: ir.Query | ir.UnionQuery) -> set[str]:
    """Every variable name *query* mentions (expressions and patterns, nested ones too)."""
    names: set[str] = set()
    for node in ir.walk(query):
        if isinstance(node, ir.Var):
            names.add(node.name)
        elif isinstance(node, ir.NodeP | ir.RelP):
            names.add(node.var)
        elif isinstance(node, ir.PathP) and node.var is not None:
            names.add(node.var)
    return names


def _aggregates(query: ir.Query | ir.UnionQuery) -> bool:
    """Whether a projection of *query* (at its own level, not in nested subqueries)
    aggregates."""
    branches = query.branches if isinstance(query, ir.UnionQuery) else (query,)
    for branch in branches:
        for part in branch.parts:
            if isinstance(part, ir.With | ir.Return):
                exprs = [i.expr for i in part.items] + [o.expr for o in part.order]
                if any(_has_aggregate(e) for e in exprs):
                    return True
    return False


def _start(ctx: Context, bindings: Mapping[str, Binding], *, rebase: bool) -> Start:
    """The first layer of a body that sees *bindings* (a new one per call: UNION branches).

    *rebase*: the variables are read from a correlated one-row derived table (see the module
    docstring); else copies of the outer bindings (a rule-3 join inside must not leak out).
    """
    names = list(bindings)

    def copies() -> Layer:
        return Layer(scope=Scope({n: copy.copy(bindings[n]) for n in names}))

    def rebased() -> Layer:
        closed = Scope({n: bindings[n] for n in names}).close(ctx)
        if not closed.columns:
            return Layer()
        imported = sa.select(*closed.columns).correlate_except(None).subquery(ctx.fresh("i"))
        return Layer(scope=closed.reopen(imported), from_=imported)

    return rebased if rebase and names else copies


def _as_with(part: ir.Return) -> ir.With:
    """A ``RETURN`` of a subquery as the ``WITH`` of the same items (no ``WHERE``)."""
    return ir.With(part.items, part.distinct, part.order, part.skip, part.limit, None)


def _rows(
    query: ir.Query | ir.UnionQuery, start: Start, ctx: Context, *, free: bool = False
) -> _Rows:
    """Compile a subquery body over the first layer of *start* (see the module docstring).

    *free*: how many rows it returns does not matter (``EXISTS {}``, ``clauses._body``)."""
    if isinstance(query, ir.UnionQuery):
        return _union_rows(query, start, ctx)
    layer, last = _body(query, ctx, start(), require_end=False, free_tail=free)
    if isinstance(last, ir.Return):
        nxt = _with(_as_with(last), layer, ctx)
        names = tuple(item.name for item in last.items)
        return _Rows(nxt, names, nxt.scope)
    if isinstance(last, ir.Finish):  # no row
        layer.where.append(sa.false())
        return _Rows(layer, (), Scope())
    return _Rows(layer, (), None)


def _template(values: list[Typed]) -> Binding:
    """The candidates of the entities of one ``UNION`` column (any branch may give it; a
    computed entity of a branch may be any node or any relationship)."""
    entities = [v for v in values if v.type in (S.NODE, S.RELATIONSHIP)]
    kind = "node" if entities[0].type is S.NODE else "relationship"
    templates = []
    for value in entities:
        if isinstance(value.entity, Binding):
            templates.append(value.entity)
        elif kind == "node":
            templates.append(Binding("node", {}, labels=frozenset(catalog.LABEL_TABLE)))
        else:
            codes = (catalog.EDGES_TBL, catalog.CATALOG_EDGES_TBL)
            templates.append(Binding("relationship", {}, any_type=True, edge_tables=codes))
    template = merge_templates(templates)
    assert template is not None  # one kind: the UNION column has one entity type
    template.nullable = True  # some branch may give null; LEFT JOIN is right either way
    return template


def _union_rows(query: ir.UnionQuery, start: Start, ctx: Context) -> _Rows:
    """The rows of a ``UNION`` body: a derived table of its compound ``SELECT``; an entity
    column is an entity again (``entity_of_reference``), any other a value."""
    statement, names, types, branches = union_parts(query, ctx, start)
    derived = statement.subquery(ctx.fresh("q"))
    scope = Scope()
    for i, (name, static_type) in enumerate(zip(names, types, strict=True)):
        column = derived.c[f"c{i}"]
        values = [b[i] for b in branches]
        if static_type in (S.NODE, S.RELATIONSHIP):
            binding = entity_of_reference(ctx, _template(values), column)
        elif static_type is S.PATH:
            binding = path_of_reference(ctx, column)
        else:
            refs = any(_holds_entities(v) for v in values)
            binding = Binding("value", {"value": column}, static_type=static_type, refs=refs)
        scope.bind(name, binding)
    return _Rows(Layer(from_=derived), names, scope)


def _rows_select(rows: _Rows, columns: list[sa.ColumnElement], ctx: Context) -> sa.Select:
    """``SELECT columns`` over the rows of a body (a one-row FROM when it has none: an
    aggregate over it belongs to the subquery, and a LATERAL needs a FROM of its own)."""
    layer = rows.layer
    if layer.from_ is None:
        layer.from_ = one_row(ctx)
    return _select(columns, layer)


# --------------------------------------------------------------------------------------------
# Expression subqueries
# --------------------------------------------------------------------------------------------


def _visible(resolver: LayerResolver, compiler: ExpressionCompiler, names: set[str]) -> dict:
    """The bindings an expression subquery sees among *names*: comprehension variables, then
    projection aliases, then the variables of the layer (the precedence of the compiler)."""
    found: dict[str, Binding] = {}
    local = compiler.local_values()
    for name in sorted(names):
        if name in local:
            found[name] = binding_of(local[name])
        elif name in resolver.aliases:
            found[name] = binding_of(resolver.aliases[name])
        elif name in resolver.scope:
            found[name] = resolver.scope.get(name)
    return found


def expression_subquery(
    expr: ir.Expr, resolver: LayerResolver, compiler: ExpressionCompiler
) -> Typed:
    """``EXISTS {}`` / ``COUNT {}`` / ``COLLECT {}`` / ``[pattern | e]`` (see the module
    docstring), correlated with the outer query."""
    ctx = resolver.ctx
    if isinstance(expr, ir.PatternComp):
        query: ir.Query | ir.UnionQuery = ir.Query(
            (
                ir.Match((expr.pattern,), expr.where, optional=False),
                ir.Return((ir.ProjItem(_PROJECTED, expr.project),), False, (), None, None),
            )
        )
    else:
        assert isinstance(expr, ir.ExistsSub | ir.CountSub | ir.CollectSub)
        query = expr.query
    seen = _visible(resolver, compiler, _referenced(query))
    exists = isinstance(expr, ir.ExistsSub)
    rows = _rows(query, _start(ctx, seen, rebase=_aggregates(query)), ctx, free=exists)
    d = ctx.dialect
    if isinstance(expr, ir.ExistsSub):
        exists = _rows_select(rows, [sa.true()], ctx).exists()
        return Typed(sa.type_coerce(exists, sa.Boolean()).self_group(), S.BOOLEAN)
    if isinstance(expr, ir.CountSub):
        count = _rows_select(rows, [sa.func.count()], ctx).scalar_subquery()
        return Typed(sa.type_coerce(count, sa.BigInteger()), S.INTEGER)
    assert rows.scope is not None and len(rows.names) == 1  # the binder checks it
    binding = rows.scope.get(rows.names[0])
    value = typed_of(binding, d)
    order = rows.layer.order(d)
    if order and not d.cypher_ordered_aggregates():
        import sqlite3

        raise CypherUnsupportedError(
            f"an ordered COLLECT {{ ... }} needs SQLite 3.44 or newer (found "
            f"{sqlite3.sqlite_version}); sort the list afterwards instead.",
            reason="unsupported",
        )
    rows_select = _rows_select(rows, [sa.true()], ctx)
    collected = d.json_agg_ordered(rows_select, compiler.to_json(value), *order)
    element = None
    if binding.kind in ("node", "relationship"):
        element = binding.carried({})  # nulls are kept: ``nullable`` stays as it is
    return Typed(
        sa.type_coerce(collected, d.json_type),
        S.LIST,
        refs=_holds_entities(value),
        element=element,
    )


# --------------------------------------------------------------------------------------------
# CALL subqueries
# --------------------------------------------------------------------------------------------


def _returns(query: ir.Query | ir.UnionQuery) -> bool:
    """Whether the subquery returns rows (``RETURN``) rather than being a unit subquery."""
    branch = query.branches[0] if isinstance(query, ir.UnionQuery) else query
    return isinstance(branch.parts[-1], ir.Return)


def _pure_aggregate(query: ir.Query | ir.UnionQuery) -> bool:
    """D17: the final ``RETURN`` only aggregates (no grouping key), without ``SKIP``/``LIMIT``
    and outside a ``UNION``: the subquery always returns exactly one row."""
    if isinstance(query, ir.UnionQuery):
        return False
    last = query.parts[-1]
    if not isinstance(last, ir.Return) or last.skip is not None or last.limit is not None:
        return False
    return all(_has_aggregate(i.expr) and not _grouped_variables(i.expr) for i in last.items)


def _sqlite_rejection(part: ir.CallSubquery) -> CypherUnsupportedError:
    imported = ", ".join(part.imports)
    return CypherUnsupportedError(
        f"CALL ({imported}) {{ ... }} imports variables and may return a number of rows other "
        "than one for each row. SQLite has no LATERAL joins, so a subquery that imports "
        "variables can only run there as a pure aggregate (its RETURN only has aggregates such "
        "as count(), sum() or collect(), without grouping keys, SKIP, LIMIT or UNION), one "
        "scalar subquery per returned column. Rewrite it that way (for example collect() the "
        "rows and UNWIND them afterwards), use MATCH / OPTIONAL MATCH instead, or run the "
        "query on Postgres.",
        reason="unsupported",
    )


def compile_call(part: ir.CallSubquery, layer: Layer, ctx: Context) -> Layer:
    """``[OPTIONAL] CALL (imports) { ... }`` in *layer* (see the module docstring)."""
    imported = {name: layer.scope.get(name) for name in part.imports}
    query = part.query
    if not _returns(query):  # unit subquery: the rows do not change
        branches = ctx.branches
        _rows(query, _start(ctx, imported, rebase=False), ctx)
        ctx.branches = branches  # nothing of it is in the statement
        return layer
    if part.imports and not ctx.dialect.supports_postgres_only_cypher:
        if not _pure_aggregate(query):
            raise _sqlite_rejection(part)
        _scalar_call(query, imported, layer, ctx)
        return layer
    rebase = bool(part.imports) and _aggregates(query)
    rows = _rows(query, _start(ctx, imported, rebase=rebase), ctx)
    assert rows.scope is not None
    closed = Scope({n: rows.scope.get(n) for n in rows.names}).close(ctx)
    statement = _rows_select(rows, closed.columns, ctx)
    if part.imports:  # Postgres: correlated with the rows of the layer
        item = statement.lateral(ctx.fresh("c"))
    else:
        item = statement.subquery(ctx.fresh("c"))
    reopened = closed.reopen(item)
    if layer.from_ is None and not part.optional and not part.imports:
        layer.from_ = item  # the first clause: the rows of the subquery
    else:
        if layer.from_ is None:  # OPTIONAL CALL first: one row of nulls when it has none
            layer.from_ = one_row(ctx)
        layer.add_from(item, sa.true(), outer=part.optional)
    for name in rows.names:
        binding = reopened.get(name)
        if part.optional:
            binding.nullable = True
        layer.scope.bind(name, binding)
    return layer


def _scalar_call(
    query: ir.Query, imported: Mapping[str, Binding], layer: Layer, ctx: Context
) -> None:
    """SQLite, D17: one correlated scalar subquery per column of a pure aggregate."""
    rows = _rows(query, _start(ctx, imported, rebase=True), ctx)
    assert rows.scope is not None
    for name in rows.names:
        binding = rows.scope.get(name)
        if binding.kind != "value":  # head(collect(n)) and the like: one subquery per column
            columns = {
                key: column
                if isinstance(column, sa.BindParameter)  # a constant label or tbl
                else sa.type_coerce(
                    _rows_select(rows, [column], ctx).scalar_subquery(), column.type
                )
                for key, column in binding.columns.items()
            }
            carried = binding.carried(columns)
            carried.nullable = True
            layer.scope.bind(name, carried)
            continue
        value = binding.columns["value"]
        assert binding.static_type is not None
        scalar = _rows_select(rows, [value], ctx).scalar_subquery()
        column = sa.type_coerce(scalar, sa_type(binding.static_type, ctx.dialect))
        layer.scope.bind(
            name,
            Binding(
                "value",
                {"value": column},
                static_type=binding.static_type,
                refs=binding.refs,
                element=binding.element,
            ),
        )
