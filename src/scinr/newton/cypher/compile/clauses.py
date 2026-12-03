"""Clauses of a query -> one ``SELECT`` (00-maestro 4.3, 4.3.1, 4.3.2; WP6a, WP6c, WP6d).

A query is a chain of layers (4.3: each clause that closes a layer is a subquery over the
previous one). A layer holds any number of ``MATCH`` clauses; ``WITH`` (and ``WITH *``,
``LET``, ``FILTER``, ``ORDER BY ... SKIP ... LIMIT`` as a clause: the binder turns them into
``ir.With``) closes it, and the final ``RETURN`` produces the statement. ``WITH`` and
``RETURN`` share one implementation (:func:`_projection`):

* **plain** projection (no aggregate, no ``DISTINCT``): the items, ``ORDER BY`` and ``WHERE``
  are compiled over the layer itself (they may use the variables of before the projection,
  ``ir.With``); a ``WITH`` closes the layer exposing only its items (rule 2);
* **grouped** projection (an aggregate or ``DISTINCT``): a first ``SELECT`` groups (``GROUP
  BY`` the non-aggregated items, entities by identity: rule 4) or removes duplicates and
  exposes the items; ``ORDER BY``, ``WHERE`` and the items that mix an aggregate with
  grouping keys (``n.x + count(*)``) are compiled over it, reading properties through the
  joins of rule 3;
* ``ORDER BY`` with 4.7 (``order_text`` / ``order_value`` / ``order_dynamic``), ``SKIP`` /
  ``LIMIT`` bound; the ``WHERE`` of a ``WITH`` is applied after them, as in Neo4j;
* the order of a ``WITH ... ORDER BY`` is kept by the next layer while no clause reorders it
  (``Layer.order_keys``): ``collect()`` of the next projection follows it (4.3.2, D13) and so
  does a final ``RETURN`` without ``ORDER BY``.

``UNWIND`` joins the elements of a list to the layer; ``UNION [ALL]`` is a compound
``SELECT`` of its branches; ``FINISH`` returns no row. ``OPTIONAL MATCH`` is in
:mod:`.patterns`.

No layer is flattened and no column is carried for later (rule 6; option B is WP16).
``CALL`` subqueries and the subqueries of expressions are in :mod:`.subqueries` (WP7): they
compile their body with :func:`_body` over a layer that already holds the variables they see.
Every ``SELECT`` of a layer correlates with the enclosing ones (:func:`_select`): inside a
subquery it may read the variables of the outer query.

SQL column labels are generated (``c0``, ``c1``... and ``__vN_*``); the Cypher names are
``CompiledQuery.columns`` (5.1.3: no identifier from the query text).
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import sqlalchemy as sa

from ...exceptions import CypherSyntaxError, CypherUnsupportedError
from .. import ir
from ..types import StaticType
from .expressions import NoScope, Typed, _holds_entities, sa_type
from .paths import multiplicity_free
from .patterns import compile_match
from .scope import (
    Binding,
    Context,
    Layer,
    LayerResolver,
    Scope,
    binding_of,
    entity_of_reference,
    group_columns,
    not_yet,
    order_columns,
    path_of_reference,
    typed_of,
)

__all__ = ["CompiledPlan", "compile_plan"]

S = StaticType

_SUBQUERIES = (ir.ExistsSub, ir.CountSub, ir.CollectSub, ir.PatternComp)


@dataclass(frozen=True)
class CompiledPlan:
    """The statement of a plan, its column names and static types.

    ``refs``: for each column, whether its values may hold entity references (an entity, or a
    value marked ``Typed.refs``); the hydration only searches those (4.6.2).
    """

    statement: sa.Select | sa.CompoundSelect
    columns: tuple[str, ...]
    types: tuple[StaticType, ...]
    refs: tuple[bool, ...] = ()


def compile_plan(plan: ir.Query | ir.UnionQuery, ctx: Context) -> CompiledPlan:
    """Compile a bound plan (``binder.bind``) to one ``SELECT`` (``UNION``: a compound one)."""
    if isinstance(plan, ir.UnionQuery):
        return _union(plan, ctx)
    layer, last = _body(plan, ctx)
    if isinstance(last, ir.Finish):
        return _finish(layer)
    p = _projection(last, layer, ctx)
    return CompiledPlan(
        _final(p, p.values, ctx, final=True),
        p.names,
        tuple(v.type for v in p.values),
        tuple(_holds_entities(v) for v in p.values),
    )


def _body(
    plan: ir.Query,
    ctx: Context,
    layer: Layer | None = None,
    *,
    require_end: bool = True,
    free_tail: bool = False,
) -> tuple[Layer, ir.Return | ir.Finish | None]:
    """Every clause but the last ``RETURN`` / ``FINISH``, compiled over *layer* (a new one by
    default; a subquery passes the layer of the variables it sees), and that last clause.

    *require_end*: the query must end with ``RETURN`` or ``FINISH`` (``EXISTS {}`` and
    ``COUNT {}`` need not: then every clause is compiled and the last one is ``None``).
    *free_tail*: how many rows the body returns does not matter (``EXISTS {}``), for the
    choice of strategy of quantified paths (``paths.multiplicity_free``).
    """
    ctx.free_matches |= multiplicity_free(plan.parts, free_tail)
    layer = layer if layer is not None else Layer()
    last = plan.parts[-1] if isinstance(plan.parts[-1], ir.Return | ir.Finish) else None
    if last is None and require_end:
        raise CypherSyntaxError("A query must conclude with a RETURN clause or a FINISH clause.")
    body = plan.parts[:-1] if last is not None else plan.parts
    for part in body:
        if isinstance(part, ir.Match):
            compile_match(part, layer, ctx)
        elif isinstance(part, ir.With):
            layer = _with(part, layer, ctx)
        elif isinstance(part, ir.Unwind):
            _unwind(part, layer, ctx)
        elif isinstance(part, ir.CallSubquery):
            from .subqueries import compile_call  # subqueries imports this module

            layer = compile_call(part, layer, ctx)
        else:
            raise CypherUnsupportedError(
                f"{type(part).__name__} is not supported here.", reason="unsupported"
            )
    return layer, last


# -- UNWIND, FINISH, UNION -------------------------------------------------------------------


def _unwind(part: ir.Unwind, layer: Layer, ctx: Context) -> None:
    """``UNWIND list AS x`` (4.3): one row per element, ``x`` ``DYNAMIC``.

    Postgres ``jsonb_array_elements(list) WITH ORDINALITY``, SQLite ``json_each(list)``, joined
    to the layer (both read the columns of the rows before them). ``null`` and ``[]`` give no
    row, any other value one (itself). The order of the layer is kept (``Layer.order_keys``,
    then the position in the list). An element of ``collect(n)`` is a node again
    (:func:`~.scope.entity_of_reference`).
    """
    if _has_aggregate(part.expr):
        raise CypherSyntaxError("Invalid use of an aggregating function in UNWIND.")
    d = ctx.dialect
    compiler = ctx.compiler(LayerResolver(layer.scope, ctx, layer=layer))
    value = compiler.compile(part.expr)
    if value.type is S.LIST:
        array = value.sql
    elif value.type is S.NULL:
        array = d.json_null()
    elif value.type is S.PATH:  # not a list: one row, the path itself (none when null)
        path = value.entity if isinstance(value.entity, Binding) else None
        binding = (
            path.carried(dict(path.columns))
            if path is not None
            else path_of_reference(ctx, value.sql)
        )
        layer.where.append(binding.columns["path"].is_not(None))
        layer.scope.bind(part.var, binding)
        return
    else:  # a single value is a list of one element (``UNWIND 1 AS x``)
        one = compiler.to_json(value)
        single = sa.case((one.is_not(None), d.json_array([one])))
        if value.type is S.DYNAMIC:
            array = sa.case((d.value_kind(one) == "array", one), else_=single)
        else:
            array = single
        array = sa.type_coerce(array, d.json_type)
    items, element, position = d.json_elements(array, ctx.fresh("u"))
    if layer.from_ is None:
        layer.from_ = items
    else:
        layer.add_from(items, None)
    template = value.element
    if template is None and value.type in (S.NODE, S.RELATIONSHIP):
        template = LayerResolver(layer.scope, ctx).element_template(value)
    if template is not None:
        binding = entity_of_reference(ctx, template, element)
    else:
        refs = value.refs or value.type in (S.NODE, S.RELATIONSHIP)
        binding = Binding("value", {"value": element}, static_type=S.DYNAMIC, refs=refs)
    layer.scope.bind(part.var, binding)
    if layer.order_keys:  # each row's elements in list order
        layer.order_keys = [*layer.order_keys, (Typed(position, S.INTEGER), False)]


def _finish(layer: Layer) -> CompiledPlan:
    """``FINISH``: the clauses run but return no row and no column (4.3). SQL needs one
    column: a ``NULL`` nobody reads (``CompiledQuery.columns`` is empty)."""
    statement = _select([sa.null()], layer).where(sa.false())
    return CompiledPlan(statement, (), ())


def _union(plan: ir.UnionQuery, ctx: Context) -> CompiledPlan:
    """``UNION`` / ``UNION ALL`` (4.3): ``sa.union`` / ``sa.union_all`` of the branches."""
    statement, names, types, branches = union_parts(plan, ctx)
    refs = tuple(any(_holds_entities(b[i]) for b in branches) for i in range(len(names)))
    return CompiledPlan(statement, names, types, refs)


def union_parts(
    plan: ir.UnionQuery, ctx: Context, start: Callable[[], Layer] | None = None
) -> tuple[Any, tuple[str, ...], tuple[StaticType, ...], list[list[Typed]]]:
    """The compound ``SELECT`` of a ``UNION``, its column names and types, and the values of
    each branch (``c0``, ``c1``... in the statement).

    Every branch counts towards the limit of 5.4. A column of different static types in
    different branches is ``DYNAMIC`` in all of them (``NULL`` takes the type of the others).
    A branch orders only to cut (``SKIP``/``LIMIT``, in a subquery of its own): the rows of a
    ``UNION`` have no order. *start*: the first layer of each branch (a subquery: the
    variables it sees; a new layer each time).
    """
    ctx.add_branches(len(plan.branches))
    compiled: list[tuple[Layer, ir.Return | ir.Finish | None]] = [
        _body(b, ctx, start() if start is not None else None) for b in plan.branches
    ]
    if any(isinstance(last, ir.Finish) for _, last in compiled):
        if not all(isinstance(last, ir.Finish) for _, last in compiled):
            raise CypherSyntaxError("All sub queries in an UNION must have the same return.")
        statements = [_finish(layer).statement for layer, _ in compiled]
        return _compound(plan, statements), (), (), []
    projections = []
    for layer, last in compiled:
        assert isinstance(last, ir.Return)  # _body requires RETURN or FINISH
        projections.append(_projection(last, layer, ctx))
    names = projections[0].names
    if any(p.names != names for p in projections):
        raise CypherSyntaxError("All sub queries in an UNION must have the same column names.")
    types = [_union_type([p.values[i].type for p in projections]) for i in range(len(names))]
    converter = ctx.compiler(NoScope())
    statements = []
    for p in projections:
        values = [_as_type(converter, v, t) for v, t in zip(p.values, types, strict=True)]
        statement = _final(p, values, ctx, final=False)
        if p.skip is not None or p.limit is not None:  # SQLite: no LIMIT inside a UNION
            sub = statement.subquery(ctx.fresh("q"))
            statement = sa.select(*(sub.c[f"c{i}"] for i in range(len(names))))
        statements.append(statement)
    return _compound(plan, statements), names, tuple(types), [p.values for p in projections]


def _compound(plan: ir.UnionQuery, statements: list[sa.Select]) -> Any:
    return sa.union_all(*statements) if plan.all else sa.union(*statements)


def _union_type(types: list[StaticType]) -> StaticType:
    present = {t for t in types if t is not S.NULL}
    if not present:
        return S.NULL
    if len(present) == 1:
        return present.pop()
    return S.DYNAMIC


def _as_type(converter: Any, value: Typed, target: StaticType) -> Typed:
    """*value* as a column of type *target* in every branch of a ``UNION``."""
    if value.type is target:
        return value
    if value.type is S.NULL:
        return Typed(sa.cast(sa.null(), sa_type(target, converter.dialect)), target)
    assert target is S.DYNAMIC
    return Typed(sa.type_coerce(converter.to_json(value), converter.dialect.json_type), target)


# -- aggregation -----------------------------------------------------------------------------


def _children(expr: ir.Expr) -> Iterator[Any]:
    for child in ir.children(expr):
        if isinstance(child, ir.Expr):
            yield child


def _is_aggregate(expr: ir.Expr) -> bool:
    return isinstance(expr, ir.CountStar) or (
        isinstance(expr, ir.Func) and expr.name in ir.AGGREGATE_FUNCTIONS
    )


def _has_aggregate(expr: ir.Expr) -> bool:
    """Whether *expr* aggregates (subqueries are other queries: not looked into).

    The IR may share a node in several places (the subject of an extended ``CASE``, 5.4):
    each node is looked at once.
    """
    stack = [expr]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if _is_aggregate(node):
            return True
        if not isinstance(node, _SUBQUERIES):
            stack.extend(_children(node))
    return False


def _local_names(expr: ir.Expr) -> frozenset[str]:
    if isinstance(expr, ir.ListComp | ir.ListPredicate):
        return frozenset({expr.var})
    if isinstance(expr, ir.Reduce):
        return frozenset({expr.acc, expr.var})
    return frozenset()


def _grouped_variables(expr: ir.Expr, local: frozenset[str] = frozenset()) -> bool:
    """Whether *expr* uses a variable of the layer outside every aggregate."""
    if _is_aggregate(expr) or isinstance(expr, _SUBQUERIES):
        return False
    if isinstance(expr, ir.Var):
        return expr.name not in local
    inner = local | _local_names(expr)
    return any(_grouped_variables(c, inner) for c in _children(expr))


def _uses_variables(expr: ir.Expr) -> bool:
    # A subquery may read the outer variables through its patterns (``(m)-->()`` binds no
    # ``Var``): taken as using them, so a subquery grouping key goes to ``GROUP BY`` (WP7).
    return any(isinstance(node, (ir.Var, *_SUBQUERIES)) for node in ir.walk(expr))


def _rewrite(node: Any, replace: Callable[[Any], ir.Expr | None]) -> Any:
    """*node* with every sub-expression for which *replace* returns an expression replaced
    (pre-order: a replaced node is not looked into)."""
    replaced = replace(node) if isinstance(node, ir.Expr) else None
    if replaced is not None:
        return replaced
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        changes = {}
        for f in dataclasses.fields(node):
            if f.name == "type":
                continue
            value = getattr(node, f.name)
            new = _rewrite(value, replace)
            if new is not value:
                changes[f.name] = new
        return dataclasses.replace(node, **changes) if changes else node
    if isinstance(node, tuple):
        items = tuple(_rewrite(v, replace) for v in node)
        return items if any(a is not b for a, b in zip(items, node, strict=True)) else node
    return node


# -- projections (WITH and RETURN) -------------------------------------------------------------


def _bound(ctx: Context, expr: ir.Expr | None, what: str) -> Any | None:
    """``SKIP``/``LIMIT``: a bound integer (literal or parameter)."""
    if expr is None:
        return None
    if isinstance(expr, ir.Lit) and isinstance(expr.value, int) and expr.value < 0:
        # Neo4j rejects it; SQLite would read ``LIMIT -1`` as "no limit". A negative
        # *parameter* is not checked here (D21: the SQL cannot depend on its value).
        raise CypherSyntaxError(f"{what} must be a non-negative integer, got {expr.value}.")
    value = ctx.compiler(NoScope()).compile(expr)
    if value.type is not S.INTEGER:
        raise CypherSyntaxError(f"{what} must be a non-negative integer, got {value.type.value}.")
    if isinstance(expr, ir.Param):
        # The value is only known when the query runs: ``CompiledQuery.bind`` rejects a
        # negative one (D21: the SQL does not depend on it; SQLite reads ``LIMIT -1`` as
        # "no limit").
        ctx.params.bounds[value.sql.key] = what
    elif not isinstance(expr, ir.Lit):
        raise CypherUnsupportedError(
            f"{what} accepts an integer literal or a parameter, not an expression: its value "
            "cannot be checked for being negative. Pass the computed value as a parameter.",
            reason="phase_b",
        )
    return value.sql


def _select(columns: list[Any], layer: Layer) -> sa.Select:
    """``SELECT columns FROM <layer> WHERE <layer>``, correlated with every enclosing
    ``SELECT`` (also as a derived table: a subquery's layers read the outer variables, WP7;
    at the top level nothing encloses it and the SQL is the same)."""
    statement = sa.select(*columns).correlate_except(None)
    if layer.from_ is not None:
        statement = statement.select_from(layer.from_)
    if layer.where:
        statement = statement.where(*layer.where)
    return statement


#: Prefix of the internal names of a projection (never a Cypher variable: those cannot hold
#: a NUL character once bound, and the scopes that use them are private to the projection).
_INTERNAL = "\x00"


@dataclass
class _Projected:
    """A projection compiled over its *source* layer, ready to become a ``SELECT``."""

    source: Layer
    names: tuple[str, ...]
    values: list[Typed]
    #: ``ORDER BY`` keys over *source* (``(key, descending)``), own or kept from before.
    order_keys: list[tuple[Typed, bool]]
    own_order: bool
    where: Any | None
    skip: Any | None
    limit: Any | None
    #: ``DISTINCT`` still to apply on the ``SELECT`` over *source*.
    distinct: bool
    #: ``GROUP BY`` still to apply on the ``SELECT`` over *source* (one-step grouping).
    group_by: list[Any] = field(default_factory=list)
    #: *source* is the closed layer of a grouping whose items are exactly *values*.
    regrouped: bool = False


def _projection(part: ir.With | ir.Return, layer: Layer, ctx: Context) -> _Projected:
    """Compile the items, ``ORDER BY``, ``WHERE``, ``SKIP`` and ``LIMIT`` of *part*."""
    where_expr = part.where if isinstance(part, ir.With) else None
    skip, limit = _bound(ctx, part.skip, "SKIP"), _bound(ctx, part.limit, "LIMIT")
    names = tuple(item.name for item in part.items)
    aggregating = any(_has_aggregate(item.expr) for item in part.items)
    if not aggregating and not part.distinct:
        return _plain(part, layer, ctx, names, where_expr, skip, limit)
    return _grouped(part, layer, ctx, names, aggregating, where_expr, skip, limit)


def _plain(
    part: ir.With | ir.Return,
    layer: Layer,
    ctx: Context,
    names: tuple[str, ...],
    where_expr: ir.Expr | None,
    skip: Any,
    limit: Any,
) -> _Projected:
    """No aggregate, no ``DISTINCT``: everything over the layer itself."""
    compiler = ctx.compiler(LayerResolver(layer.scope, ctx, layer=layer))
    values = [compiler.compile(item.expr) for item in part.items]
    aliased = ctx.compiler(
        LayerResolver(layer.scope, ctx, dict(zip(names, values, strict=True)), layer=layer)
    )
    if part.order:
        order_keys = [(aliased.compile(o.expr), o.descending) for o in part.order]
    else:
        order_keys = list(layer.order_keys)  # a plain projection does not reorder
    where = aliased.condition(where_expr) if where_expr is not None else None
    return _Projected(
        layer, names, values, order_keys, bool(part.order), where, skip, limit, distinct=False
    )


def _grouped(
    part: ir.With | ir.Return,
    layer: Layer,
    ctx: Context,
    names: tuple[str, ...],
    aggregating: bool,
    where_expr: ir.Expr | None,
    skip: Any,
    limit: Any,
) -> _Projected:
    """An aggregate or ``DISTINCT``: group (rule 4) in a first ``SELECT``, then the rest."""
    for expr in [o.expr for o in part.order] + ([where_expr] if where_expr is not None else []):
        if _has_aggregate(expr):
            raise not_yet("aggregates in ORDER BY / WHERE that are not projected items", "WP12")
    inner = ctx.compiler(
        LayerResolver(layer.scope, ctx, layer=layer), aggregate_order=layer.order(ctx.dialect)
    )
    projected: dict[str, Binding] = {}
    group_by: list[Any] = []
    mixed: dict[int, ir.Expr] = {}
    grouping: dict[ir.Expr, str] = {}
    hidden: dict[str, Binding] = {}
    counter = itertools.count()
    first_values: list[Typed | None] = []
    for i, item in enumerate(part.items):
        # Every expression *around* an aggregate is compiled over the grouped layer, where the
        # aggregates are columns: its large operands can then be evaluated once (expressions
        # ``_compile_sharing``), which an aggregate in place does not allow.
        if aggregating and _has_aggregate(item.expr) and not _is_aggregate(item.expr):
            mixed[i] = item.expr
            first_values.append(None)
            continue
        value = inner.compile(item.expr)
        first_values.append(value)
        projected[item.name] = binding_of(value)
        if aggregating and not _has_aggregate(item.expr):
            grouping[item.expr] = item.name
            if _uses_variables(item.expr):
                group_by.extend(group_columns(value))
    rewritten: dict[int, ir.Expr] = {}
    grouping_names: dict[str, str] = {}  # placeholder -> grouping item name

    def split(node: ir.Expr) -> ir.Expr | None:
        if isinstance(node, _SUBQUERIES):
            return node
        if node in grouping and _uses_variables(node):
            placeholder = f"{_INTERNAL}g{next(counter)}"
            grouping_names[placeholder] = grouping[node]
            return ir.Var(placeholder)
        if _is_aggregate(node):
            placeholder = f"{_INTERNAL}a{next(counter)}"
            hidden[placeholder] = binding_of(inner.compile(node))
            return ir.Var(placeholder)
        return None

    for i, expr in mixed.items():
        rewritten[i] = _rewrite(expr, split)
    if not mixed and not part.order and where_expr is None and skip is None and limit is None:
        # One step: the grouping SELECT is the projection.
        values = [v for v in first_values if v is not None]
        return _Projected(
            layer,
            names,
            values,
            [],
            False,
            None,
            None,
            None,
            distinct=part.distinct,
            group_by=group_by if aggregating else [],
        )
    closed = Scope(projected).close(ctx)
    closed_hidden = Scope(hidden).close(ctx)
    statement = _select(closed.columns + closed_hidden.columns, layer)
    if aggregating and group_by:
        statement = statement.group_by(*group_by)
    if part.distinct and not mixed:
        statement = statement.distinct()
    subquery = statement.subquery(ctx.fresh("q"))
    grouped = Layer(scope=closed.reopen(subquery), from_=subquery)
    hidden_scope = closed_hidden.reopen(subquery)
    outer_aliases = {p: typed_of(hidden_scope.get(p), ctx.dialect) for p in hidden}
    outer_aliases.update(
        {p: typed_of(grouped.scope.get(n), ctx.dialect) for p, n in grouping_names.items()}
    )
    mixed_compiler = ctx.compiler(LayerResolver(Scope(), ctx, outer_aliases, layer=grouped))
    values = []
    for i, item in enumerate(part.items):
        if i in rewritten:
            try:
                values.append(mixed_compiler.compile(rewritten[i]))
            except CypherSyntaxError as error:
                if not str(error).startswith("Variable"):
                    raise
                raise CypherSyntaxError(
                    f"Aggregation column {item.name!r} contains implicit grouping expressions: "
                    "outside the aggregates it may only use the grouping keys of the "
                    "projection."
                ) from error
        else:
            values.append(typed_of(grouped.scope.get(item.name), ctx.dialect))
    aliased = ctx.compiler(
        LayerResolver(grouped.scope, ctx, dict(zip(names, values, strict=True)), layer=grouped)
    )
    order_keys = [(aliased.compile(o.expr), o.descending) for o in part.order]
    where = aliased.condition(where_expr) if where_expr is not None else None
    return _Projected(
        grouped,
        names,
        values,
        order_keys,
        bool(part.order),
        where,
        skip,
        limit,
        distinct=part.distinct and bool(mixed),
        regrouped=not mixed,
    )


def _ordered(statement: sa.Select, p: _Projected, ctx: Context, *, final: bool) -> sa.Select:
    """``ORDER BY`` (when it matters here), ``OFFSET`` and ``LIMIT`` of a projection."""
    sliced = p.skip is not None or p.limit is not None
    if p.order_keys and (final or sliced) and not (p.distinct and not p.own_order):
        elements: list[Any] = []
        for key, descending in p.order_keys:
            elements.extend(order_columns(ctx.dialect, key, desc=descending))
        statement = statement.order_by(*elements)
    if p.skip is not None:
        statement = statement.offset(p.skip)
    if p.limit is not None:
        statement = statement.limit(p.limit)
    return statement


def _with(part: ir.With, layer: Layer, ctx: Context) -> Layer:
    """``WITH``: the next layer (rule 2), reading the projected items."""
    p = _projection(part, layer, ctx)
    sliced = p.skip is not None or p.limit is not None
    if p.regrouped and not p.order_keys and not sliced and not p.distinct:
        if p.where is not None:  # the grouping layer is the new one: filter it
            p.source.where.append(p.where)
        return p.source
    items = Scope({n: binding_of(v) for n, v in zip(p.names, p.values, strict=True)})
    keys = Scope({f"o{i}": binding_of(k) for i, (k, _) in enumerate(p.order_keys)})
    late_where = p.where is not None and sliced  # Neo4j: WHERE after ORDER BY/SKIP/LIMIT
    flags = Scope(
        {"w": Binding("value", {"value": p.where}, static_type=S.BOOLEAN)} if late_where else {}
    )
    closed = [items.close(ctx), keys.close(ctx), flags.close(ctx)]
    source = p.source
    statement = _select([c for layer_ in closed for c in layer_.columns], source)
    if p.where is not None and not late_where:
        statement = statement.where(p.where)
    if p.group_by:
        statement = statement.group_by(*p.group_by)
    if p.distinct:
        statement = statement.distinct()
    statement = _ordered(statement, p, ctx, final=False)
    subquery = statement.subquery(ctx.fresh("q"))
    nxt = Layer(scope=closed[0].reopen(subquery), from_=subquery)
    key_scope = closed[1].reopen(subquery)
    descending = [d for _, d in p.order_keys]
    if not p.distinct or p.own_order:
        nxt.order_keys = [
            (typed_of(key_scope.get(f"o{i}"), ctx.dialect), d) for i, d in enumerate(descending)
        ]
    if late_where:
        nxt.where.append(closed[2].reopen(subquery).get("w").columns["value"])
    return nxt


def _final(p: _Projected, values: list[Typed], ctx: Context, *, final: bool) -> sa.Select:
    """The ``SELECT`` of a ``RETURN``: *values* under generated labels (``c0``, ``c1``...).
    *final*: the statement itself (else a branch of a ``UNION``: no order of its own)."""
    statement = _select([v.sql.label(f"c{i}") for i, v in enumerate(values)], p.source)
    if p.group_by:
        statement = statement.group_by(*p.group_by)
    if p.distinct:
        statement = statement.distinct()
    return _ordered(statement, p, ctx, final=final)
