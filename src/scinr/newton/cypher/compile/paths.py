"""Quantified paths, variable-length relationships, named paths and ``SHORTEST`` (00-maestro
4.5; WP8).

``(a)((x WHERE c1)-[r:T WHERE cr]->(y WHERE c2)){m,n}(b)`` (a variable-length relationship
is one already, D15) is compiled into a derived table of ``(a_label, a_key, b_label, b_key)``
(plus the path and the group variables when they are used) that :mod:`.patterns` joins with
``a`` and ``b``. Where each condition applies (03-compilador, WP8):

* ``c1`` on every node a hop leaves from (``a`` included), ``c2`` on every node a hop reaches
  (``b`` included), ``cr`` / ``:T`` / ``{k: v}`` of ``r`` on every relationship; the
  ``WHERE`` of the parenthesized pattern on every hop, with ``x``, ``r`` and ``y`` bound to
  that hop; none of them with zero iterations (``a`` = ``b``);
* a condition on one node is :func:`node_condition` (one ``EXISTS`` on the table of each
  candidate label), so the guard's ``P*`` of every inner node is applied at every step.

Strategies (in this order, 4.5), chosen from the query alone (never from parameter values,
D21):

1. ``ANY SHORTEST`` / ``SHORTEST 1``: not SQL. :class:`ShortestPlan` (``CompiledQuery.shortest``)
   runs a prefix ``SELECT`` of the end pairs, ``navigation/sql/_bfs.py`` ``shortest_path``
   per pair with the callbacks :meth:`ShortestPlan.callbacks`, and the statement reads the
   paths from one JSON parameter. ``ALL SHORTEST`` is rejected: ``shortest_path`` returns one
   path only.
2. **Reach** (``navigation/sql/_walk.py`` ``walk``, ``UNION``: which ends are reached) when
   every type is a tree type (``catalog.TREE_TYPES``: one path between two nodes), or when
   the result does not depend on how many paths there are (the rows of the ``MATCH`` only
   feed a ``DISTINCT`` or an ``EXISTS {}``, :func:`multiplicity_free`) **and** a walk
   reaches the same ends as a trail (``m = 0``; ``m = 1`` on a directed pattern, or when
   ``a`` and ``b`` can never be the same node). Over tree types the walk is taken only when
   the rows do not count (option A of the owner, WP14, ``_TREE_REACH_ONLY_WHEN_FREE``): on
   data that is not a tree (a cycle, a node with two parents) a walk gives an end once per
   walk reaching it, not once per trail as Neo4j does, so when the rows count the trails
   are enumerated. Never with a named path, used group variables, a relationship
   condition, a pattern ``WHERE``, or another relationship of the ``MATCH`` that could be
   the same one. Unbounded: ``UNBOUNDED_HOPS``.
3. **Enumeration**: a recursive CTE with one row per trail (``UNION ALL``; the relationships
   used are in ``trail``), up to ``limits.max_enumeration_hops`` hops (D14, configurable); more, or unbounded, is
   rejected (``reason="limits"``). Over tree types only and a directed pattern (one trail
   per reached node, so no blow-up) a bound up to ``MAX_TREE_ENUMERATION_HOPS`` (64) is
   enumerated, and unbounded stops there (``UNBOUNDED_HOPS``, as the walk): a named path or a
   used group variable over ``HAS_STRUCTURE|HAS_CHILD`` needs the trail. While every node
   has at most one incoming relationship of those types, a directed trail reaches each node
   once even through a cycle (a second arrival would reuse that relationship); an undirected
   one goes round a cycle both ways and multiplies with every cycle, so an undirected pattern
   gets the general limit (WP11). A node with two parents breaks the tree assumption: the
   trails through it multiply, up to the depth limit.

The start of both CTEs is computed once and joined by ``(label, key)``: the nodes of the
candidate labels of ``a`` that pass the conditions of ``a`` that only use ``a`` (its pattern
and the ``AND`` terms of the ``WHERE`` of the ``MATCH``). When ``a`` is restricted by more
than that (bound by an earlier clause, or reached by a relationship) and the layer so far
only joins tables, an enumeration starts instead from ``SELECT DISTINCT`` ``a`` over a copy
of that layer and the conditions of the ``MATCH`` that only read bound variables (option A
(c), ``_CORRELATE_START``); its CTE is then nested in the derived table, since those
conditions may read an enclosing query. ``walk().c.origin`` is the key of the start node
only: one walk per candidate label of ``a``.

A path value is ``[[label, key], [tbl, id], [label, key], ...]`` (``{"$p": ...}``, 4.6.1);
group variables are lists of references (``{"$r": ...}`` / ``{"$n": ...}``) with the
template of their elements (``UNWIND`` gives the entities back).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import sqlalchemy as sa
from sqlalchemy.sql.elements import True_

from ...exceptions import CypherUnsupportedError
from ...navigation.sql import _bfs
from ...navigation.sql._walk import LABEL_SEP, PATH_SEP, UNBOUNDED_HOPS, walk
from .. import catalog, ir
from ..limits import DEFAULT_MAX_SHORTEST_PAIRS, MAX_TREE_ENUMERATION_HOPS
from ..types import StaticType
from .scope import (
    DERIVED,
    Binding,
    Context,
    Layer,
    LayerResolver,
    Scope,
    candidate_labels,
    ordered_labels,
    phase_b,
)

__all__ = [
    "MAX_TREE_ENUMERATION_HOPS",
    "UNBOUNDED_HOPS",
    "Ends",
    "ShortestPlan",
    "multiplicity_free",
    "node_condition",
]

S = StaticType

_ALL_LABELS = frozenset(catalog.LABEL_TABLE)
_SUBQUERIES = (ir.ExistsSub, ir.CountSub, ir.CollectSub, ir.PatternComp)
#: Aggregates whose result does not change when the rows are repeated.
_IDEMPOTENT_AGGREGATES = frozenset({"min", "max"})
#: Keys of the elements of the JSON parameter of a SHORTEST plan (fixed translator names).
_SHORTEST_KEYS = ("a_label", "a_key", "b_label", "b_key", "path", "rels", "xs", "ys")


# --------------------------------------------------------------------------------------------
# Analysis of the query
# --------------------------------------------------------------------------------------------


#: Option A (owner, WP14; on since 2026-12-02 with (c), :data:`_CORRELATE_START`): a pattern
#: over tree types takes the walk only when its rows do not count (:func:`multiplicity_free`);
#: otherwise it enumerates the trails, exact on any data (with ``False``, the walk for every
#: tree pattern: an end repeated once per walk reaching it when the data is not a tree).
_TREE_REACH_ONLY_WHEN_FREE = True

#: (c) of option A: an enumeration whose first node is restricted by more than its own
#: conditions (bound by an earlier clause, reached by a relationship) starts from the distinct
#: nodes of the layer so far (``patterns._bound_starts``, :func:`_bound_start`), not from every
#: candidate: on the synthetic graph of ``scripts/cypher_bench`` the enumeration of a subtree
#: went through all 5,800 ``StructureNode`` to keep 200 (``progreso.md``, WP14).
_CORRELATE_START = True

#: Label of the start select of :func:`_bound_start` (one select for every label of ``a``).
_BOUND = "\x00bound"


def multiplicity_free(parts: Sequence[Any], tail_free: bool) -> set[int]:
    """``id()`` of the ``MATCH`` clauses of *parts* whose row multiplicity cannot change the
    result (4.5, strategy 2).

    Read backwards from the end (*tail_free*: the rows of the end do not matter, as in
    ``EXISTS {}``): a projection with ``DISTINCT`` (and no aggregate), or whose aggregates are
    all ``DISTINCT`` or ``min``/``max``, makes the rows before it free; any other aggregate,
    ``SKIP`` or ``LIMIT`` makes them count; ``FINISH`` returns no row. ``MATCH``, ``UNWIND``
    and ``CALL`` keep the state.
    """
    free = tail_free
    found: set[int] = set()
    for part in reversed(parts):
        if isinstance(part, ir.Finish):
            free = True
        elif isinstance(part, ir.With | ir.Return):
            exprs = [i.expr for i in part.items] + [o.expr for o in part.order]
            aggregates = [a for e in exprs for a in _aggregates(e)]
            if aggregates:
                free = all(
                    isinstance(a, ir.Func) and (a.distinct or a.name in _IDEMPOTENT_AGGREGATES)
                    for a in aggregates
                )
            elif part.distinct:
                free = True
            elif part.skip is not None or part.limit is not None:
                free = False
        elif isinstance(part, ir.Match) and free:
            found.add(id(part))
    return found


def _aggregates(expr: Any) -> list[Any]:
    """The aggregate calls of *expr* (not those of nested subqueries)."""
    if isinstance(expr, ir.CountStar) or (
        isinstance(expr, ir.Func) and expr.name in ir.AGGREGATE_FUNCTIONS
    ):
        return [expr]
    if isinstance(expr, _SUBQUERIES):
        return []
    found: list[Any] = []
    for child in ir.children(expr):
        if isinstance(child, ir.Expr):
            found.extend(_aggregates(child))
    return found


def var_counts(plan: Any) -> dict[str, int]:
    """How many times each variable is mentioned (``ir.Var``) in *plan*, subqueries included."""
    counts: dict[str, int] = {}
    for node in ir.walk(plan):
        if isinstance(node, ir.Var):
            counts[node.name] = counts.get(node.name, 0) + 1
    return counts


def free_names(expr: Any, local: frozenset[str] = frozenset()) -> set[str]:
    """The variables *expr* reads from outside (comprehension variables left out); a subquery
    adds the marker ``"\\x00subquery"`` (its variables are not looked into)."""
    if isinstance(expr, ir.Var):
        return set() if expr.name in local else {expr.name}
    if isinstance(expr, _SUBQUERIES):
        return {"\x00subquery"}
    if isinstance(expr, ir.ListComp | ir.ListPredicate):
        names = free_names(expr.source, local)
        inner = local | {expr.var}
        for part in (expr.where, getattr(expr, "project", None)):
            if part is not None:
                names |= free_names(part, inner)
        return names
    if isinstance(expr, ir.Reduce):
        names = free_names(expr.init, local) | free_names(expr.source, local)
        return names | free_names(expr.expr, local | {expr.acc, expr.var})
    names = set()
    for child in ir.children(expr):
        if isinstance(child, ir.Expr):
            names |= free_names(child, local)
    return names


def _conjuncts(expr: Any) -> list[Any]:
    """The ``AND`` terms of *expr* (``a AND b AND c`` -> ``[a, b, c]``)."""
    if isinstance(expr, ir.Binary) and expr.op == "AND":
        return _conjuncts(expr.left) + _conjuncts(expr.right)
    return [expr]


def _equalities(var: ir.Var, props: tuple[tuple[str, ir.Expr], ...]) -> list[ir.Expr]:
    """A property map ``{k: v}`` of a pattern is ``x.k = v`` (00-maestro 4.2)."""
    return [ir.Compare((ir.Prop(var, key), value), ("=",)) for key, value in props]


def _own(pattern: ir.NodeP | ir.RelP) -> list[ir.Expr]:
    """The conditions of a node or relationship pattern: its ``{k: v}`` and its ``WHERE``."""
    kind = ir.VarKind.NODE if isinstance(pattern, ir.NodeP) else ir.VarKind.RELATIONSHIP
    exprs = _equalities(ir.Var(pattern.var, kind), pattern.props)
    if pattern.where is not None:
        exprs.append(pattern.where)
    return exprs


def _only(exprs: Iterable[Any], names: set[str]) -> bool:
    """Every expression of *exprs* only reads the variables *names* (and parameters)."""
    return all(free_names(e) <= names for e in exprs)


def _overlap(first: ir.RelP, second: ir.RelP) -> bool:
    """Whether two relationship patterns may match the same relationship (by types)."""
    if first.types is None or second.types is None:
        return True
    return bool(set(first.types) & set(second.types))


def _relationships(match: ir.Match) -> list[ir.RelP]:
    """Every relationship pattern of *match* (the inner one of each quantified pattern too)."""
    found: list[ir.RelP] = []
    for path in match.patterns:
        for element in path.elements:
            if isinstance(element, ir.RelP):
                found.append(element)
            elif isinstance(element, ir.Quantified):
                found.append(element.inner[1])
    return found


# --------------------------------------------------------------------------------------------
# Which relationships a pattern may match (uniqueness, 4.2; WP12)
# --------------------------------------------------------------------------------------------

#: Type key of "any type outside ``EDGE_ENDPOINTS``" (an untyped pattern may match one).
_DYNAMIC = "\x00dynamic"

#: A relationship a pattern may match: ``(type key, stored source label, stored target label)``.
Signature = tuple[str, str, str]


def _type_pairs(type_key: str) -> frozenset[tuple[str, str]]:
    """``(source, target)`` primary labels a relationship of *type_key* may join.

    A fixed type: its ``EDGE_ENDPOINTS``. Any other type (named after a model field or a
    predicate, or :data:`_DYNAMIC`): the pairs of the groups of ``DYNAMIC_EDGE_ENDPOINTS``,
    each group on its own (a relationship of such a type belongs to one group).
    """
    known = catalog.EDGE_ENDPOINTS.get(type_key)
    groups = [known] if known is not None else list(catalog.DYNAMIC_EDGE_ENDPOINTS)
    return frozenset((s, t) for sources, targets in groups for s in sources for t in targets)


def _hop_signatures(
    types: tuple[str, ...] | None,
    direction: str,
    near: frozenset[str],
    far: frozenset[str],
) -> list[tuple[str, str, str, str, str]]:
    """Every hop ``near`` -> ``far`` a relationship pattern allows: ``(type key, near label,
    far label, stored source, stored target)``."""
    keys = (*catalog.EDGE_ENDPOINTS, _DYNAMIC) if types is None else types
    hops: list[tuple[str, str, str, str, str]] = []
    for key in keys:
        for source, target in _type_pairs(key):
            if direction in ("out", "both") and source in near and target in far:
                hops.append((key, source, target, source, target))
            if direction in ("in", "both") and target in near and source in far:
                hops.append((key, target, source, source, target))
    return hops


def relationship_signatures(
    rel: ir.RelP, left: frozenset[str], right: frozenset[str]
) -> frozenset[Signature]:
    """The relationships a fixed relationship pattern between nodes of *left* and *right*
    (candidate primary labels) may match."""
    return frozenset(
        h[0:1] + h[3:5] for h in _hop_signatures(rel.types, rel.direction, left, right)
    )


def quantified_signatures(
    q: ir.Quantified, left: frozenset[str], right: frozenset[str]
) -> frozenset[Signature]:
    """The relationships a path of the quantified pattern *q* from a node of *left* to a
    node of *right* may use: a hop ``u -> v`` is on such a path only when ``u`` can be
    reached from *left* and *right* can be reached from ``v`` (labels only, through the
    hops *q* allows)."""
    x, r, y = q.inner
    hops = _hop_signatures(
        r.types,
        r.direction,
        frozenset(candidate_labels(x.label_expr)),
        frozenset(candidate_labels(y.label_expr)),
    )
    forward, backward = set(left), set(right)
    changed = True
    while changed:
        changed = False
        for _, near, far, _, _ in hops:
            if near in forward and far not in forward:
                forward.add(far)
                changed = True
            if far in backward and near not in backward:
                backward.add(near)
                changed = True
    return frozenset(h[0:1] + h[3:5] for h in hops if h[1] in forward and h[2] in backward)


def signatures_overlap(first: frozenset[Signature], second: frozenset[Signature]) -> bool:
    """Whether one relationship may match both sets of signatures."""
    by_ends: dict[tuple[str, str], set[str]] = {}
    for key, source, target in first:
        by_ends.setdefault((source, target), set()).add(key)
    for key, source, target in second:
        for other in by_ends.get((source, target), ()):
            if key == other:
                return True
            # "any type outside EDGE_ENDPOINTS" against a type outside it
            if _DYNAMIC in (key, other) and not (
                key in catalog.EDGE_ENDPOINTS or other in catalog.EDGE_ENDPOINTS
            ):
                return True
    return False


def push_group_predicates(plan: Any) -> Any:
    """Move ``all(x IN g WHERE p(x))`` into the quantified pattern of group variable ``g``.

    An ``AND`` term of the ``WHERE`` of a ``MATCH`` that tests every relationship of the
    group variable of a quantified pattern (or variable-length relationship) of that same
    ``MATCH`` with a predicate that only reads the element (and parameters) is the
    relationship condition ``-[g WHERE p(g)]-`` of each iteration: a path is kept when every
    relationship passes, as ``all`` (``NULL`` for one of them drops the path in both; an empty
    list is ``true`` and a zero-length path has no iteration). The library writes
    ``WHERE all(x IN hr WHERE type(x) STARTS WITH 'HAS_')`` over ``-[hr*1..12]->``; as a
    relationship condition the group variable is no longer read after the pattern, so the
    path can be a reach (4.5 strategy 2) instead of an enumeration limited to 6 hops (D14).
    """
    memo: dict[int, Any] = {}

    def rewrite(node: Any) -> Any:
        key = id(node)
        if key in memo:
            return memo[key]
        result = node
        if dataclasses.is_dataclass(node) and not isinstance(node, type):
            changes = {}
            for f in dataclasses.fields(node):
                if f.name == "type":
                    continue
                value = getattr(node, f.name)
                new = rewrite_value(value)
                if new is not value:
                    changes[f.name] = new
            if changes:
                result = dataclasses.replace(node, **changes)
            if isinstance(result, ir.Match):
                result = _push_into_match(result)
        memo[key] = result
        return result

    def rewrite_value(value: Any) -> Any:
        if isinstance(value, tuple):
            items = tuple(rewrite_value(v) for v in value)
            return value if all(a is b for a, b in zip(items, value, strict=True)) else items
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return rewrite(value)
        return value

    return rewrite(plan)


def _push_into_match(match: ir.Match) -> ir.Match:
    if match.where is None:
        return match
    groups: dict[str, ir.Quantified] = {}
    for path in match.patterns:
        for element in path.elements:
            if isinstance(element, ir.Quantified):
                groups[element.inner[1].var] = element
    if not groups:
        return match
    kept: list[ir.Expr] = []
    pushed: dict[str, list[ir.Expr]] = {}
    for term in _conjuncts(match.where):
        source = term.source if isinstance(term, ir.ListPredicate) else None
        if (
            isinstance(term, ir.ListPredicate)
            and term.kind == "all"
            and isinstance(source, ir.Var)
            and source.kind is ir.VarKind.RELATIONSHIP_GROUP
            and source.name in groups
            and free_names(term.where) <= {term.var}
        ):
            element = ir.Var(source.name, ir.VarKind.RELATIONSHIP)
            pushed.setdefault(source.name, []).append(_substitute(term.where, term.var, element))
        else:
            kept.append(term)
    if not pushed:
        return match
    replaced: dict[int, ir.Quantified] = {}
    for name, conditions in pushed.items():
        q = groups[name]
        x, r, y = q.inner
        where = _and([*([r.where] if r.where is not None else []), *conditions])
        replaced[id(q)] = dataclasses.replace(q, inner=(x, dataclasses.replace(r, where=where), y))
    patterns = tuple(
        dataclasses.replace(path, elements=tuple(replaced.get(id(e), e) for e in path.elements))
        for path in match.patterns
    )
    return dataclasses.replace(match, patterns=patterns, where=_and(kept) if kept else None)


def _and(terms: Sequence[ir.Expr]) -> ir.Expr:
    result = terms[0]
    for term in terms[1:]:
        result = ir.Binary("AND", result, term)
    return result


def _substitute(expr: Any, name: str, value: ir.Expr) -> Any:
    """*expr* with the variable *name* replaced by *value* (not inside a comprehension,
    quantifier or ``reduce`` that declares *name* again). *expr* has no subquery."""
    if isinstance(expr, ir.Var):
        return value if expr.name == name else expr
    if isinstance(expr, ir.ListComp | ir.ListPredicate) and expr.var == name:
        return dataclasses.replace(expr, source=_substitute(expr.source, name, value))
    if isinstance(expr, ir.Reduce) and name in (expr.var, expr.acc):
        return dataclasses.replace(
            expr,
            init=_substitute(expr.init, name, value),
            source=_substitute(expr.source, name, value),
        )
    if not (dataclasses.is_dataclass(expr) and not isinstance(expr, type)):
        return expr
    changes = {}
    for f in dataclasses.fields(expr):
        if f.name == "type":
            continue
        old = getattr(expr, f.name)
        new = _substitute_value(old, name, value)
        if new is not old:
            changes[f.name] = new
    return dataclasses.replace(expr, **changes) if changes else expr


def _substitute_value(old: Any, name: str, value: ir.Expr) -> Any:
    if isinstance(old, tuple):
        items = tuple(_substitute_value(v, name, value) for v in old)
        return old if all(a is b for a, b in zip(items, old, strict=True)) else items
    return _substitute(old, name, value)


# --------------------------------------------------------------------------------------------
# Node conditions inside a CTE
# --------------------------------------------------------------------------------------------


def _one(ctx: Context) -> Any:
    return sa.true().label(DERIVED["one"])


def _int(ctx: Context, value: int) -> Any:
    """An integer constant of the query (a bound ``pN``, cast so both engines type it)."""
    return sa.cast(ctx.params.literal(int(value), S.INTEGER), sa.Integer)


def _node_binding(ctx: Context, label: str, table: Any) -> Binding:
    return Binding(
        "node",
        {"label": ctx.constant(label), "key": table.c[catalog.key_column(label)]},
        labels=frozenset({label}),
        table=table,
        table_label=label,
    )


def _pattern_conditions(
    ctx: Context, patterns: Sequence[ir.NodeP], binding: Binding, layer: Layer
) -> list[Any] | None:
    """The conditions of node *patterns* (label expression, ``{k: v}``, ``WHERE``) on one
    node of a fixed table (*binding*, bound to each pattern variable in *layer*); ``None``
    when a label expression can never match."""
    resolver = LayerResolver(layer.scope, ctx, layer=layer)
    compiler = ctx.compiler(resolver)
    conditions: list[Any] = []
    for pattern in patterns:
        if pattern.label_expr is not None:
            test = resolver.node_condition(binding, pattern.label_expr)
            if isinstance(test, sa.sql.elements.False_):
                return None
            if not isinstance(test, True_):
                conditions.append(test)
        conditions.extend(compiler.condition(e) for e in _own(pattern))
    return conditions


def _has_conditions(pattern: ir.NodeP) -> bool:
    return pattern.label_expr is not None or bool(pattern.props) or pattern.where is not None


def node_condition(
    ctx: Context, label_col: Any, key_col: Any, candidates: frozenset[str], pattern: ir.NodeP
) -> Any | None:
    """The conditions of node *pattern* on the node ``(label_col, key_col)`` of a CTE
    (03-compilador, WP8): ``OR`` of ``label = :pL AND EXISTS (SELECT 1 FROM <table of L> x
    WHERE x.<key> = key AND <conditions on x>)``, one term per candidate label. ``None``
    when the pattern has no condition (any node).

    *pattern* may only read its own variable (and parameters): the caller checks it.
    """
    if not _has_conditions(pattern):
        return None
    terms: list[Any] = []
    for label in ordered_labels(candidates):
        table = catalog.node_table(label).alias(ctx.fresh("n"))
        binding = _node_binding(ctx, label, table)
        layer = Layer(scope=Scope({pattern.var: binding}), from_=table)
        conditions = _pattern_conditions(ctx, [pattern], binding, layer)
        if conditions is None:
            continue
        term = label_col == ctx.constant(label)
        if conditions or layer.where:
            key = table.c[catalog.key_column(label)]
            exists = (
                sa.select(_one(ctx))
                .select_from(layer.from_)
                .where(key == key_col, *layer.where, *conditions)
                .exists()
            )
            term = sa.and_(term, exists)
        terms.append(term)
    return sa.or_(*terms) if terms else sa.false()


# --------------------------------------------------------------------------------------------
# The inner pattern
# --------------------------------------------------------------------------------------------


@dataclass
class _Inner:
    """What the compilation of one quantified pattern needs to know about it."""

    q: ir.Quantified
    x: ir.NodeP
    r: ir.RelP
    y: ir.NodeP
    cand_x: frozenset[str]
    cand_y: frozenset[str]
    codes: tuple[str, ...]
    #: The conditions of ``x`` / ``y`` only read that node (:func:`node_condition` applies).
    x_alone: bool
    y_alone: bool

    @property
    def step_conditions(self) -> bool:
        """A condition of a hop that needs more than one node: ``cr``, the pattern ``WHERE``,
        or a node condition that reads another inner variable."""
        r = self.r
        return (
            bool(r.props)
            or r.where is not None
            or self.q.where is not None
            or not self.x_alone
            or not self.y_alone
        )

    @property
    def names(self) -> tuple[str, str, str]:
        return (self.x.var, self.r.var, self.y.var)


def _inner(q: ir.Quantified) -> _Inner:
    """Check the inner pattern of *q* and work out its candidates and edge tables."""
    from .patterns import _edge_tables, _endpoint_labels

    x, r, y = q.inner
    if x.var == y.var:
        raise phase_b("a quantified path pattern whose two nodes are the same variable")
    inner_names = {x.var, r.var, y.var}
    exprs = [*_own(x), *_own(r), *_own(y), *([q.where] if q.where is not None else [])]
    for expr in exprs:
        names = free_names(expr)
        if "\x00subquery" in names:
            raise phase_b("subqueries inside a quantified path pattern")
        if not names <= inner_names:
            raise phase_b(
                "conditions inside a quantified path pattern that use variables declared "
                "outside it (move them to the WHERE of the MATCH)"
            )
    ends = _endpoint_labels(r)
    if ends is None:
        near = far = _ALL_LABELS
    else:
        sources, targets = ends
        near, far = {
            "out": (sources, targets),
            "in": (targets, sources),
            "both": (sources | targets, sources | targets),
        }[r.direction]
    cand_x = frozenset(candidate_labels(x.label_expr)) & near
    cand_y = frozenset(candidate_labels(y.label_expr)) & far
    codes = tuple(code for _, code in _edge_tables(cand_x, cand_y))
    return _Inner(
        q,
        x,
        r,
        y,
        cand_x,
        cand_y,
        codes,
        x_alone=_only(_own(x), {x.var}),
        y_alone=_only(_own(y), {y.var}),
    )


@dataclass(frozen=True)
class _Hop:
    """One recursive branch of a hop: the oriented relationships and their columns."""

    from_: Any
    tbl: Any
    id: Any
    near_label: Any
    near_key: Any
    far_label: Any
    far_key: Any
    conditions: tuple[Any, ...] = ()


def _hops(ctx: Context, inner: _Inner) -> list[_Hop]:
    """The relationships one hop may follow, oriented ``near`` -> ``far``.

    SQLite gets one recursive ``SELECT`` per table and orientation (each joins on its own
    indexed columns, as ``walk``); Postgres one over ``edges_both`` / ``edge_union``
    (``Dialect.recursive_branches``).
    """
    from .patterns import _edges, _type_filter

    rel = inner.r
    tables = {
        catalog.EDGES_TBL: catalog.edge_table(),
        catalog.CATALOG_EDGES_TBL: catalog.catalog_edge_table(),
    }
    pairs = [(tables[code], code) for code in inner.codes]
    if not ctx.dialect.recursive_branches:
        edges = _edges(ctx, rel, pairs)
        return [
            _Hop(
                edges.from_,
                edges.tbl,
                edges.from_.c.id,
                edges.near_label,
                edges.near_key,
                edges.far_label,
                edges.far_key,
                edges.filters,
            )
        ]
    orientations = ("out", "in") if rel.direction == "both" else (rel.direction,)
    types = [ctx.constant(t) for t in rel.types] if rel.types is not None else None
    hops: list[_Hop] = []
    for table, code in pairs:
        for i, orientation in enumerate(orientations):
            alias = table.alias(ctx.fresh("e"))
            src, dst = (alias.c.src_label, alias.c.src_key), (alias.c.dst_label, alias.c.dst_key)
            near, far = (src, dst) if orientation == "out" else (dst, src)
            conditions: list[Any] = []
            if types is not None:
                conditions.append(_type_filter(alias, types))
            if i == 1:  # a self-loop once (as ``edges_both``)
                conditions.append(sa.not_(sa.and_(src[0] == dst[0], src[1] == dst[1])))
            hops.append(_Hop(alias, ctx.constant(code), alias.c.id, *near, *far, tuple(conditions)))
    if len(hops) > 1:
        ctx.add_branches(len(hops))
    return hops


def _step_condition(ctx: Context, inner: _Inner, near: tuple[Any, Any], hop: _Hop) -> Any | None:
    """The conditions of one hop that need ``x``, ``r`` and ``y`` together (``cr``, the
    pattern ``WHERE``, node conditions that read another inner variable), with the three
    bound to the hop (rule 3 joins the node tables): ``EXISTS`` over those joins, or the
    condition itself when it needs none."""
    if not inner.step_conditions:
        return None
    x_binding = Binding("node", {"label": near[0], "key": near[1]}, labels=inner.cand_x)
    y_binding = Binding("node", {"label": hop.far_label, "key": hop.far_key}, labels=inner.cand_y)
    r = inner.r
    r_binding = Binding(
        "relationship",
        {"tbl": hop.tbl, "id": hop.id},
        labels=frozenset(r.types or ()),
        table=hop.from_,
        any_type=r.types is None,
        edge_tables=inner.codes,
    )
    layer = Layer(scope=Scope({inner.x.var: x_binding, r.var: r_binding, inner.y.var: y_binding}))
    resolver = LayerResolver(layer.scope, ctx, layer=layer)
    compiler = ctx.compiler(resolver)
    conditions: list[Any] = []
    for pattern, binding, alone in (
        (inner.x, x_binding, inner.x_alone),
        (inner.y, y_binding, inner.y_alone),
    ):
        if alone:
            continue  # node_condition
        if pattern.label_expr is not None:
            conditions.append(resolver.node_condition(binding, pattern.label_expr))
        conditions.extend(compiler.condition(e) for e in _own(pattern))
    conditions.extend(compiler.condition(e) for e in _own(r))
    if inner.q.where is not None:
        conditions.append(compiler.condition(inner.q.where))
    if layer.from_ is None:
        return sa.and_(*layer.where, *conditions)
    return sa.select(_one(ctx)).select_from(layer.from_).where(*layer.where, *conditions).exists()


# --------------------------------------------------------------------------------------------
# The ends of a quantified pattern
# --------------------------------------------------------------------------------------------


@dataclass
class Ends:
    """The derived table of a quantified pattern: one row per path (enumeration, SHORTEST)
    or per reached end (reach), joined by :mod:`.patterns` with ``a`` and ``b``."""

    from_: Any
    a_label: Any
    a_key: Any
    b_label: Any
    b_key: Any
    #: The path from ``a`` to ``b`` (``[[label, key], [tbl, id], ...]``; with ``a`` when the
    #: caller asked for the head) or ``None``.
    steps: Any | None = None
    #: The relationships of the path (``Dialect.trail_empty``), for uniqueness.
    trail: Any | None = None
    #: group variable -> (JSON list column, template of its elements).
    groups: dict[str, tuple[Any, Binding]] = field(default_factory=dict)
    #: Candidate labels of the nodes of the path and template of its relationships.
    node_labels: frozenset[str] = frozenset()
    relationship_template: Binding | None = None
    #: Conditions of the ``MATCH`` (IR objects: ``AND`` terms of its ``WHERE``, the ``WHERE``
    #: of the pattern of ``a``) that the start nodes passed already (:func:`_start_selects`):
    #: every row of the derived table has such an ``a``, so the layer need not test them
    #: again (WP14: on SQLite each copy is pushed into every branch of an ``any_node``).
    applied: tuple[Any, ...] = ()


def _templates(inner: _Inner, a: Binding) -> tuple[Binding, Binding, Binding, frozenset[str]]:
    """Templates of ``x``, ``y`` and ``r`` elements and the labels of every path node."""
    r = inner.r
    rel = Binding(
        "relationship",
        {},
        labels=frozenset(r.types or ()),
        any_type=r.types is None,
        edge_tables=inner.codes,
    )
    labels = a.labels | inner.cand_x | inner.cand_y
    x = Binding("node", {}, labels=inner.cand_x | a.labels)
    y = Binding("node", {}, labels=inner.cand_y)
    return x, y, rel, labels


def _start_selects(
    ctx: Context,
    a: Binding,
    a_pattern: ir.NodeP,
    inner: _Inner,
    match: ir.Match | None,
    *,
    hops: bool,
) -> tuple[list[tuple[str, sa.Select]], tuple[Any, ...]]:
    """``(label, SELECT label, key)`` of the start nodes, one per candidate label of ``a``,
    and the conditions of the ``MATCH`` they apply (``Ends.applied``).

    Uncorrelated: the conditions of ``a`` that only read ``a`` (its pattern, the ``AND``
    terms of the ``MATCH`` ``WHERE``) are applied here; the others stay in the layer.
    *hops*: every path has at least one hop, so ``a`` must be a source of the inner types.
    """
    labels = a.labels & inner.cand_x if hops else a.labels
    own = [e for e in _own(a_pattern) if _only([e], {a_pattern.var})]
    # The same IR objects as in the MATCH (the property-map equalities are built anew: not these).
    applied = (
        [own[-1]] if own and a_pattern.where is not None and own[-1] is a_pattern.where else []
    )
    if match is not None and match.where is not None:
        terms = [c for c in _conjuncts(match.where) if _only([c], {a_pattern.var})]
        own.extend(terms)
        applied.extend(terms)
    candidates = [
        label
        for label in ordered_labels(labels)
        if _pattern_conditions(
            ctx,
            [ir.NodeP(a_pattern.var, a_pattern.label_expr, (), None)],
            *_probe(ctx, a_pattern.var, label),
        )
        is not None
    ]
    # Without conditions of its own, a start per label is small (and reads no _doc).
    shared = _shared_start(ctx, a_pattern, candidates, own) if len(candidates) > 1 and own else None
    selects: list[tuple[str, sa.Select]] = []
    for label in candidates:
        if shared is not None:  # the conditions of ``a`` are compiled once (_shared_start)
            selects.append(
                (
                    label,
                    sa.select(
                        sa.cast(ctx.constant(label), sa.Text).label("label"),
                        shared.c.key.label("key"),
                    ).where(shared.c.label == ctx.constant(label)),
                )
            )
            continue
        table = catalog.node_table(label).alias(ctx.fresh("n"))
        binding = _node_binding(ctx, label, table)
        layer = Layer(scope=Scope({a_pattern.var: binding}), from_=table)
        label_only = ir.NodeP(a_pattern.var, a_pattern.label_expr, (), None)
        conditions = _pattern_conditions(ctx, [label_only], binding, layer)
        assert conditions is not None  # checked above
        compiler = ctx.compiler(LayerResolver(layer.scope, ctx, layer=layer))
        conditions.extend(compiler.condition(e) for e in own)
        key = table.c[catalog.key_column(label)]
        select = sa.select(
            sa.cast(ctx.constant(label), sa.Text).label("label"), key.label("key")
        ).select_from(layer.from_)
        if layer.where or conditions:
            select = select.where(*layer.where, *conditions)
        selects.append((label, select))
    if len(selects) > 1 and shared is None:  # any_node counted the shared start's branches
        ctx.add_branches(len(selects))
    # No candidate: the conditions were never compiled; the layer keeps them (no rows anyway).
    return selects, tuple(applied) if selects else ()


def _probe(ctx: Context, var: str, label: str) -> tuple[Binding, Layer]:
    """A node of *label* bound to *var* in a layer of its own (to test a label expression)."""
    table = catalog.node_table(label).alias(ctx.fresh("n"))
    binding = _node_binding(ctx, label, table)
    return binding, Layer(scope=Scope({var: binding}), from_=table)


def _shared_start(ctx: Context, a_pattern: ir.NodeP, candidates: list[str], own: list[Any]) -> Any:
    """The start nodes of several candidate labels as one CTE ``(label, key)``: the
    conditions of ``a`` (label expression and *own*) compiled once, over an ``any_node`` of
    the candidates, instead of once per label (a condition repeated per label multiplied the
    SQL by the number of labels: 16 for a node without a label)."""
    from .patterns import any_node  # patterns imports this module

    table = any_node(ctx, candidates, document=ctx.needs_document(a_pattern.var))
    binding = Binding(
        "node",
        {"label": table.c[DERIVED["label"]], "key": table.c[DERIVED["key"]]},
        labels=frozenset(candidates),
        table=table,
        table_label=None,
    )
    layer = Layer(scope=Scope({a_pattern.var: binding}), from_=table)
    label_only = ir.NodeP(a_pattern.var, a_pattern.label_expr, (), None)
    conditions = _pattern_conditions(ctx, [label_only], binding, layer) or []
    compiler = ctx.compiler(LayerResolver(layer.scope, ctx, layer=layer))
    conditions.extend(compiler.condition(e) for e in own)
    select = sa.select(
        binding.columns["label"].label("label"), binding.columns["key"].label("key")
    ).select_from(layer.from_)
    if layer.where or conditions:
        select = select.where(*layer.where, *conditions)
    # One reference per candidate label: SQLite would copy the CTE into each one (and then
    # push its conditions into each branch of the any_node of every copy: labels squared;
    # 3 s and 3M VM instructions to prepare a guarded `(o)-[*1..1]->(s)`, WP14). It is
    # evaluated once instead, as Postgres does for a CTE referenced more than once.
    return select.cte(ctx.fresh("start")).prefix_with("MATERIALIZED", dialect="sqlite")


def _no_start(ctx: Context) -> tuple[str, sa.Select]:
    """A start with no node (``a`` can have no label here): no rows."""
    label = "Document"
    table = catalog.node_table(label).alias(ctx.fresh("n"))
    select = sa.select(
        sa.cast(ctx.constant(label), sa.Text).label("label"),
        table.c[catalog.key_column(label)].label("key"),
    ).where(sa.false())
    return label, select


def _node_ref(ctx: Context, label: Any, key: Any) -> Any:
    d = ctx.dialect
    return d.json_reference(
        "$n", [d.to_json_value(label, "string"), d.to_json_value(key, "string")]
    )


def _rel_ref(ctx: Context, tbl: Any, id_: Any) -> Any:
    d = ctx.dialect
    return d.json_reference("$r", [d.to_json_value(tbl, "string"), d.to_json_value(id_, "integer")])


def _pair(ctx: Context, first: Any, second: Any, second_kind: str = "string") -> Any:
    d = ctx.dialect
    return d.json_array([d.to_json_value(first, "string"), d.to_json_value(second, second_kind)])  # type: ignore[arg-type]


def _bound_start(
    ctx: Context, a: Binding, inner: _Inner, rows: sa.Select, *, hops: bool
) -> sa.Select:
    """The start of an enumeration from the nodes ``a`` of the rows of the layer so far
    (*rows*: ``SELECT DISTINCT label, key`` of ``a`` over that layer, from
    ``patterns._bound_starts``), instead of every candidate start that passes the conditions
    of ``a`` alone (:func:`_start_selects`). Only the labels a hop can leave from are kept,
    as there (*hops*)."""
    if hops and not a.labels <= inner.cand_x:
        label = rows.selected_columns.label
        allowed = ordered_labels(a.labels & inner.cand_x)
        rows = rows.where(
            sa.or_(*[label == ctx.constant(name) for name in allowed]) if allowed else sa.false()
        )
    return rows


def _enumeration(
    ctx: Context,
    inner: _Inner,
    starts: list[tuple[str, sa.Select]],
    *,
    head: bool,
    track: bool,
    groups: list[tuple[str, str, Binding]],
    max_hops: int,
    reach: bool = False,
    nested: bool = False,
) -> Ends:
    """Plantilla B (03-compilador, WP8): one row per trail of ``m..max_hops`` hops.

    *reach*: one row per ``(start, reached node, depth)`` instead (``UNION``, no trail): the
    reach of strategy 2 for a pattern with conditions on its hops, which ``walk`` cannot
    apply.

    *nested*: the start reads the layer (:func:`_bound_start`), whose conditions may refer
    to an enclosing query: the recursive CTE goes inside the derived table (``WITH`` of the
    subquery) instead of the ``WITH`` of the statement.
    """
    d = ctx.dialect
    q = inner.q
    selects = [s for _, s in starts or [_no_start(ctx)]]
    start = (selects[0] if len(selects) == 1 else sa.union_all(*selects)).subquery(ctx.fresh("s"))
    columns: list[Any] = [
        start.c.label.label("a_label"),
        start.c.key.label("a_key"),
        start.c.label.label("label"),
        start.c.key.label("key"),
        _int(ctx, 0).label("depth"),
    ]
    if not reach:
        columns.append(d.trail_empty().label("trail"))
    if track:
        first = [_pair(ctx, start.c.label, start.c.key)] if head else []
        columns.append(d.json_array(first).label("steps"))
    for i, _ in enumerate(groups):
        columns.append(d.json_array([]).label(f"g{i}"))
    cte = (
        sa.select(*columns)
        .select_from(start)
        .cte(ctx.fresh("enum"), recursive=True, nesting=nested)
    )
    recursive = []
    for hop in _hops(ctx, inner):
        token = sa.cast(hop.tbl, sa.Text) + ctx.constant(":") + sa.cast(hop.id, sa.Text)
        step: list[Any] = [
            cte.c.a_label,
            cte.c.a_key,
            hop.far_label,
            hop.far_key,
            cte.c.depth + _int(ctx, 1),
        ]
        if not reach:
            step.append(d.trail_add(cte.c.trail, token))
        if track:
            step.append(
                d.json_append(
                    cte.c.steps,
                    [
                        _pair(ctx, hop.tbl, hop.id, "integer"),
                        _pair(ctx, hop.far_label, hop.far_key),
                    ],
                )
            )
        for i, (_, kind, _template) in enumerate(groups):
            if kind == "x":
                item = _node_ref(ctx, cte.c.label, cte.c.key)
            elif kind == "y":
                item = _node_ref(ctx, hop.far_label, hop.far_key)
            else:
                item = _rel_ref(ctx, hop.tbl, hop.id)
            step.append(d.json_append(cte.c[f"g{i}"], [item]))
        conditions: list[Any] = [cte.c.depth < _int(ctx, max_hops), *hop.conditions]
        if not reach:
            conditions.append(sa.not_(d.trail_has(cte.c.trail, token)))
        if inner.x_alone:
            c1 = node_condition(ctx, cte.c.label, cte.c.key, inner.cand_x, inner.x)
            if c1 is not None:
                conditions.append(c1)
        if inner.y_alone:
            c2 = node_condition(ctx, hop.far_label, hop.far_key, inner.cand_y, inner.y)
            if c2 is not None:
                conditions.append(c2)
        joint = _step_condition(ctx, inner, (cte.c.label, cte.c.key), hop)
        if joint is not None:
            conditions.append(joint)
        joined = cte.join(
            hop.from_, sa.and_(hop.near_label == cte.c.label, hop.near_key == cte.c.key)
        )
        recursive.append(sa.select(*step).select_from(joined).where(*conditions))
    cte = cte.union(*recursive) if reach else cte.union_all(*recursive)
    out: list[Any] = [
        cte.c.a_label,
        cte.c.a_key,
        cte.c.label.label("b_label"),
        cte.c.key.label("b_key"),
    ]
    if reach:  # one row per reached end, as ``_reach``
        ends = (
            sa.select(*out)
            .where(cte.c.depth >= _int(ctx, q.min))
            .distinct()
            .subquery(ctx.fresh("q"))
        )
        return Ends(ends, ends.c.a_label, ends.c.a_key, ends.c.b_label, ends.c.b_key)
    out.append(cte.c.trail)
    if track:
        out.append(cte.c.steps)
    out.extend(cte.c[f"g{i}"] for i in range(len(groups)))
    ends = sa.select(*out).where(cte.c.depth >= _int(ctx, q.min)).subquery(ctx.fresh("q"))
    return Ends(
        ends,
        ends.c.a_label,
        ends.c.a_key,
        ends.c.b_label,
        ends.c.b_key,
        steps=ends.c.steps if track else None,
        trail=ends.c.trail,
        groups={name: (ends.c[f"g{i}"], template) for i, (name, _, template) in enumerate(groups)},
    )


def _reach(ctx: Context, inner: _Inner, starts: list[tuple[str, sa.Select]]) -> Ends:
    """Plantilla A (03-compilador, WP8): the ends a walk reaches (``walk``, ``UNION``).

    One walk per candidate label of ``a``: ``walk().c.origin`` is the key of the start node
    only, and keys of different labels may coincide.
    """
    q, rel = inner.q, inner.r
    max_hops = q.max if q.max is not None else UNBOUNDED_HOPS
    edge_table = catalog.all_edges_view() if catalog.CATALOG_EDGES_TBL in inner.codes else None

    def guard(cte: Any) -> Any:
        conditions = []
        c1 = node_condition(ctx, cte.c.label, cte.c.key, inner.cand_x, inner.x)
        if c1 is not None:
            conditions.append(c1)
        c2 = node_condition(ctx, cte.c.label, cte.c.key, inner.cand_y, inner.y)
        if c2 is not None:
            conditions.append(sa.or_(cte.c.depth == _int(ctx, 0), c2))
        return sa.and_(*conditions)

    guarded = _has_conditions(inner.x) or _has_conditions(inner.y)
    # A walk() has one branch per edge table and direction (``navigation/sql/_walk.py``
    # ``_branches``: ``all_edges`` is ``edges`` + ``catalog_edges``; ``both`` is out + in),
    # joined by UNION in the recursive step: they count towards the limit of 5.4 like the
    # branches of ``_hops``.
    walk_branches = (2 if edge_table is not None else 1) * (2 if rel.direction == "both" else 1)
    selects = []
    for label, start in starts or [_no_start(ctx)]:
        if walk_branches > 1:
            ctx.add_branches(walk_branches)
        cte = walk(
            start,
            max_hops=max_hops,
            direction=rel.direction,
            types=sorted(rel.types) if rel.types is not None else None,
            no_backtrack=rel.direction == "both",
            guard=guard if guarded else None,
            name=ctx.fresh("w"),
            edge_table=edge_table,
            dialect=ctx.dialect,
        )
        conditions = [cte.c.depth >= _int(ctx, q.min)]
        c2 = node_condition(ctx, cte.c.label, cte.c.key, inner.cand_y, inner.y)
        if c2 is not None:
            conditions.append(sa.or_(cte.c.depth == _int(ctx, 0), c2))
        selects.append(
            sa.select(
                sa.cast(ctx.constant(label), sa.Text).label("a_label"),
                cte.c.origin.label("a_key"),
                cte.c.label.label("b_label"),
                cte.c.key.label("b_key"),
            ).where(*conditions)
        )
    if len(selects) > 1:
        ctx.add_branches(len(selects))
    ends = (selects[0] if len(selects) == 1 else sa.union_all(*selects)).subquery(ctx.fresh("q"))
    return Ends(ends, ends.c.a_label, ends.c.a_key, ends.c.b_label, ends.c.b_key)


def quantified_ends(
    q: ir.Quantified,
    a: Binding,
    a_pattern: ir.NodeP,
    b_labels: frozenset[str],
    *,
    match: ir.Match,
    ctx: Context,
    head: bool,
    track: bool,
    fixed_overlap: bool,
    bound_starts: Callable[[], sa.Select | None] | None = None,
) -> Ends:
    """The derived table of the quantified pattern *q* after node ``a`` (see the module
    docstring for the strategy).

    *b_labels*: candidate labels of ``b``. *head*: the path column starts with ``a`` (the
    pattern is the first element after the first node of a named path). *track*: the path
    is named. *fixed_overlap*: another relationship of the ``MATCH`` may be one of the path
    (uniqueness needs the trail). *bound_starts*: when ``a`` is restricted by more than its
    own conditions (bound by an earlier clause, reached by a relationship), builds
    ``SELECT DISTINCT label, key`` of ``a`` over the layer so far (``None``: not possible);
    an enumeration then starts from those nodes only (:func:`_bound_start`, WP14 option A
    (c)), not from every candidate of ``a``.
    """
    inner = _inner(q)
    x_t, y_t, r_t, labels = _templates(inner, a)
    used = _used_outside(ctx, q, inner)
    groups = [
        (name, kind, template)
        for name, kind, template in (
            (inner.x.var, "x", x_t),
            (inner.r.var, "r", r_t),
            (inner.y.var, "y", y_t),
        )
        if used.get(name, 0) > 0
    ]
    rel = inner.r
    tree = rel.types is not None and set(rel.types) <= catalog.TREE_TYPES
    free = id(match) in ctx.free_matches
    m = q.min
    same_end = bool(a.labels & b_labels)
    # Tree types: one trail per reached node only while the data is a tree; with option A
    # (_TREE_REACH_ONLY_WHEN_FREE) the enumeration when the rows count.
    tree_reach = tree and (free or not _TREE_REACH_ONLY_WHEN_FREE)
    exact = tree_reach or (
        free and (m == 0 or (m == 1 and (rel.direction != "both" or not same_end)))
    )
    reach = exact and not track and not groups and not fixed_overlap and q.max != 0
    rows = None
    if bound_starts is not None and _CORRELATE_START and not (reach and not inner.step_conditions):
        # the enumeration CTE (also a reach with hop conditions); walk() takes a plain SELECT
        rows = bound_starts()
    if rows is None:
        starts, applied = _start_selects(ctx, a, a_pattern, inner, match, hops=m >= 1)
    else:  # the conditions of ``a`` stay in the layer too
        starts, applied = [(_BOUND, _bound_start(ctx, a, inner, rows, hops=m >= 1))], ()
    if reach and inner.step_conditions:
        # A walk whose every hop passes the hop's conditions reaches the same ends as such a
        # trail (its shortest sub-walk is a path, and each hop keeps its own x, r, y), but
        # ``walk`` only tests nodes: the hops of the enumeration, deduplicated (WP12).
        limit = q.max if q.max is not None else UNBOUNDED_HOPS
        ends = _enumeration(
            ctx,
            inner,
            starts,
            head=False,
            track=False,
            groups=[],
            max_hops=limit,
            reach=True,
            nested=rows is not None,
        )
    elif reach:
        ends = _reach(ctx, inner, starts)
    else:
        _check_enumeration_bound(ctx, q, tree=tree and rel.direction != "both", tree_types=tree)
        limit = q.max if q.max is not None else MAX_TREE_ENUMERATION_HOPS
        ends = _enumeration(
            ctx,
            inner,
            starts,
            head=head,
            track=track,
            groups=groups,
            max_hops=limit,
            nested=rows is not None,
        )
    ends.node_labels = labels
    ends.relationship_template = r_t
    ends.applied = applied
    return ends


def _check_enumeration_bound(
    ctx: Context, q: ir.Quantified, *, tree: bool, tree_types: bool
) -> None:
    """Reject an enumeration whose upper bound is too large (5.4, D14; WP11).

    *tree*: the pattern only follows tree types and is directed: one trail per reached node
    (as many rows as the walk), so up to ``MAX_TREE_ENUMERATION_HOPS``, the stand-in of the
    walk for an unbounded path. Otherwise the configured ``max_enumeration_hops``, bounded
    explicitly.
    *tree_types*: only tree types, in any direction (for the message).

    Raises:
        CypherUnsupportedError: ``reason="limits"``.
    """
    if tree:
        if q.max is not None and q.max > MAX_TREE_ENUMERATION_HOPS:
            raise CypherUnsupportedError(
                f"This quantified path (or variable-length relationship) has an upper bound "
                f"of {q.max}; over tree relationship types every path is enumerated up to "
                f"{MAX_TREE_ENUMERATION_HOPS} hops (for example *1..{MAX_TREE_ENUMERATION_HOPS}"
                " or *1.. without a bound). Without a path variable or used group variables, "
                "the reached nodes can be looked up with any bound.",
                reason="limits",
            )
        return
    max_hops = ctx.limits.max_enumeration_hops
    if q.max is not None and q.max <= max_hops:
        return
    bound = "no upper bound" if q.max is None else f"an upper bound of {q.max}"
    undirected = (
        " Over tree relationship types, only a directed pattern (-> or <-) can go deeper."
        if tree_types
        else ""
    )
    raise CypherUnsupportedError(
        f"This quantified path (or variable-length relationship) has {bound}; here "
        f"every path is enumerated, which needs an upper bound of at most "
        f"{max_hops} hops (for example *1..{max_hops} or {{1,{max_hops}}}; the limit is "
        "cypher_max_enumeration_hops / CYPHER_MAX_ENUMERATION_HOPS). Without a path variable, used group "
        "variables, relationship conditions or another relationship of the MATCH that "
        "could be the same, a lower bound of 0 or 1 and a result that only depends on "
        "which nodes are reached (RETURN DISTINCT, count(DISTINCT ...), "
        f"EXISTS {{ ... }}) can use any bound.{undirected}",
        reason="limits",
    )


def _used_outside(ctx: Context, q: ir.Quantified, inner: _Inner) -> dict[str, int]:
    """How many times each inner variable of *q* is mentioned outside *q* (an anonymous one,
    or one only read by the conditions inside the pattern: ``0``)."""
    inside: dict[str, int] = {}
    for node in ir.walk(q):
        if isinstance(node, ir.Var):
            inside[node.name] = inside.get(node.name, 0) + 1
    return {name: ctx.var_counts.get(name, 0) - inside.get(name, 0) for name in inner.names}


# --------------------------------------------------------------------------------------------
# SHORTEST (D18)
# --------------------------------------------------------------------------------------------


#: A hop of a shortest path: (node nearer the start, node nearer the goal).
_Hop2 = tuple[tuple[str, str], tuple[str, str]]


@dataclass
class _PassableLabel:
    table: Any
    key: Any
    conditions: list[Any]


@dataclass
class ShortestPlan:
    """``MATCH [p =] ANY SHORTEST (a)(...){m,n}(b)`` (00-maestro 4.5 strategy 1, D18).

    ``cypher/run.py`` (WP10) runs it on the ``AsyncConnection`` of the execution:

    1. :attr:`prefix` (``a_label, a_key, b_label, b_key, same``): the end pairs, each end with
       its own conditions and the ``WHERE`` of the ``MATCH`` (which may only read ``a``,
       ``b`` and parameters); a pair of two different nodes also needs ``c1`` on ``a`` and
       ``c2`` on ``b`` (the path has a hop);
    2. per pair, ``_bfs.shortest_path({a}, {b})`` with the callbacks of :meth:`callbacks`:
       ``neighbours`` follows the relationships of the inner pattern (out of the start side,
       into the goal side of a directed pattern), ``passable`` applies ``c1 AND c2`` of the
       inner nodes; a pair of one node is the path of zero hops when ``m = 0``;
    3. :attr:`CompiledQuery.statement` with the paths in the JSON parameter :attr:`param`
       (:meth:`find_paths` returns its value).

    Ties between shortest paths: the smallest path string (``_bfs``); between parallel
    relationships of one hop: the smallest ``(tbl, id)``.
    """

    prefix: sa.Select
    param: str
    direction: str
    types: tuple[str, ...] | None
    codes: tuple[str, ...]
    min_hops: int
    max_hops: int
    #: Candidate label -> conditions of an inner node of that label; ``None``: every node.
    passable_labels: dict[str, _PassableLabel] | None

    def callbacks(
        self,
        connection: Any,
        params: Mapping[str, Any],
        starts: Iterable[_bfs.Node],
        goals: Iterable[_bfs.Node],
    ) -> tuple[_bfs.Neighbours, _bfs.Passable | None, dict[_Hop2, tuple[str, int]]]:
        """``(neighbours, passable, edges)`` for one search from *starts* to *goals* on
        *connection* (an ``AsyncConnection``), with the statement parameters *params*.

        *edges* collects, for every hop the search saw (``(node nearer the start, node nearer
        the goal)``), the smallest ``(tbl, id)`` of a relationship that makes it.

        A directed pattern follows outgoing relationships from the start side and incoming
        ones from the goal side: a batch is of the side whose reached nodes hold it (the
        sides never share a node while the search goes on); anything else is an error.
        """
        forward: set[_bfs.Node] = set(starts)
        backward: set[_bfs.Node] = set(goals)
        edges: dict[_Hop2, tuple[str, int]] = {}
        plan = self

        async def neighbours(batch: Sequence[_bfs.Node]) -> list[tuple[_bfs.Node, _bfs.Node]]:
            nodes = set(batch)
            if nodes <= forward and not nodes & backward:
                side = "forward"
            elif nodes <= backward and not nodes & forward:
                side = "backward"
            else:
                raise RuntimeError("SHORTEST: a frontier batch of no single side")
            if plan.direction == "both":
                ways = ("out", "in")
            elif (plan.direction == "out") == (side == "forward"):
                ways = ("out",)
            else:
                ways = ("in",)
            statement = plan._neighbours_statement(batch, ways)
            pairs: list[tuple[_bfs.Node, _bfs.Node]] = []
            reached = forward if side == "forward" else backward
            for row in (await connection.execute(statement, dict(params))).mappings():
                near = (row["near_label"], row["near_key"])
                far = (row["far_label"], row["far_key"])
                pairs.append((near, far))
                reached.add(far)
                hop = (near, far) if side == "forward" else (far, near)
                edge = (row["tbl"], int(row["id"]))
                if hop not in edges or edge < edges[hop]:
                    edges[hop] = edge
            return pairs

        async def passable(batch: Sequence[_bfs.Node]) -> set[_bfs.Node]:
            statement = plan._passable_statement(batch)
            if statement is None:
                return set()
            rows = (await connection.execute(statement, dict(params))).mappings()
            return {(r["label"], r["key"]) for r in rows}

        return neighbours, (passable if self.passable_labels is not None else None), edges

    def _neighbours_statement(self, batch: Sequence[_bfs.Node], ways: Sequence[str]) -> Any:
        by_label: dict[str, list[str]] = {}
        for label, key in batch:
            by_label.setdefault(label, []).append(key)
        tables = {
            catalog.EDGES_TBL: catalog.edge_table(),
            catalog.CATALOG_EDGES_TBL: catalog.catalog_edge_table(),
        }
        selects = []
        for code in self.codes:
            table = tables[code]
            for way in ways:
                src, dst = (
                    (table.c.src_label, table.c.src_key),
                    (table.c.dst_label, table.c.dst_key),
                )
                near, far = (src, dst) if way == "out" else (dst, src)
                match = sa.or_(
                    *[
                        sa.and_(near[0] == sa.literal(label, sa.Text), near[1].in_(keys))
                        for label, keys in sorted(by_label.items())
                    ]
                )
                conditions = [match]
                if self.types is not None:
                    conditions.append(table.c.type.in_(list(self.types)))
                selects.append(
                    sa.select(
                        near[0].label("near_label"),
                        near[1].label("near_key"),
                        far[0].label("far_label"),
                        far[1].label("far_key"),
                        sa.literal(code, sa.Text).label("tbl"),
                        table.c.id.label("id"),
                    ).where(*conditions)
                )
        return selects[0] if len(selects) == 1 else sa.union_all(*selects)

    def _passable_statement(self, batch: Sequence[_bfs.Node]) -> Any | None:
        assert self.passable_labels is not None
        by_label: dict[str, list[str]] = {}
        for label, key in batch:
            by_label.setdefault(label, []).append(key)
        selects = []
        for label, keys in sorted(by_label.items()):
            spec = self.passable_labels.get(label)
            if spec is None:
                continue  # an inner node can never have this label
            selects.append(
                sa.select(sa.literal(label, sa.Text).label("label"), spec.key.label("key"))
                .select_from(spec.table)
                .where(spec.key.in_(keys), *spec.conditions)
            )
        if not selects:
            return None
        return selects[0] if len(selects) == 1 else sa.union_all(*selects)

    async def find_paths(
        self,
        connection: Any,
        params: Mapping[str, Any],
        *,
        max_pairs: int = DEFAULT_MAX_SHORTEST_PAIRS,
    ) -> list[dict[str, Any]]:
        """Steps 1 and 2: the value of :attr:`param` (one element per pair with a path).

        The end pairs are streamed and at most ``max_pairs + 1`` are read (one search runs
        per pair: ``cypher_max_shortest_pairs``), so neither the memory nor the number of
        searches grows with ``|A| x |B|`` beyond the ceiling.

        Raises:
            CypherUnsupportedError: More than *max_pairs* end pairs (``reason="limits"``); a
                pair of one node with ``m >= 1`` (a shortest cycle, which
                ``_bfs.shortest_path`` cannot search: ``reason="phase_b"``).
        """
        node_key, rel_key = params["ref_n"], params["ref_r"]  # the references of this run
        result = await connection.stream(self.prefix, dict(params))
        try:
            rows = (await result.mappings().fetchmany(max_pairs + 1)) if max_pairs >= 0 else []
        finally:
            await result.close()
        if len(rows) > max_pairs:
            raise CypherUnsupportedError(
                f"This SHORTEST pattern has more than {max_pairs} pairs of end nodes, and "
                "one search runs per pair. Bind the ends more tightly (labels, properties, "
                "WHERE), or raise cypher_max_shortest_pairs (CYPHER_MAX_SHORTEST_PAIRS).",
                reason="limits",
            )
        found: list[dict[str, Any]] = []
        for row in rows:
            a = (row["a_label"], row["a_key"])
            b = (row["b_label"], row["b_key"])
            if a == b:
                if self.min_hops == 0:
                    found.append(_shortest_element([a], [], node_key, rel_key))
                    continue
                raise CypherUnsupportedError(
                    "SHORTEST from a node to itself (a shortest cycle) is not supported yet "
                    "(Phase B); exclude it with WHERE a <> b.",
                    reason="phase_b",
                )
            neighbours, passable, edges = self.callbacks(connection, params, [a], [b])
            result = await _bfs.shortest_path(
                [a], [b], max_hops=self.max_hops, neighbours=neighbours, passable=passable
            )
            if result is None:
                continue
            _, text = result
            nodes = [tuple(token.split(LABEL_SEP, 1)) for token in text.split(PATH_SEP)]
            hops = [edges[(u, v)] for u, v in zip(nodes, nodes[1:], strict=False)]  # type: ignore[index]
            found.append(_shortest_element(nodes, hops, node_key, rel_key))  # type: ignore[arg-type]
        return found


def _shortest_element(
    nodes: Sequence[_bfs.Node], hops: Sequence[tuple[str, int]], node_key: str, rel_key: str
) -> dict[str, Any]:
    """One element of the JSON parameter of a SHORTEST plan (keys :data:`_SHORTEST_KEYS`);
    its references are keyed *node_key* / *rel_key* (the keys bound for this execution,
    ``Dialect.reference_parameters``)."""
    path: list[list[Any]] = [list(nodes[0])]
    for (tbl, id_), node in zip(hops, nodes[1:], strict=True):
        path.extend(([tbl, id_], list(node)))
    return {
        "a_label": nodes[0][0],
        "a_key": nodes[0][1],
        "b_label": nodes[-1][0],
        "b_key": nodes[-1][1],
        "path": path,
        "rels": [{rel_key: [tbl, id_]} for tbl, id_ in hops],
        "xs": [{node_key: list(n)} for n in nodes[:-1]],
        "ys": [{node_key: list(n)} for n in nodes[1:]],
    }


def all_shortest_error() -> CypherUnsupportedError:
    """``ALL SHORTEST``: ``_bfs.shortest_path`` returns one shortest path per search, not
    all of them (00-maestro 4.5: stop rather than change ``_bfs.py``)."""
    return phase_b(
        "ALL SHORTEST (the search of navigation/sql/_bfs.py returns one shortest path per "
        "pair; use ANY SHORTEST or SHORTEST 1)"
    )


def check_shortest(path: ir.PathP, match: ir.Match, ctx: Context, layer: Layer) -> ir.Quantified:
    """Reject the ``SHORTEST`` patterns that :class:`ShortestPlan` cannot run."""
    if path.selector == "ALL SHORTEST":
        raise all_shortest_error()
    if id(match) != ctx.shortest_match or ctx.shortest is not None or layer.scope.names():
        raise phase_b("SHORTEST outside the first MATCH of the query")
    if len(match.patterns) != 1:
        raise phase_b("SHORTEST in a MATCH with other path patterns")
    elements = path.elements
    if len(elements) != 3 or not isinstance(elements[1], ir.Quantified):
        raise phase_b("SHORTEST patterns other than (a)-[*m..n]-(b) / (a)((x)-[r]-(y)){m,n}(b)")
    q = elements[1]
    a, b = elements[0], elements[2]
    assert isinstance(a, ir.NodeP) and isinstance(b, ir.NodeP)
    if a.var == b.var:
        raise phase_b("SHORTEST from a node to itself")
    if q.min > 1:
        raise phase_b("SHORTEST with a lower bound above 1")
    inner = _inner(q)
    if inner.step_conditions:
        raise phase_b(
            "SHORTEST with relationship conditions, a pattern WHERE, or inner node conditions "
            "that read another variable"
        )
    names = {a.var, b.var}
    if match.where is not None and not _only([match.where], names):
        raise phase_b(
            "a WHERE of a SHORTEST MATCH that reads the path or its inner variables (whether "
            "it filters before or after the selection is not settled)"
        )
    if "\x00subquery" in set().union(*(free_names(e) for e in (*_own(a), *_own(b)))):
        raise phase_b("subqueries in the end nodes of a SHORTEST pattern")
    return q


def shortest_ends(
    path: ir.PathP,
    match: ir.Match,
    a: Binding,
    ctx: Context,
) -> Ends:
    """Compile the SHORTEST pattern of *match*: :class:`ShortestPlan` in ``ctx.shortest`` and
    the derived table of the paths read from its JSON parameter."""
    from . import patterns

    q = path.elements[1]
    assert isinstance(q, ir.Quantified)
    a_pattern, b_pattern = path.elements[0], path.elements[2]
    assert isinstance(a_pattern, ir.NodeP) and isinstance(b_pattern, ir.NodeP)
    inner = _inner(q)
    d = ctx.dialect
    # 1. The prefix: the end pairs.
    prefix_layer = Layer()
    candidates = patterns._candidates(match, prefix_layer, {})
    pending = patterns._Pending()
    first = patterns._node(a_pattern, prefix_layer, ctx, pending, candidates)
    second = patterns._node(b_pattern, prefix_layer, ctx, pending, candidates)
    compiler = ctx.compiler(LayerResolver(prefix_layer.scope, ctx, layer=prefix_layer))
    conditions = [compiler.condition(c) for c in pending.conditions]
    if match.where is not None:
        conditions.append(compiler.condition(match.where))
    hop_ends = [
        c
        for c in (
            node_condition(
                ctx,
                first.columns["label"],
                first.columns["key"],
                inner.cand_x & first.labels,
                inner.x,
            ),
            node_condition(
                ctx,
                second.columns["label"],
                second.columns["key"],
                inner.cand_y & second.labels,
                inner.y,
            ),
        )
        if c is not None
    ]
    same = sa.and_(
        first.columns["label"] == second.columns["label"],
        first.columns["key"] == second.columns["key"],
    )
    prefix = (
        sa.select(
            sa.cast(first.columns["label"], sa.Text).label("a_label"),
            first.columns["key"].label("a_key"),
            sa.cast(second.columns["label"], sa.Text).label("b_label"),
            second.columns["key"].label("b_key"),
        )
        .select_from(prefix_layer.from_)
        .where(*prefix_layer.where, *conditions, sa.or_(same, sa.and_(sa.true(), *hop_ends)))
        .distinct()
    )
    # The passable nodes: both c1 and c2 (an inner node leaves one hop and ends another).
    passable: dict[str, _PassableLabel] | None = None
    if _has_conditions(inner.x) or _has_conditions(inner.y):
        passable = {}
        for label in ordered_labels(inner.cand_x & inner.cand_y):
            table = catalog.node_table(label).alias(ctx.fresh("n"))
            binding = _node_binding(ctx, label, table)
            layer = Layer(scope=Scope({inner.x.var: binding, inner.y.var: binding}), from_=table)
            found = _pattern_conditions(ctx, [inner.x, inner.y], binding, layer)
            if found is None:
                continue
            if layer.where:
                raise phase_b("SHORTEST inner node conditions that need other tables")
            passable[label] = _PassableLabel(table, table.c[catalog.key_column(label)], found)
    name, parameter = ctx.params.placeholder([], d.json_type)
    ctx.shortest = ShortestPlan(
        prefix=prefix,
        param=name,
        direction=inner.r.direction,
        types=tuple(inner.r.types) if inner.r.types is not None else None,
        codes=inner.codes,
        min_hops=q.min,
        max_hops=q.max if q.max is not None else UNBOUNDED_HOPS,
        passable_labels=passable,
    )
    # 3. The paths in the statement: one row per element of the parameter.
    items, element, _ = d.json_elements(parameter, ctx.fresh("sp"))
    texts = {k: d.value_text(d.json_value(element, k)) for k in _SHORTEST_KEYS[:4]}
    lists = {k: d.json_value(element, k) for k in _SHORTEST_KEYS[4:]}
    ends_select = sa.select(
        *(sa.cast(v, sa.Text).label(k) for k, v in texts.items()),
        *(sa.type_coerce(v, d.json_type).label(k) for k, v in lists.items()),
    ).select_from(items)
    ends = ends_select.subquery(ctx.fresh("q"))
    x_t, y_t, r_t, labels = _templates(inner, a)
    used = _used_outside(ctx, q, inner)
    groups: dict[str, tuple[Any, Binding]] = {}
    for var, key, template in (
        (inner.x.var, "xs", x_t),
        (inner.r.var, "rels", r_t),
        (inner.y.var, "ys", y_t),
    ):
        if used.get(var, 0) > 0:
            groups[var] = (ends.c[key], template)
    return Ends(
        ends,
        ends.c.a_label,
        ends.c.a_key,
        ends.c.b_label,
        ends.c.b_key,
        steps=ends.c.path,
        groups=groups,
        node_labels=labels,
        relationship_template=r_t,
    )


def path_items(ctx: Context, pieces: Sequence[tuple[str, Any]]) -> Any:
    """The JSON array of a named path from its *pieces*: ``("item", json)`` fixed elements and
    ``("steps", array)`` of quantified patterns (each without its first node, unless it is
    the first piece)."""
    d = ctx.dialect
    array: Any | None = None
    fixed: list[Any] = []
    for kind, value in pieces:
        if kind == "item":
            fixed.append(value)
            continue
        if fixed:
            array = d.json_array(fixed) if array is None else d.json_append(array, fixed)
            fixed = []
        array = value if array is None else d.json_concat(array, value)
    if fixed:
        array = d.json_array(fixed) if array is None else d.json_append(array, fixed)
    assert array is not None
    return array


def node_item(ctx: Context, binding: Binding) -> Any:
    """``[label, key]`` of a node of a path (``NULL`` when the node is)."""
    return _pair(ctx, binding.columns["label"], binding.columns["key"])


def relationship_item(ctx: Context, binding: Binding) -> Any:
    """``[tbl, id]`` of a relationship of a path."""
    return _pair(ctx, binding.columns["tbl"], binding.columns["id"], "integer")


def trail_token(ctx: Context, binding: Binding) -> Any:
    """The token of a relationship in a trail (``<tbl>:<id>``)."""
    return (
        sa.cast(binding.columns["tbl"], sa.Text)
        + ctx.constant(":")
        + sa.cast(binding.columns["id"], sa.Text)
    )
