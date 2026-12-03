"""``MATCH`` patterns -> FROM / JOIN / WHERE (00-maestro 4.2; WP6a, WP6b).

Nodes:

* the **candidate labels** of a new node are the primary labels its label expressions allow
  (all of them without one) and, when that leaves several, the ends of the relationships of
  the ``MATCH`` that touch it (``catalog.edge_endpoints``, dynamic types included);
* one candidate: its table (``(n:Section)`` = ``structure_nodes`` + ``role``); several: an
  ``any_node`` subquery (``UNION ALL`` of one branch per candidate with ``_label``, ``_key``,
  ``tenant_id``, ``role`` and ``_doc``, :func:`any_node`); none (``(n:Document:Theme)``, an
  unknown label): no rows (``false``), as in Cypher;
* ``{k: v}`` and ``WHERE`` inside node and relationship patterns, the ``WHERE`` of the
  ``MATCH``.

Relationships (``->``, ``<-``, ``--``), with or without types:

* ``edges`` when no end can be a catalog node, ``catalog_edges`` when both ends can only be
  catalog nodes (invariant of the writers, ``catalog.catalog_edge_table``), ``edge_union``
  (both, with ``_tbl``) otherwise;
* undirected: ``edges_both`` (both orientations, ``near_*``/``far_*`` columns); a self-loop
  appears once (the second orientation leaves loops out). Provisional rule, to check against
  Neo4j in WP12 (00-maestro 4.7);
* relationship uniqueness inside one ``MATCH`` by ``(_tbl, id)``.

Every ``UNION ALL`` branch counts towards the limit of 00-maestro 5.4.

``OPTIONAL MATCH`` (00-maestro 4.3) is the same pattern compiled as its own ``SELECT`` and
joined with ``LEFT JOIN``; its new variables may be ``NULL`` afterwards (``Binding.nullable``:
rule 3 then joins them with ``LEFT JOIN`` and ``n:Label`` is ``NULL``):

* Postgres: ``LEFT JOIN LATERAL (SELECT <new variables> ...) ON true``; the subquery reads
  the variables of before directly (correlated);
* SQLite (no ``LATERAL``): ``LEFT JOIN (SELECT <all its variables> ...) ON`` the identity of
  the nodes it shares with the earlier clauses, which the subquery matches again on its own.
  An ``OPTIONAL MATCH`` that uses any other variable of before (``WHERE x.k = y.k`` with
  ``y`` outside the pattern) cannot be written that way: rejected with
  ``reason="unsupported"``.

Quantified path patterns, variable-length relationships, named paths (``p = ...``) and
``SHORTEST`` are in :mod:`.paths` (WP8): a quantified pattern is a derived table of its ends
joined like a relationship; a named path is the JSON array of its nodes and relationships.

Rejected with ``reason="phase_b"``: a relationship variable reused in a later pattern, a value
(not a node variable) used as a node pattern, two quantified patterns of one ``MATCH`` that
may share a relationship. A variable that ``UNWIND`` made from ``collect(n)`` is a node again
(``scope.entity_of_reference``).

Every condition goes to the ``WHERE`` of the layer, compiled as written (never moved into a
``JOIN ON``: 00-maestro 4.4, ``CASE``); the ``ON`` clauses only hold the join of a
relationship with its two nodes. Labels, types and roles are bound parameters (5.1.4).
"""

from __future__ import annotations

import copy
import functools
from dataclasses import dataclass, field
from typing import Any

import sqlalchemy as sa
from sqlalchemy.sql.elements import True_

from ...exceptions import CypherSyntaxError, CypherUnsupportedError
from .. import catalog, ir
from ..types import StaticType
from . import paths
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

__all__ = ["any_node", "compile_match", "edge_union", "one_row"]

_ALL_LABELS = frozenset(catalog.LABEL_TABLE)


@dataclass
class _Pending:
    """What one ``MATCH`` adds to the layer: IR conditions (compiled once every variable of
    the ``MATCH`` is bound) and its relationships (for uniqueness)."""

    conditions: list[ir.Expr] = field(default_factory=list)
    relationships: list[Binding] = field(default_factory=list)
    #: ``(trail column, inner relationship pattern)`` of each enumerated quantified pattern.
    trails: list[tuple[Any, ir.RelP]] = field(default_factory=list)
    #: The fixed relationship patterns of the ``MATCH`` with their bindings.
    fixed: list[tuple[ir.RelP, Binding]] = field(default_factory=list)
    #: Conditions every row passed already (``paths.Ends.applied``), by identity.
    applied: list[ir.Expr] = field(default_factory=list)


def compile_match(match: ir.Match, layer: Layer, ctx: Context) -> None:
    """Add a ``[OPTIONAL] MATCH`` to *layer* (its FROM, WHERE and scope)."""
    for path in match.patterns:
        _check_path(path)
    if not match.optional:
        _match_into(match, layer, ctx)
    elif ctx.dialect.supports_postgres_only_cypher:
        _optional_lateral(match, layer, ctx)
    else:
        _optional_join(match, layer, ctx)


def one_row(ctx: Context) -> Any:
    """A derived table with one row and no variable (the FROM of a query that starts with
    ``OPTIONAL MATCH``: one row of nulls when nothing matches)."""
    return sa.select(sa.true().label(DERIVED["one"])).subquery(ctx.fresh("q"))


def _match_into(
    match: ir.Match,
    layer: Layer,
    ctx: Context,
    restrict: dict[str, frozenset[str]] | None = None,
) -> None:
    """The FROM, WHERE and new variables of a ``MATCH`` in *layer* (*restrict*: candidate
    labels a new node may not leave)."""
    candidates = _candidates(match, layer, restrict or {})
    pending = _Pending()
    for path in match.patterns:
        _path(path, match, layer, ctx, pending, candidates)
    compiler = ctx.compiler(LayerResolver(layer.scope, ctx, layer=layer))
    applied = {id(c) for c in pending.applied}
    for condition in pending.conditions:
        if id(condition) not in applied:
            layer.where.append(compiler.condition(condition))
    if match.where is not None:
        terms = paths._conjuncts(match.where)
        if applied.isdisjoint(id(t) for t in terms):
            layer.where.append(compiler.condition(match.where))
        else:  # WHERE a AND b with a true on every row: WHERE b (the same rows)
            layer.where.extend(compiler.condition(t) for t in terms if id(t) not in applied)
    layer.where.extend(_uniqueness(pending.relationships))
    for trail, inner in pending.trails:  # a path never repeats a relationship of the MATCH
        for rel, binding in pending.fixed:
            if paths._overlap(rel, inner):
                token = paths.trail_token(ctx, binding)
                layer.where.append(sa.not_(ctx.dialect.trail_has(trail, token)))


def _optional_select(inner: Layer, columns: list[Any]) -> sa.Select:
    # Correlated with every enclosing SELECT (the LATERAL siblings, and the outer query of a
    # subquery, WP7), as clauses._select.
    statement = sa.select(*(columns or [sa.true().label(DERIVED["one"])])).correlate_except(None)
    if inner.from_ is not None:
        statement = statement.select_from(inner.from_)
    return statement.where(*inner.where) if inner.where else statement


def _join_optional(layer: Layer, ctx: Context, item: Any, on: Any, new: dict[str, Binding]) -> None:
    """``LEFT JOIN`` *item* and bind its new variables, which may be ``NULL`` from now on."""
    if layer.from_ is None:
        layer.from_ = one_row(ctx)
    layer.add_from(item, on, outer=True)
    for name, binding in new.items():
        binding.nullable = True
        layer.scope.bind(name, binding)


def _optional_lateral(match: ir.Match, layer: Layer, ctx: Context) -> None:
    """Postgres: ``LEFT JOIN LATERAL (SELECT <new variables> ...) ON true`` (4.3)."""
    before = layer.scope.names()
    # Copies: a rule-3 join made inside the subquery must not leak into the outer layer.
    inner = Layer(scope=Scope({n: copy.copy(layer.scope.get(n)) for n in before}))
    _match_into(match, inner, ctx)
    if inner.from_ is None:  # only nodes of before: a FROM of its own (nothing correlated away)
        inner.from_ = one_row(ctx)
    new = [n for n in inner.scope.names() if n not in before]
    closed = Scope({n: inner.scope.get(n) for n in new}).close(ctx)
    lateral = _optional_select(inner, closed.columns).lateral(ctx.fresh("o"))
    reopened = closed.reopen(lateral)
    _join_optional(layer, ctx, lateral, sa.true(), {n: reopened.get(n) for n in new})


def _optional_join(match: ir.Match, layer: Layer, ctx: Context) -> None:
    """SQLite: ``LEFT JOIN (SELECT ...) ON`` the identity of the shared nodes (4.3)."""
    nodes: list[str] = []
    relationships: list[str] = []
    declared: set[str] = set()  # path variables and the variables of quantified patterns
    for path in match.patterns:
        if path.var is not None:
            declared.add(path.var)
        for element in path.elements:
            if isinstance(element, ir.Quantified):
                declared.update(e.var for e in element.inner)
                continue
            names = nodes if isinstance(element, ir.NodeP) else relationships
            if element.var not in names:
                names.append(element.var)
    shared = [n for n in nodes if n in layer.scope]
    for name in shared:
        _check_node_kind(layer.scope.get(name))
    if any(r in layer.scope for r in relationships):
        raise phase_b("reusing a relationship variable in another pattern")
    pattern_names = set(nodes) | set(relationships) | declared
    others = sorted(
        {
            node.name
            for node in ir.walk(match)
            if isinstance(node, ir.Var) and node.name in layer.scope
        }
        - pattern_names
    )
    if others:
        listed = ", ".join(f"`{name}`" for name in others)
        raise CypherUnsupportedError(
            f"This OPTIONAL MATCH uses {listed} from an earlier clause outside its pattern; "
            "SQLite has no LATERAL joins, so an OPTIONAL MATCH can only depend on the earlier "
            "clauses through the nodes of its pattern. Move the condition after the OPTIONAL "
            "MATCH (WITH ... WHERE) or run the query on Postgres.",
            reason="unsupported",
        )
    inner = Layer()
    restrict = {n: layer.scope.get(n).labels for n in shared}
    _match_into(match, inner, ctx, restrict)
    closed = inner.scope.close(ctx)
    subquery = _optional_select(inner, closed.columns).subquery(ctx.fresh("o"))
    reopened = closed.reopen(subquery)
    on: list[Any] = []
    for name in shared:
        outer, matched = layer.scope.get(name), reopened.get(name)
        on.extend(_same_node(outer, matched))
    new = {n: reopened.get(n) for n in inner.scope.names() if n not in shared}
    _join_optional(layer, ctx, subquery, sa.and_(*on) if on else sa.true(), new)


def _same_node(first: Binding, second: Binding) -> list[Any]:
    """The identity of two node bindings is the same (constant labels compared here)."""
    label1, label2 = first.columns["label"], second.columns["label"]
    const1, const2 = _constant_value(label1), _constant_value(label2)
    conditions = [first.columns["key"] == second.columns["key"]]
    if const1 is None or const2 is None:
        conditions.insert(0, label1 == label2)
    elif const1 != const2:
        conditions.insert(0, sa.false())
    return conditions


def _check_path(path: ir.PathP) -> None:
    if path.selector == "ALL SHORTEST":
        raise paths.all_shortest_error()


def _quantified_overlap(match: ir.Match) -> dict[int, bool]:
    """``id()`` of each quantified pattern of *match* -> whether a fixed relationship of the
    ``MATCH`` may be one of its relationships (uniqueness then needs its trail).

    Two quantified patterns that may share a relationship are rejected (``phase_b``).
    Whether two patterns may match the same relationship: their types, and the labels of
    the nodes the relationship may join (``paths.quantified_signatures``: a path from an
    ``ExtractionResult`` never reaches a ``StructureNode``, so it cannot use a
    ``HAS_CHILD`` of the document tree).
    """
    quantified: list[tuple[ir.Quantified, frozenset[paths.Signature]]] = []
    fixed: list[frozenset[paths.Signature]] = []
    for path in match.patterns:
        elements = path.elements
        for i in range(1, len(elements), 2):
            element, left, right = elements[i], elements[i - 1], elements[i + 1]
            assert isinstance(left, ir.NodeP) and isinstance(right, ir.NodeP)
            left_labels = frozenset(candidate_labels(left.label_expr))
            right_labels = frozenset(candidate_labels(right.label_expr))
            if isinstance(element, ir.Quantified):
                signatures = paths.quantified_signatures(element, left_labels, right_labels)
                quantified.append((element, signatures))
            else:
                assert isinstance(element, ir.RelP)
                fixed.append(paths.relationship_signatures(element, left_labels, right_labels))
    for i, (_, first) in enumerate(quantified):
        for _, second in quantified[i + 1 :]:
            if paths.signatures_overlap(first, second):
                raise phase_b(
                    "two quantified path patterns (or variable-length relationships) in one "
                    "MATCH that may use the same relationship; give them different types or "
                    "split the MATCH"
                )
    return {
        id(q): any(paths.signatures_overlap(signatures, r) for r in fixed)
        for q, signatures in quantified
    }


def _path(
    path: ir.PathP,
    match: ir.Match,
    layer: Layer,
    ctx: Context,
    pending: _Pending,
    candidates: dict[str, frozenset[str]],
) -> None:
    """One path pattern: its nodes, relationships and quantified patterns, joined in order;
    a named path is then bound to the JSON array of its elements (4.6.1)."""
    elements = path.elements
    if path.selector is not None:
        paths.check_shortest(path, match, ctx, layer)
    overlap = (
        _quantified_overlap(match) if any(isinstance(e, ir.Quantified) for e in elements) else {}
    )
    first = elements[0]
    assert isinstance(first, ir.NodeP)
    first_new = _bound_node(first, layer) is None
    left = _node(first, layer, ctx, pending, candidates)
    # The first node is new and alone in the FROM: only its own conditions filter it, and
    # the uncorrelated start of a quantified pattern applies them (paths._start_selects).
    alone = first_new and left.table is not None and layer.from_ is left.table
    track = path.var is not None
    pieces: list[tuple[str, Any]] = [("item", paths.node_item(ctx, left))]
    node_labels = set(left.labels)
    rel_templates: list[Binding] = []
    for i in range(1, len(elements), 2):
        element, right_pattern = elements[i], elements[i + 1]
        assert isinstance(right_pattern, ir.NodeP)
        if isinstance(element, ir.Quantified):
            head = i == 1
            if path.selector is not None:
                ends = paths.shortest_ends(path, match, left, ctx)
            else:
                ends = paths.quantified_ends(
                    element,
                    left,
                    elements[i - 1],  # type: ignore[arg-type]
                    _right_labels(right_pattern, layer, candidates),
                    match=match,
                    ctx=ctx,
                    head=head,
                    track=track,
                    fixed_overlap=overlap[id(element)],
                    bound_starts=(
                        None
                        if i == 1 and alone
                        else functools.partial(_bound_starts, left, match, layer, ctx, pending)
                    ),
                )
            left = _join_ends(ends, left, right_pattern, layer, ctx, pending, candidates)
            pending.applied.extend(ends.applied)
            if track:
                assert ends.steps is not None
                if head:
                    pieces = []
                pieces.append(("steps", ends.steps))
            if ends.trail is not None:
                pending.trails.append((ends.trail, element.inner[1]))
            node_labels |= ends.node_labels | left.labels
            if ends.relationship_template is not None:
                rel_templates.append(ends.relationship_template)
            continue
        assert isinstance(element, ir.RelP)
        left = _relationship(element, left, right_pattern, layer, ctx, pending, candidates)
        rel_binding = layer.scope.get(element.var)
        pending.fixed.append((element, rel_binding))
        rel_templates.append(rel_binding)
        node_labels |= left.labels
        if track:
            pieces.append(("item", paths.relationship_item(ctx, rel_binding)))
            pieces.append(("item", paths.node_item(ctx, left)))
    if track:
        assert path.var is not None
        layer.scope.bind(
            path.var,
            Binding(
                "path",
                {"path": paths.path_items(ctx, pieces)},
                path_nodes=Binding("node", {}, labels=frozenset(node_labels)),
                path_relationships=_relationship_template(rel_templates),
            ),
        )


def _plain_from(item: Any) -> bool:
    """*item* only joins tables (no derived table, union or earlier layer)."""
    if isinstance(item, sa.Join):
        return _plain_from(item.left) and _plain_from(item.right)
    return isinstance(item, sa.Alias) and isinstance(item.element, sa.Table)


def _bound_starts(
    a: Binding, match: ir.Match, layer: Layer, ctx: Context, pending: _Pending
) -> sa.Select | None:
    """``SELECT DISTINCT label, key`` of node *a* over the layer so far, for the start of an
    enumeration (``paths.quantified_ends``, WP14 option A (c)): its FROM and WHERE, plus the
    conditions of this ``MATCH`` that only read variables bound already (pending node
    conditions, ``AND`` terms of its ``WHERE``). They hold for every row of the ``MATCH``,
    so the set keeps every ``a`` that can be in a result; the layer applies them again.

    ``None`` (start from every candidate instead) when the layer is not only joined tables
    (after a ``WITH``, an ``any_node``, a derived table: the copy would repeat it), when
    there is no FROM (``a`` comes from an enclosing query), or when compiling the
    conditions again would add ``UNION ALL`` branches.
    """
    if layer.from_ is None or not _plain_from(layer.from_):
        return None
    bound = set(layer.scope.names())
    # Copies: a rule-3 join made for these conditions must not leak into the layer.
    copied = Layer(
        scope=Scope({n: copy.copy(layer.scope.get(n)) for n in bound}),
        from_=layer.from_,
        where=list(layer.where),
        derived=dict(layer.derived),
    )
    compiler = ctx.compiler(LayerResolver(copied.scope, ctx, layer=copied))
    terms = [*pending.conditions, *(paths._conjuncts(match.where) if match.where else [])]
    branches = ctx.branches
    conditions: list[Any] = []
    for term in terms:
        if not paths.free_names(term) <= bound:  # an unbound variable or a subquery
            continue
        try:
            conditions.append(compiler.condition(term))
        except (CypherSyntaxError, CypherUnsupportedError):  # the layer reports it
            continue
    if ctx.branches != branches or not _plain_from(copied.from_):
        ctx.branches = branches
        return None
    label = sa.cast(a.columns["label"], sa.Text).label("label")
    select = sa.select(label, a.columns["key"].label("key")).select_from(copied.from_)
    if copied.where or conditions:
        select = select.where(*copied.where, *conditions)
    return select.distinct()


def _relationship_template(bindings: list[Binding]) -> Binding:
    """The template of the relationships of a path (``relationships(p)``)."""
    codes = {code for b in bindings for code in (b.edge_tables or (catalog.EDGES_TBL,))}
    return Binding(
        "relationship",
        {},
        labels=frozenset().union(*(b.labels for b in bindings)) if bindings else frozenset(),
        any_type=any(b.any_type for b in bindings),
        edge_tables=tuple(c for c in (catalog.EDGES_TBL, catalog.CATALOG_EDGES_TBL) if c in codes),
    )


def _right_labels(
    pattern: ir.NodeP, layer: Layer, candidates: dict[str, frozenset[str]]
) -> frozenset[str]:
    right = _bound_node(pattern, layer)
    return right.labels if right is not None else candidates[pattern.var]


def _join_ends(
    ends: paths.Ends,
    left: Binding,
    right_pattern: ir.NodeP,
    layer: Layer,
    ctx: Context,
    pending: _Pending,
    candidates: dict[str, frozenset[str]],
) -> Binding:
    """Join the derived table of a quantified pattern with its first node (bound), then its
    last node (bound already, or new), and bind its group variables. Returns the last node."""
    on = [ends.a_label == left.columns["label"], ends.a_key == left.columns["key"]]
    right = _bound_node(right_pattern, layer)
    if right is not None:
        on += [ends.b_label == right.columns["label"], ends.b_key == right.columns["key"]]
    layer.add_from(ends.from_, sa.and_(*on))
    for name, (column, template) in ends.groups.items():
        layer.scope.bind(
            name,
            Binding(
                "value", {"value": column}, static_type=StaticType.LIST, refs=True, element=template
            ),
        )
    if right is None:
        right = _new_node(right_pattern, candidates[right_pattern.var], layer, ctx)
        join = [ends.b_label == right.columns["label"], ends.b_key == right.columns["key"]]
        layer.add_from(right.table, sa.and_(*join))
    _node_conditions(right_pattern, right, layer, ctx, pending)
    return right


# -- candidate labels ------------------------------------------------------------------------


def _endpoint_labels(rel: ir.RelP) -> tuple[frozenset[str], frozenset[str]] | None:
    """``(sources, destinations)`` of the types of *rel*; ``None``: any type (no limit)."""
    if rel.types is None:
        return None
    sources: frozenset[str] = frozenset()
    targets: frozenset[str] = frozenset()
    for rel_type in rel.types:
        s, t = catalog.edge_endpoints(rel_type)
        sources, targets = sources | s, targets | t
    return sources, targets


def _label_only(expr: ir.Expr) -> tuple[str, ir.LabelExpr] | None:
    """``(variable, label expression)`` when *expr* only tests labels of one node variable
    (``a:A``, and ``AND`` / ``OR`` / ``NOT`` of such tests); else ``None``.

    As an ``AND`` term of the ``WHERE`` of a ``MATCH`` it limits the candidate labels of the
    node like a label in its pattern: a label test on a node is ``true`` or ``false``, never
    ``NULL``, so a row whose node fails it is dropped either way.
    """
    if isinstance(expr, ir.LabelTest) and isinstance(expr.expr, ir.Var):
        if expr.expr.kind is ir.VarKind.NODE:
            return expr.expr.name, expr.label_expr
        return None
    if isinstance(expr, ir.Unary) and expr.op == "NOT":
        inner = _label_only(expr.expr)
        return None if inner is None else (inner[0], ir.LabelNot(inner[1]))
    if isinstance(expr, ir.Binary) and expr.op in ("AND", "OR"):
        left, right = _label_only(expr.left), _label_only(expr.right)
        if left is None or right is None or left[0] != right[0]:
            return None
        combine = ir.LabelAnd if expr.op == "AND" else ir.LabelOr
        return left[0], combine((left[1], right[1]))
    return None


def _candidates(
    match: ir.Match, layer: Layer, restrict_to: dict[str, frozenset[str]]
) -> dict[str, frozenset[str]]:
    """Candidate primary labels of every node variable this ``MATCH`` declares (00-maestro 4.2).

    The labels its label expressions allow; when that leaves several, intersected with the
    ends of the typed relationships that touch it. A node with one label is never narrowed by
    the relationships (nothing to gain; the join finds the rows or not).
    """
    by_labels: dict[str, frozenset[str]] = {}
    by_edges: dict[str, frozenset[str]] = {}
    #: Labels of the inner nodes of the quantified patterns next to a node (WP14). Applied
    #: last and never to leave no label: a node without candidates is left as before.
    by_inner: dict[str, frozenset[str]] = {}

    def restrict(table: dict[str, frozenset[str]], var: str, labels: frozenset[str]) -> None:
        if var not in layer.scope:
            table[var] = table.get(var, _ALL_LABELS) & labels

    for path in match.patterns:
        elements = path.elements
        for node in elements[0::2]:
            assert isinstance(node, ir.NodeP)
            restrict(by_labels, node.var, frozenset(candidate_labels(node.label_expr)))
        for i in range(1, len(elements), 2):
            rel, left, right = elements[i], elements[i - 1], elements[i + 1]
            if isinstance(rel, ir.Quantified):
                if rel.min == 0:  # zero hops: a and b are the same node, of any label
                    continue
                # At least one hop: a is the x of the first and b the y of the last (WP14:
                # an any_node of 16 tables less for `()((x:Document)--(y)){1,2}()`).
                x, _, y = rel.inner
                restrict(by_inner, left.var, frozenset(candidate_labels(x.label_expr)))
                restrict(by_inner, right.var, frozenset(candidate_labels(y.label_expr)))
                rel = rel.inner[1]
            assert isinstance(rel, ir.RelP)
            ends = _endpoint_labels(rel)
            if ends is None:
                continue
            sources, targets = ends
            if rel.direction == "out":
                near, far = sources, targets
            elif rel.direction == "in":
                near, far = targets, sources
            else:
                near = far = sources | targets
            restrict(by_edges, left.var, near)
            restrict(by_edges, right.var, far)
    if match.where is not None:  # WP12: ``WHERE (a:CatalogModel OR a:EntityLabel) AND ...``
        for term in paths._conjuncts(match.where):
            found = _label_only(term)
            if found is not None and found[0] in by_labels:
                restrict(by_labels, found[0], frozenset(candidate_labels(found[1])))
    for var, labels in restrict_to.items():  # a shared node matched again (SQLite OPTIONAL)
        if var in by_labels:
            by_labels[var] = by_labels[var] & labels
    result: dict[str, frozenset[str]] = {}
    for var, labels in by_labels.items():
        if len(labels) > 1 and var in by_edges:
            labels = labels & by_edges[var]
        if len(labels) > 1 and labels & by_inner.get(var, labels):
            labels = labels & by_inner.get(var, labels)
        result[var] = labels
    return result


# -- nodes -----------------------------------------------------------------------------------


def any_node(ctx: Context, labels: list[str], *, fence: bool = False, document: bool = True) -> Any:
    """``UNION ALL`` of the node tables of *labels* (00-maestro 4.2).

    Columns ``_label`` (bound constant), ``_key``, ``tenant_id`` (``NULL`` in the catalog),
    ``role`` (``NULL`` outside ``structure_nodes``) and, with *document*, ``_doc`` (every
    property, ``Dialect.node_document``; ``Context.needs_document``).

    *fence*: end it with ``OFFSET 0`` (``Dialect.fence_rejoined_unions``), so the engine does
    not flatten it into the query that joins it.
    """
    ctx.add_branches(len(labels))
    branches = []
    for label in labels:
        table = catalog.node_table(label).alias(ctx.fresh("n"))
        tenant = table.c.tenant_id if catalog.has_tenant(label) else sa.cast(sa.null(), sa.Text)
        role = table.c.role if label == catalog.ROLE_TABLE_LABEL else sa.cast(sa.null(), sa.Text)
        columns = [
            sa.cast(ctx.constant(label), sa.Text).label(DERIVED["label"]),
            table.c[catalog.key_column(label)].label(DERIVED["key"]),
            tenant.label(DERIVED["tenant_id"]),
            role.label(DERIVED["role"]),
        ]
        if document:
            columns.append(ctx.dialect.node_document(table).label(DERIVED["doc"]))
        branches.append(sa.select(*columns))
    union = sa.union_all(*branches)
    if fence:
        union = union.offset(0)
    return union.subquery(ctx.fresh("n"))


def _first_known_label(expr: ir.LabelExpr | None) -> str | None:
    if expr is None:
        return None
    for node in ir.walk(expr):
        if isinstance(node, ir.LabelName):
            primary = catalog.primary_label_of(node.name)
            if primary is not None:
                return primary
    return None


def _new_node(pattern: ir.NodeP, labels: frozenset[str], layer: Layer, ctx: Context) -> Binding:
    """Bind a new node variable: its table, an ``any_node`` or (no labels) an impossible node."""
    ordered = ordered_labels(labels)
    if len(ordered) > 1:
        subquery = any_node(ctx, ordered, document=ctx.needs_document(pattern.var))
        binding = Binding(
            "node",
            {"label": subquery.c[DERIVED["label"]], "key": subquery.c[DERIVED["key"]]},
            labels=labels,
            table=subquery,
        )
    else:
        # No node can match: no rows. Any table does for the alias; take the first label named.
        label = ordered[0] if ordered else _first_known_label(pattern.label_expr) or "Document"
        alias = catalog.node_table(label).alias(ctx.fresh("n"))
        binding = Binding(
            "node",
            {"label": ctx.constant(label), "key": alias.c[catalog.key_column(label)]},
            labels=labels,
            table=alias,
            table_label=label,
        )
    layer.scope.bind(pattern.var, binding)
    return binding


def _node_conditions(
    pattern: ir.NodeP, binding: Binding, layer: Layer, ctx: Context, pending: _Pending
) -> None:
    if not binding.labels:
        layer.where.append(sa.false())
    elif pattern.label_expr is not None:
        resolver = LayerResolver(layer.scope, ctx, layer=layer)
        condition = resolver.node_condition(binding, pattern.label_expr)
        if not isinstance(condition, True_):  # every candidate matches: nothing to test
            layer.where.append(condition)
    var = ir.Var(pattern.var, ir.VarKind.NODE)
    pending.conditions.extend(_equalities(var, pattern.props))
    if pattern.where is not None:
        pending.conditions.append(pattern.where)


def _equalities(var: ir.Var, props: tuple[tuple[str, ir.Expr], ...]) -> list[ir.Expr]:
    """A property map ``{k: v}`` of a pattern is ``x.k = v`` (00-maestro 4.2)."""
    return [ir.Compare((ir.Prop(var, key), value), ("=",)) for key, value in props]


def _bound_node(pattern: ir.NodeP, layer: Layer) -> Binding | None:
    if pattern.var not in layer.scope:
        return None
    binding = layer.scope.get(pattern.var)
    _check_node_kind(binding)
    # A node of an earlier clause (``table`` None) joins by its identity columns; its
    # properties and role join its table again (rule 3) when a condition needs them.
    return binding


def _check_node_kind(binding: Binding) -> None:
    """A variable used as a node pattern must be a node."""
    if binding.kind == "value":
        raise phase_b("using a value (not a node variable) as a node pattern")
    if binding.kind != "node":
        raise CypherSyntaxError(f"Type mismatch: a {binding.kind} variable used as a node.")


def _node(
    pattern: ir.NodeP,
    layer: Layer,
    ctx: Context,
    pending: _Pending,
    candidates: dict[str, frozenset[str]],
) -> Binding:
    """The first node of a path: bound already, or a new table in the join tree."""
    binding = _bound_node(pattern, layer)
    if binding is None:
        binding = _new_node(pattern, candidates[pattern.var], layer, ctx)
        layer.add_from(binding.table, None)
    _node_conditions(pattern, binding, layer, ctx, pending)
    return binding


# -- relationships ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Edges:
    """The FROM item of one relationship pattern and its columns."""

    from_: Any
    tbl: Any  # bound constant, or the ``_tbl`` column of a union
    near_label: Any
    near_key: Any
    far_label: Any
    far_key: Any
    #: Conditions of the pattern itself (its types) for the ``ON`` of a plain table.
    filters: tuple[Any, ...] = ()


def _edge_tables(left: frozenset[str], right: frozenset[str]) -> list[tuple[Any, str]]:
    """``(table, _tbl)`` of the relationship tables that may hold a relationship between a
    node of *left* and one of *right* (candidate primary labels)."""
    cat = catalog.CATALOG_LABELS
    if not left or not right:  # an impossible end: no rows anyway
        return [(catalog.edge_table(), catalog.EDGES_TBL)]
    tables = []
    if not (left <= cat and right <= cat):  # some pair with a tenant node: ``edges``
        tables.append((catalog.edge_table(), catalog.EDGES_TBL))
    if left & cat and right & cat:  # some pair of catalog nodes: ``catalog_edges``
        tables.append((catalog.catalog_edge_table(), catalog.CATALOG_EDGES_TBL))
    return tables


def _edges(ctx: Context, rel: ir.RelP, tables: list[tuple[Any, str]]) -> _Edges:
    """The relationships of *rel* read from *tables*: the table itself (one table, directed)
    or a ``UNION ALL`` subquery (``edge_union``, ``edges_both``, 00-maestro 4.2)."""
    types = [ctx.constant(t) for t in rel.types] if rel.types is not None else None
    if len(tables) == 1 and rel.direction != "both":
        table, tbl = tables[0]
        alias = table.alias(ctx.fresh("e"))
        src, dst = (alias.c.src_label, alias.c.src_key), (alias.c.dst_label, alias.c.dst_key)
        near, far = (src, dst) if rel.direction == "out" else (dst, src)
        filters = (_type_filter(alias, types),) if types is not None else ()
        return _Edges(alias, ctx.constant(tbl), *near, *far, filters=filters)
    orientations = ("out", "in") if rel.direction == "both" else (rel.direction,)
    if len(tables) > 1:
        ctx.add_branches(2)  # edge_union
    if rel.direction == "both":
        ctx.add_branches(2)  # edges_both
    branches = []
    for table, tbl in tables:
        for i, orientation in enumerate(orientations):
            alias = table.alias(ctx.fresh("e"))
            src, dst = (alias.c.src_label, alias.c.src_key), (alias.c.dst_label, alias.c.dst_key)
            near, far = (src, dst) if orientation == "out" else (dst, src)
            conditions = []
            if types is not None:
                conditions.append(_type_filter(alias, types))
            if i == 1:
                # Both orientations of a self-loop are the same row once (provisional, WP12).
                conditions.append(sa.not_(sa.and_(src[0] == dst[0], src[1] == dst[1])))
            branch = sa.select(
                alias.c.id,
                sa.cast(ctx.constant(tbl), sa.Text).label(DERIVED["tbl"]),
                alias.c.type,
                alias.c.props,
                alias.c.src_label,
                alias.c.src_key,
                alias.c.dst_label,
                alias.c.dst_key,
                near[0].label(DERIVED["near_label"]),
                near[1].label(DERIVED["near_key"]),
                far[0].label(DERIVED["far_label"]),
                far[1].label(DERIVED["far_key"]),
            )
            branches.append(branch.where(*conditions) if conditions else branch)
    subquery = (branches[0] if len(branches) == 1 else sa.union_all(*branches)).subquery(
        ctx.fresh("e")
    )
    c = subquery.c
    return _Edges(
        subquery,
        c[DERIVED["tbl"]],
        c[DERIVED["near_label"]],
        c[DERIVED["near_key"]],
        c[DERIVED["far_label"]],
        c[DERIVED["far_key"]],
    )


def edge_union(ctx: Context, codes: tuple[str, ...]) -> Any:
    """``edge_union``: ``edges`` ``UNION ALL`` ``catalog_edges`` with ``_tbl`` (4.2), for the
    join of a carried relationship (rule 3)."""
    tables = {
        catalog.EDGES_TBL: catalog.edge_table(),
        catalog.CATALOG_EDGES_TBL: catalog.catalog_edge_table(),
    }
    every = ir.RelP("__union", None, "out", (), None)
    return _edges(ctx, every, [(tables[code], code) for code in codes]).from_


def _type_filter(table: Any, types: list[Any]) -> Any:
    return table.c.type == types[0] if len(types) == 1 else table.c.type.in_(types)


def _relationship(
    rel: ir.RelP,
    left: Binding,
    right_pattern: ir.NodeP,
    layer: Layer,
    ctx: Context,
    pending: _Pending,
    candidates: dict[str, frozenset[str]],
) -> Binding:
    """``(left)-[rel]-(right)``: join the relationships, then the right node. Returns it."""
    if rel.var in layer.scope:
        raise phase_b("reusing a relationship variable in another pattern")
    right = _bound_node(right_pattern, layer)
    right_labels = right.labels if right is not None else candidates[right_pattern.var]
    tables = _edge_tables(left.labels, right_labels)
    edges = _edges(ctx, rel, tables)
    on = [
        edges.near_label == left.columns["label"],
        edges.near_key == left.columns["key"],
        *edges.filters,
    ]
    if right is not None:
        on += [edges.far_label == right.columns["label"], edges.far_key == right.columns["key"]]
    layer.add_from(edges.from_, sa.and_(*on))
    binding = Binding(
        "relationship",
        {"tbl": edges.tbl, "id": edges.from_.c.id},
        labels=frozenset(rel.types or ()),
        table=edges.from_,
        any_type=rel.types is None,
        edge_tables=tuple(code for _, code in tables),
    )
    layer.scope.bind(rel.var, binding)
    var = ir.Var(rel.var, ir.VarKind.RELATIONSHIP)
    pending.conditions.extend(_equalities(var, rel.props))
    if rel.where is not None:
        pending.conditions.append(rel.where)
    pending.relationships.append(binding)
    if right is None:
        right = _new_node(right_pattern, right_labels, layer, ctx)
        join = [edges.far_label == right.columns["label"], edges.far_key == right.columns["key"]]
        layer.add_from(right.table, sa.and_(*join))
    _node_conditions(right_pattern, right, layer, ctx, pending)
    return right


def _constant_value(column: Any) -> Any:
    return column.value if isinstance(column, sa.BindParameter) else None


def _uniqueness(relationships: list[Binding]) -> list[Any]:
    """Two relationships of one ``MATCH`` whose types may coincide are different (4.2):
    ``(r1._tbl, r1.id) <> (r2._tbl, r2.id)``, or ``r1.id <> r2.id`` in the same table."""
    conditions = []
    for i, first in enumerate(relationships):
        for second in relationships[i + 1 :]:
            overlap = first.any_type or second.any_type or (first.labels & second.labels)
            if not overlap:
                continue
            tbl1, tbl2 = first.columns["tbl"], second.columns["tbl"]
            id1, id2 = first.columns["id"], second.columns["id"]
            const1, const2 = _constant_value(tbl1), _constant_value(tbl2)
            if const1 is not None and const2 is not None:
                if const1 == const2:  # same table: the ids are enough
                    conditions.append(id1 != id2)
                continue  # different tables: never the same relationship
            conditions.append(sa.or_(tbl1 != tbl2, id1 != id2))
    return conditions
