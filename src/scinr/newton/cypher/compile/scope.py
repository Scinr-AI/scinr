"""The SQL scope of the layer being compiled (00-maestro 4.3.1: rules 1 and 2).

Every visible variable has a :class:`Binding`: what it holds (node, relationship, path or
value), its identity columns, its candidate labels (types, for a relationship) and, inside the
layer that declares it, the alias of its table (rule 1: ``n.prop`` is read from there).

Closing a layer (rule 2, :meth:`Scope.close`) exposes only the identity columns of each
variable (the label of a node is left out when it has one candidate label: it becomes a
constant); in the next layer (:meth:`ClosedLayer.reopen`) no binding has a table. Reading a
property there needs a join by key (rule 3), which arrives with ``WITH`` (WP6c).

The SQL names of aliases and exposed columns are generated (``__n0``, ``__v3_key``...): no
identifier ever comes from the query text (00-maestro 5.1.3), not even a variable name.

:class:`LayerResolver` is the :class:`~.expressions.Resolver` of the expression compiler over
a scope.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import sqlalchemy as sa

from ...exceptions import CypherSyntaxError, CypherUnsupportedError
from ...navigation.sql._walk import LABEL_SEP
from ...sql.dialect import Dialect
from .. import catalog, ir
from ..limits import CypherLimits
from ..types import StaticType
from .expressions import (
    ExpressionCompiler,
    NoScope,
    Parameters,
    Typed,
    check_no_refs,
    json_property,
    table_property,
)

__all__ = [
    "Binding",
    "DocumentsNeeded",
    "ClosedLayer",
    "Context",
    "Layer",
    "LayerResolver",
    "Scope",
    "entity_of_reference",
    "document_variables",
    "label_condition",
    "local_entity",
    "merge_templates",
    "path_of_reference",
    "node_label_condition",
    "not_yet",
    "phase_b",
    "typed_of",
]

S = StaticType

BindingKind = Literal["node", "relationship", "path", "value"]

#: ``_tbl`` of a relationship stored in ``edges`` (00-maestro 4.6.5).
EDGES_TBL = catalog.EDGES_TBL

#: Columns of the translator's derived tables (``any_node``, ``edges_both``, ``edge_union``).
DERIVED = catalog.DERIVED


def not_yet(what: str, wp: str) -> CypherUnsupportedError:
    """The error for a construct of Phase A that is not compiled yet (rejected, never guessed)."""
    return CypherUnsupportedError(f"{what} is not supported yet ({wp}).", reason="phase_b")


def phase_b(what: str) -> CypherUnsupportedError:
    """The error for a construct no work package of Phase A compiles (rejected, never
    guessed)."""
    return CypherUnsupportedError(f"{what} is not supported yet (Phase B).", reason="phase_b")


# --------------------------------------------------------------------------------------------
# Statement context
# --------------------------------------------------------------------------------------------


@dataclass
class Context:
    """What every layer of one statement shares: dialect, bound parameters and SQL names."""

    dialect: Dialect
    params: Parameters
    #: The configurable limits of this translation (``limits.current_limits``).
    limits: CypherLimits = field(default_factory=CypherLimits)
    names: Iterator[int] = field(default_factory=itertools.count)
    #: ``UNION ALL`` branches generated so far (00-maestro 5.4).
    branches: int = 0
    #: ``id()`` of the ``MATCH`` clauses whose row multiplicity cannot change the result (a
    #: ``DISTINCT`` or ``EXISTS {}`` follows; ``paths.multiplicity_free``): their quantified
    #: paths may use the reach CTE (00-maestro 4.5).
    free_matches: set[int] = field(default_factory=set)
    #: How many times each variable name is mentioned in the statement (``ir.Var``): a group
    #: variable mentioned only inside its own quantified pattern is not used outside it.
    var_counts: dict[str, int] = field(default_factory=dict)
    #: ``id()`` of the ``MATCH`` that may hold a ``SHORTEST`` pattern (the first clause of the
    #: query) and the plan compiled for it (``paths.ShortestPlan``, ``CompiledQuery.shortest``).
    shortest_match: int | None = None
    shortest: Any | None = None
    #: Variables whose ``any_node`` of a pattern carries ``_doc`` (every property of the
    #: node, :func:`document_variables`); ``None``: every ``any_node`` carries it.
    documents: frozenset[str] | None = None

    def needs_document(self, var: str) -> bool:
        """Whether the ``any_node`` of the pattern variable *var* must carry ``_doc``."""
        return self.documents is None or var in self.documents

    def add_branches(self, count: int) -> None:
        """Count *count* more ``UNION ALL`` branches of the statement.

        Raises:
            CypherUnsupportedError: More than the configured ``max_union_branches``
                (``reason="limits"``).
        """
        self.branches += count
        limit = self.limits.max_union_branches
        if self.branches > limit:
            raise CypherUnsupportedError(
                f"the query needs more than {limit} UNION ALL branches (nodes "
                "with several possible labels, undirected relationships, catalog "
                "relationships): add labels or relationship types, or raise "
                "cypher_max_union_branches (CYPHER_MAX_UNION_BRANCHES).",
                reason="limits",
            )

    def fresh(self, prefix: str) -> str:
        """A new SQL alias of the statement (``__<prefix><n>``), never from the query text."""
        return f"__{prefix}{next(self.names)}"

    #: Text constants already bound (one ``pN`` per distinct constant of the statement).
    constants: dict[str, Any] = field(default_factory=dict)

    def constant(self, value: str) -> Any:
        """A text constant of the translator (label, relationship type, role, ``_tbl``) as a
        bound ``pN``; the same constant reuses its ``pN`` (the literals of the query do not:
        they go through ``Parameters.literal``)."""
        if value not in self.constants:
            self.constants[value] = self.params.literal(value, S.STRING)
        return self.constants[value]

    def compiler(self, resolver: Any, *, aggregate_order: Sequence[Any] = ()) -> ExpressionCompiler:
        """An expression compiler over *resolver* that shares the parameters and names
        (*aggregate_order*: the order of the input rows for ``collect``, 4.3.2)."""
        return ExpressionCompiler(
            self.dialect,
            self.params,
            resolver,
            names=self.names,
            aggregate_order=aggregate_order,
        )


class DocumentsNeeded(Exception):
    """An ``any_node`` built without ``_doc`` (:func:`document_variables` missed a reader):
    ``compile_query`` compiles the query again with ``_doc`` in every ``any_node``."""


#: Functions that read every property of an entity (``_doc`` of an ``any_node``).
_DOCUMENT_FUNCTIONS = frozenset({"properties", "keys"})


def document_variables(plan: Any) -> frozenset[str]:
    """Names of the variables whose properties the query reads (WP14).

    The ``_doc`` column of an ``any_node`` (every property of each candidate row as one JSON
    object, ``Dialect.node_document``) is about a sixth of the SQL of the corpus, and most
    ``any_node`` never read it: the guard only reads ``tenant_id``, which ``any_node`` has as
    a column of its own. A pattern node whose name is not here gets an ``any_node`` without
    it. By name only: a reader that reaches the table under another name (an alias in a
    projection, a list element ``x IN [n]``) is not seen, and then the compiler raises
    :class:`DocumentsNeeded` and the query is compiled again with ``_doc`` everywhere. The
    result depends on the shape of the query only (D21).
    """
    names: set[str] = set()
    stack = [plan]
    seen: set[int] = set()
    while stack:  # the IR may share nodes (extended CASE): each one once
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        target = None
        if isinstance(node, ir.Prop) and node.key != "tenant_id":
            target = node.expr
        elif isinstance(node, ir.DynProp):
            target = node.expr
        elif isinstance(node, ir.MapProjection):
            target = node.var
        elif isinstance(node, ir.Func) and node.name in _DOCUMENT_FUNCTIONS and node.args:
            target = node.args[0]
        elif isinstance(node, ir.NodeP) and any(key != "tenant_id" for key, _ in node.props):
            names.add(node.var)  # a property map in the pattern reads those properties
        if isinstance(target, ir.Var):
            names.add(target.name)
        stack.extend(ir.children(node))
    return frozenset(names)


# --------------------------------------------------------------------------------------------
# Bindings and scopes
# --------------------------------------------------------------------------------------------


@dataclass
class Binding:
    """One visible variable of a layer (00-maestro 4.3.1).

    Attributes:
        kind: What the variable holds.
        columns: Identity columns: ``label``/``key`` (node), ``tbl``/``id`` (relationship),
            ``path`` (path) or ``value`` (value). A constant (one candidate label, the table
            of a relationship) is a bound parameter.
        labels: Candidate primary labels (node; empty: the pattern can match no node) or
            relationship types (relationship; see ``any_type``).
        table: Alias of the table of the entity when it is in the FROM of this layer (rule 1):
            a node table, an ``any_node`` subquery, ``edges``/``catalog_edges`` or an
            ``edges_both``/``edge_union`` subquery; ``None`` in a later layer (rule 2).
        table_label: Primary label of ``table`` (node); ``None`` for an ``any_node``.
        any_type: Relationship without a type restriction (``labels`` is then empty).
        static_type: Static type of a ``value``.
        nullable: The entity may be ``NULL`` (rule 3 then joins with ``LEFT JOIN``).
        edge_tables: Relationship: the ``_tbl`` codes of the tables that may hold it
            (``"e"``, ``"c"``), for rule 3.
        refs: A ``value`` that may hold entity references (``Typed.refs``).
        element: A ``value`` that is a ``collect()`` of entities: the template of its
            elements (``Typed.element``, :func:`entity_of_reference`).
        path_nodes: A ``path``: the template of the elements of ``nodes(p)``.
        path_relationships: A ``path``: the template of the elements of
            ``relationships(p)``.
        local: An entity read from a JSON reference inside an expression (an element of a
            list in a list comprehension, ``xs[0]``, ``head(nodes(p))``...; WP9): its identity
            columns may only be valid inside that expression, so its table is never joined
            to the layer (rule 3) but read by a correlated subquery
            (:meth:`LayerResolver._lookup`).
    """

    kind: BindingKind
    columns: dict[str, Any]
    labels: frozenset[str] = frozenset()
    table: Any | None = None
    table_label: str | None = None
    any_type: bool = False
    static_type: StaticType | None = None
    nullable: bool = False
    edge_tables: tuple[str, ...] = ()
    refs: bool = False
    element: Binding | None = None
    path_nodes: Binding | None = None
    path_relationships: Binding | None = None
    local: bool = False

    def carried(self, columns: dict[str, Any]) -> Binding:
        """This variable in the next layer: same identity and candidates, no table (rule 2)."""
        return Binding(
            self.kind,
            columns,
            labels=self.labels,
            table=None,
            table_label=self.table_label,
            any_type=self.any_type,
            static_type=self.static_type,
            nullable=self.nullable,
            edge_tables=self.edge_tables,
            refs=self.refs,
            element=self.element,
            path_nodes=self.path_nodes,
            path_relationships=self.path_relationships,
        )

    @property
    def is_any_node(self) -> bool:
        """A node read from an ``any_node`` subquery of this layer (``_label``, ``_doc``...)."""
        return self.kind == "node" and self.table is not None and self.table_label is None

    def exposed_keys(self) -> tuple[str, ...]:
        """The columns rule 2 exposes when the layer is closed."""
        if self.kind == "node":  # a constant label (one candidate) is not exposed
            return ("key",) if _is_constant(self.columns["label"]) else ("label", "key")
        if self.kind == "relationship":
            return ("tbl", "id")
        if self.kind == "path":
            return ("path",)
        return ("value",)


@dataclass
class ClosedLayer:
    """A closed layer: the columns its subquery exposes and how to see them from outside."""

    columns: list[Any]
    #: variable -> {binding column -> exposed SQL column name}.
    exposed: dict[str, dict[str, str]]
    bindings: dict[str, Binding]

    def reopen(self, subquery: Any) -> Scope:
        """The scope of the next layer, reading the variables from *subquery* (rule 2)."""
        scope = Scope()
        for name, binding in self.bindings.items():
            names = self.exposed[name]
            columns = {k: subquery.c[names[k]] for k in names}
            for k, v in binding.columns.items():
                columns.setdefault(k, v)  # constants left out (the single label of a node)
            scope.bind(name, binding.carried(columns))
        return scope


class Scope:
    """The variables visible in one layer, by Cypher name (dictionary keys only, never SQL)."""

    def __init__(self, bindings: Mapping[str, Binding] | None = None) -> None:
        self._bindings: dict[str, Binding] = dict(bindings or {})

    def __contains__(self, name: object) -> bool:
        return name in self._bindings

    def get(self, name: str) -> Binding:
        try:
            return self._bindings[name]
        except KeyError:
            raise CypherSyntaxError(f"Variable `{name}` not defined.") from None

    def bind(self, name: str, binding: Binding) -> None:
        if name in self._bindings:
            raise CypherSyntaxError(f"Variable `{name}` already declared.")
        self._bindings[name] = binding

    def names(self) -> tuple[str, ...]:
        return tuple(self._bindings)

    def close(self, ctx: Context) -> ClosedLayer:
        """Rule 2: the identity columns of every variable, under generated names."""
        columns: list[Any] = []
        exposed: dict[str, dict[str, str]] = {}
        for name, binding in self._bindings.items():
            prefix = ctx.fresh("v")
            names: dict[str, str] = {}
            for key in binding.exposed_keys():
                column_name = f"{prefix}_{key}"
                columns.append(binding.columns[key].label(column_name))
                names[key] = column_name
            exposed[name] = names
        return ClosedLayer(columns, exposed, dict(self._bindings))


@dataclass
class Layer:
    """The FROM / WHERE of the layer being compiled and its scope."""

    scope: Scope = field(default_factory=Scope)
    from_: Any | None = None
    where: list[Any] = field(default_factory=list)
    #: Order of the rows of this layer (``WITH ... ORDER BY`` of the previous one, kept while
    #: no clause reorders): ``(sort key, descending)``. ``collect()`` and a final ``RETURN``
    #: without ``ORDER BY`` follow it (4.3.2).
    order_keys: list[tuple[Typed, bool]] = field(default_factory=list)
    #: Rule-3 joins of nodes that are no variable (``startNode(r)``), by relationship and end.
    derived: dict[tuple[int, str], Binding] = field(default_factory=dict)

    def add_from(self, item: Any, on: Any | None = None, *, outer: bool = False) -> None:
        """Join *item* to the FROM (``ON on``; ``ON true`` for a new pattern: a product).

        One join tree, so that every ``ON`` may refer to any earlier alias. *outer*: ``LEFT
        JOIN`` (rule 3 for an entity that may be ``NULL``).
        """
        if self.from_ is None:
            self.from_ = item
            if on is not None:
                self.where.append(on)
            return
        on = on if on is not None else sa.true()
        self.from_ = self.from_.join(item, on, isouter=outer)

    def order(self, dialect: Dialect) -> list[Any]:
        """``ORDER BY`` elements of :attr:`order_keys` (00-maestro 4.7)."""
        elements: list[Any] = []
        for key, descending in self.order_keys:
            elements.extend(order_columns(dialect, key, desc=descending))
        return elements


# --------------------------------------------------------------------------------------------
# Labels (00-maestro 4.2)
# --------------------------------------------------------------------------------------------


def _label_sets(primary: str) -> list[tuple[str | None, frozenset[str]]]:
    """``(role, labels)`` of every kind of node of the table of *primary*.

    A structure node has its role label (``Section``...) or none (a role outside
    ``ROLE_TO_LABEL``); every other node has exactly its primary label.
    """
    sets: list[tuple[str | None, frozenset[str]]] = [(None, frozenset({primary}))]
    if primary == catalog.ROLE_TABLE_LABEL:
        sets.extend(
            (role, frozenset({primary, label})) for label, role in catalog.ROLE_LABELS.items()
        )
    return sets


def satisfies(expr: ir.LabelExpr, labels: frozenset[str]) -> bool:
    """Whether a node with exactly *labels* matches the label expression *expr*."""
    if isinstance(expr, ir.LabelName):
        return expr.name in labels
    if isinstance(expr, ir.LabelAny):
        return bool(labels)
    if isinstance(expr, ir.LabelNot):
        return not satisfies(expr.operand, labels)
    if isinstance(expr, ir.LabelAnd):
        return all(satisfies(o, labels) for o in expr.operands)
    if isinstance(expr, ir.LabelOr):
        return any(satisfies(o, labels) for o in expr.operands)
    raise TypeError(f"not a label expression: {expr!r}")


def candidate_labels(expr: ir.LabelExpr | None) -> tuple[str, ...]:
    """Primary labels whose table may hold a node matching *expr* (all without *expr*)."""
    if expr is None:
        return tuple(catalog.LABEL_TABLE)
    return tuple(
        primary
        for primary in catalog.LABEL_TABLE
        if any(satisfies(expr, labels) for _, labels in _label_sets(primary))
    )


def _matching_roles(primary: str, expr: ir.LabelExpr) -> list[str | None] | bool:
    """Which nodes of the table of *primary* match *expr*: ``True`` all, ``False`` none, else
    the roles that match (``None``: a structure node without a role label)."""
    sets = _label_sets(primary)
    matching = [role for role, labels in sets if satisfies(expr, labels)]
    if len(matching) == len(sets):
        return True
    return matching or False


def label_condition(ctx: Context, primary: str | None, table: Any, expr: ir.LabelExpr) -> Any:
    """SQL condition: the node of *table* (primary label *primary*) matches *expr*.

    A constant for a primary label; a test of ``role`` for the role labels of a structure
    node. Always ``true``/``false``, never ``NULL`` (a node either has a label or not).
    ``primary`` ``None``: a node that cannot exist (``false``).
    """
    if primary is None:
        return sa.false()
    matching = _matching_roles(primary, expr)
    if matching is True:
        return sa.true()
    if matching is False:
        return sa.false()
    return _role_condition(ctx, table.c.role, matching)


def _role_condition(ctx: Context, role: Any, matching: list[str | None]) -> Any:
    """``role`` is one of the *matching* roles of a structure node (two-valued)."""
    roles = [r for r in matching if r is not None]
    conditions = []
    if roles:
        conditions.append(sa.and_(role.is_not(None), role.in_([ctx.constant(r) for r in roles])))
    if None in matching:  # the node has no role label
        every_role = [ctx.constant(r) for r in catalog.ROLE_LABELS.values()]
        conditions.append(sa.or_(role.is_(None), role.not_in(every_role)))
    return sa.or_(*conditions)


def ordered_labels(labels: frozenset[str]) -> list[str]:
    """*labels* in catalog order: the SQL never depends on the order of a set."""
    return [label for label in catalog.LABEL_TABLE if label in labels]


def node_label_condition(ctx: Context, binding: Binding, expr: ir.LabelExpr) -> Any:
    """SQL condition: the node of *binding* matches the label expression *expr* (two-valued).

    A node of a fixed table: :func:`label_condition`. Several candidate tables (``any_node``,
    or a node carried over from an earlier clause): ``_label IN (...)`` for the tables whose
    nodes all match, ``_label = 'StructureNode' AND role ...`` for the role labels.
    """
    if not binding.labels:
        return sa.false()
    if binding.table is not None and binding.table_label is not None:
        return label_condition(ctx, binding.table_label, binding.table, expr)
    label = binding.columns["label"]
    whole: list[str] = []
    partial: list[Any] = []
    for primary in ordered_labels(binding.labels):
        matching = _matching_roles(primary, expr)
        if matching is True:
            whole.append(primary)
        elif matching is not False:
            if binding.table is None:
                raise not_yet(
                    "label tests on the role of a node carried over from an earlier clause",
                    "WP6c",
                )
            role = binding.table.c[DERIVED["role"]]
            condition = _role_condition(ctx, role, matching)
            partial.append(sa.and_(label == ctx.constant(primary), condition))
    if len(whole) == len(binding.labels):
        return sa.true()
    conditions = []
    if whole:
        constants = [ctx.constant(primary) for primary in whole]
        conditions.append(label == constants[0] if len(whole) == 1 else label.in_(constants))
    conditions.extend(partial)
    return sa.or_(*conditions) if conditions else sa.false()


def type_condition(ctx: Context, type_: Any, expr: ir.LabelExpr) -> Any:
    """``r:T1|T2`` on a relationship: its (only, never null) type against *expr*."""
    if isinstance(expr, ir.LabelName):
        return type_ == ctx.constant(expr.name)
    if isinstance(expr, ir.LabelAny):
        return sa.true()
    if isinstance(expr, ir.LabelNot):
        return sa.not_(type_condition(ctx, type_, expr.operand))
    if isinstance(expr, ir.LabelAnd):
        return sa.and_(*(type_condition(ctx, type_, o) for o in expr.operands))
    if isinstance(expr, ir.LabelOr):
        return sa.or_(*(type_condition(ctx, type_, o) for o in expr.operands))
    raise TypeError(f"not a label expression: {expr!r}")


# --------------------------------------------------------------------------------------------
# Values of the bindings
# --------------------------------------------------------------------------------------------


def _is_constant(column: Any) -> bool:
    return isinstance(column, sa.BindParameter)


def typed_of(binding: Binding, dialect: Dialect) -> Typed:
    """The value of a variable: an entity is its JSON reference (00-maestro 4.6.1)."""
    columns = binding.columns
    if binding.kind == "node":
        label, key = columns["label"], columns["key"]
        reference = dialect.json_reference(
            "$n", [dialect.to_json_value(label, "string"), dialect.to_json_value(key, "string")]
        )
        sql = sa.type_coerce(sa.case((key.is_not(None), reference)), dialect.json_type)
        return Typed(sql, S.NODE, identity=(label, key), entity=binding)
    if binding.kind == "relationship":
        tbl, id_ = columns["tbl"], columns["id"]
        reference = dialect.json_reference(
            "$r", [dialect.to_json_value(tbl, "string"), dialect.to_json_value(id_, "integer")]
        )
        sql = sa.type_coerce(sa.case((id_.is_not(None), reference)), dialect.json_type)
        return Typed(sql, S.RELATIONSHIP, identity=(tbl, id_), entity=binding)
    if binding.kind == "path":
        array = columns["path"]
        tagged = dialect.json_tagged("$p", array)
        sql = sa.type_coerce(sa.case((array.is_not(None), tagged)), dialect.json_type)
        return Typed(sql, S.PATH, identity=(array,), entity=binding)
    assert binding.static_type is not None
    return Typed(columns["value"], binding.static_type, refs=binding.refs, element=binding.element)


def entity_of_reference(ctx: Context, template: Binding, value: Any) -> Binding:
    """The entity of a JSON reference *value* (an element of ``collect(n)``, 4.6.1).

    Its identity columns are read from the reference; its candidates (labels, types,
    relationship tables) are those of *template*; it has no table (rule 3 joins it).
    """
    d = ctx.dialect
    if template.kind == "node":
        labels = ordered_labels(template.labels)
        label = ctx.constant(labels[0]) if len(labels) == 1 else d.reference_text(value, "$n", 0)
        key = d.reference_text(value, "$n", 1)
        columns = {"label": label, "key": key}
    else:
        codes = template.edge_tables or (EDGES_TBL,)
        tbl = ctx.constant(codes[0]) if len(codes) == 1 else d.reference_text(value, "$r", 0)
        columns = {"tbl": tbl, "id": d.value_integer(d.reference_item(value, "$r", 1))}
    return template.carried(columns)


def local_entity(ctx: Context, template: Binding, value: Any) -> Typed:
    """The entity of the JSON reference *value* read inside an expression (an element of a
    list whose elements have the template *template*, ``Typed.element``): a ``local``
    binding (its properties are read by a correlated subquery). ``NULL`` when *value* is
    not a reference (a ``null`` element)."""
    binding = entity_of_reference(ctx, template, value)
    binding.local = True
    binding.nullable = True
    binding.table = None
    return typed_of(binding, ctx.dialect)


def _all_nodes() -> Binding:
    return Binding("node", {}, labels=frozenset(catalog.LABEL_TABLE), nullable=True)


def _all_relationships() -> Binding:
    codes = (catalog.EDGES_TBL, catalog.CATALOG_EDGES_TBL)
    return Binding("relationship", {}, any_type=True, nullable=True, edge_tables=codes)


def merge_templates(templates: Sequence[Binding | None]) -> Binding | None:
    """One template for the elements of a list built from entities of several templates
    (``[a, b]``, ``xs + ys``); ``None`` when one is unknown or they are of different kinds."""
    if not templates or any(t is None for t in templates):
        return None
    known: list[Binding] = [t for t in templates if t is not None]
    kinds = {t.kind for t in known}
    if len(kinds) != 1 or kinds.pop() not in ("node", "relationship"):
        return None
    codes = {c for t in known for c in t.edge_tables}
    any_type = any(t.any_type for t in known)
    return Binding(
        known[0].kind,
        {},
        labels=frozenset() if any_type else frozenset().union(*(t.labels for t in known)),
        any_type=any_type,
        nullable=True,
        edge_tables=tuple(c for c in (catalog.EDGES_TBL, catalog.CATALOG_EDGES_TBL) if c in codes),
    )


def path_of_reference(ctx: Context, value: Any) -> Binding:
    """The path of a JSON reference *value* (``{"$p": [...]}``: a path computed or returned
    by a ``UNION``): any node and any relationship may be in it."""
    array = ctx.dialect.reference_items(value, "$p")
    return Binding(
        "path",
        {"path": array},
        nullable=True,
        path_nodes=_all_nodes(),
        path_relationships=_all_relationships(),
    )


def binding_of(typed: Typed) -> Binding:
    """A binding for a projected value (``RETURN x AS y``): an entity keeps its identity."""
    if typed.type in (S.NODE, S.RELATIONSHIP, S.PATH) and typed.entity is None:
        # ``startNode(null)`` and the like: a null typed as an entity
        return Binding("value", {"value": typed.sql}, static_type=S.NULL)
    if typed.type in (S.NODE, S.RELATIONSHIP):
        original = typed.entity
        if not isinstance(original, Binding):
            raise phase_b("projecting a computed node or relationship")
        return Binding(
            original.kind,
            dict(original.columns),
            labels=original.labels,
            table=original.table,
            table_label=original.table_label,
            any_type=original.any_type,
            nullable=original.nullable,
            edge_tables=original.edge_tables,
        )
    if typed.type is S.PATH:
        original = typed.entity
        if not isinstance(original, Binding):
            raise phase_b("projecting a computed path")
        return original.carried(dict(original.columns))
    return Binding(
        "value",
        {"value": typed.sql},
        static_type=typed.type,
        refs=typed.refs,
        element=typed.element,
    )


def group_columns(typed: Typed) -> list[Any]:
    """What a grouping key groups by: an entity by its identity (rule 4), else its value."""
    if typed.type in (S.NODE, S.RELATIONSHIP, S.PATH):
        return [c for c in typed.identity if not _is_constant(c)]
    if typed.type is S.NULL:
        return []
    return [typed.sql]


def order_columns(dialect: Dialect, typed: Typed, *, desc: bool) -> list[Any]:
    """``ORDER BY`` elements of a value, with the rules of 00-maestro 4.7."""
    t = typed.type
    check_no_refs(typed, "ORDER BY")
    if t is S.STRING:
        return [dialect.order_text(typed.sql, desc=desc)]
    if t in (S.INTEGER, S.FLOAT, S.BOOLEAN):
        return [dialect.order_value(typed.sql, desc=desc)]
    if t is S.DYNAMIC:
        return list(dialect.order_dynamic(typed.sql, desc=desc))
    if t is S.NULL:
        return []
    if t in (S.NODE, S.RELATIONSHIP):  # by identity (rule 4); text by code point
        return [
            dialect.order_text(c, desc=desc)
            if isinstance(c.type, sa.String)
            else dialect.order_value(c, desc=desc)
            for c in group_columns(typed)
        ]
    raise CypherUnsupportedError(f"ORDER BY a {t.value} is not supported yet.", reason="phase_b")


# --------------------------------------------------------------------------------------------
# The resolver
# --------------------------------------------------------------------------------------------


class LayerResolver:
    """:class:`~.expressions.Resolver` over a :class:`Scope`.

    *aliases* (``RETURN``/``WITH`` items already compiled) take precedence over the scope,
    as in the ``ORDER BY`` of a projection (00-maestro 4.3, ``ir.With``).

    *layer*: the layer whose FROM receives the joins of rule 3 (4.3.1): a property (or
    ``properties()``, ``keys()``, ``type()``, ``startNode()``, the role of a node...) of an
    entity carried over from an earlier clause joins its table again by key, once per
    variable and layer (``LEFT JOIN`` when the entity may be ``NULL``).
    """

    def __init__(
        self,
        scope: Scope,
        ctx: Context,
        aliases: Mapping[str, Typed] | None = None,
        *,
        layer: Layer | None = None,
    ) -> None:
        self.scope = scope
        self.ctx = ctx
        self.aliases = dict(aliases or {})
        self.layer = layer

    @property
    def dialect(self) -> Dialect:
        return self.ctx.dialect

    def variable(self, var: ir.Var) -> Typed:
        if var.name in self.aliases:
            return self.aliases[var.name]
        return typed_of(self.scope.get(var.name), self.dialect)

    @staticmethod
    def _entity(target: Typed, what: str) -> Binding:
        """The binding of an entity value (a variable, not a computed value)."""
        binding = target.entity
        if not isinstance(binding, Binding):
            kind = "path" if target.type is S.PATH else "node or relationship"
            raise phase_b(
                f"{what} of a {kind} computed by an expression the translator cannot follow "
                "(a CASE, coalesce() or a list that mixes entities with other values)"
            )
        return binding

    def _binding(self, target: Typed, what: str) -> Binding:
        """The binding of an entity with its table in the FROM of this layer (rule 1; rule 3
        joins it when it comes from an earlier clause)."""
        binding = self._entity(target, what)
        if binding.kind == "path":
            raise CypherSyntaxError(
                f"Type mismatch: {what} of a path (expected a node or a relationship)."
            )
        if binding.table is None:
            self.rejoin(binding, what)
        return binding

    def _join_target(self, binding: Binding, what: str) -> tuple[Any, Any, str | None]:
        """``(table, on, table label)`` that reads the entity of *binding* by its identity
        columns (rule 3, and the subquery of a ``local`` entity)."""
        from .patterns import any_node, edge_union  # patterns imports this module

        ctx, columns = self.ctx, binding.columns
        if binding.kind == "relationship":
            codes = binding.edge_tables or (EDGES_TBL,)
            if len(codes) == 1:
                table = (
                    catalog.edge_table() if codes[0] == EDGES_TBL else catalog.catalog_edge_table()
                ).alias(ctx.fresh("e"))
                on = table.c.id == columns["id"]
            else:
                table = edge_union(ctx, codes)
                on = sa.and_(table.c[DERIVED["tbl"]] == columns["tbl"], table.c.id == columns["id"])
            return table, on, None
        if binding.kind == "node":
            candidates = ordered_labels(binding.labels)
            if len(candidates) > 1:
                table = any_node(ctx, candidates, fence=ctx.dialect.fence_rejoined_unions)
                on = sa.and_(
                    table.c[DERIVED["label"]] == columns["label"],
                    table.c[DERIVED["key"]] == columns["key"],
                )
                return table, on, None
            label = candidates[0] if candidates else binding.table_label or "Document"
            table = catalog.node_table(label).alias(ctx.fresh("n"))
            on = table.c[catalog.key_column(label)] == columns["key"]
            if not _is_constant(columns["label"]):  # a label column: it must match too
                on = sa.and_(on, columns["label"] == ctx.constant(label))
            return table, on, label
        raise CypherSyntaxError(f"Type mismatch: {what} of a {binding.kind}.")

    def rejoin(self, binding: Binding, what: str = "properties") -> None:
        """Rule 3 (4.3.1): join the table of a carried entity by its identity columns."""
        if binding.local:  # its identity may only be valid inside an expression: _lookup
            raise phase_b(
                f"{what} of a node or relationship taken from a list inside an expression, "
                "used where its table must be joined (a pattern, for example); UNWIND the "
                "list first"
            )
        if self.layer is None:
            raise CypherUnsupportedError(
                f"{what} of a variable of an earlier clause are not available here.",
                reason="unsupported",
            )
        table, on, label = self._join_target(binding, what)
        binding.table = table
        if binding.kind == "node":
            binding.table_label = label
        self.layer.add_from(table, on, outer=binding.nullable)

    def _lookup(self, binding: Binding, what: str, compute: Callable[[Binding], Typed]) -> Typed:
        """*compute* over the table of the ``local`` entity *binding*, as correlated scalar
        subqueries: ``(SELECT <value> FROM <table> WHERE <key> = <key of the reference>)``,
        ``NULL`` when the entity is ``null``. The value must be one SQL value (not an
        entity).

        With several candidate tables (labels of a node, ``edges``/``catalog_edges`` of a
        relationship) it is a ``CASE`` on the label (``tbl``) with one subquery per table:
        each one an indexed read of one row, and no ``UNION ALL`` branch (5.4). Values of
        different static types become ``DYNAMIC``.
        """
        if binding.kind == "node":
            selector = binding.columns["label"]
            options = [
                (label, dataclasses.replace(binding, labels=frozenset({label}), table_label=None))
                for label in ordered_labels(binding.labels)
            ]
        else:
            selector = binding.columns["tbl"]
            options = [
                (code, dataclasses.replace(binding, edge_tables=(code,)))
                for code in (binding.edge_tables or (EDGES_TBL,))
            ]
        if len(options) == 1:
            return self._lookup_one(options[0][1], what, compute)
        values = [(name, self._lookup_one(b, what, compute)) for name, b in options]
        types = {v.type for _, v in values}
        if len(types) == 1:
            (static_type,) = types
            whens = [(selector == self.ctx.constant(n), v.sql) for n, v in values]
            sql_type = values[0][1].sql.type
            return Typed(sa.type_coerce(sa.case(*whens), sql_type), static_type)
        converter = self.ctx.compiler(NoScope())
        whens = [(selector == self.ctx.constant(n), converter.to_json(v)) for n, v in values]
        return Typed(sa.type_coerce(sa.case(*whens), self.dialect.json_type), S.DYNAMIC)

    def _lookup_one(
        self, binding: Binding, what: str, compute: Callable[[Binding], Typed]
    ) -> Typed:
        """:meth:`_lookup` with one candidate table."""
        table, on, label = self._join_target(binding, what)
        inner = dataclasses.replace(binding, table=table, local=False)
        if binding.kind == "node":
            inner.table_label = label
        typed = compute(inner)
        subquery = (
            sa.select(typed.sql.label(DERIVED["one"]))
            .select_from(table)
            .where(on)
            .correlate_except(table)
            .scalar_subquery()
        )
        return dataclasses.replace(typed, sql=sa.type_coerce(subquery, typed.sql.type))

    def _with_table(self, target: Typed, what: str, compute: Callable[[Binding], Typed]) -> Typed:
        """*compute* over the binding of the entity *target* with its table: in the FROM of
        this layer (:meth:`_binding`), or a correlated subquery for a ``local`` entity."""
        binding = self._entity(target, what)
        if binding.local and binding.table is None:
            if binding.kind == "path":
                raise CypherSyntaxError(
                    f"Type mismatch: {what} of a path (expected a node or a relationship)."
                )
            return self._lookup(binding, what, compute)
        return compute(self._binding(target, what))

    @staticmethod
    def _any_node_document(table: Any) -> Any:
        """The ``_doc`` column of an ``any_node`` (:class:`DocumentsNeeded` without it)."""
        if DERIVED["doc"] not in table.c:
            raise DocumentsNeeded
        return table.c[DERIVED["doc"]]

    def _document(self, binding: Binding) -> Any:
        """Every property of the entity of *binding* as one JSON object."""
        table = binding.table
        if binding.kind == "relationship":
            return sa.type_coerce(table.c.props, self.dialect.json_type)
        if binding.is_any_node:
            return self._any_node_document(table)
        return self.dialect.node_document(table)

    def property(self, target: Typed, key: str) -> Typed:
        return self._with_table(target, "properties", lambda b: self._property(b, key))

    def _property(self, binding: Binding, key: str) -> Typed:
        if binding.kind == "relationship":
            return json_property(self.dialect, binding.table.c.props, key)
        if binding.is_any_node:
            if key == "tenant_id":  # a column of any_node: NULL in the catalog branches
                return Typed(binding.table.c[DERIVED["tenant_id"]], S.STRING)
            return json_property(self.dialect, self._any_node_document(binding.table), key)
        label = binding.table_label
        assert label is not None
        if key == "tenant_id" and not catalog.has_tenant(label):
            # Catalog nodes have no tenant (00-maestro 4.2).
            return Typed(sa.cast(sa.null(), sa.Text), S.STRING)
        return table_property(self.dialect, binding.table, label, key)

    def dynamic_property(self, target: Typed, key: Typed) -> Typed:
        """``n[k]``: the key is a bound text, read from the whole document (DYNAMIC)."""
        d = self.dialect

        def read(binding: Binding) -> Typed:
            return Typed(d.json_nullif(d.json_value(self._document(binding), key.sql)), S.DYNAMIC)

        return self._with_table(target, "dynamic properties", read)

    def _present(self, target: Typed, value: Any) -> Any:
        """*value* when the entity is not null (an entity of a later OPTIONAL MATCH)."""
        return sa.type_coerce(sa.case((target.identity[-1].is_not(None), value)), value.type)

    def _labels(self, primary: str, role: Any) -> Any:
        """``labels(n)`` of a node of the table of *primary* (JSON list): the table's label,
        then the role label, the order Neo4j gives (the order the labels were created in the
        database: the ingestion creates a node with its table label first; WP12)."""
        d = self.dialect

        def as_list(labels: list[str]) -> Any:
            items = [d.to_json_value(self.ctx.constant(x), "string") for x in labels]
            return d.json_array(items)

        if primary != catalog.ROLE_TABLE_LABEL:
            return as_list([primary])
        assert role is not None
        whens = [
            (role == self.ctx.constant(r), as_list([primary, label]))
            for label, r in catalog.ROLE_LABELS.items()
        ]
        return sa.type_coerce(sa.case(*whens, else_=as_list([primary])), d.json_type)

    def _node_labels(self, binding: Binding) -> Any:
        if not binding.labels:
            return self.dialect.json_array([])
        if binding.table is None and catalog.ROLE_TABLE_LABEL in binding.labels:
            self.rejoin(binding, "labels()")  # the role labels need the role column
        if binding.table_label is not None and binding.table is not None:
            primary = binding.table_label
            role = binding.table.c.role if primary == catalog.ROLE_TABLE_LABEL else None
            return self._labels(primary, role)
        role = binding.table.c[DERIVED["role"]] if binding.table is not None else None
        candidates = ordered_labels(binding.labels)
        if len(candidates) == 1:
            return self._labels(candidates[0], role)
        # Every node but a structure node has exactly its table's label, the ``label`` column
        # itself (WP14: one array instead of one per candidate; ``labels(n)`` used to be a
        # 16-way CASE, repeated wherever the query names it).
        label = binding.columns["label"]
        d = self.dialect
        own = d.json_array([d.to_json_value(label, "string")])
        if catalog.ROLE_TABLE_LABEL not in candidates:
            return sa.type_coerce(own, d.json_type)
        structure = self._labels(catalog.ROLE_TABLE_LABEL, role)
        is_structure = label == self.ctx.constant(catalog.ROLE_TABLE_LABEL)
        return sa.type_coerce(sa.case((is_structure, structure), else_=own), d.json_type)

    def _element_id(self, binding: Binding) -> Any:
        """00-maestro 4.6.5: ``label + LABEL_SEP + key`` / ``tbl + LABEL_SEP + id``."""
        sep = self.ctx.constant(LABEL_SEP)
        if binding.kind == "node":
            first, second = binding.columns["label"], binding.columns["key"]
        else:
            first, second = binding.columns["tbl"], binding.columns["id"]
        return sa.cast(first, sa.Text) + sep + sa.cast(second, sa.Text)

    @staticmethod
    def _end_labels(binding: Binding, end: str) -> frozenset[str]:
        """The candidate labels of one end of the relationships of *binding*."""
        if binding.any_type:
            return frozenset(catalog.LABEL_TABLE)
        ends = [catalog.edge_endpoints(t)[0 if end == "src" else 1] for t in binding.labels]
        return frozenset().union(*ends)

    def _local_end_node(self, binding: Binding, end: str) -> Typed:
        """``startNode(x)`` / ``endNode(x)`` of a ``local`` relationship: a ``local`` node
        whose label and key are read by correlated subqueries."""
        columns = {
            name: self._lookup(
                binding, f"{end}Node()", lambda b, n=name: Typed(b.table.c[f"{end}_{n}"], S.STRING)
            ).sql
            for name in ("label", "key")
        }
        node = Binding(
            "node", columns, labels=self._end_labels(binding, end), nullable=True, local=True
        )
        return typed_of(node, self.dialect)

    def _end_node(self, binding: Binding, end: str) -> Typed:
        """``startNode(r)`` / ``endNode(r)``: a node reference read from the relationship.

        Its candidates are the ends of the types of the relationship; its properties join
        its table by key (rule 3), once per relationship and end in this layer, with ``LEFT
        JOIN`` (a missing end never drops the row).
        """
        cache_key = (id(binding), end)
        if self.layer is not None and cache_key in self.layer.derived:
            return typed_of(self.layer.derived[cache_key], self.dialect)
        labels = self._end_labels(binding, end)
        table = binding.table
        node = Binding(
            "node",
            {"label": table.c[f"{end}_label"], "key": table.c[f"{end}_key"]},
            labels=labels,
            table=None,
            nullable=True,
        )
        if self.layer is not None:
            self.layer.derived[cache_key] = node
        return typed_of(node, self.dialect)

    def entity_function(self, name: str, args: Sequence[Typed]) -> Typed:
        target = args[0]
        d = self.dialect
        if name in ("length", "nodes", "relationships"):
            return self._path_function(name, target)
        if target.type is S.PATH:
            raise CypherSyntaxError(f"Type mismatch: {name}() of a path.")
        if name == "elementid":
            binding = self._entity(target, "elementId()")
            return Typed(self._element_id(binding), S.STRING)
        what = f"{name}()"
        entity = self._entity(target, what)
        if entity.local and entity.table is None:
            return self._local_function(name, target, entity)
        binding = self._binding(target, what)
        if name == "type" and binding.kind == "relationship":
            return Typed(binding.table.c.type, S.STRING)
        if name in ("startnode", "endnode") and binding.kind == "relationship":
            return self._end_node(binding, "src" if name == "startnode" else "dst")
        if name == "labels" and binding.kind == "node":
            labels = self._present(target, self._node_labels(binding))
            return Typed(labels, S.LIST, items=S.STRING)
        if name == "properties":
            return Typed(self._present(target, self._document(binding)), S.MAP)
        if name == "keys":
            keys = d.json_keys(self._document(binding))
            keys = self._present(target, sa.type_coerce(keys, d.json_type))
            return Typed(keys, S.LIST, items=S.STRING)
        raise CypherSyntaxError(f"Type mismatch: {name}() of a {target.type.value}.")

    def _local_function(self, name: str, target: Typed, binding: Binding) -> Typed:
        """:meth:`entity_function` on a ``local`` entity (a correlated subquery reads what
        its identity does not give)."""
        d, what = self.dialect, f"{name}()"
        if binding.kind == "path":
            raise CypherSyntaxError(f"Type mismatch: {what} of a path.")
        if name == "type" and binding.kind == "relationship":
            if not binding.any_type and len(binding.labels) == 1:  # one candidate type
                (only,) = binding.labels
                present = target.identity[-1].is_not(None)
                return Typed(sa.case((present, self.ctx.constant(only))), S.STRING)
            return self._lookup(binding, what, lambda b: Typed(b.table.c.type, S.STRING))
        if name in ("startnode", "endnode") and binding.kind == "relationship":
            return self._local_end_node(binding, "src" if name == "startnode" else "dst")
        if name == "labels" and binding.kind == "node":
            if catalog.ROLE_TABLE_LABEL in binding.labels:  # the role labels need the role
                return self._lookup(binding, what, lambda b: Typed(self._node_labels(b), S.LIST))
            return Typed(self._present(target, self._node_labels(binding)), S.LIST)
        if name == "properties":
            return self._lookup(binding, what, lambda b: Typed(self._document(b), S.MAP))
        if name == "keys":
            return self._lookup(
                binding,
                what,
                lambda b: Typed(
                    sa.type_coerce(d.json_keys(self._document(b)), d.json_type), S.LIST
                ),
            )
        raise CypherSyntaxError(f"Type mismatch: {name}() of a {target.type.value}.")

    def _path_function(self, name: str, target: Typed) -> Typed:
        """``length(p)``, ``nodes(p)``, ``relationships(p)`` of a path variable (4.6.1).

        The path is ``[[label, key], [tbl, id], [label, key], ...]``: ``length`` is
        ``(elements - 1) / 2``, ``nodes`` the even positions as ``{"$n": ...}``,
        ``relationships`` the odd ones as ``{"$r": ...}`` (their templates make ``UNWIND``
        give the entities back). A ``NULL`` path gives ``NULL``.
        """
        if target.type is S.DYNAMIC or (
            target.type is S.PATH and not isinstance(target.entity, Binding)
        ):  # a computed path (a list element, CASE, coalesce...): {"$p": [...]} or not a path
            binding = path_of_reference(self.ctx, target.sql)
        elif target.type is S.PATH:
            binding = self._entity(target, f"{name}()")
        else:
            raise CypherSyntaxError(f"Type mismatch: {name}() of a {target.type.value}.")
        d = self.dialect
        array = binding.columns["path"]
        if name == "length":
            length = (d.json_array_length(array) - 1) // 2
            return Typed(sa.type_coerce(length, sa.BigInteger()), S.INTEGER)
        items, element, position = d.json_elements(array, self.ctx.fresh("pe"))
        odd = 1 if name == "relationships" else 0
        tag = "$r" if odd else "$n"
        rows = sa.select().select_from(items).where(position % 2 == odd).correlate_except(items)
        listed = d.json_agg_ordered(rows, d.json_tagged(tag, element), position)
        value = sa.type_coerce(sa.case((array.is_not(None), listed)), d.json_type)
        template = binding.path_relationships if odd else binding.path_nodes
        return Typed(value, S.LIST, refs=True, element=template)

    def label_test(self, target: Typed, label_expr: ir.LabelExpr) -> Typed:
        binding = self._entity(target, "label tests")
        if binding.kind == "relationship":
            condition = self._with_table(
                target,
                "type tests",
                lambda b: Typed(type_condition(self.ctx, b.table.c.type, label_expr), S.BOOLEAN),
            ).sql
        elif binding.local and binding.table is None and self._needs_role(binding, label_expr):
            condition = self._lookup(
                binding,
                "label tests",
                lambda b: Typed(node_label_condition(self.ctx, b, label_expr), S.BOOLEAN),
            ).sql
        else:
            condition = self.node_condition(binding, label_expr)
        if binding.nullable:  # a null entity has no labels: the test is null
            condition = sa.case((target.identity[-1].is_not(None), condition))
        return Typed(sa.type_coerce(condition, sa.Boolean()).self_group(), S.BOOLEAN)

    @staticmethod
    def _needs_role(binding: Binding, label_expr: ir.LabelExpr) -> bool:
        return any(_matching_roles(p, label_expr) not in (True, False) for p in binding.labels)

    def node_condition(self, binding: Binding, label_expr: ir.LabelExpr) -> Any:
        """:func:`node_label_condition`, joining the table first when it needs the role."""
        if binding.table is None and self._needs_role(binding, label_expr):
            self.rejoin(binding, "label tests")
        return node_label_condition(self.ctx, binding, label_expr)

    def subquery(self, expr: ir.Expr, compiler: ExpressionCompiler) -> Typed:
        """``EXISTS {}``, ``COUNT {}``, ``COLLECT {}``, pattern comprehensions (WP7)."""
        from .subqueries import expression_subquery  # subqueries imports this module

        return expression_subquery(expr, self, compiler)

    def element_template(self, target: Typed) -> Binding | None:
        """``collect(n)``: the candidates of *n* (never ``NULL`` in the list: ``collect``
        leaves nulls out)."""
        binding = target.entity
        if not isinstance(binding, Binding) or binding.kind not in ("node", "relationship"):
            return None
        template = binding.carried({})
        template.nullable = False
        template.local = False
        return template

    def element_entity(self, template: Binding, value: Any) -> Typed:
        """An element *value* (a JSON reference) of a list of entities of *template*, as an
        entity of the expression (:func:`local_entity`)."""
        return local_entity(self.ctx, template, value)

    def merge_elements(self, templates: Sequence[Any]) -> Binding | None:
        """:func:`merge_templates`: the template of a list of entities of *templates*."""
        return merge_templates(templates)
