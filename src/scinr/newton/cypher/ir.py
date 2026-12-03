"""Logical plan (IR) of a read-only Cypher query (WP4, 02-ir-expresiones.md).

The binder (:mod:`.binder`) turns a validated parse tree into these immutable dataclasses; the
compiler (``compile/``) turns them into SQLAlchemy Core. The IR is already normalized:

* ``LET``, ``FILTER`` and a standalone ``ORDER BY ... SKIP ... LIMIT`` are :class:`With` parts
  whose items repeat every visible variable (``WITH *`` is expanded, alphabetically).
* A variable-length relationship (``-[r:T*1..3]->``) and a quantified relationship
  (``-[r:T]->{1,3}``) are :class:`Quantified` elements (D15, 00-maestro 4.5.1).
* ``CALL { WITH x ... }`` is ``CallSubquery(imports=("x",), ...)`` without that ``WITH`` (D17).
* A pattern predicate (``WHERE (a)-->(b)``) is an :class:`ExistsSub`.
* Every anonymous node and relationship has an internal variable (``__a0``, ``__r0``...) that
  never collides with a name of the query and is never visible to the query.
* A path pattern alternates nodes and relationships: ``(node, rel|quantified, node, ...)``; the
  implicit node patterns around a quantified path pattern are explicit anonymous nodes.

Every expression has a ``type`` field (the static type of 00-maestro 4.1). The binder leaves it
``None``; WP5 fills it (``cypher/types.py``). It does not take part in equality.

:func:`ir_debug` prints a plan for tests and logs.
"""

from __future__ import annotations

import enum
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Literal

#: Aggregating functions of Cypher (lowercase). ``count(*)`` is :class:`CountStar`.
#: ``functions.py`` (WP5) must flag exactly these as aggregates.
AGGREGATE_FUNCTIONS: frozenset[str] = frozenset(
    {
        "avg",
        "collect",
        "count",
        "max",
        "min",
        "percentilecont",
        "percentiledisc",
        "stdev",
        "stdevp",
        "sum",
    }
)


class VarKind(enum.Enum):
    """What a variable holds, as the binder resolved it from its declaration."""

    NODE = "node"
    RELATIONSHIP = "relationship"
    PATH = "path"
    #: Group variable of a quantified path pattern: the list of nodes bound at each iteration.
    NODE_GROUP = "node_group"
    #: Group variable of a quantified path pattern (or of a variable-length relationship).
    RELATIONSHIP_GROUP = "relationship_group"
    #: Anything else (``UNWIND``, ``WITH expr AS x``, ``LET``, comprehension variables...). A
    #: value can still hold a node at run time (``UNWIND nodes(p) AS n``); WP5 types it.
    VALUE = "value"


# --------------------------------------------------------------------------------------------
# Label expressions (node patterns and ``n:Label`` tests)
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LabelName:
    """A label (``:Document``)."""

    name: str


@dataclass(frozen=True)
class LabelAny:
    """The wildcard ``%``: any node with at least one label."""


@dataclass(frozen=True)
class LabelNot:
    """``!expr``."""

    operand: LabelExpr


@dataclass(frozen=True)
class LabelAnd:
    """``A&B`` (also the old ``:A:B``)."""

    operands: tuple[LabelExpr, ...]


@dataclass(frozen=True)
class LabelOr:
    """``A|B``."""

    operands: tuple[LabelExpr, ...]


LabelExpr = LabelName | LabelAny | LabelNot | LabelAnd | LabelOr


# --------------------------------------------------------------------------------------------
# Expressions
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Expr:
    """Base class of every expression."""

    #: Static type (``cypher.types.StaticType``), filled in by WP5. ``None`` after binding.
    type: Any = field(default=None, compare=False, repr=False, kw_only=True)


@dataclass(frozen=True)
class Lit(Expr):
    """A literal: ``None``, ``bool``, ``int`` (64-bit), ``float`` (``inf``/``nan`` too) or ``str``.

    List and map literals are :class:`ListLit` and :class:`MapLit`.
    """

    value: None | bool | int | float | str


@dataclass(frozen=True)
class Param(Expr):
    """``$name`` (``name`` without the ``$``)."""

    name: str


@dataclass(frozen=True)
class Var(Expr):
    """A reference to a variable, with the kind of its declaration."""

    name: str
    kind: VarKind = VarKind.VALUE


@dataclass(frozen=True)
class Prop(Expr):
    """``expr.key`` (and ``expr['key']`` with a string literal)."""

    expr: Expr
    key: str


@dataclass(frozen=True)
class DynProp(Expr):
    """``n[key_expr]`` on a node or relationship variable (dynamic property key)."""

    expr: Expr
    key_expr: Expr


@dataclass(frozen=True)
class Index(Expr):
    """``expr[index]``.

    The binder cannot always tell a list index from a map key: an index that is not an integer
    literal (``m[$k]``, ``l[$i]``) stays an :class:`Index` and its static type (WP5) decides
    (``STRING`` index -> map key, ``INTEGER`` -> list position).
    """

    expr: Expr
    index: Expr


@dataclass(frozen=True)
class Slice(Expr):
    """``expr[start..end]``; either bound may be ``None``."""

    expr: Expr
    start: Expr | None
    end: Expr | None


@dataclass(frozen=True)
class Unary(Expr):
    """``NOT x``, ``-x``, ``+x``."""

    op: Literal["NOT", "-", "+"]
    expr: Expr


#: Operators of :class:`Binary`.
BinaryOp = Literal[
    "AND",
    "OR",
    "XOR",
    "+",
    "-",
    "*",
    "/",
    "%",
    "^",
    "||",
    "STARTS WITH",
    "ENDS WITH",
    "CONTAINS",
    "=~",
    "IN",
]


@dataclass(frozen=True)
class Binary(Expr):
    """A binary operator. Chains (``a OR b OR c``) are folded to the left."""

    op: BinaryOp
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Compare(Expr):
    """``a < b <= c``: ``len(ops) == len(operands) - 1``. A single comparison has one op."""

    operands: tuple[Expr, ...]
    ops: tuple[Literal["=", "<>", "<", "<=", ">", ">="], ...]


@dataclass(frozen=True)
class IsNull(Expr):
    """``expr IS [NOT] NULL``."""

    expr: Expr
    negated: bool


@dataclass(frozen=True)
class TypeTest(Expr):
    """``expr IS [NOT] :: TYPE`` with a basic type.

    ``type_name`` is one of ``BOOLEAN``, ``STRING``, ``INTEGER``, ``FLOAT``, ``MAP``, ``NODE``,
    ``RELATIONSHIP``, ``PATH``, ``NULL`` (synonyms are normalized). Cypher types are nullable:
    ``null IS :: INTEGER`` is ``true``. (The plan calls the field ``type``; that name is taken
    by the static type.)
    """

    expr: Expr
    type_name: str
    negated: bool


@dataclass(frozen=True)
class LabelTest(Expr):
    """``expr:Label`` / ``expr IS Label`` (``IS NOT`` is ``Unary("NOT", LabelTest(...))``)."""

    expr: Expr
    label_expr: LabelExpr


@dataclass(frozen=True)
class Case(Expr):
    """``CASE [subject] WHEN ... THEN ... [ELSE default] END``.

    With a ``subject``, each ``when`` value is compared with ``=``. A ``WHEN a, b THEN r``
    alternative is two entries with the same result. The extended forms of Cypher 25
    (``WHEN > 3``, ``WHEN IS NULL``...) are the generic form with the subject repeated in each
    condition. Never simplified or reordered (00-maestro 4.4).
    """

    subject: Expr | None
    whens: tuple[tuple[Expr, Expr], ...]
    default: Expr | None


@dataclass(frozen=True)
class ListLit(Expr):
    """``[a, b, ...]``."""

    items: tuple[Expr, ...]


@dataclass(frozen=True)
class MapLit(Expr):
    """``{k: v, ...}``, keys in written order."""

    items: tuple[tuple[str, Expr], ...]


@dataclass(frozen=True)
class MapProjection(Expr):
    """``var {.a, k: e, x, .*}``.

    ``elements`` in written order: ``.a`` is ``("a", Prop(var, "a"))``, ``x`` is
    ``("x", Var(x))``. ``.*`` sets ``all_props``; explicit elements take precedence over it.
    """

    var: Var
    elements: tuple[tuple[str, Expr], ...]
    all_props: bool


@dataclass(frozen=True)
class Func(Expr):
    """A function call. ``name`` is lowercase and has no namespace (namespaced calls are rejected).

    ``TRIM(...)`` is ``trim``/``ltrim``/``rtrim``/``btrim`` with ``(source[, characters])``.
    The name is checked against ``functions.FUNCTIONS`` in WP5, not by the binder.
    """

    name: str
    args: tuple[Expr, ...]
    distinct: bool = False


@dataclass(frozen=True)
class CountStar(Expr):
    """``count(*)``."""


@dataclass(frozen=True)
class ListComp(Expr):
    """``[var IN source WHERE where | project]``; ``where``/``project`` may be ``None``."""

    var: str
    source: Expr
    where: Expr | None
    project: Expr | None


@dataclass(frozen=True)
class ListPredicate(Expr):
    """``all/any/none/single(var IN source WHERE where)``."""

    kind: Literal["all", "any", "none", "single"]
    var: str
    source: Expr
    where: Expr


@dataclass(frozen=True)
class Reduce(Expr):
    """``reduce(acc = init, var IN source | expr)``."""

    acc: str
    init: Expr
    var: str
    source: Expr
    expr: Expr


@dataclass(frozen=True)
class ExistsSub(Expr):
    """``EXISTS { ... }`` and pattern predicates. Correlated with every outer variable."""

    query: Query | UnionQuery


@dataclass(frozen=True)
class CountSub(Expr):
    """``COUNT { ... }``."""

    query: Query | UnionQuery


@dataclass(frozen=True)
class CollectSub(Expr):
    """``COLLECT { ... RETURN x }`` (exactly one returned column)."""

    query: Query | UnionQuery


@dataclass(frozen=True)
class PatternComp(Expr):
    """``[p = (a)-->(b) WHERE where | project]``."""

    pattern: PathP
    where: Expr | None
    project: Expr


# --------------------------------------------------------------------------------------------
# Patterns
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NodeP:
    """``(var:labels {props} WHERE where)``. ``var`` is never ``None`` (anonymous -> ``__aN``)."""

    var: str
    label_expr: LabelExpr | None
    props: tuple[tuple[str, Expr], ...]
    where: Expr | None


@dataclass(frozen=True)
class RelP:
    """``-[var:T1|T2 {props} WHERE where]->``. ``types`` ``None``: any type.

    ``direction`` is ``"out"`` (``->``), ``"in"`` (``<-``) or ``"both"`` (``--``, ``<-->``).
    ``var`` is never ``None`` (anonymous -> ``__rN``).
    """

    var: str
    types: tuple[str, ...] | None
    direction: Literal["out", "in", "both"]
    props: tuple[tuple[str, Expr], ...]
    where: Expr | None


@dataclass(frozen=True)
class Quantified:
    """``((x)-[r]->(y)){min,max}``: one inner relationship (00-maestro 4.5). ``max`` ``None``: unbounded.

    Inside ``inner`` the variables are singletons; outside (the rest of the ``MATCH`` and later
    clauses) they are group variables (``NODE_GROUP`` / ``RELATIONSHIP_GROUP``).

    ``where`` is the ``WHERE`` of the parenthesized pattern, evaluated once per iteration with the
    inner variables as singletons. It only refers to those variables and to parameters (the
    binder rejects any outer variable).
    """

    inner: tuple[NodeP, RelP, NodeP]
    min: int
    max: int | None
    where: Expr | None


@dataclass(frozen=True)
class PathP:
    """One path pattern of a ``MATCH``: ``[var =] [selector] elements``.

    ``elements`` alternates ``NodeP`` and ``RelP``/``Quantified``, starting and ending with a
    ``NodeP``. ``selector`` is ``None`` (all paths, the default), ``"ANY SHORTEST"`` (also
    ``SHORTEST 1``) or ``"ALL SHORTEST"``.
    """

    var: str | None
    elements: tuple[NodeP | RelP | Quantified, ...]
    selector: Literal["ANY SHORTEST", "ALL SHORTEST"] | None


# --------------------------------------------------------------------------------------------
# Clauses (parts) and queries
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjItem:
    """One item of ``WITH``/``RETURN``: column name and expression.

    ``name`` is the alias, or for a ``RETURN`` item without alias the item text as written
    (a plain variable: its name), like Neo4j.
    """

    name: str
    expr: Expr


@dataclass(frozen=True)
class SortItem:
    """One ``ORDER BY`` item."""

    expr: Expr
    descending: bool


@dataclass(frozen=True)
class Match:
    """``[OPTIONAL] MATCH patterns [WHERE where]``. Hints are dropped."""

    patterns: tuple[PathP, ...]
    where: Expr | None
    optional: bool


@dataclass(frozen=True)
class With:
    """``WITH [DISTINCT] items [ORDER BY] [SKIP] [LIMIT] [WHERE]``.

    ``order`` and ``where`` see the projected items; when the projection neither aggregates nor
    has ``DISTINCT`` they can also reference the variables of before the ``WITH``. A
    sub-expression equal to an item expression has been replaced by ``Var(<item name>)``.
    ``skip``/``limit`` reference no variable. Neo4j applies ``where`` after
    ``ORDER BY``/``SKIP``/``LIMIT``.
    """

    items: tuple[ProjItem, ...]
    distinct: bool
    order: tuple[SortItem, ...]
    skip: Expr | None
    limit: Expr | None
    where: Expr | None


@dataclass(frozen=True)
class Return:
    """``RETURN [DISTINCT] items [ORDER BY] [SKIP] [LIMIT]`` (``order`` as in :class:`With`)."""

    items: tuple[ProjItem, ...]
    distinct: bool
    order: tuple[SortItem, ...]
    skip: Expr | None
    limit: Expr | None


@dataclass(frozen=True)
class Unwind:
    """``UNWIND expr AS var``."""

    expr: Expr
    var: str


@dataclass(frozen=True)
class CallSubquery:
    """``[OPTIONAL] CALL (imports) { query }``; ``CALL (*)`` lists every visible variable.

    ``optional``: when the subquery returns no rows for an input row, that row is kept with the
    returned columns set to null (``OPTIONAL CALL``).
    """

    imports: tuple[str, ...]
    query: Query | UnionQuery
    optional: bool


@dataclass(frozen=True)
class Finish:
    """``FINISH``: the query returns no rows."""


Part = Match | With | Return | Unwind | CallSubquery | Finish


@dataclass(frozen=True)
class Query:
    """A single query: its clauses in order."""

    parts: tuple[Part, ...]


@dataclass(frozen=True)
class UnionQuery:
    """``branch UNION [ALL] branch ...``; every branch returns the same column names, in order."""

    branches: tuple[Query, ...]
    all: bool


# --------------------------------------------------------------------------------------------
# Traversal
# --------------------------------------------------------------------------------------------


def children(node: Any) -> Iterator[Any]:
    """Direct IR children of *node* (dataclasses), in field order, looking into tuples."""
    for f in fields(node):
        if f.name == "type":
            continue
        yield from _flatten(getattr(node, f.name))


def _flatten(value: Any) -> Iterator[Any]:
    if is_dataclass(value) and not isinstance(value, type):
        yield value
    elif isinstance(value, tuple):
        for item in value:
            yield from _flatten(item)


def walk(node: Any) -> Iterator[Any]:
    """*node* and every IR node below it (pre-order), subqueries included."""
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(list(children(current))))


# --------------------------------------------------------------------------------------------
# Debug printing
# --------------------------------------------------------------------------------------------


def ir_debug(ir: Query | UnionQuery) -> str:
    """Print a plan: one line per part, two spaces per nesting level, S-expressions.

    A subquery inside an expression prints as ``(Exists #0)`` (``Count``, ``Collect``,
    ``PatternComp``) and its body follows the line that holds it, under a ``#0 Exists`` header.
    """
    return "\n".join(_Printer().query(ir, 0)) + "\n"


class _Printer:
    def __init__(self) -> None:
        self._next = 0
        self._pending: list[tuple[int, Any]] = []

    # -- structure -------------------------------------------------------------------------

    def query(self, q: Query | UnionQuery, indent: int) -> list[str]:
        if isinstance(q, UnionQuery):
            out = [self._line(indent, f"Union all={q.all}")]
            for branch in q.branches:
                out.append(self._line(indent + 1, "Query"))
                out.extend(self.query(branch, indent + 2))
            return out
        out = []
        for part in q.parts:
            out.extend(self.part(part, indent))
        return out

    def part(self, part: Part, indent: int) -> list[str]:
        if isinstance(part, Match):
            out = self._emit(indent, f"Match optional={part.optional}")
            for path in part.patterns:
                out.extend(self.path(path, indent + 1))
            out.extend(self._emit(indent + 1, f"where={self._opt(part.where)}"))
            return out
        if isinstance(part, With | Return):
            name = "With" if isinstance(part, With) else "Return"
            head = (
                f"{name} distinct={part.distinct} order={self._order(part.order)} "
                f"skip={self._opt(part.skip)} limit={self._opt(part.limit)}"
            )
            out = self._emit(indent, head)
            for item in part.items:
                out.extend(self._emit(indent + 1, f"{item.name} = {self.expr(item.expr)}"))
            if isinstance(part, With):
                out.extend(self._emit(indent + 1, f"where={self._opt(part.where)}"))
            return out
        if isinstance(part, Unwind):
            return self._emit(indent, f"Unwind var={part.var} expr={self.expr(part.expr)}")
        if isinstance(part, CallSubquery):
            flag = " optional=True" if part.optional else ""
            out = [self._line(indent, f"CallSubquery imports=({', '.join(part.imports)}){flag}")]
            out.extend(self.query(part.query, indent + 1))
            return out
        if isinstance(part, Finish):
            return [self._line(indent, "Finish")]
        raise TypeError(f"not an IR part: {part!r}")

    def path(self, path: PathP, indent: int) -> list[str]:
        out = [self._line(indent, f"Path var={path.var} selector={path.selector}")]
        for element in path.elements:
            out.extend(self.element(element, indent + 1))
        return out

    def element(self, element: NodeP | RelP | Quantified, indent: int) -> list[str]:
        if isinstance(element, NodeP):
            text = (
                f"Node var={element.var} labels={_labels(element.label_expr)} "
                f"props={self._props(element.props)} where={self._opt(element.where)}"
            )
            return self._emit(indent, text)
        if isinstance(element, RelP):
            types = "*" if element.types is None else "(" + "|".join(element.types) + ")"
            text = (
                f"Rel var={element.var} types={types} dir={element.direction} "
                f"props={self._props(element.props)} where={self._opt(element.where)}"
            )
            return self._emit(indent, text)
        out = [self._line(indent, f"Quantified min={element.min} max={element.max}")]
        for inner in element.inner:
            out.extend(self.element(inner, indent + 1))
        if element.where is not None:
            out.extend(self._emit(indent + 1, f"where={self.expr(element.where)}"))
        return out

    # -- expressions -----------------------------------------------------------------------

    def expr(self, e: Expr) -> str:
        x = self.expr
        if isinstance(e, Lit):
            return f"(Lit {_literal(e.value)})"
        if isinstance(e, Param):
            return f"(Param {e.name})"
        if isinstance(e, Var):
            return f"(Var {e.name})"
        if isinstance(e, Prop):
            return f"(Prop {x(e.expr)} {e.key})"
        if isinstance(e, DynProp):
            return f"(DynProp {x(e.expr)} {x(e.key_expr)})"
        if isinstance(e, Index):
            return f"(Index {x(e.expr)} {x(e.index)})"
        if isinstance(e, Slice):
            return f"(Slice {x(e.expr)} {self._opt(e.start)} {self._opt(e.end)})"
        if isinstance(e, Unary):
            return f"({e.op} {x(e.expr)})"
        if isinstance(e, Binary):
            return f"({e.op} {x(e.left)} {x(e.right)})"
        if isinstance(e, Compare):
            if len(e.ops) == 1:
                return f"({e.ops[0]} {x(e.operands[0])} {x(e.operands[1])})"
            pieces = [x(e.operands[0])]
            for op, operand in zip(e.ops, e.operands[1:], strict=True):
                pieces.extend((op, x(operand)))
            return f"(Compare {' '.join(pieces)})"
        if isinstance(e, IsNull):
            return f"(IS {'NOT ' if e.negated else ''}NULL {x(e.expr)})"
        if isinstance(e, TypeTest):
            return f"(IS {'NOT ' if e.negated else ''}:: {e.type_name} {x(e.expr)})"
        if isinstance(e, LabelTest):
            return f"(LabelTest {x(e.expr)} {_labels(e.label_expr)})"
        if isinstance(e, Case):
            pieces = ["Case"]
            if e.subject is not None:
                pieces.append(f"subject={x(e.subject)}")
            pieces.extend(f"(WHEN {x(c)} {x(r)})" for c, r in e.whens)
            pieces.append(f"else={self._opt(e.default)}")
            return "(" + " ".join(pieces) + ")"
        if isinstance(e, ListLit):
            return "(" + " ".join(["List", *(x(i) for i in e.items)]) + ")"
        if isinstance(e, MapLit):
            return "(" + " ".join(["Map", *(f"({k} {x(v)})" for k, v in e.items)]) + ")"
        if isinstance(e, MapProjection):
            pieces = ["MapProjection", x(e.var)]
            if e.all_props:
                pieces.append(".*")
            pieces.extend(f"({k} {x(v)})" for k, v in e.elements)
            return "(" + " ".join(pieces) + ")"
        if isinstance(e, Func):
            pieces = ["Func", e.name]
            if e.distinct:
                pieces.append("DISTINCT")
            pieces.extend(x(a) for a in e.args)
            return "(" + " ".join(pieces) + ")"
        if isinstance(e, CountStar):
            return "(CountStar)"
        if isinstance(e, ListComp):
            return (
                f"(ListComp {e.var} {x(e.source)} where={self._opt(e.where)} "
                f"project={self._opt(e.project)})"
            )
        if isinstance(e, ListPredicate):
            return f"({e.kind} {e.var} {x(e.source)} where={x(e.where)})"
        if isinstance(e, Reduce):
            return f"(Reduce {e.acc} {x(e.init)} {e.var} {x(e.source)} {x(e.expr)})"
        if isinstance(e, ExistsSub | CountSub | CollectSub | PatternComp):
            label = {
                ExistsSub: "Exists",
                CountSub: "Count",
                CollectSub: "Collect",
                PatternComp: "PatternComp",
            }[type(e)]
            ref = self._next
            self._next += 1
            self._pending.append((ref, e))
            return f"({label} #{ref})"
        raise TypeError(f"not an IR expression: {e!r}")

    # -- helpers ---------------------------------------------------------------------------

    def _opt(self, e: Expr | None) -> str:
        return "None" if e is None else self.expr(e)

    def _props(self, props: tuple[tuple[str, Expr], ...]) -> str:
        return "{" + ", ".join(f"{k}: {self.expr(v)}" for k, v in props) + "}"

    def _order(self, order: tuple[SortItem, ...]) -> str:
        items = (f"{self.expr(s.expr)} {'DESC' if s.descending else 'ASC'}" for s in order)
        return "(" + ", ".join(items) + ")"

    @staticmethod
    def _line(indent: int, text: str) -> str:
        return "  " * indent + text

    def _emit(self, indent: int, text: str) -> list[str]:
        """The line, then the bodies of the subqueries its expressions referenced."""
        out = [self._line(indent, text)]
        pending, self._pending = self._pending, []
        for ref, sub in pending:
            out.extend(self._sub(ref, sub, indent + 1))
        return out

    def _sub(self, ref: int, sub: Expr, indent: int) -> list[str]:
        if isinstance(sub, PatternComp):
            out = [self._line(indent, f"#{ref} PatternComp")]
            out.extend(self.path(sub.pattern, indent + 1))
            out.extend(self._emit(indent + 1, f"where={self._opt(sub.where)}"))
            out.extend(self._emit(indent + 1, f"project={self.expr(sub.project)}"))
            return out
        label = {ExistsSub: "Exists", CountSub: "Count", CollectSub: "Collect"}[type(sub)]
        out = [self._line(indent, f"#{ref} {label}")]
        out.extend(self.query(sub.query, indent + 1))  # type: ignore[attr-defined]
        return out


def _literal(value: Any) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return repr(value)
    if isinstance(value, int):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


def _labels(expr: LabelExpr | None) -> str:
    return "*" if expr is None else "(" + _label_text(expr) + ")"


def _label_text(expr: LabelExpr) -> str:
    if isinstance(expr, LabelName):
        return expr.name
    if isinstance(expr, LabelAny):
        return "%"
    if isinstance(expr, LabelNot):
        return "!" + _label_atom(expr.operand)
    sep = "&" if isinstance(expr, LabelAnd) else "|"
    return sep.join(_label_atom(o) for o in expr.operands)


def _label_atom(expr: LabelExpr) -> str:
    text = _label_text(expr)
    return f"({text})" if isinstance(expr, LabelAnd | LabelOr) else text
