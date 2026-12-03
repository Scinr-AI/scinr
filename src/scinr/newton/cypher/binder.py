"""Binder: validated parse tree -> IR (WP4, 02-ir-expresiones.md).

:func:`bind` takes the tree that :func:`.parser.parse` returns and :func:`.validate.validate`
accepted, resolves every variable to its declaration (scopes per ``WITH``/``RETURN``), names the
anonymous pattern elements, normalizes the sugar of 00-maestro 4.3 and 4.5.1 and applies the
finer restrictions the validator leaves to it (4.5: one inner relationship per quantified path
pattern, ``SHORTEST k`` with ``k > 1``; basic types in ``IS ::``; no namespaced functions).

Errors:

* :class:`CypherSyntaxError` for what Neo4j itself rejects (undefined or redeclared variables,
  ``WITH expr`` without alias, ``RETURN`` not at the end...).
* :class:`CypherUnsupportedError` for valid Cypher the translator does not support
  (``reason="phase_b"`` for planned constructs, ``"unsupported"`` otherwise).

The binder emits no SQL and imports neither SQLAlchemy nor the catalog. Static types are left
for WP5 (every ``Expr.type`` is ``None``).
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import re
from dataclasses import dataclass, field
from typing import Any

from ..exceptions import CypherSyntaxError, CypherUnsupportedError
from .ir import (
    AGGREGATE_FUNCTIONS,
    Binary,
    CallSubquery,
    Case,
    CollectSub,
    Compare,
    CountStar,
    CountSub,
    DynProp,
    ExistsSub,
    Expr,
    Finish,
    Func,
    Index,
    IsNull,
    LabelAnd,
    LabelAny,
    LabelExpr,
    LabelName,
    LabelNot,
    LabelOr,
    LabelTest,
    ListComp,
    ListLit,
    ListPredicate,
    Lit,
    MapLit,
    MapProjection,
    Match,
    NodeP,
    Param,
    Part,
    PathP,
    PatternComp,
    ProjItem,
    Prop,
    Quantified,
    Query,
    Reduce,
    RelP,
    Return,
    Slice,
    SortItem,
    TypeTest,
    Unary,
    UnionQuery,
    Unwind,
    Var,
    VarKind,
    With,
    children,
    walk,
)
from .limits import MAX_REPEATED_NODES

__all__ = ["bind"]

_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1

#: Escape sequences Neo4j decodes in string literals; any other ``\\x`` stays as is. Same table
#: as the graphApi guard (checked there against Neo4j 2026.08).
_STRING_ESCAPES = {
    "'": "'",
    '"': '"',
    "\\": "\\",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}
_ESCAPE_RE = re.compile(r"\\(.)", re.DOTALL)

#: ``IS :: <type>`` spellings accepted (00-maestro 4.4: basic types only) -> normalized name.
_BASIC_TYPES = {
    "BOOL": "BOOLEAN",
    "BOOLEAN": "BOOLEAN",
    "VARCHAR": "STRING",
    "STRING": "STRING",
    "INT": "INTEGER",
    "INTEGER": "INTEGER",
    "SIGNED INTEGER": "INTEGER",
    "INT64": "INTEGER",
    "INTEGER64": "INTEGER",
    "FLOAT": "FLOAT",
    "FLOAT64": "FLOAT",
    "NULL": "NULL",
    "MAP": "MAP",
    "ANY MAP": "MAP",
    "NODE": "NODE",
    "ANY NODE": "NODE",
    "VERTEX": "NODE",
    "ANY VERTEX": "NODE",
    "RELATIONSHIP": "RELATIONSHIP",
    "ANY RELATIONSHIP": "RELATIONSHIP",
    "EDGE": "RELATIONSHIP",
    "ANY EDGE": "RELATIONSHIP",
    "PATH": "PATH",
}

_COMPARE_OPS = {"=": "=", "<>": "<>", "<": "<", "<=": "<=", ">": ">", ">=": ">="}

#: Single-child wrappers the expression walk skips without recursing.
_PASS_THROUGH = frozenset(
    {
        "Expression",
        "Expression11",
        "Expression10",
        "Expression9",
        "Expression8",
        "Expression7",
        "Expression6",
        "Expression5",
        "Expression4",
        "Expression3",
        "Expression2",
        "Expression1",
        "FunctionArgument",
    }
)

_SUBQUERY_EXPRS = (ExistsSub, CountSub, CollectSub, PatternComp)

# Scope: variable name -> (kind, tag). ``tag`` is ``None`` or ``(projection token, origin)``
# with origin ``"old"`` (declared before a WITH/RETURN) or ``"alias"`` (projected by it); it is
# only set while binding the ORDER BY / WHERE of a projection (see ``_Binder._projection``).
_Tag = tuple[int, str] | None
_Scope = dict[str, tuple[VarKind, _Tag]]


def bind(tree: Any) -> Query | UnionQuery:
    """
    Turn a validated parse tree into the IR.

    Args:
        tree: The ``StatementsContext`` from :func:`.parser.parse`, already accepted by
            :func:`.validate.validate`.

    Returns:
        The plan: :class:`~.ir.Query` or :class:`~.ir.UnionQuery`.

    Raises:
        CypherSyntaxError: For queries Neo4j rejects too (scoping and clause order errors).
        CypherUnsupportedError: For constructs the translator does not support.
    """
    return _Binder(tree).bind()


# --------------------------------------------------------------------------------------------
# Parse tree helpers
# --------------------------------------------------------------------------------------------


def _name(node: Any) -> str:
    """Context class name without ``Context`` (``""`` for a terminal token)."""
    if not hasattr(node, "getRuleIndex"):
        return ""
    name = type(node).__name__
    return name[:-7] if name.endswith("Context") else name


def _kids(node: Any) -> list[Any]:
    return list(node.children) if getattr(node, "children", None) else []


def _rules(node: Any) -> list[Any]:
    return [c for c in _kids(node) if hasattr(c, "getRuleIndex")]


def _all(node: Any, name: str) -> list[Any]:
    return [c for c in _kids(node) if _name(c) == name]


def _first(node: Any, name: str) -> Any | None:
    for c in _kids(node):
        if _name(c) == name:
            return c
    return None


def _token_texts(node: Any) -> list[str]:
    """Texts of the direct terminal children, uppercased."""
    return [c.getText().upper() for c in _kids(node) if not hasattr(c, "getRuleIndex")]


def _has_token(node: Any, text: str) -> bool:
    return text in _token_texts(node)


def _unescape(text: str) -> str:
    """A symbolic name as Neo4j reads it: ``\\`a``b\\``` is ``a`b``."""
    if len(text) >= 2 and text[0] == "`" and text[-1] == "`":
        return text[1:-1].replace("``", "`")
    return text


def _syntax(message: str) -> CypherSyntaxError:
    return CypherSyntaxError(message)


def _phase_b(message: str) -> CypherUnsupportedError:
    return CypherUnsupportedError(message, reason="phase_b")


def _unsupported(message: str) -> CypherUnsupportedError:
    return CypherUnsupportedError(message, reason="unsupported")


def _kind_of(expr: Expr) -> VarKind:
    """Kind of a projected item: a plain variable keeps its kind, anything else is a value."""
    return expr.kind if isinstance(expr, Var) else VarKind.VALUE


def _has_aggregate(expr: Any) -> bool:
    """Whether *expr* aggregates (not looking into subquery expressions).

    The IR may share a node in several places (the subject of an extended ``CASE``): each node
    is looked at once.
    """
    stack = [expr]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, CountStar):
            return True
        if isinstance(node, Func) and node.name in AGGREGATE_FUNCTIONS:
            return True
        if isinstance(node, _SUBQUERY_EXPRS):
            continue
        stack.extend(children(node))
    return False


# --------------------------------------------------------------------------------------------
# Pattern skeleton (first pass over a path pattern: structure and names, no expressions)
# --------------------------------------------------------------------------------------------


@dataclass
class _Raw:
    kind: str  # "node", "rel" or "quant"
    ctx: Any = None  # NodePatternContext / RelationshipPatternContext; None: implicit node
    var: str = ""
    group: bool = False  # inside a quantified pattern (or a variable-length relationship)
    inner: list[_Raw] = field(default_factory=list)
    min: int = 0
    max: int | None = None
    where: Any = None  # expression context of the WHERE of a parenthesized quantified pattern


@dataclass
class _Decl:
    """Variables a pattern list declares: name -> kind outside the pattern."""

    kinds: dict[str, VarKind] = field(default_factory=dict)
    #: Group variables -> their kind inside their quantified pattern (singleton).
    single: dict[str, VarKind] = field(default_factory=dict)


@dataclass
class _Bound:
    """A bound single query or union: the IR, the returned columns and the legacy imports."""

    query: Query | UnionQuery
    columns: _Scope | None  # None: no RETURN
    imports: tuple[str, ...] = ()


# --------------------------------------------------------------------------------------------
# Binder
# --------------------------------------------------------------------------------------------


class _Binder:
    def __init__(self, tree: Any) -> None:
        from ._generated.Cypher25Parser import Cypher25Parser

        self._tree = tree
        self._p = Cypher25Parser
        self._used = self._variable_names(tree)
        self._counters = {"a": itertools.count(), "r": itertools.count()}
        self._tokens = itertools.count()
        #: id(Var) -> (Var, projection token, origin) for the Vars created with a tagged scope.
        self._origins: dict[int, tuple[Var, int, str]] = {}
        #: id(node) -> (node, expanded tree size) (:meth:`_expanded_size`).
        self._sizes: dict[int, tuple[Any, int]] = {}
        #: IR nodes added so far by repeating an expression (:meth:`_repeat`).
        self._repeated = 0

    @staticmethod
    def _variable_names(tree: Any) -> set[str]:
        names: set[str] = set()
        stack = [tree]
        while stack:
            node = stack.pop()
            if _name(node) == "Variable":
                names.add(_unescape(node.getText()))
            stack.extend(_rules(node))
        return names

    def _fresh(self, prefix: str) -> str:
        while True:
            name = f"__{prefix}{next(self._counters[prefix])}"
            if name not in self._used:
                self._used.add(name)
                return name

    @staticmethod
    def _source(ctx: Any) -> str:
        """The text of *ctx* exactly as written (whitespace and comments included)."""
        return ctx.start.getInputStream().getText(ctx.start.start, ctx.stop.stop)

    # -- repeated expressions (5.4, WP11) ----------------------------------------------------

    def _expanded_size(self, root: Any) -> int:
        """IR nodes below *root* (itself included) counting a shared node once per reference:
        what a traversal of the IR visits. Linear in the distinct nodes (memoized by id)."""
        sizes = self._sizes
        stack: list[tuple[Any, bool]] = [(root, False)]
        while stack:
            node, ready = stack.pop()
            if id(node) in sizes:
                continue
            kids = list(children(node))
            if ready:
                sizes[id(node)] = (node, 1 + sum(sizes[id(kid)][1] for kid in kids))
            else:
                stack.append((node, True))
                stack.extend((kid, False) for kid in kids if id(kid) not in sizes)
        return sizes[id(root)][1]

    def _repeat(self, expr: Expr, copies: int) -> None:
        """Account for *copies* more references to *expr* in the IR.

        A shared node is visited once per reference by every later traversal (binder,
        compiler), so the copies count as their expanded size; nested copies multiply. Over
        :data:`~.limits.MAX_REPEATED_NODES` for the whole query, the query is rejected before
        any traversal gets slow.

        Raises:
            CypherUnsupportedError: ``reason="limits"``.
        """
        if copies <= 0:
            return
        self._repeated += copies * self._expanded_size(expr)
        if self._repeated > MAX_REPEATED_NODES:
            raise CypherUnsupportedError(
                "The query repeats expressions too many times: each condition of "
                "CASE x WHEN <comparison> ... repeats x, and nesting such CASE expressions in "
                "x multiplies the copies. Compute x once with WITH (WITH ..., x AS v) and "
                "use CASE WHEN v ... THEN ... END.",
                reason="limits",
            )

    # -- queries -----------------------------------------------------------------------------

    def bind(self) -> Query | UnionQuery:
        statements = _all(self._tree, "Statement")
        if len(statements) != 1:
            raise _unsupported("Only one statement per query is supported.")
        body = _first(statements[0], "QueryWithLocalDefinitions")
        if body is None:
            raise _unsupported("Only read-only queries are supported.")
        return self._query(body, {}, "top", legacy_outer=None).query

    def _query(self, ctx: Any, scope: _Scope, mode: str, *, legacy_outer: _Scope | None) -> _Bound:
        """``queryWithLocalDefinitions`` -> IR. *mode*: top, call, exists, count, collect."""
        if _first(ctx, "LocalDefinition") is not None:
            raise _unsupported("DEFINE of local procedures and functions is not supported.")
        nxt = _first(ctx, "NextStatement")
        regular = _all(nxt, "RegularQuery")
        if len(regular) != 1:
            raise _unsupported("NEXT is not supported; send the statements separately.")
        union = _first(regular[0], "Union")
        if union is None:
            raise _phase_b("conditional queries (WHEN ... THEN) are not supported yet.")
        return self._union(union, scope, mode, legacy_outer=legacy_outer)

    def _union(self, ctx: Any, scope: _Scope, mode: str, *, legacy_outer: _Scope | None) -> _Bound:
        flags: list[bool] = []
        kids = _kids(ctx)
        for i, kid in enumerate(kids):
            if not hasattr(kid, "getRuleIndex") and kid.getText().upper() == "UNION":
                nxt = kids[i + 1] if i + 1 < len(kids) else None
                is_all = nxt is not None and not hasattr(nxt, "getRuleIndex")
                flags.append(is_all and nxt.getText().upper() == "ALL")
        bound = [
            self._single(s, scope, mode, legacy_outer=legacy_outer)
            for s in _all(ctx, "SingleQuery")
        ]
        if len(bound) == 1:
            return bound[0]
        if len(set(flags)) > 1:
            raise _syntax("Invalid combination of UNION and UNION ALL.")
        branches: list[Query] = []
        for b in bound:
            if not isinstance(b.query, Query):
                raise _phase_b("a UNION nested in a UNION branch is not supported yet.")
            branches.append(b.query)
        columns = [tuple(b.columns or ()) for b in bound]
        for other in columns[1:]:
            if other != columns[0]:
                if sorted(other) == sorted(columns[0]):
                    raise _phase_b(
                        "UNION branches must return their columns in the same order; "
                        "reorder the RETURN items."
                    )
                raise _syntax("All sub queries in a UNION must have the same return column names.")
        if len({b.imports for b in bound}) > 1:
            raise _phase_b(
                "the branches of this CALL { ... UNION ... } import different variables; "
                "use CALL (x, y) { ... } instead."
            )
        return _Bound(UnionQuery(tuple(branches), all=flags[0]), bound[0].columns, bound[0].imports)

    def _single(self, ctx: Any, scope: _Scope, mode: str, *, legacy_outer: _Scope | None) -> _Bound:
        braced = _first(ctx, "QueryWithLocalDefinitions")
        if braced is not None:
            return self._query(braced, scope, mode, legacy_outer=legacy_outer)
        clauses = [_rules(c)[0] for c in _all(ctx, "Clause")]
        imports: tuple[str, ...] = ()
        if legacy_outer is not None:
            imports, scope = self._legacy_imports(clauses, legacy_outer)
            if clauses and _name(clauses[0]) == "WithClause":
                clauses = clauses[1:]  # the importing WITH (validated by _legacy_imports)
        parts, columns = self._clauses(clauses, scope, mode)
        return _Bound(Query(tuple(parts)), columns, imports)

    def _legacy_imports(self, clauses: list[Any], outer: _Scope) -> tuple[tuple[str, ...], _Scope]:
        """``CALL { WITH x, y ... }`` -> imports ``("x", "y")`` (D17). The WITH is dropped."""
        if not clauses or _name(clauses[0]) != "WithClause":
            return (), {}
        with_ctx = clauses[0]
        body = with_ctx.returnBody()
        hint = (
            "the first WITH of CALL { ... } must only import variables (WITH x, y); "
            "use CALL (x, y) { ... } and move the rest after it."
        )
        if (
            body.DISTINCT() is not None
            or body.orderBy() is not None
            or body.skip() is not None
            or body.limit() is not None
            or with_ctx.whereClause() is not None
        ):
            raise _phase_b(hint)
        items_ctx = body.returnItems()
        items = _all(items_ctx, "ReturnItem")
        if items_ctx.TIMES() is not None:
            if items:
                raise _phase_b(hint)
            names = tuple(sorted(outer))
        else:
            found: list[str] = []
            for item in items:
                if item.variable() is not None:
                    raise _phase_b(hint)
                expr = self._expr(item.expression(), outer)
                if not isinstance(expr, Var):
                    raise _phase_b(hint)
                if expr.name not in found:
                    found.append(expr.name)
            names = tuple(found)
        return names, {n: (outer[n][0], None) for n in names}

    def _clauses(
        self, clauses: list[Any], scope: _Scope, mode: str
    ) -> tuple[list[Part], _Scope | None]:
        parts: list[Part] = []
        columns: _Scope | None = None
        ended: str | None = None
        for clause in clauses:
            name = _name(clause)
            if ended is not None:
                raise _syntax(f"{ended} can only be used at the end of the query.")
            if name == "MatchClause":
                part, scope = self._match(clause, scope)
                parts.append(part)
            elif name == "WithClause":
                part, scope = self._projection(
                    clause.returnBody(), scope, is_with=True, where_ctx=clause.whereClause()
                )
                parts.append(part)
            elif name == "ReturnClause":
                part, scope = self._projection(clause.returnBody(), scope, is_with=False)
                parts.append(part)
                columns, ended = scope, "RETURN"
            elif name == "UnwindClause":
                expr = self._expr(clause.expression(), scope)
                self._no_aggregate(expr, "UNWIND")
                var = _unescape(clause.variable().getText())
                self._new_variable(var, scope)
                parts.append(Unwind(expr, var))
                scope = {**scope, var: (VarKind.VALUE, None)}
            elif name == "LetClause":
                for item in _all(clause, "LetItem"):
                    var = _unescape(item.variable().getText())
                    expr = self._expr(item.expression(), scope)
                    self._no_aggregate(expr, "LET")
                    self._new_variable(var, scope)
                    parts.append(self._star_with(scope, extra=(ProjItem(var, expr),)))
                    scope = {**scope, var: (_kind_of(expr), None)}
            elif name == "FilterClause":
                where = self._expr(clause.expression(), scope)
                self._no_aggregate(where, "FILTER")
                parts.append(self._star_with(scope, where=where))
            elif name == "OrderBySkipLimitClause":
                order = self._order(clause.orderBy(), scope)
                skip = self._constant(clause.skip(), "SKIP")
                limit = self._constant(clause.limit(), "LIMIT")
                parts.append(self._star_with(scope, order=order, skip=skip, limit=limit))
            elif name == "FinishClause":
                parts.append(Finish())
                columns, ended = {}, "FINISH"
            elif name == "SubqueryClause":
                part, scope = self._call(clause, scope)
                parts.append(part)
            else:
                raise _unsupported(f"{name} is not supported.")
        if mode in ("top", "call") and ended is None:
            raise _syntax(
                "A query must conclude with a RETURN clause or a FINISH clause "
                f"(it ends with {_clause_word(clauses[-1])})."
            )
        if mode == "collect" and (ended != "RETURN" or columns is None or len(columns) != 1):
            raise _syntax("A COLLECT subquery must end with a RETURN of exactly one column.")
        return parts, columns

    def _star_with(
        self,
        scope: _Scope,
        *,
        extra: tuple[ProjItem, ...] = (),
        order: tuple[SortItem, ...] = (),
        skip: Expr | None = None,
        limit: Expr | None = None,
        where: Expr | None = None,
    ) -> With:
        """``WITH *`` (every visible variable, alphabetically) plus *extra* items (4.3)."""
        items = tuple(ProjItem(n, Var(n, scope[n][0])) for n in sorted(scope)) + extra
        return With(items, distinct=False, order=order, skip=skip, limit=limit, where=where)

    def _new_variable(self, name: str, scope: _Scope) -> None:
        if name in scope:
            raise _syntax(f"Variable `{name}` already declared.")

    # -- CALL subqueries ---------------------------------------------------------------------

    def _call(self, ctx: Any, scope: _Scope) -> tuple[CallSubquery, _Scope]:
        if ctx.subqueryInTransactionsParameters() is not None:
            raise _unsupported("CALL { ... } IN TRANSACTIONS is not supported.")
        body = ctx.queryWithLocalDefinitions()
        scope_ctx = ctx.subqueryScope()
        if scope_ctx is not None:
            if scope_ctx.TIMES() is not None:
                imports = tuple(sorted(scope))
            else:
                names: list[str] = []
                for var_ctx in _all(scope_ctx, "Variable"):
                    var = _unescape(var_ctx.getText())
                    if var not in scope:
                        raise _syntax(f"Variable `{var}` not defined.")
                    if var not in names:
                        names.append(var)
                imports = tuple(names)
            inner = {n: (scope[n][0], None) for n in imports}
            bound = self._query(body, inner, "call", legacy_outer=None)
        else:
            outer = {n: (kind, None) for n, (kind, _) in scope.items()}
            bound = self._query(body, {}, "call", legacy_outer=outer)
            imports = bound.imports
        columns = bound.columns or {}
        for col in columns:
            if col in scope:
                raise _syntax(f"Variable `{col}` already declared (returned by CALL {{ ... }}).")
        new_scope = {**scope, **{c: (kind, None) for c, (kind, _) in columns.items()}}
        return CallSubquery(imports, bound.query, ctx.OPTIONAL() is not None), new_scope

    # -- MATCH and patterns ------------------------------------------------------------------

    def _match(self, ctx: Any, scope: _Scope) -> tuple[Match, _Scope]:
        paths, decl, pattern_scope = self._pattern_list(ctx.patternList(), scope)
        where_ctx = ctx.whereClause()
        where = None
        if where_ctx is not None:
            where = self._expr(where_ctx.expression(), pattern_scope)
            self._no_aggregate(where, "WHERE")
        new_scope = {**scope, **{n: (k, None) for n, k in decl.kinds.items()}}
        return Match(paths, where, optional=ctx.OPTIONAL() is not None), new_scope

    def _pattern_list(self, ctx: Any, scope: _Scope) -> tuple[tuple[PathP, ...], _Decl, _Scope]:
        skeletons = []
        for pattern in _all(ctx, "Pattern"):
            var_ctx = pattern.variable()
            path_var = _unescape(var_ctx.getText()) if var_ctx is not None else None
            selector = self._selector(pattern.pathPatternPrefix())
            element = pattern.anonymousPattern().patternElement()
            if element is None:
                raise _unsupported(
                    "shortestPath()/allShortestPaths() are not supported; "
                    "use the SHORTEST / ANY SHORTEST path pattern prefix."
                )
            skeletons.append((path_var, selector, self._skeleton(_rules(element))))
        decl = _Decl()
        for path_var, _, raws in skeletons:
            if path_var is not None:
                if path_var in scope or path_var in decl.kinds:
                    raise _syntax(f"Variable `{path_var}` already declared.")
                decl.kinds[path_var] = VarKind.PATH
            self._declare(raws, scope, decl)
        pattern_scope = {**scope, **{n: (k, None) for n, k in decl.kinds.items()}}
        paths = tuple(
            PathP(path_var, self._elements(raws, pattern_scope, decl), selector)
            for path_var, selector, raws in skeletons
        )
        return paths, decl, pattern_scope

    def _single_path(
        self, var_ctx: Any | None, ctx: Any, scope: _Scope, *, what: str | None = None
    ) -> tuple[PathP, _Decl, _Scope]:
        """A ``pathPatternNonEmpty`` (pattern comprehension or pattern predicate)."""
        raws = self._skeleton(_rules(ctx))
        decl = _Decl()
        path_var = None
        if var_ctx is not None:
            path_var = _unescape(var_ctx.getText())
            if path_var in scope:
                raise _syntax(f"Variable `{path_var}` already declared.")
            decl.kinds[path_var] = VarKind.PATH
        self._declare(raws, scope, decl)
        if what is not None and decl.kinds:
            names = ", ".join(sorted(decl.kinds))
            raise _syntax(f"{what} are not allowed to introduce new variables: {names}.")
        pattern_scope = {**scope, **{n: (k, None) for n, k in decl.kinds.items()}}
        return PathP(path_var, self._elements(raws, pattern_scope, decl), None), decl, pattern_scope

    def _selector(self, prefix: Any | None) -> str | None:
        if prefix is None:
            return None
        if _first(prefix, "PathMode") is not None:
            raise _phase_b(
                "path modes (WALK, TRAIL, ACYCLIC) are not supported yet; omit the mode."
            )
        name = _name(prefix)
        if name == "AllPath":
            return None
        if name == "AllShortestPath":
            return "ALL SHORTEST"
        if name == "AnyShortestPath":
            spec = _first(prefix, "NonNegativeIntegerSpecification")
            if spec is None:
                return "ANY SHORTEST"
            if _first(spec, "Parameter") is not None:
                raise _phase_b("SHORTEST $k is not supported yet; use SHORTEST 1 or ANY SHORTEST.")
            k = int(spec.getText().replace("_", ""))
            if k == 0:
                raise _unsupported("SHORTEST 0 returns no paths; use SHORTEST 1 or ANY SHORTEST.")
            if k > 1:
                raise _phase_b(
                    f"SHORTEST {k} is not supported yet; use SHORTEST 1 or ANY SHORTEST."
                )
            return "ANY SHORTEST"
        if name == "AnyPath":
            raise _phase_b(
                "ANY k path patterns are not supported yet; use ANY SHORTEST or SHORTEST 1."
            )
        if name == "ShortestGroup":
            raise _unsupported(
                "SHORTEST k GROUPS is not supported; use SHORTEST 1 or ANY SHORTEST."
            )
        raise _unsupported(f"path selector {name} is not supported.")

    def _skeleton(self, kids: list[Any]) -> list[_Raw]:
        seq: list[_Raw] = []
        i = 0
        while i < len(kids):
            kid, name = kids[i], _name(kids[i])
            if name == "NodePattern":
                seq.append(_Raw("node", kid))
            elif name == "RelationshipPattern":
                quantifier = None
                if i + 1 < len(kids) and _name(kids[i + 1]) == "Quantifier":
                    quantifier = kids[i + 1]
                    i += 1
                length = kid.pathLength()
                rel = _Raw("rel", kid)
                if length is not None and quantifier is not None:
                    raise _syntax("A variable-length relationship cannot have a quantifier.")
                if length is not None or quantifier is not None:
                    # D15: -[r:T*m..n]-> and -[r:T]->{m,n} are ((())-[r:T]->()){m,n}
                    lo, hi = (
                        self._path_length(length)
                        if length is not None
                        else self._quantifier(quantifier)
                    )
                    rel.group = True
                    inner = [_Raw("node", group=True), rel, _Raw("node", group=True)]
                    seq.append(_Raw("quant", inner=inner, min=lo, max=hi))
                else:
                    seq.append(rel)
            elif name == "ParenthesizedPath":
                seq.append(self._parenthesized(kid))
            else:
                raise _unsupported(f"{name} in a path pattern is not supported.")
            i += 1
        out: list[_Raw] = []
        for raw in seq:
            if raw.kind == "node":
                if out and out[-1].kind == "node":
                    raise _syntax(
                        "Juxtaposed node patterns are only supported around a quantified path "
                        "pattern; connect them with a relationship."
                    )
            elif not out or out[-1].kind != "node":
                out.append(_Raw("node"))
            out.append(raw)
        if out and out[-1].kind != "node":
            out.append(_Raw("node"))
        return out

    def _parenthesized(self, ctx: Any) -> _Raw:
        quantifier = ctx.quantifier()
        if quantifier is None:
            raise _phase_b(
                "parenthesized path patterns without a quantifier are not supported yet; "
                "remove the parentheses."
            )
        inner = ctx.pattern()
        if inner.variable() is not None:
            raise _phase_b("path variables inside a quantified path pattern are not supported.")
        if inner.pathPatternPrefix() is not None:
            raise _syntax("Path selectors are not allowed inside a quantified path pattern.")
        element = inner.anonymousPattern().patternElement()
        kids = _rules(element) if element is not None else []
        shape = [_name(k) for k in kids]
        if (
            shape != ["NodePattern", "RelationshipPattern", "NodePattern"]
            or kids[1].pathLength() is not None
        ):
            raise _phase_b(
                "a quantified path pattern must contain exactly one relationship: "
                "((a)-[r:T]->(b)){m,n}. Split longer ones into consecutive quantified patterns."
            )
        lo, hi = self._quantifier(quantifier)
        inner_raws = [
            _Raw("node", kids[0], group=True),
            _Raw("rel", kids[1], group=True),
            _Raw("node", kids[2], group=True),
        ]
        return _Raw("quant", inner=inner_raws, min=lo, max=hi, where=ctx.expression())

    @staticmethod
    def _bounds(lo: int, hi: int | None) -> tuple[int, int | None]:
        if hi is not None and lo > hi:
            raise _syntax(
                f"The lower bound {lo} of a quantifier is greater than its upper bound {hi}."
            )
        return lo, hi

    def _quantifier(self, ctx: Any) -> tuple[int, int | None]:
        tokens = _token_texts(ctx)
        if tokens == ["+"]:
            return 1, None
        if tokens == ["*"]:
            return 0, None
        if "," in tokens:
            lo = int(ctx.from_.text.replace("_", "")) if ctx.from_ is not None else 0
            hi = int(ctx.to.text.replace("_", "")) if ctx.to is not None else None
            return self._bounds(lo, hi)
        n = int(ctx.UNSIGNED_DECIMAL_INTEGER(0).getText().replace("_", ""))
        return n, n

    def _path_length(self, ctx: Any) -> tuple[int, int | None]:
        """``*`` {1,}, ``*n`` {n}, ``*m..`` {m,}, ``*..n`` {1,n}, ``*m..n`` {m,n} (4.5.1)."""
        if ctx.single is not None:
            n = int(ctx.single.text.replace("_", ""))
            return n, n
        if ctx.DOTDOT() is None:
            return 1, None
        lo = int(ctx.from_.text.replace("_", "")) if ctx.from_ is not None else 1
        hi = int(ctx.to.text.replace("_", "")) if ctx.to is not None else None
        return self._bounds(lo, hi)

    def _declare(self, raws: list[_Raw], scope: _Scope, decl: _Decl) -> None:
        for raw in raws:
            if raw.kind == "quant":
                group: set[str] = set()
                for inner in raw.inner:
                    self._declare_element(inner, scope, decl, group)
            else:
                self._declare_element(raw, scope, decl, None)

    def _declare_element(
        self, raw: _Raw, scope: _Scope, decl: _Decl, group: set[str] | None
    ) -> None:
        is_node = raw.kind == "node"
        var_ctx = raw.ctx.variable() if raw.ctx is not None else None
        if var_ctx is None:
            raw.var = self._fresh("a" if is_node else "r")
            return
        name = raw.var = _unescape(var_ctx.getText())
        single = VarKind.NODE if is_node else VarKind.RELATIONSHIP
        if raw.group:
            group_kind = VarKind.NODE_GROUP if is_node else VarKind.RELATIONSHIP_GROUP
            repeated = is_node and group is not None and name in group
            if not repeated and (name in scope or name in decl.kinds):
                raise _syntax(
                    f"Variable `{name}` already declared; the variables of a quantified path "
                    "pattern (or of a variable-length relationship) must be new."
                )
            decl.kinds[name] = group_kind
            decl.single[name] = single
            if group is not None:
                group.add(name)
            return
        if name in scope:
            kind = scope[name][0]
            if kind not in (single, VarKind.VALUE):
                raise _syntax(f"Type mismatch: `{name}` is a {kind.value}, not a {single.value}.")
            return
        if name in decl.kinds:
            if decl.kinds[name] != single or not is_node:
                what = "relationship" if not is_node else decl.kinds[name].value
                raise _syntax(f"Variable `{name}` cannot be used for more than one {what} here.")
            return
        decl.kinds[name] = single

    def _elements(
        self, raws: list[_Raw], scope: _Scope, decl: _Decl
    ) -> tuple[NodeP | RelP | Quantified, ...]:
        out: list[NodeP | RelP | Quantified] = []
        for raw in raws:
            if raw.kind == "node":
                out.append(self._node(raw, scope))
            elif raw.kind == "rel":
                out.append(self._rel(raw, scope))
            else:
                inner_scope = dict(scope)
                for inner in raw.inner:
                    if inner.var in decl.single:
                        inner_scope[inner.var] = (decl.single[inner.var], None)
                a, r, b = raw.inner
                inner_elems = (
                    self._node(a, inner_scope),
                    self._rel(r, inner_scope),
                    self._node(b, inner_scope),
                )
                where = self._quantified_where(raw, inner_elems, decl, scope)
                out.append(Quantified(inner_elems, raw.min, raw.max, where))  # type: ignore[arg-type]
        return tuple(out)

    def _quantified_where(
        self, raw: _Raw, inner: tuple[Any, ...], decl: _Decl, scope: _Scope
    ) -> Expr | None:
        """The ``WHERE`` of a quantified path pattern: inner variables and parameters only."""
        if raw.where is None:
            return None
        local: _Scope = {}
        for element in inner:
            if element.var in decl.single:
                local[element.var] = (decl.single[element.var], None)
        try:
            where = self._expr(raw.where, local)
        except CypherSyntaxError as err:
            # Binds with the outer scope too: if that works, the WHERE refers to an outer
            # variable (a limit of v1, phase_b); otherwise it is an ordinary error.
            try:
                self._expr(raw.where, {**scope, **local})
            except CypherSyntaxError:
                raise err from None
            raise _phase_b(
                "WHERE inside a quantified path pattern can only refer to the variables of "
                "that pattern and to parameters, not to variables declared outside it; "
                "move the condition to the WHERE of the MATCH."
            ) from err
        self._no_aggregate(where, "WHERE")
        return where

    def _node(self, raw: _Raw, scope: _Scope) -> NodeP:
        ctx = raw.ctx
        if ctx is None:
            return NodeP(raw.var, None, (), None)
        label_ctx = ctx.labelExpression()
        label = self._label_expr(label_ctx) if label_ctx is not None else None
        props = self._pattern_props(ctx.properties(), scope)
        where = self._element_where(ctx.expression(), scope)
        return NodeP(raw.var, label, props, where)

    def _rel(self, raw: _Raw, scope: _Scope) -> RelP:
        ctx = raw.ctx
        left = ctx.leftArrow() is not None
        right = ctx.rightArrow() is not None
        direction = "both" if left == right else ("in" if left else "out")
        label_ctx = ctx.labelExpression()
        types = self._rel_types(self._label_expr(label_ctx)) if label_ctx is not None else None
        props = self._pattern_props(ctx.properties(), scope)
        where = self._element_where(ctx.expression(), scope)
        return RelP(raw.var, types, direction, props, where)  # type: ignore[arg-type]

    def _element_where(self, ctx: Any | None, scope: _Scope) -> Expr | None:
        if ctx is None:
            return None
        where = self._expr(ctx, scope)
        self._no_aggregate(where, "WHERE")
        return where

    def _pattern_props(self, ctx: Any | None, scope: _Scope) -> tuple[tuple[str, Expr], ...]:
        if ctx is None:
            return ()
        map_ctx = _first(ctx, "Map")
        if map_ctx is None:
            raise _syntax(
                "Parameter maps cannot be used in MATCH patterns; use a literal map "
                "({k: $param.k}) or WHERE."
            )
        items = self._map_items(map_ctx, scope)
        for _, value in items:
            self._no_aggregate(value, "a pattern")
        return items

    @staticmethod
    def _rel_types(expr: LabelExpr) -> tuple[str, ...] | None:
        """``:A|B`` -> ``("A", "B")``; ``:%`` -> ``None``. Other type expressions: Phase B."""
        if isinstance(expr, LabelAny):
            return None
        names: list[str] = []
        stack: list[LabelExpr] = [expr]
        while stack:
            item = stack.pop()
            if isinstance(item, LabelName):
                names.append(item.name)
            elif isinstance(item, LabelOr):
                stack.extend(reversed(item.operands))
            else:
                raise _phase_b(
                    "relationship type expressions other than alternatives (:A|B) are not "
                    "supported yet."
                )
        return tuple(names)

    # -- label expressions -------------------------------------------------------------------

    def _label_expr(self, ctx: Any) -> LabelExpr:
        """``labelExpression`` / ``labelExpression4`` -> IR."""
        if _name(ctx) == "LabelExpression":
            ctx = _first(ctx, "LabelExpression4")
        ors = [self._label3(c) for c in _all(ctx, "LabelExpression3")]
        return ors[0] if len(ors) == 1 else LabelOr(tuple(ors))

    def _label3(self, ctx: Any) -> LabelExpr:
        ands = [self._label2(c) for c in _all(ctx, "LabelExpression2")]
        return ands[0] if len(ands) == 1 else LabelAnd(tuple(ands))

    def _label2(self, ctx: Any) -> LabelExpr:
        nots = _token_texts(ctx).count("!")
        inner = self._label1(_rules(ctx)[0])
        for _ in range(nots):
            inner = LabelNot(inner)
        return inner

    def _label1(self, ctx: Any) -> LabelExpr:
        name = _name(ctx)
        if name == "ParenthesizedLabelExpression":
            return self._label_expr(_first(ctx, "LabelExpression4"))
        if name == "AnyLabel":
            return LabelAny()
        if name == "LabelName":
            return LabelName(_unescape(_rules(ctx)[0].getText()))
        raise _phase_b("dynamic labels are not supported yet; use a fixed label.")

    # -- projections -------------------------------------------------------------------------

    def _projection(
        self, body: Any, scope: _Scope, *, is_with: bool, where_ctx: Any | None = None
    ) -> tuple[With | Return, _Scope]:
        """``WITH``/``RETURN`` body -> part and the new scope (only the projected items)."""
        if _first(body, "GroupBy") is not None:
            raise _unsupported("GROUP BY in RETURN/WITH is not supported; group with aggregates.")
        distinct = body.DISTINCT() is not None
        items = self._items(body.returnItems(), scope, is_with)
        new_scope: _Scope = {it.name: (_kind_of(it.expr), None) for it in items}
        aggregating = any(_has_aggregate(it.expr) for it in items)
        token = next(self._tokens)
        post: _Scope = {n: (k, (token, "old")) for n, (k, _) in scope.items()}
        post.update({n: (k, (token, "alias")) for n, (k, _) in new_scope.items()})
        ctx_post = (post, items, token, aggregating or distinct, aggregating)
        order: tuple[SortItem, ...] = ()
        order_ctx = body.orderBy()
        if order_ctx is not None:
            order = tuple(
                SortItem(self._post_expr(oi.expression(), ctx_post, "ORDER BY"), _descending(oi))
                for oi in _all(order_ctx, "OrderItem")
            )
        skip = self._constant(body.skip(), "SKIP")
        limit = self._constant(body.limit(), "LIMIT")
        if is_with:
            where = None
            if where_ctx is not None:
                where = self._post_expr(where_ctx.expression(), ctx_post, "WHERE")
            return With(items, distinct, order, skip, limit, where), new_scope
        return Return(items, distinct, order, skip, limit), new_scope

    def _items(self, ctx: Any, scope: _Scope, is_with: bool) -> tuple[ProjItem, ...]:
        items: list[ProjItem] = []
        explicit = _all(ctx, "ReturnItem")
        if ctx.TIMES() is not None:
            if not scope and not explicit and not is_with:
                raise _syntax("RETURN * is not allowed when there are no variables in scope.")
            items.extend(ProjItem(n, Var(n, scope[n][0])) for n in sorted(scope))
        for item in explicit:
            expr = self._expr(item.expression(), scope)
            alias = item.variable()
            if alias is not None:
                name = _unescape(alias.getText())
            elif isinstance(expr, Var):
                name = expr.name
            elif is_with:
                raise _syntax(
                    f"Expression in WITH must be aliased (use AS): {self._source(item.expression())}"
                )
            else:
                name = self._source(item.expression())
            items.append(ProjItem(name, expr))
        seen: set[str] = set()
        for it in items:
            if it.name in seen:
                raise _syntax(
                    f"Multiple result columns with the same name are not supported: {it.name}."
                )
            seen.add(it.name)
        return tuple(items)

    def _post_expr(self, ctx: Any, post: tuple[Any, ...], what: str) -> Expr:
        """ORDER BY / WHERE of a projection (see :class:`~.ir.With`)."""
        scope, items, token, restricted, aggregating = post
        expr = self._replace_projected(self._expr(ctx, scope), items, token)
        if restricted:
            for node in walk(expr):
                if isinstance(node, Var) and self._origin(node, token) == "old":
                    raise _syntax(
                        "In a WITH/RETURN with DISTINCT or an aggregation, it is not possible to "
                        f"access variables declared before the WITH/RETURN: {node.name}."
                    )
        if _has_aggregate(expr):
            if not aggregating or what == "WHERE":
                raise _syntax(f"Invalid use of an aggregating function in {what}.")
            raise _phase_b(
                f"an aggregate in {what} must also be projected; give it an alias in the "
                f"WITH/RETURN and use the alias in {what}."
            )
        return expr

    def _origin(self, var: Var, token: int) -> str | None:
        entry = self._origins.get(id(var))
        if entry is None or entry[0] is not var or entry[1] != token:
            return None
        return entry[2]

    def _replace_projected(self, expr: Expr, items: tuple[ProjItem, ...], token: int) -> Expr:
        """Replace sub-expressions equal to a projected item by ``Var(<item name>)``.

        Only sub-expressions over variables of before the projection qualify (or, without
        variables, aggregates: ``ORDER BY count(*)``), so a name shadowed by an alias or a
        comprehension variable never matches by accident.
        """

        def qualifies(node: Expr) -> bool:
            vars_ = [v for v in walk(node) if isinstance(v, Var)]
            if not vars_:
                return _has_aggregate(node)
            return all(self._origin(v, token) == "old" for v in vars_)

        def rewrite(value: Any) -> Any:
            if isinstance(value, tuple):
                new = tuple(rewrite(v) for v in value)
                return value if all(a is b for a, b in zip(new, value, strict=True)) else new
            if not dataclasses.is_dataclass(value) or isinstance(value, type):
                return value
            if isinstance(value, Expr) and not isinstance(value, Var):
                for item in items:
                    if value == item.expr and qualifies(value):
                        return self._tagged_var(item.name, _kind_of(item.expr), token, "alias")
            if isinstance(value, Var):
                for item in items:
                    if value == item.expr and self._origin(value, token) == "old":
                        return self._tagged_var(item.name, value.kind, token, "alias")
                return value
            changes = {}
            for f in dataclasses.fields(value):
                if f.name == "type":
                    continue
                old = getattr(value, f.name)
                new = rewrite(old)
                if new is not old:
                    changes[f.name] = new
            return dataclasses.replace(value, **changes) if changes else value

        return rewrite(expr)

    def _tagged_var(self, name: str, kind: VarKind, token: int, origin: str) -> Var:
        var = Var(name, kind)
        self._origins[id(var)] = (var, token, origin)
        return var

    def _order(self, ctx: Any | None, scope: _Scope) -> tuple[SortItem, ...]:
        if ctx is None:
            return ()
        out = []
        for item in _all(ctx, "OrderItem"):
            expr = self._expr(item.expression(), scope)
            self._no_aggregate(expr, "ORDER BY")
            out.append(SortItem(expr, _descending(item)))
        return tuple(out)

    def _constant(self, ctx: Any | None, what: str) -> Expr | None:
        """SKIP/LIMIT: an expression without variables (Neo4j requires it)."""
        if ctx is None:
            return None
        try:
            expr = self._expr(ctx.expression(), {})
        except CypherSyntaxError as exc:
            raise _syntax(f"{what} cannot reference variables: {exc}") from exc
        self._no_aggregate(expr, what)
        return expr

    @staticmethod
    def _no_aggregate(expr: Expr, what: str) -> None:
        if _has_aggregate(expr):
            raise _syntax(f"Invalid use of an aggregating function in {what}.")

    # -- expressions -------------------------------------------------------------------------

    def _expr(self, ctx: Any, scope: _Scope) -> Expr:
        while True:
            name = _name(ctx)
            kids = _kids(ctx)
            if name in _PASS_THROUGH and len(kids) == 1 and hasattr(kids[0], "getRuleIndex"):
                ctx = kids[0]
                continue
            if name == "ParenthesizedExpression":
                ctx = _first(ctx, "Expression")
                continue
            break
        if name in ("Expression", "Expression11", "Expression10"):
            return self._fold(ctx, scope)
        if name == "Expression9":
            nots = sum(1 for k in kids if not hasattr(k, "getRuleIndex"))
            expr = self._expr(_first(ctx, "Expression8"), scope)
            for _ in range(nots):
                expr = Unary("NOT", expr)
            return expr
        if name == "Expression8":
            return self._comparison_chain(ctx, scope)
        if name == "Expression7":
            left = self._expr(_first(ctx, "Expression6"), scope)
            return self._comparison(left, ctx.comparisonExpression6(), scope)
        if name in ("Expression6", "Expression5", "Expression4"):
            return self._fold(ctx, scope)
        if name == "Expression3":
            op = kids[0].getText()
            return Unary(op, self._expr(_first(ctx, "Expression2"), scope))  # type: ignore[arg-type]
        if name == "Expression2":
            return self._postfix(ctx, scope)
        if name == "NumericLiteral":
            return self._number(_first(ctx, "NumberLiteral"))
        if name == "StringsLiteral":
            return Lit(self._string(_first(ctx, "StringLiteral").getText()))
        if name == "OtherLiteral":
            return MapLit(self._map_items(_first(ctx, "Map"), scope))
        if name == "BooleanLiteral":
            return Lit(ctx.getText().upper() == "TRUE")
        if name == "KeywordLiteral":
            word = ctx.getText().upper()
            if word == "NULL":
                return Lit(None)
            return Lit(math.nan if word == "NAN" else math.inf)
        if name == "Parameter":
            return Param(_unescape(_first(ctx, "ParameterName").getText()))
        if name == "Variable":
            return self._var(_unescape(ctx.getText()), scope)
        if name == "ListLiteral":
            return ListLit(tuple(self._expr(e, scope) for e in _all(ctx, "Expression")))
        if name == "CaseExpression":
            return self._case(ctx, scope)
        if name == "ExtendedCaseExpression":
            return self._extended_case(ctx, scope)
        if name == "CountStar":
            return CountStar()
        if name in ("ExistsExpression", "CountExpression"):
            return self._exists_or_count(ctx, scope, name == "ExistsExpression")
        if name == "CollectExpression":
            bound = self._query(
                ctx.queryWithLocalDefinitions(), scope, "collect", legacy_outer=None
            )
            return CollectSub(bound.query)
        if name == "MapProjection":
            return self._map_projection(ctx, scope)
        if name == "ListComprehension":
            return self._list_comprehension(ctx, scope)
        if name == "PatternComprehension":
            path, _, inner = self._single_path(ctx.variable(), ctx.pathPatternNonEmpty(), scope)
            where = self._expr(ctx.whereExp, inner) if ctx.whereExp is not None else None
            return PatternComp(path, where, self._expr(ctx.barExp, inner))
        if name == "ReduceExpression":
            acc = _unescape(ctx.variable(0).getText())
            var = _unescape(ctx.variable(1).getText())
            init = self._expr(ctx.expression(0), scope)
            source = self._expr(ctx.expression(1), scope)
            inner = {**scope, acc: (VarKind.VALUE, None), var: (VarKind.VALUE, None)}
            return Reduce(acc, init, var, source, self._expr(ctx.expression(2), inner))
        if name == "ListItemsPredicate":
            kind = _token_texts(ctx)[0].lower()
            var = _unescape(ctx.variable().getText())
            if ctx.whereExp is None:
                raise _phase_b(f"{kind}(x IN list) without WHERE is not supported yet; add WHERE.")
            source = self._expr(ctx.inExp, scope)
            where = self._expr(ctx.whereExp, {**scope, var: (VarKind.VALUE, None)})
            return ListPredicate(kind, var, source, where)  # type: ignore[arg-type]
        if name == "TrimFunction":
            return self._trim(ctx, scope)
        if name == "PatternExpression":
            path, _, _ = self._single_path(
                None, ctx.pathPatternNonEmpty(), scope, what="Pattern predicates"
            )
            return ExistsSub(Query((Match((path,), None, optional=False),)))
        if name == "FunctionInvocation":
            return self._function(ctx, scope)
        raise _unsupported(f"{name} is not supported.")

    def _var(self, name: str, scope: _Scope) -> Var:
        entry = scope.get(name)
        if entry is None:
            raise _syntax(f"Variable `{name}` not defined.")
        kind, tag = entry
        var = Var(name, kind)
        if tag is not None:
            self._origins[id(var)] = (var, tag[0], tag[1])
        return var

    def _fold(self, ctx: Any, scope: _Scope) -> Expr:
        """``a op b op c`` -> ``((a op b) op c)`` for OR, XOR, AND, + - ||, * / %, ^."""
        kids = _kids(ctx)
        expr = self._expr(kids[0], scope)
        for i in range(1, len(kids), 2):
            op = kids[i].getText().upper()
            expr = Binary(op, expr, self._expr(kids[i + 1], scope))  # type: ignore[arg-type]
        return expr

    def _comparison_chain(self, ctx: Any, scope: _Scope) -> Expr:
        kids = _kids(ctx)
        operands = [self._expr(kids[0], scope)]
        ops: list[str] = []
        for i in range(1, len(kids), 2):
            ops.append(self._compare_op(kids[i].getText()))
            operands.append(self._expr(kids[i + 1], scope))
        return Compare(tuple(operands), tuple(ops))  # type: ignore[arg-type]

    @staticmethod
    def _compare_op(text: str) -> str:
        if text == "!=":
            raise _syntax("Unknown operation '!=' (you probably meant to use '<>').")
        return _COMPARE_OPS[text]

    def _comparison(self, left: Expr, ctx: Any, scope: _Scope) -> Expr:
        """``left`` followed by a ``comparisonExpression6`` (string/list, null, type, label)."""
        name = _name(ctx)
        tokens = _token_texts(ctx)
        if name == "StringAndListComparison":
            op = " ".join(tokens)
            return Binary(op, left, self._expr(_first(ctx, "Expression6"), scope))  # type: ignore[arg-type]
        if name == "NullComparison":
            return IsNull(left, negated="NOT" in tokens)
        if name == "TypeComparison":
            return TypeTest(left, self._type_name(ctx.type_()), negated="NOT" in tokens)
        if name == "LabelComparison":
            test: Expr = LabelTest(left, self._label_expr(ctx.labelExpression4()))
            return Unary("NOT", test) if "NOT" in tokens else test
        raise _phase_b(f"{name} is not supported yet.")

    def _type_name(self, ctx: Any) -> str:
        parts = _all(ctx, "TypePart")
        hint = (
            "only the basic types (BOOLEAN, STRING, INTEGER, FLOAT, MAP, NODE, RELATIONSHIP, "
            "PATH, NULL) are supported in IS ::."
        )
        if len(parts) != 1:
            raise _phase_b(f"type unions in IS :: are not supported yet; {hint}")
        part = parts[0]
        if (
            _first(part, "TypeNullability") is not None
            or _first(part, "TypeListSuffix") is not None
        ):
            raise _phase_b(f"NOT NULL and LIST types in IS :: are not supported yet; {hint}")
        type_name = _first(part, "TypeName")
        if _rules(type_name):
            raise _phase_b(f"{type_name.getText()} in IS :: is not supported yet; {hint}")
        text = " ".join(_token_texts(type_name))
        if text not in _BASIC_TYPES:
            raise _phase_b(f"{text} in IS :: is not supported yet; {hint}")
        return _BASIC_TYPES[text]

    def _postfix(self, ctx: Any, scope: _Scope) -> Expr:
        expr = self._expr(_first(ctx, "Expression1"), scope)
        for postfix in ctx.postFix():
            name = _name(postfix)
            if name == "PropertyPostfix":
                key = _first(_first(postfix, "Property"), "PropertyKeyName")
                expr = Prop(expr, _unescape(key.getText()))
            elif name == "IndexPostfix":
                index = self._expr(_first(postfix, "Expression"), scope)
                if isinstance(index, Lit) and isinstance(index.value, str):
                    expr = Prop(expr, index.value)
                elif isinstance(expr, Var) and expr.kind in (VarKind.NODE, VarKind.RELATIONSHIP):
                    expr = DynProp(expr, index)
                else:
                    expr = Index(expr, index)
            elif name == "RangePostfix":
                start = self._expr(postfix.fromExp, scope) if postfix.fromExp is not None else None
                end = self._expr(postfix.toExp, scope) if postfix.toExp is not None else None
                expr = Slice(expr, start, end)
            else:
                raise _unsupported(f"{name} is not supported.")
        return expr

    def _number(self, ctx: Any) -> Lit:
        kids = _kids(ctx)
        negative = len(kids) == 2
        token = kids[-1]
        text = token.getText().replace("_", "").lower()
        kind = token.symbol.type
        if kind == self._p.DECIMAL_DOUBLE:
            value: int | float = float(text)
            if math.isinf(value):
                raise _syntax(f"floating point number is too large: {token.getText()}")
            return Lit(-value if negative else value)
        if kind == self._p.UNSIGNED_HEX_INTEGER:
            value = int(text[2:], 16)
        elif kind == self._p.UNSIGNED_OCTAL_INTEGER:
            value = int(text[2:] if text.startswith("0o") else text, 8)
        else:
            value = int(text, 10)
        value = -value if negative else value
        if not _INT64_MIN <= value <= _INT64_MAX:
            raise _syntax(f"integer is too large: {ctx.getText()}")
        return Lit(value)

    @staticmethod
    def _string(literal: str) -> str:
        body = literal[1:-1]
        if "\\u" in body or "\\U" in body:
            raise _unsupported(
                "\\u / \\U escapes are not supported in string literals; pass the text as a "
                "parameter ($name) instead."
            )
        return _ESCAPE_RE.sub(lambda m: _STRING_ESCAPES.get(m[1], m[0]), body)

    def _map_items(self, ctx: Any, scope: _Scope) -> tuple[tuple[str, Expr], ...]:
        keys = [_unescape(k.getText()) for k in _all(ctx, "PropertyKeyName")]
        values = [self._expr(v, scope) for v in _all(ctx, "Expression")]
        return tuple(zip(keys, values, strict=True))

    def _case(self, ctx: Any, scope: _Scope) -> Case:
        whens = tuple(
            (self._expr(alt.expression(0), scope), self._expr(alt.expression(1), scope))
            for alt in _all(ctx, "CaseAlternative")
        )
        default_ctx = _first(ctx, "Expression")
        default = self._expr(default_ctx, scope) if default_ctx is not None else None
        return Case(None, whens, default)

    def _extended_case(self, ctx: Any, scope: _Scope) -> Case:
        """``CASE x WHEN ... END`` (simple form, with the extended comparisons of Cypher 25)."""
        subject = self._expr(_first(ctx, "Expression"), scope)
        default = self._expr(ctx.elseExp, scope) if ctx.elseExp is not None else None
        alternatives = []
        for alt in _all(ctx, "ExtendedCaseAlternative"):
            result = self._expr(_first(alt, "Expression"), scope)
            for when in alt.extendedWhen():
                alternatives.append((when, result))
        if all(_name(w) == "WhenEquals" for w, _ in alternatives):
            whens = tuple((self._expr(_first(w, "Expression"), scope), r) for w, r in alternatives)
            return Case(subject, whens, default)
        generic = []
        for when, result in alternatives:
            name = _name(when)
            if name == "WhenEquals":
                value = self._expr(_first(when, "Expression"), scope)
                cond: Expr = Compare((subject, value), ("=",))
            elif name == "WhenSimpleComparison":
                op = self._compare_op(_kids(when)[0].getText())
                value = self._expr(_first(when, "Expression7"), scope)
                cond = Compare((subject, value), (op,))  # type: ignore[arg-type]
            else:
                cond = self._comparison(subject, when.comparisonExpression6(), scope)
            generic.append((cond, result))
        # Every condition holds the same subject node: account for the extra references.
        self._repeat(subject, len(generic) - 1)
        return Case(None, tuple(generic), default)

    def _exists_or_count(self, ctx: Any, scope: _Scope, exists: bool) -> Expr:
        full = ctx.queryWithLocalDefinitions()
        if full is not None:
            query = self._query(
                full, scope, "exists" if exists else "count", legacy_outer=None
            ).query
        else:
            if ctx.matchMode() is not None:
                raise _phase_b("match modes are not supported yet; omit it.")
            paths, _, pattern_scope = self._pattern_list(ctx.patternList(), scope)
            where_ctx = ctx.whereClause()
            where = None
            if where_ctx is not None:
                where = self._expr(where_ctx.expression(), pattern_scope)
                self._no_aggregate(where, "WHERE")
            query = Query((Match(paths, where, optional=False),))
        return ExistsSub(query) if exists else CountSub(query)

    def _map_projection(self, ctx: Any, scope: _Scope) -> MapProjection:
        var = self._var(_unescape(ctx.variable().getText()), scope)
        elements: list[tuple[str, Expr]] = []
        all_props = False
        for element in _all(ctx, "MapProjectionElement"):
            key_ctx = _first(element, "PropertyKeyName")
            prop_ctx = _first(element, "Property")
            var_ctx = _first(element, "Variable")
            if key_ctx is not None:
                elements.append(
                    (_unescape(key_ctx.getText()), self._expr(_first(element, "Expression"), scope))
                )
            elif prop_ctx is not None:
                key = _unescape(_first(prop_ctx, "PropertyKeyName").getText())
                elements.append((key, Prop(var, key)))
            elif var_ctx is not None:
                name = _unescape(var_ctx.getText())
                elements.append((name, self._var(name, scope)))
            else:
                all_props = True
        return MapProjection(var, tuple(elements), all_props)

    def _list_comprehension(self, ctx: Any, scope: _Scope) -> ListComp:
        var = _unescape(ctx.variable().getText())
        source = self._expr(ctx.expression(0), scope)
        inner = {**scope, var: (VarKind.VALUE, None)}
        where = self._expr(ctx.whereExp, inner) if ctx.whereExp is not None else None
        project = self._expr(ctx.barExp, inner) if ctx.barExp is not None else None
        return ListComp(var, source, where, project)

    def _trim(self, ctx: Any, scope: _Scope) -> Func:
        """``trim([BOTH|LEADING|TRAILING] [chars] FROM s)`` -> trim/btrim/ltrim/rtrim."""
        source = self._expr(ctx.trimSource, scope)
        chars = (
            self._expr(ctx.trimCharacterString, scope)
            if ctx.trimCharacterString is not None
            else None
        )
        tokens = _token_texts(ctx)
        if "LEADING" in tokens:
            name = "ltrim"
        elif "TRAILING" in tokens:
            name = "rtrim"
        else:
            name = "trim" if chars is None else "btrim"
        return Func(name, (source,) if chars is None else (source, chars))

    def _function(self, ctx: Any, scope: _Scope) -> Func:
        fname = ctx.functionName()
        namespace = _first(fname, "Namespace")
        if namespace is not None and namespace.getText():
            full = _unescape_dotted(fname.getText())
            raise _unsupported(
                f"function {full!r} is not supported: only built-in Cypher functions can be used."
            )
        name = _unescape(_first(fname, "SymbolicNameString").getText()).lower()
        args = tuple(self._expr(a, scope) for a in _all(ctx, "FunctionArgument"))
        return Func(name, args, distinct=ctx.DISTINCT() is not None)


def _descending(item: Any) -> bool:
    return _first(item, "DescToken") is not None


def _unescape_dotted(text: str) -> str:
    return text.replace("`", "")


def _clause_word(clause: Any) -> str:
    return {
        "MatchClause": "MATCH",
        "WithClause": "WITH",
        "UnwindClause": "UNWIND",
        "LetClause": "LET",
        "FilterClause": "FILTER",
        "OrderBySkipLimitClause": "ORDER BY",
        "SubqueryClause": "CALL { ... }",
    }.get(_name(clause), _name(clause))
