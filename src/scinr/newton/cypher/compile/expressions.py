"""Cypher expressions -> SQLAlchemy Core (WP5; 00-maestro 4.1, 4.4, 4.7, 5.1).

:class:`ExpressionCompiler` turns an IR expression into a :class:`Typed`: a SQLAlchemy column
expression plus its static type (``cypher/types.py``). Rules (normative, 00-maestro):

* Literals and parameters are always bound (``pN``); one ``pN`` per Cypher parameter (and
  mode), one per literal. Nothing in the SQL depends on the *value* of a parameter, only on
  its type (D21): no Python branch ever looks at a value.
* A ``DYNAMIC`` value is JSON (``jsonb`` / JSON text taken with ``->``), Cypher ``null`` is
  SQL ``NULL`` (JSON ``null`` is turned into SQL ``NULL`` where a value is extracted). Values
  are converted only by :meth:`ExpressionCompiler.to_json` / :meth:`~ExpressionCompiler.from_json`.
* A value of an unexpected type at run time gives ``NULL`` (Cypher raises; accepted, 4.1
  rule 8). A static type mismatch raises :class:`CypherSyntaxError` (``Type mismatch``).
* Function names come only from ``functions.FUNCTIONS`` (and their SQL from
  :data:`FUNCTION_COMPILERS`); no SQL text is built from the query.
* ``CASE`` is compiled as written: never simplified, reordered or moved.

Variables, entity properties, label tests, entity functions and subqueries belong to the
clause being compiled: the compiler asks a :class:`Resolver` (``compile/scope.py``, WP6).
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Protocol

import sqlalchemy as sa

from ...exceptions import CypherSyntaxError, CypherUnsupportedError
from ...sql.dialect import Dialect, new_reference_nonce, reference_parameters
from .. import catalog, ir
from ..functions import FUNCTIONS, MIN_SQLITE_REDUCE_VERSION, RUNTIME_TYPE_ERRORS, lookup
from ..types import (
    ENTITY_TYPES,
    JSON_TYPES,
    NUMERIC_TYPES,
    SCALAR_TYPES,
    TYPE_TEST_TYPES,
    StaticType,
    literal_type,
    unify,
)

__all__ = [
    "FUNCTION_COMPILERS",
    "check_no_refs",
    "ExpressionCompiler",
    "NoScope",
    "Parameters",
    "Resolver",
    "Typed",
    "json_property",
    "property_key",
    "sa_type",
    "table_property",
]

S = StaticType

#: Characters removed by ``trim()`` / ``ltrim()`` / ``rtrim()`` without an explicit set: Java's
#: ``Character.isWhitespace``, as Neo4j (checked in WP12): the ASCII controls ``\t``-``\r`` and
#: ``\x1c``-``\x1f``, the space, and the Unicode space, line and paragraph separators except the
#: no-break ones (U+00A0, U+2007, U+202F).
_WHITESPACE = (
    " \t\n\x0b\x0c\r\x1c\x1d\x1e\x1f"
    "\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2008\u2009\u200a"
    "\u2028\u2029\u205f\u3000"
)
#: Text patterns accepted by ``toInteger`` / ``toFloat`` (both engines; no locale digits).
_INTEGER_TEXT = r"^[+-]?[0-9]+$"
_FLOAT_TEXT = r"^[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?$"


# --------------------------------------------------------------------------------------------
# Values
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Typed:
    """A compiled expression and its static type.

    Attributes:
        sql: The SQLAlchemy expression. For an entity, its JSON reference (4.6), built by the
            resolver.
        type: Static type.
        identity: For an entity, its identity columns (``label``, ``key`` / ``tbl``, ``id``;
            the last one is ``NULL`` exactly when the entity is ``null``). Empty otherwise.
        entity: Opaque data of the resolver for an entity (its binding).
        refs: A ``LIST``/``MAP``/``DYNAMIC`` value that may hold entity references (4.6.1:
            ``collect(n)``, ``[n, m]``, ``CASE ... THEN n``, an element of such a list...).
            Reading it as a map (``x.k``, ``keys(x)``, ``x {.k}``, ``x IS :: MAP``) or
            ordering it would treat a node as the map ``{"$n": [...]}``: rejected
            (``reason="phase_b"``), never translated wrong.
        element: For a list of entities built by ``collect(n)``: the resolver's template of
            its elements (``UNWIND`` turns them back into entities).
        items: For a ``LIST`` whose elements are all of one scalar type and never ``null``
            (``labels(n)``, ``keys(x)``: strings): that type. ``None``: unknown.
        known: For a ``DYNAMIC`` value that is always of one scalar type or ``null`` (an
            element of a list with ``items``): that type. The static type stays ``DYNAMIC``
            (what the query may do with it does not change); comparisons and ``IN`` read it
            as that type, which gives the same value with much less SQL (WP14).
    """

    sql: Any
    type: StaticType
    identity: tuple[Any, ...] = ()
    entity: Any = None
    refs: bool = False
    element: Any = None
    items: StaticType | None = None
    known: StaticType | None = None


def sa_type(static_type: StaticType, dialect: Dialect) -> Any:
    """The SQLAlchemy type of a value of *static_type* on *dialect*."""
    if static_type in JSON_TYPES or static_type in ENTITY_TYPES:
        return dialect.json_type
    return {
        S.STRING: sa.Text(),
        S.INTEGER: sa.BigInteger(),
        S.FLOAT: sa.Float(),
        S.BOOLEAN: sa.Boolean(),
    }.get(static_type, sa.types.NullType())


def _type_error(message: str) -> CypherSyntaxError:
    return CypherSyntaxError(f"Type mismatch: {message}")


#: Static types of values that may hold entity references (``Typed.refs``).
_CONTAINER_TYPES = frozenset({S.LIST, S.MAP, S.DYNAMIC})

#: Expressions whose result may hold the values compiled directly under them (an entity or
#: a value marked ``refs``): lists, maps, ``CASE``, element access, ``+`` of lists...
#: (A list comprehension marks itself: it holds what it projects, not its source.)
_EMBEDDING = (ir.ListLit, ir.MapLit, ir.Case, ir.Index, ir.Slice, ir.Binary, ir.Reduce)

#: Functions whose result may hold their arguments (or their elements).
_EMBEDDING_FUNCTIONS = frozenset(
    {"collect", "coalesce", "head", "last", "tail", "reverse", "nodes", "relationships"}
)


def _holds_entities(value: Typed) -> bool:
    """*value* is an entity or a container that may hold entity references."""
    return value.refs or value.type in ENTITY_TYPES


def check_no_refs(value: Typed, what: str) -> None:
    """Reject reading *value* as a map / ordering it when it may hold an entity (4.6.1).

    Raises:
        CypherUnsupportedError: ``reason="phase_b"``.
    """
    if value.refs:
        raise CypherUnsupportedError(
            f"{what} of a value that may hold nodes or relationships (a list element, a "
            "CASE or coalesce() result...) is not supported yet: read the properties before "
            "collecting, or UNWIND a collect() of the entities directly.",
            reason="phase_b",
        )


def property_key(key: str) -> str:
    """*key* if it is a plain identifier (the only property keys the translator emits).

    Raises:
        CypherUnsupportedError: Otherwise (``$n``, keys with spaces...).
    """
    try:
        return Dialect.validate_identifier(key)
    except ValueError:
        raise CypherUnsupportedError(
            f"property key {key!r} is not supported: use letters, digits and '_'.",
            reason="unsupported",
        ) from None


def _column_type(column: Any) -> StaticType:
    column_type = column.type
    if isinstance(column_type, sa.Boolean):
        return S.BOOLEAN
    if isinstance(column_type, sa.Integer):
        return S.INTEGER
    if isinstance(column_type, sa.Float):
        return S.FLOAT
    if isinstance(column_type, sa.String):
        return S.STRING
    raise CypherUnsupportedError(f"column {column.name} has no Cypher type", reason="unsupported")


def json_property(dialect: Dialect, document: Any, key: str) -> Typed:
    """Property *key* of a JSON document (``props``, ``_doc``) as ``DYNAMIC`` (4.1 rule 3)."""
    value = dialect.json_value(document, property_key(key))
    return Typed(dialect.json_nullif(value), S.DYNAMIC)


def table_property(dialect: Dialect, table: Any, label: str, key: str) -> Typed:
    """Property *key* of a node of *label* read from its table alias (4.1 rule 3).

    A typed column of the table if there is one (a list column as a JSON ``LIST``), else
    ``props`` as ``DYNAMIC``.
    """
    key = property_key(key)
    if key in catalog.typed_columns(label):
        column = table.c[key]
        if key in catalog.list_columns(label):
            return Typed(dialect.list_column_json(column), S.LIST)
        return Typed(column, _column_type(column))
    return json_property(dialect, table.c.props, key)


# --------------------------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------------------------


class Parameters:
    """The bound parameters of one statement (4.1 rules 1, 2, 7).

    Cypher parameter ``$q`` gets one ``pN`` (per mode: plain or expanding ``IN``); every
    literal gets its own. Only the parameter *types* are known here (D21); :meth:`values`
    fills in the values when the statement runs.
    """

    def __init__(self, dialect: Dialect, types: Mapping[str, StaticType]) -> None:
        self._dialect = dialect
        self._types = dict(types)
        self._counter = itertools.count()
        self._cypher: dict[tuple[str, bool], str] = {}
        #: ``pN`` -> Cypher parameter name.
        self.cypher_names: dict[str, str] = {}
        #: ``pN`` of an expanding ``IN`` list -> static type of the value searched in it.
        self.expanding: dict[str, StaticType] = {}
        #: ``pN`` -> literal value.
        self.literals: dict[str, Any] = {}
        #: ``pN`` of a parameter that is a whole ``SKIP``/``LIMIT`` -> the clause (``"SKIP"``
        #: or ``"LIMIT"``): the runner rejects a negative value when it binds the parameters.
        self.bounds: dict[str, str] = {}

    def _next(self) -> str:
        return f"p{next(self._counter)}"

    def type_of(self, name: str) -> StaticType:
        """Static type of ``$name``.

        Raises:
            CypherSyntaxError: The parameter was not given (Neo4j: ``ParameterMissing``).
        """
        if name not in self._types:
            raise CypherSyntaxError(f"Expected parameter(s): {name}")
        return self._types[name]

    def cypher(self, name: str, *, searched: StaticType | None = None) -> Any:
        """The bound parameter of ``$name``.

        ``searched`` set (a scalar type): ``$name`` is the list of ``x IN $name`` with ``x`` of
        that type, an expanding parameter of that type (4.1 rule 7).
        """
        expanding = searched is not None
        key = (name, expanding)
        if key not in self._cypher:
            self._cypher[key] = self._next()
            self.cypher_names[self._cypher[key]] = name
        bind_name = self._cypher[key]
        if searched is not None:
            self.expanding[bind_name] = searched
            return sa.bindparam(bind_name, expanding=True, type_=sa_type(searched, self._dialect))
        return sa.bindparam(bind_name, type_=sa_type(self.type_of(name), self._dialect))

    def literal(self, value: Any, static_type: StaticType) -> Any:
        """A new bound parameter for a literal of the query."""
        bind_name = self._next()
        self.literals[bind_name] = value
        return sa.bindparam(bind_name, value, type_=sa_type(static_type, self._dialect))

    def placeholder(self, default: Any, sql_type: Any) -> tuple[str, Any]:
        """A new bound parameter whose value the runner sets (the paths of a ``SHORTEST``
        plan, ``paths.ShortestPlan``): ``(pN, bindparam)``, *default* until then."""
        bind_name = self._next()
        self.literals[bind_name] = default
        return bind_name, sa.bindparam(bind_name, default, type_=sql_type)

    def values(self, params: Mapping[str, Any] | None) -> dict[str, Any]:
        """``pN`` -> value for running the statement with these Cypher *params*, plus the
        keys of the entity references with a new nonce (``Dialect.reference_parameters``):
        every call binds its own, so stored data can never hold a valid reference."""
        given = params or {}
        bound: dict[str, Any] = reference_parameters(new_reference_nonce())
        bound.update(self.literals)
        for bind_name, name in self.cypher_names.items():
            value = given[name]
            if bind_name in self.expanding and value is not None:
                value = _comparable_items(value, self.expanding[bind_name])
            bound[bind_name] = value
        return bound


def _comparable_items(items: Sequence[Any], searched: StaticType) -> list[Any]:
    """The elements of an expanding ``IN`` list that can equal a value of type *searched*.

    The others (another type: never equal in Cypher) are dropped, so that the engine never
    compares or casts across types (Postgres would fail casting ``'abc'`` to ``bigint``); the
    SQL does not change (D21). ``None`` stays (``2 IN [1, null]`` is ``null``). Numbers are
    kept when they convert exactly (``1 IN [1.0]`` is true, ``1 IN [1.5]`` false).
    """
    kept: list[Any] = []
    for item in items:
        if item is None:
            kept.append(None)
        elif searched is S.STRING:
            if isinstance(item, str):
                kept.append(item)
        elif searched is S.BOOLEAN:
            if isinstance(item, bool):
                kept.append(item)
        elif isinstance(item, bool) or not isinstance(item, int | float):
            continue
        elif searched is S.INTEGER:
            if isinstance(item, int):
                kept.append(item)
            elif item.is_integer() and -(2**63) <= item < 2**63:
                kept.append(int(item))
        elif isinstance(item, float):
            kept.append(item)
        elif float(item) == item:
            kept.append(float(item))
    return kept


# --------------------------------------------------------------------------------------------
# Resolver (the clause scope, WP6)
# --------------------------------------------------------------------------------------------


class Resolver(Protocol):
    """What the expression compiler needs from the clause being compiled."""

    def variable(self, var: ir.Var) -> Typed:
        """The value of a variable (an entity: reference + identity)."""
        ...

    def property(self, target: Typed, key: str) -> Typed:
        """Property *key* (validated) of a node or relationship."""
        ...

    def dynamic_property(self, target: Typed, key: Typed) -> Typed:
        """``n[key]`` on a node or relationship (*key*: ``STRING``)."""
        ...

    def entity_function(self, name: str, args: Sequence[Typed]) -> Typed:
        """``type``, ``labels``, ``keys``, ``properties``, ``startnode``, ``endnode``,
        ``nodes``, ``relationships``, ``length``, ``elementid`` on entities."""
        ...

    def label_test(self, target: Typed, label_expr: ir.LabelExpr) -> Typed:
        """``n:Label`` (4.2)."""
        ...

    def subquery(self, expr: ir.Expr, compiler: ExpressionCompiler) -> Typed:
        """``EXISTS {}``, ``COUNT {}``, ``COLLECT {}`` and pattern comprehensions (WP7)."""
        ...

    def element_template(self, target: Typed) -> Any:
        """What ``collect(target)`` remembers of its entities to turn them back into
        entities after ``UNWIND`` (``Typed.element``); ``None``: nothing."""
        ...

    def element_entity(self, template: Any, value: Any) -> Typed:
        """The element *value* (a JSON reference) of a list whose ``Typed.element`` is
        *template*, as an entity (its properties are read with a correlated subquery)."""
        ...

    def merge_elements(self, templates: Sequence[Any]) -> Any:
        """The template of the elements of a list built from entities or lists of entities
        with *templates* (``[a, b]``, ``xs + ys``); ``None`` if there is none."""
        ...


class NoScope:
    """A :class:`Resolver` without variables (closed expressions: ``RETURN 1 + 2``)."""

    def variable(self, var: ir.Var) -> Typed:
        raise CypherSyntaxError(f"Variable `{var.name}` not defined.")

    def _no(self, what: str) -> CypherUnsupportedError:
        return CypherUnsupportedError(f"{what} needs a clause scope.", reason="unsupported")

    def property(self, target: Typed, key: str) -> Typed:
        raise self._no("entity properties")

    def dynamic_property(self, target: Typed, key: Typed) -> Typed:
        raise self._no("entity properties")

    def entity_function(self, name: str, args: Sequence[Typed]) -> Typed:
        raise self._no(f"{name}()")

    def label_test(self, target: Typed, label_expr: ir.LabelExpr) -> Typed:
        raise self._no("label tests")

    def subquery(self, expr: ir.Expr, compiler: ExpressionCompiler) -> Typed:
        raise self._no("subqueries")

    def element_template(self, target: Typed) -> Any:
        return None

    def element_entity(self, template: Any, value: Any) -> Typed:
        raise self._no("entities in lists")

    def merge_elements(self, templates: Sequence[Any]) -> Any:
        return None


# --------------------------------------------------------------------------------------------
# The compiler
# --------------------------------------------------------------------------------------------

_COMPARE: dict[str, Callable[[Any, Any], Any]] = {
    "=": lambda a, b: a == b,
    "<>": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
}


def _divisor(value: Any) -> Any:
    """``NULLIF(value, 0)``: a division by zero gives ``NULL`` on both engines (00-maestro 4.1
    rule 8; Neo4j raises an error for integers and gives ``Infinity``/``NaN`` for floats).
    Postgres raises "division by zero" otherwise, even in a ``CASE`` branch never taken: it
    folds a constant ``1 / 0`` while planning (WP12, the ``1/0`` traps of the fuzz corpus)."""
    return sa.func.nullif(value, sa.literal(0, value.type), type_=value.type)


#: ``Dialect.value_kind`` of the JSON values of a scalar family (``compare``).
_KIND_OF_FAMILY = {S.FLOAT: "number", S.STRING: "string", S.BOOLEAN: "boolean"}

_ARITHMETIC = frozenset({"+", "-", "*", "/", "%", "^"})


class ExpressionCompiler:
    """Compile IR expressions for one statement (see the module docstring)."""

    def __init__(
        self,
        dialect: Dialect,
        params: Parameters,
        resolver: Resolver | None = None,
        *,
        names: Iterator[int] | None = None,
        aggregate_order: Sequence[Any] = (),
    ) -> None:
        self.dialect = dialect
        self.params = params
        self.resolver: Resolver = resolver if resolver is not None else NoScope()
        #: ``ORDER BY`` of the input rows for ``collect()`` (00-maestro 4.3.2, D13): the
        #: order of the previous layer, when it has one.
        self.aggregate_order = tuple(aggregate_order)
        self._names = names if names is not None else itertools.count()
        self._locals: dict[str, Typed] = {}
        #: The values compiled directly under each expression being compiled (``refs``).
        self._frames: list[list[Typed]] = []
        #: The expression each operand placeholder of :meth:`_compile_sharing` stands for.
        self._operands: dict[str, ir.Expr] = {}

    # -- utilities -------------------------------------------------------------------------

    def fresh(self, prefix: str) -> str:
        """A new internal SQL alias (``__<prefix><n>``)."""
        return f"__{prefix}{next(self._names)}"

    def local_values(self) -> dict[str, Typed]:
        """The comprehension / ``reduce`` variables bound while compiling (a subquery in their
        body sees them, WP7)."""
        return dict(self._locals)

    @contextmanager
    def local(self, **bindings: Typed) -> Iterator[None]:
        """Bind comprehension / ``reduce`` variables while compiling their body."""
        saved = dict(self._locals)
        self._locals.update(bindings)
        try:
            yield
        finally:
            self._locals = saved

    def _coerce(self, sql: Any, static_type: StaticType) -> Typed:
        # Grouped: a coerced ``a AND b`` must stay one operand under the operators that do not
        # group their operand themselves (``NOT``, SQLite's ``= 0``, ``IS NULL``).
        coerced = sa.type_coerce(sql, sa_type(static_type, self.dialect)).self_group()
        return Typed(coerced, static_type)

    @staticmethod
    def _null() -> Typed:
        return Typed(sa.null(), S.NULL)

    @staticmethod
    def _null_bool() -> Any:
        return sa.cast(sa.null(), sa.Boolean)

    def _bool(self, sql: Any) -> Typed:
        return self._coerce(sql, S.BOOLEAN)

    def _json(self, sql: Any, static_type: StaticType = S.DYNAMIC) -> Typed:
        return self._coerce(sql, static_type)

    def _const_int(self, value: int) -> Any:
        """An integer constant of the compiler itself (never a value of the query)."""
        return sa.literal(value, sa.BigInteger)

    # -- conversions (4.1 rule 6: the only place) ------------------------------------------

    def to_json(self, value: Typed) -> Any:
        """*value* as a JSON value (``LIST``/``MAP``/``DYNAMIC`` unchanged)."""
        t = value.type
        if t in JSON_TYPES:
            return value.sql
        if t is S.NULL:
            return self.dialect.json_null()
        if t in SCALAR_TYPES:
            return self.dialect.to_json_value(value.sql, t.value)  # type: ignore[arg-type]
        if value.sql is None:
            raise CypherUnsupportedError(f"a {t.value} cannot be used here", reason="unsupported")
        return value.sql  # entity reference (4.6)

    def from_json(self, value: Typed, target: StaticType) -> Typed:
        """A JSON *value* as *target* (``NULL`` when its kind does not match)."""
        d, v = self.dialect, value.sql
        if target is S.STRING:
            return Typed(d.value_text(v), S.STRING)
        if target is S.INTEGER:
            return Typed(d.value_integer(v), S.INTEGER)
        if target is S.FLOAT:
            return Typed(sa.cast(d.value_number(v), sa.Float), S.FLOAT)
        if target is S.BOOLEAN:
            return self._bool(d.value_bool(v))
        if target is S.LIST:
            return self._json(sa.case((d.value_kind(v) == "array", v)), S.LIST)
        if target is S.MAP:
            return self._json(sa.case((d.value_kind(v) == "object", v)), S.MAP)
        if target is S.DYNAMIC:
            return value
        raise CypherUnsupportedError(f"cannot convert to {target.value}", reason="unsupported")

    def boolean(self, value: Typed) -> Any:
        """*value* as a SQL condition (three-valued)."""
        if value.type is S.BOOLEAN:
            return value.sql
        if value.type is S.DYNAMIC:
            return self.dialect.value_bool(value.sql)
        if value.type is S.NULL:
            return self._null_bool()
        raise _type_error(f"expected a boolean, got {value.type.value}")

    def condition(self, expr: ir.Expr) -> Any:
        """Compile *expr* as a condition (``WHERE``, ``CASE WHEN``)."""
        return self.boolean(self.compile(expr))

    def _text(self, value: Typed) -> Any | None:
        """*value* as text, or ``None`` when it can never be a string (result ``NULL``)."""
        if value.type is S.STRING:
            return value.sql
        if value.type is S.DYNAMIC:
            return self.dialect.value_text(value.sql)
        return None

    def _integer(self, value: Typed) -> Any | None:
        if value.type is S.INTEGER:
            return value.sql
        if value.type is S.DYNAMIC:
            return self.dialect.value_integer(value.sql)
        if value.type is S.NULL:
            return None
        raise _type_error(f"expected an integer, got {value.type.value}")

    def _float(self, value: Typed) -> Any | None:
        if value.type in NUMERIC_TYPES:
            return sa.cast(value.sql, sa.Float)
        if value.type is S.DYNAMIC:
            return sa.cast(self.dialect.value_number(value.sql), sa.Float)
        if value.type is S.NULL:
            return None
        raise _type_error(f"expected a number, got {value.type.value}")

    def _array(self, value: Typed) -> Any | None:
        """*value* as a JSON array expression (``None`` for ``NULL``)."""
        if value.type is S.LIST:
            return value.sql
        if value.type is S.DYNAMIC:
            return sa.type_coerce(
                sa.case((self.dialect.value_kind(value.sql) == "array", value.sql)),
                self.dialect.json_type,
            )
        if value.type is S.NULL:
            return None
        raise _type_error(f"expected a list, got {value.type.value}")

    def to_text(self, value: Typed) -> Any | None:
        """``toString`` of *value* (``None``: always ``NULL``)."""
        d, t, v = self.dialect, value.type, value.sql
        if t is S.STRING:
            return v
        if t is S.INTEGER:
            return sa.cast(v, sa.Text)
        if t is S.FLOAT:
            return d.float_text(v)
        if t is S.BOOLEAN:
            return sa.case((v, sa.literal("true", sa.Text)), (sa.not_(v), "false"))
        if t is S.DYNAMIC:
            kind = d.value_kind(v)
            flag = d.value_bool(v)
            return sa.case(
                (kind == "string", d.value_text(v)),
                (kind == "number", d.json_number_text(v)),
                (kind == "boolean", sa.case((flag, sa.literal("true", sa.Text)), else_="false")),
            )
        return None

    # -- dispatch --------------------------------------------------------------------------

    def compile(self, expr: ir.Expr) -> Typed:
        """Compile one expression.

        A container result (``LIST``/``MAP``/``DYNAMIC``) is marked ``refs`` when one of the
        values compiled directly under it is an entity or is marked itself (``Typed.refs``).
        """
        method = _DISPATCH.get(type(expr))
        if method is None:
            raise CypherUnsupportedError(
                f"{type(expr).__name__} expressions are not supported.", reason="unsupported"
            )
        frame: list[Typed] = []
        self._frames.append(frame)
        try:
            shared = [n for n in _shared_operands(expr) if not _aggregates(n)]
            if shared:
                result = self._compile_sharing(method, expr, shared)
            else:
                result = method(self, expr)
        finally:
            self._frames.pop()
        if (
            not result.refs
            and result.type in _CONTAINER_TYPES
            and _embeds(expr)
            and any(_holds_entities(child) for child in frame)
        ):
            result = replace(result, refs=True)
        if self._frames:
            self._frames[-1].append(result)
        return result

    def _compile_sharing(
        self, method: Callable[[ExpressionCompiler, Any], Typed], expr: ir.Expr, shared: list
    ) -> Typed:
        """Compile *expr*, whose SQL may repeat the sub-expressions *shared* (evaluated
        whenever *expr* is, see :func:`_shared_operands`), evaluating each large one **once**.

        The SQL of a ``DYNAMIC`` ``+`` (and of comparisons, conversions, indexes, ``CASE x
        WHEN``...) repeats each operand several times (one per kind of value in its ``CASE``);
        a chain of them would grow multiplicatively (``x + 1 + 1 + 1 + 1`` was 275 MB of SQL).
        A large operand (more than :data:`_SHARE_ABOVE` SQL nodes) goes to a correlated one-row
        derived table and the expression reads it from there: ``(SELECT <expr over l.a0> FROM
        (SELECT <operand> AS a0 OFFSET 0) AS l)``. Correct with aggregates in the operand too
        (an aggregate of outer columns belongs to the outer query, as it would in place). Small
        operands, entities and values holding entities are used in place: the SQL of usual
        expressions does not change.
        """
        values = [self.compile(node) for node in shared]
        large = [
            i
            for i, v in enumerate(values)
            if v.type not in ENTITY_TYPES and not v.refs and v.element is None and _large(v.sql)
        ]
        derived = None
        if large:
            columns = [values[i].sql.label(f"a{n}") for n, i in enumerate(large)]
            # OFFSET 0 is the fence: without it Postgres pulls the derived table up and
            # SQLite flattens it (rule 14 of its flattener), copying the operand back into
            # every reference while planning (a planner stuck at 15 GB for ``x + 1 + ...``).
            operands = sa.select(*columns).correlate_except(None).offset(0)
            derived = operands.subquery(self.fresh("let"))
            for n, i in enumerate(large):
                values[i] = replace(values[i], sql=derived.c[f"a{n}"])
        placeholders: dict[str, Typed] = {}
        variables: dict[int, ir.Var] = {}
        for node, value in zip(shared, values, strict=True):
            name = f"\x00operand{next(self._names)}"  # never a Cypher variable (NUL)
            placeholders[name] = value
            variables[id(node)] = ir.Var(name)
            self._operands[name] = node
        with self.local(**placeholders):
            result = method(self, _substitute_operands(expr, variables))
        if derived is None:
            return result
        if result.type in ENTITY_TYPES:  # never: only values without entities are shared
            raise CypherUnsupportedError(
                "this expression is too large to compile; simplify it.", reason="limits"
            )
        reader = sa.select(result.sql).select_from(derived).correlate_except(None)
        sql = sa.type_coerce(reader.scalar_subquery(), sa_type(result.type, self.dialect))
        return replace(result, sql=sql)

    def _lit(self, expr: ir.Lit) -> Typed:
        static_type = literal_type(expr.value)
        if static_type is S.NULL:
            return self._null()
        return Typed(self.params.literal(expr.value, static_type), static_type)

    def _param(self, expr: ir.Param) -> Typed:
        static_type = self.params.type_of(expr.name)
        if static_type is S.NULL:
            return self._null()
        return Typed(self.params.cypher(expr.name), static_type)

    def _var(self, expr: ir.Var) -> Typed:
        local = self._locals.get(expr.name)
        if local is not None:
            return local
        return self.resolver.variable(expr)

    # -- property and element access -------------------------------------------------------

    def _prop(self, expr: ir.Prop) -> Typed:
        target = self.compile(expr.expr)
        key = property_key(expr.key)
        if target.type in (S.NODE, S.RELATIONSHIP):
            return self.resolver.property(target, key)
        if target.type in (S.MAP, S.DYNAMIC):
            check_no_refs(target, "property access")
            return json_property(self.dialect, target.sql, key)
        if target.type is S.NULL:
            return self._null()
        raise _type_error(f"property access on a {target.type.value}")

    def _key_text(self, key: Typed) -> Any | None:
        if key.type is S.NULL:
            return None
        if key.type not in (S.STRING, S.DYNAMIC):
            raise _type_error(f"a property key must be a string, got {key.type.value}")
        return self._text(key)

    def _dyn_prop(self, expr: ir.DynProp) -> Typed:
        target = self.compile(expr.expr)
        key_sql = self._key_text(self.compile(expr.key_expr))
        if key_sql is None or target.type is S.NULL:
            return self._null()
        if target.type in (S.NODE, S.RELATIONSHIP):
            return self.resolver.dynamic_property(target, Typed(key_sql, S.STRING))
        if target.type in (S.MAP, S.DYNAMIC):
            check_no_refs(target, "dynamic property access")
            return self._json(
                self.dialect.json_nullif(self.dialect.json_value(target.sql, key_sql))
            )
        raise _type_error(f"dynamic property access on a {target.type.value}")

    def _index(self, expr: ir.Index) -> Typed:
        d = self.dialect
        target = self.compile(expr.expr)
        index = self.compile(expr.index)
        if target.type is S.NULL or index.type is S.NULL:
            return self._null()
        if target.type in (S.NODE, S.RELATIONSHIP):
            key_sql = self._key_text(index)
            assert key_sql is not None
            return self.resolver.dynamic_property(target, Typed(key_sql, S.STRING))
        v = target.sql
        kind = d.value_kind(v)

        def by_position(position: Any) -> Any:
            return d.json_index(v, position)

        def by_key(key: Any) -> Any:
            return d.json_nullif(d.json_value(v, key))

        if index.type not in (S.INTEGER, S.STRING, S.DYNAMIC):
            raise _type_error(f"index of type {index.type.value}")
        if target.type in (S.MAP, S.DYNAMIC) and index.type is not S.INTEGER:
            check_no_refs(target, "key access")
        if target.type is S.LIST:
            if index.type is S.STRING:
                raise _type_error("a list index must be an integer")
            item = by_position(self._integer(index))
            if target.element is not None:  # an element of a list of entities: an entity
                return self.resolver.element_entity(target.element, item)
            return self._json(item)
        if target.type is S.MAP:
            if index.type is S.INTEGER:
                raise _type_error("a map key must be a string")
            return self._json(by_key(self._text(index)))
        if target.type is not S.DYNAMIC:
            raise _type_error(f"index access on a {target.type.value}")
        if index.type is S.INTEGER:
            return self._json(sa.case((kind == "array", by_position(index.sql))))
        if index.type is S.STRING:
            return self._json(sa.case((kind == "object", by_key(index.sql))))
        index_kind = d.value_kind(index.sql)
        return self._json(
            sa.case(
                (
                    sa.and_(kind == "array", index_kind == "number"),
                    by_position(d.value_integer(index.sql)),
                ),
                (
                    sa.and_(kind == "object", index_kind == "string"),
                    by_key(d.value_text(index.sql)),
                ),
            )
        )

    def _slice_of(self, target: Typed, start: Typed | None, end: Typed | None) -> Typed:
        d = self.dialect
        array = self._array(target)
        if array is None:
            return self._null()
        bounds = [self._integer(b) if b is not None else None for b in (start, end)]
        if any(b is not None and v is None for b, v in zip((start, end), bounds, strict=True)):
            return self._null()  # a null bound
        length = d.json_array_length(array)

        def normalized(bound: Any) -> Any:
            return sa.case((bound < 0, length + bound), else_=bound)

        low = normalized(bounds[0]) if bounds[0] is not None else self._const_int(0)
        high = normalized(bounds[1]) if bounds[1] is not None else length
        items, element, position = d.json_elements(array, self.fresh("slice"))
        rows = (
            sa.select()
            .select_from(items)
            .where(position >= low, position < high)
            .correlate_except(items)
        )
        sliced = d.json_agg_ordered(rows, element, position)
        present = [array.is_not(None), *(b.is_not(None) for b in bounds if b is not None)]
        result = self._json(sa.case((sa.and_(*present), sliced)), S.LIST)
        return replace(result, element=target.element)

    def _slice(self, expr: ir.Slice) -> Typed:
        target = self.compile(expr.expr)
        start = self.compile(expr.start) if expr.start is not None else None
        end = self.compile(expr.end) if expr.end is not None else None
        return self._slice_of(target, start, end)

    # -- operators -------------------------------------------------------------------------

    def _unary(self, expr: ir.Unary) -> Typed:
        value = self.compile(expr.expr)
        if expr.op == "NOT":
            return self._bool(sa.not_(self.boolean(value)))
        if value.type is S.NULL:
            return self._null()
        if value.type in NUMERIC_TYPES:
            return Typed(-value.sql if expr.op == "-" else value.sql, value.type)
        if value.type is not S.DYNAMIC:
            raise _type_error(f"unary {expr.op} on a {value.type.value}")
        d, v = self.dialect, value.sql
        if expr.op == "+":
            return self._json(sa.case((d.value_kind(v) == "number", v)))
        integer, number = d.value_integer(v), sa.cast(d.value_number(v), sa.Float)
        return self._json(
            sa.case(
                (integer.is_not(None), d.to_json_value(-integer, "integer")),
                (number.is_not(None), d.to_json_value(-number, "float")),
            )
        )

    def _binary(self, expr: ir.Binary) -> Typed:
        op = expr.op
        if op == "IN":
            label_test = self._label_in_labels(expr)
            if label_test is not None:
                return label_test
            return self._in(self.compile(expr.left), expr.right)
        left, right = self.compile(expr.left), self.compile(expr.right)
        if op in ("AND", "OR", "XOR"):
            a, b = self.boolean(left), self.boolean(right)
            if op == "AND":
                return self._bool(sa.and_(a, b))
            if op == "OR":
                return self._bool(sa.or_(a, b))
            return self._bool(sa.and_(sa.or_(a, b), sa.not_(sa.and_(a, b))))
        if op in ("STARTS WITH", "ENDS WITH", "CONTAINS", "=~"):
            return self._string_predicate(op, left, right)
        if op in ("+", "||"):
            return self._add(left, right, concat_only=op == "||")
        if op in _ARITHMETIC:
            return self._arithmetic(op, left, right)
        raise CypherUnsupportedError(f"operator {op} is not supported.", reason="unsupported")

    def _string_predicate(self, op: str, left: Typed, right: Typed) -> Typed:
        text, other = self._text(left), self._text(right)
        if text is None or other is None:
            return self._bool(self._null_bool())
        d = self.dialect
        if op == "STARTS WITH":
            return self._bool(d.str_starts_with(text, other))
        if op == "ENDS WITH":
            return self._bool(d.str_ends_with(text, other))
        if op == "CONTAINS":
            return self._bool(d.str_contains(text, other))
        return self._bool(d.regex_full_match(text, other))

    @staticmethod
    def _integer_op(op: str, a: Any, b: Any) -> Any:
        if op in ("/", "%"):
            b = _divisor(b)
        return a.op(op, return_type=sa.BigInteger)(b)

    @staticmethod
    def _float_op(op: str, a: Any, b: Any) -> Any:
        if op == "^":
            return sa.func.power(a, b, type_=sa.Float)
        if op == "%":  # remainder with the sign of the dividend, like Java
            quotient = a.op("/", return_type=sa.Float)(_divisor(b))
            return a - b * sa.func.trunc(quotient, type_=sa.Float)
        if op == "/":
            b = _divisor(b)
        return a.op(op, return_type=sa.Float)(b)

    def _numeric_parts(self, value: Typed) -> tuple[Any | None, Any | None]:
        """``(integer, float)`` views of a numeric operand (``None``: never that kind)."""
        if value.type is S.INTEGER:
            return value.sql, sa.cast(value.sql, sa.Float)
        if value.type is S.FLOAT:
            return None, value.sql
        if value.type is S.DYNAMIC:
            d = self.dialect
            return d.value_integer(value.sql), sa.cast(d.value_number(value.sql), sa.Float)
        raise _type_error(f"arithmetic on a {value.type.value}")

    def _arithmetic(self, op: str, left: Typed, right: Typed) -> Typed:
        if S.NULL in (left.type, right.type):
            return self._null()
        if left.type in NUMERIC_TYPES and right.type in NUMERIC_TYPES:
            if op != "^" and left.type is S.INTEGER and right.type is S.INTEGER:
                return Typed(self._integer_op(op, left.sql, right.sql), S.INTEGER)
            a, b = sa.cast(left.sql, sa.Float), sa.cast(right.sql, sa.Float)
            return Typed(self._float_op(op, a, b), S.FLOAT)
        return self._dynamic_arithmetic(op, left, right)

    def _dynamic_arithmetic(self, op: str, left: Typed, right: Typed) -> Typed:
        """Arithmetic with a ``DYNAMIC`` operand: ``DYNAMIC`` result, integers stay integers."""
        d = self.dialect
        (ia, fa), (ib, fb) = self._numeric_parts(left), self._numeric_parts(right)
        whens = []
        if op != "^" and ia is not None and ib is not None:
            both_integers = sa.and_(ia.is_not(None), ib.is_not(None))
            whens.append((both_integers, d.to_json_value(self._integer_op(op, ia, ib), "integer")))
        both_numbers = sa.and_(fa.is_not(None), fb.is_not(None))
        whens.append((both_numbers, d.to_json_value(self._float_op(op, fa, fb), "float")))
        return self._json(sa.case(*whens))

    def _concat_text(self, a: Any, b: Any) -> Any:
        return a.op("||", return_type=sa.Text)(b)

    def _add(self, left: Typed, right: Typed, *, concat_only: bool) -> Typed:
        d = self.dialect
        lt, rt = left.type, right.type
        if S.NULL in (lt, rt):
            return self._null()
        if S.DYNAMIC in (lt, rt):
            return self._dynamic_add(left, right)
        if lt in NUMERIC_TYPES and rt in NUMERIC_TYPES and not concat_only:
            return self._arithmetic("+", left, right)
        if lt is S.STRING and rt is S.STRING:
            return Typed(self._concat_text(left.sql, right.sql), S.STRING)
        if not concat_only and S.STRING in (lt, rt) and {lt, rt} - {S.STRING} <= NUMERIC_TYPES:
            a, b = self.to_text(left), self.to_text(right)
            return Typed(self._concat_text(a, b), S.STRING)
        if lt is S.LIST and rt is S.LIST:
            joined = self._json(d.json_concat(left.sql, right.sql), S.LIST)
            return self._with_element(joined, [left, right])
        if not concat_only and lt is S.LIST:
            joined = self._json(
                d.json_concat(left.sql, d.json_array([self.to_json(right)])), S.LIST
            )
            return self._with_element(joined, [left, right])
        if not concat_only and rt is S.LIST:
            joined = self._json(
                d.json_concat(d.json_array([self.to_json(left)]), right.sql), S.LIST
            )
            return self._with_element(joined, [left, right])
        op = "||" if concat_only else "+"
        raise _type_error(f"{lt.value} {op} {rt.value}")

    def _dynamic_add(self, left: Typed, right: Typed) -> Typed:
        """``+`` with a ``DYNAMIC`` operand: by the kinds of both values (4.4)."""
        d = self.dialect
        a, b = self.to_json(left), self.to_json(right)
        ka, kb = d.value_kind(a), d.value_kind(b)
        dyn_a, dyn_b = Typed(a, S.DYNAMIC), Typed(b, S.DYNAMIC)
        numbers = self._dynamic_arithmetic("+", dyn_a, dyn_b).sql
        text_a, text_b = d.value_text(a), d.value_text(b)
        number_a, number_b = d.json_number_text(a), d.json_number_text(b)
        return self._json(
            sa.case(
                (sa.and_(ka == "number", kb == "number"), numbers),
                (
                    sa.and_(ka == "string", kb == "string"),
                    d.to_json_value(self._concat_text(text_a, text_b), "string"),
                ),
                (
                    sa.and_(ka == "string", kb == "number"),
                    d.to_json_value(self._concat_text(text_a, number_b), "string"),
                ),
                (
                    sa.and_(ka == "number", kb == "string"),
                    d.to_json_value(self._concat_text(number_a, text_b), "string"),
                ),
                (sa.and_(ka == "array", kb == "array"), d.json_concat(a, b)),
                (sa.and_(ka == "array", b.is_not(None)), d.json_concat(a, d.json_array([b]))),
                (sa.and_(kb == "array", a.is_not(None)), d.json_concat(d.json_array([a]), b)),
            )
        )

    # -- comparisons -----------------------------------------------------------------------

    def compare(self, op: str, left: Typed, right: Typed) -> Any:
        """``left op right`` with Cypher semantics (4.1 rule 5); a SQL condition.

        Values of different types: ``=`` is ``false`` and ``<>`` is ``true`` when neither is
        ``null`` (checked against Neo4j in WP12: ``1 = 'a'`` is ``false``); the ordering
        comparisons give ``NULL``.
        """
        d = self.dialect
        left, right = self._settle(left), self._settle(right)
        lt, rt = left.type, right.type
        if S.NULL in (lt, rt):
            return self._null_bool()
        if lt in ENTITY_TYPES or rt in ENTITY_TYPES:
            return self._compare_entities(op, left, right)
        if lt is S.DYNAMIC and rt is S.DYNAMIC:
            return self._compare_dynamic(op, left.sql, right.sql)
        if S.DYNAMIC in (lt, rt):
            static = rt if lt is S.DYNAMIC else lt
            if static in (S.LIST, S.MAP):
                kind = "array" if static is S.LIST else "object"
                dynamic = left if lt is S.DYNAMIC else right
                if op not in ("=", "<>"):
                    raise CypherUnsupportedError(
                        "ordering comparisons of lists and maps are not supported yet.",
                        reason="phase_b",
                    )
                equal = d.json_equal(left.sql, right.sql)
                result = equal if op == "=" else sa.not_(equal)
                other = left if lt is not S.DYNAMIC else right
                return sa.case(
                    (d.value_kind(dynamic.sql) == kind, result),
                    *self._mismatch(op, dynamic, other),
                )
            family = S.FLOAT if static in NUMERIC_TYPES else static
            dynamic, other = (left, right) if lt is S.DYNAMIC else (right, left)
            if lt is S.DYNAMIC:
                left = self.from_json(left, family)
            else:
                right = self.from_json(right, family)
            result = self.compare(op, left, right)
            if op not in ("=", "<>") or family not in _KIND_OF_FAMILY:
                return result
            return sa.case(
                (d.value_kind(dynamic.sql) == _KIND_OF_FAMILY[family], result),
                *self._mismatch(op, dynamic, other),
            )
        return self._compare_static(op, left, right)

    def _settle(self, value: Typed) -> Typed:
        """A ``DYNAMIC`` value of a known scalar type (``Typed.known``) as that type: the same
        value (``NULL`` for a ``null``), compared without the ``CASE`` over every kind."""
        if value.type is S.DYNAMIC and value.known is not None:
            return self.from_json(value, value.known)
        return value

    def _present(self, value: Typed) -> Any:
        """SQL condition: *value* is not ``null`` (a JSON ``null`` included)."""
        if value.type in ENTITY_TYPES and value.identity:
            return value.identity[-1].is_not(None)
        if value.type is S.DYNAMIC:
            return self.dialect.value_kind(value.sql) != "null"  # NULL for SQL NULL
        return value.sql.is_not(None)

    def _mismatch(self, op: str, left: Typed, right: Typed) -> list[tuple[Any, Any]]:
        """The ``CASE`` branch of two values of different types: ``=`` is ``false`` and
        ``<>`` is ``true`` when neither is ``null``; no branch (``NULL``) for ``<``…"""
        if op not in ("=", "<>"):
            return []
        both = sa.and_(self._present(left), self._present(right))
        return [(both, sa.false() if op == "=" else sa.true())]

    def _mismatched(self, op: str, left: Typed, right: Typed) -> Any:
        """:meth:`_mismatch` as a whole condition (``NULL`` when it has no branch)."""
        branches = self._mismatch(op, left, right)
        return sa.case(*branches) if branches else self._null_bool()

    def _compare_static(self, op: str, left: Typed, right: Typed) -> Any:
        d = self.dialect
        lt, rt = left.type, right.type
        if lt in NUMERIC_TYPES and rt in NUMERIC_TYPES:
            return _COMPARE[op](left.sql, right.sql)
        if lt is not rt:
            return self._mismatched(op, left, right)
        if lt is S.STRING:
            if op in ("=", "<>"):
                return _COMPARE[op](left.sql, right.sql)
            return _COMPARE[op](d.text_cmp(left.sql), d.text_cmp(right.sql))
        if lt is S.BOOLEAN:
            return _COMPARE[op](left.sql, right.sql)
        if op not in ("=", "<>"):
            raise CypherUnsupportedError(
                "ordering comparisons of lists and maps are not supported yet.", reason="phase_b"
            )
        equal = d.json_equal(left.sql, right.sql)
        return equal if op == "=" else sa.not_(equal)

    def _compare_dynamic(self, op: str, a: Any, b: Any) -> Any:
        d = self.dialect
        ka, kb = d.value_kind(a), d.value_kind(b)
        compare = _COMPARE[op]
        by_kind = {
            "string": compare(d.text_cmp(d.value_text(a)), d.text_cmp(d.value_text(b))),
            "number": compare(d.value_number(a), d.value_number(b)),
            "boolean": compare(d.value_bool(a), d.value_bool(b)),
        }
        others = None
        if op in ("=", "<>"):
            equal = d.json_equal(a, b)
            others = sa.case((ka.in_(("array", "object")), equal if op == "=" else sa.not_(equal)))
        # ``CASE kind WHEN 'string' ...``: the kind of *a* written once, not once per branch
        # (WP14: on SQLite the kind is itself a CASE; the same value).
        same_kind = sa.case(by_kind, value=ka, else_=others)
        mismatch = self._mismatch(op, Typed(a, S.DYNAMIC), Typed(b, S.DYNAMIC))
        return sa.case((ka == kb, same_kind), *mismatch)

    def _compare_entities(self, op: str, left: Typed, right: Typed) -> Any:
        if op not in ("=", "<>"):
            return self._null_bool()
        if left.type is right.type and len(left.identity) == len(right.identity) > 0:
            equal = sa.and_(*(a == b for a, b in zip(left.identity, right.identity, strict=True)))
        elif S.DYNAMIC in (left.type, right.type) or left.type is right.type:
            equal = self.dialect.json_equal(self.to_json(left), self.to_json(right))
        else:
            return self._mismatched(op, left, right)
        return equal if op == "=" else sa.not_(equal)

    def _compare_chain(self, expr: ir.Compare) -> Typed:
        operands = [self.compile(o) for o in expr.operands]
        pieces = [self.compare(op, operands[i], operands[i + 1]) for i, op in enumerate(expr.ops)]
        return self._bool(pieces[0] if len(pieces) == 1 else sa.and_(*pieces))

    def _label_in_labels(self, expr: ir.Binary) -> Typed | None:
        """``'Label' IN labels(n)`` (a string literal, a node) is the label test ``n:Label``.

        The same value: a node's labels are a list of strings without nulls, so the test is
        ``true``/``false`` for a node and ``null`` for a null node, as ``label_test`` gives.
        The navigation methods write it in ``CASE WHEN 'Document' IN labels(m) ...`` chains
        that repeated ``labels(m)`` once per label (WP14). Only a literal: the SQL never
        depends on the value of a parameter (D21). ``None``: not this form.
        """
        left, right = expr.left, expr.right
        while isinstance(left, ir.Var) and left.name in self._operands:
            left = self._operands[left.name]  # a shared operand (_compile_sharing)
        if not (
            isinstance(left, ir.Lit)
            and isinstance(left.value, str)
            and isinstance(right, ir.Func)
            and right.name == "labels"
            and len(right.args) == 1
            and isinstance(right.args[0], ir.Var)  # compiling a variable has no side effect
        ):
            return None
        target = self.compile(right.args[0])
        if target.type is not S.NODE:
            return None
        return self.resolver.label_test(target, ir.LabelName(left.value))

    def _in(self, left: Typed, right_expr: ir.Expr) -> Typed:
        left = self._settle(left)
        if isinstance(right_expr, ir.ListLit):
            items = [self.compile(i) for i in right_expr.items]
            if not items:
                return self._bool(sa.false())
            family = _family(left.type)
            if family is not None and all(_family(i.type) in (family, "null") for i in items):
                return self._bool(left.sql.in_([i.sql for i in items]))
            return self._bool(sa.or_(*(self.compare("=", left, i) for i in items)))
        if (
            isinstance(right_expr, ir.Param)
            and self.params.type_of(right_expr.name) is S.LIST
            and left.type in SCALAR_TYPES
        ):
            return self._bool(left.sql.in_(self.params.cypher(right_expr.name, searched=left.type)))
        right = self.compile(right_expr)
        array = self._array(right)
        if array is None:
            return self._bool(self._null_bool())
        if left.type is S.NULL:
            return self._bool(
                sa.case(
                    (self.dialect.json_array_length(array) > 0, self._null_bool()),
                    else_=sa.false(),
                )
            )
        items, element, _ = self.dialect.json_elements(array, self.fresh("in"))
        equal = self.compare("=", left, Typed(element, S.DYNAMIC))
        return self._bool(self._any_of(array, items, equal))

    def _exists(self, items: Any, condition: Any) -> Any:
        return sa.exists(
            sa.select(sa.literal(1)).select_from(items).where(condition).correlate_except(items)
        )

    def _any_of(self, array: Any, items: Any, condition: Any) -> Any:
        """Cypher ``any``: true if one is true, else null if one is null, else false."""
        return sa.case(
            (array.is_(None), self._null_bool()),
            (self._exists(items, condition), sa.true()),
            (self._exists(items, condition.is_(None)), self._null_bool()),
            else_=sa.false(),
        )

    def _is_null(self, expr: ir.IsNull) -> Typed:
        value = self.compile(expr.expr)
        if value.type is S.NULL:
            return self._bool(sa.false() if expr.negated else sa.true())
        column = value.identity[-1] if value.identity else value.sql
        return self._bool(column.is_not(None) if expr.negated else column.is_(None))

    def _null_check(self, value: Typed) -> Any:
        column = value.identity[-1] if value.identity else value.sql
        return column.is_(None)

    def _type_test(self, expr: ir.TypeTest) -> Typed:
        d = self.dialect
        target = TYPE_TEST_TYPES.get(expr.type_name)
        if target is None:
            raise CypherUnsupportedError(f"IS :: {expr.type_name}", reason="phase_b")
        value = self.compile(expr.expr)
        if value.type is S.NULL:
            matches: Any = sa.true()
        elif target is S.NULL:
            matches = self._null_check(value)
        elif value.type is S.DYNAMIC:
            if target not in (S.STRING, S.INTEGER, S.FLOAT, S.BOOLEAN, S.LIST):
                check_no_refs(value, f"IS :: {expr.type_name}")
            v, kind = value.sql, d.value_kind(value.sql)
            checks = {
                S.STRING: kind == "string",
                S.INTEGER: d.value_integer(v).is_not(None),
                S.FLOAT: sa.and_(kind == "number", d.value_integer(v).is_(None)),
                S.BOOLEAN: kind == "boolean",
                S.MAP: kind == "object",
            }
            check = checks.get(target, sa.false())
            matches = sa.or_(v.is_(None), check)
        elif value.type is target:
            matches = sa.true()
        else:
            matches = self._null_check(value)
        return self._bool(sa.not_(matches) if expr.negated else matches)

    def _label_test(self, expr: ir.LabelTest) -> Typed:
        value = self.compile(expr.expr)
        if value.type is S.NULL:
            return self._bool(self._null_bool())
        return self.resolver.label_test(value, expr.label_expr)

    # -- CASE, lists, maps -----------------------------------------------------------------

    def _case(self, expr: ir.Case) -> Typed:
        if expr.subject is not None:
            subject = self.compile(expr.subject)
            conditions = [self.compare("=", subject, self.compile(w)) for w, _ in expr.whens]
        else:
            conditions = [self.condition(w) for w, _ in expr.whens]
        results = [self.compile(r) for _, r in expr.whens]
        default = self.compile(expr.default) if expr.default is not None else None
        branches = results + ([default] if default is not None else [])
        result_type = unify(b.type for b in branches)
        if result_type in ENTITY_TYPES:
            result_type = S.DYNAMIC
        if result_type in JSON_TYPES:
            values = [self.to_json(b) for b in branches]
        else:
            values = [b.sql for b in branches]
        whens = list(zip(conditions, values[: len(results)], strict=True))
        else_ = values[-1] if default is not None else None
        return self._coerce(sa.case(*whens, else_=else_), result_type)

    def _list(self, expr: ir.ListLit) -> Typed:
        values = [self.compile(i) for i in expr.items]
        items = [self.to_json(v) for v in values]
        return self._with_element(self._json(self.dialect.json_array(items), S.LIST), values)

    def _template(self, value: Typed) -> Any:
        """What the elements of a list remember of *value* (an entity, or a list of
        entities: ``Typed.element``); ``None`` when *value* is something else."""
        if value.type in (S.NODE, S.RELATIONSHIP):
            return self.resolver.element_template(value)
        if value.type is S.LIST:
            return value.element
        return None

    def _with_element(self, listed: Typed, parts: Sequence[Typed]) -> Typed:
        """*listed* (a list built from *parts*: its items, or the operands of ``+``) with the
        template of its elements when every part is an entity or a list of entities of a
        known template (a ``null`` item is a ``null`` element)."""
        present = [p for p in parts if p.type is not S.NULL]
        if not present:
            return listed
        templates = [self._template(p) for p in present]
        if any(t is None for t in templates):  # a part that is not an entity (or list of)
            return listed
        element = self.resolver.merge_elements(templates)
        return replace(listed, element=element) if element is not None else listed

    def _element_variable(self, source: Typed, expr: Any, element: Any) -> Typed:
        """The value of the variable of a list comprehension, list predicate or ``reduce``
        over *source*: an entity when the elements are (``Typed.element``), else ``DYNAMIC``.

        ``x IN [v]`` with a node or relationship variable ``v`` (the guard's
        ``all(__scope_x IN [r] WHERE ...)``): ``x`` is ``v`` itself, so its properties are
        read as those of ``v`` (one element: the same value).
        """
        original = expr.source
        while isinstance(original, ir.Var) and original.name in self._operands:
            original = self._operands[original.name]  # a shared operand (_compile_sharing)
        items = getattr(original, "items", None)
        if isinstance(original, ir.ListLit) and len(items) == 1 and isinstance(items[0], ir.Var):
            only = self.compile(items[0])
            if only.type in (S.NODE, S.RELATIONSHIP) and only.entity is not None:
                return only
        if source.element is not None:
            return self.resolver.element_entity(source.element, element)
        return Typed(element, S.DYNAMIC, refs=source.refs, known=source.items)

    def _map(self, expr: ir.MapLit) -> Typed:
        pairs = [(property_key(k), self.to_json(self.compile(v))) for k, v in expr.items]
        return self._json(self.dialect.json_object(pairs), S.MAP)

    def _map_projection(self, expr: ir.MapProjection) -> Typed:
        d = self.dialect
        target = self.compile(expr.var)
        if target.type is S.NULL:
            return self._null()
        if target.type not in (S.NODE, S.RELATIONSHIP, S.MAP, S.DYNAMIC):
            raise _type_error(f"map projection of a {target.type.value}")
        check_no_refs(target, "map projection")
        values = [(property_key(k), self.compile(e)) for k, e in expr.elements]
        pairs = [(k, self.to_json(v)) for k, v in values]
        if expr.all_props:
            if target.type in (S.NODE, S.RELATIONSHIP):
                result = self.resolver.entity_function("properties", [target]).sql
            else:
                result = self.from_json(target, S.MAP).sql
            for key, value in pairs:
                result = d.json_set_key(result, key, value)
        else:
            result = d.json_object(pairs)
        projected = self._json(sa.case((sa.not_(self._null_check(target)), result)), S.MAP)
        # The entity projected is not in the map; its values (``{.k, friend: m}``) may be.
        return replace(projected, refs=any(_holds_entities(v) for _, v in values))

    def _list_comprehension(self, expr: ir.ListComp) -> Typed:
        d = self.dialect
        source = self.compile(expr.source)
        array = self._array(source)
        if array is None:
            return self._null()
        items, element, position = d.json_elements(array, self.fresh("comp"))
        variable = self._element_variable(source, expr, element)
        template = source.element
        refs = _holds_entities(source)
        with self.local(**{expr.var: variable}):
            where = self.condition(expr.where) if expr.where is not None else None
            if expr.project is not None:
                projected = self.compile(expr.project)
                template = self._template(projected) if projected.type in ENTITY_TYPES else None
                refs = _holds_entities(projected)
                value = self.to_json(projected)
            else:
                value = element
        rows = sa.select().select_from(items).correlate_except(items)
        if where is not None:
            rows = rows.where(where)
        listed = d.json_agg_ordered(rows, value, position)
        result = self._json(sa.case((array.is_not(None), listed)), S.LIST)
        return replace(result, element=template, refs=refs)

    def _list_predicate(self, expr: ir.ListPredicate) -> Typed:
        source = self.compile(expr.source)
        array = self._array(source)
        if array is None:
            return self._bool(self._null_bool())
        items, element, _ = self.dialect.json_elements(array, self.fresh("pred"))
        with self.local(**{expr.var: self._element_variable(source, expr, element)}):
            condition = self.condition(expr.where)
        null, true, false = self._null_bool(), sa.true(), sa.false()
        unknown = self._exists(items, condition.is_(None))
        if expr.kind == "any":
            return self._bool(self._any_of(array, items, condition))
        if expr.kind == "all":
            found = self._exists(items, sa.not_(condition))
            result = sa.case((array.is_(None), null), (found, false), (unknown, null), else_=true)
            return self._bool(result)
        if expr.kind == "none":
            found = self._exists(items, condition)
            result = sa.case((array.is_(None), null), (found, false), (unknown, null), else_=true)
            return self._bool(result)
        matches = (
            sa.select(sa.func.count())
            .select_from(items)
            .where(condition)
            .correlate_except(items)
            .scalar_subquery()
        )
        result = sa.case(
            (array.is_(None), null),
            (matches > 1, false),
            (unknown, null),
            else_=matches == 1,
        )
        return self._bool(result)

    def _reduce(self, expr: ir.Reduce) -> Typed:
        d = self.dialect
        if not d.meets_sqlite_version(MIN_SQLITE_REDUCE_VERSION):
            version = ".".join(map(str, MIN_SQLITE_REDUCE_VERSION))
            raise CypherUnsupportedError(
                f"reduce() needs SQLite {version} or newer (older versions overflow their "
                "parser stack on the nested statement); use a list comprehension, sum() or "
                "collect() instead.",
                reason="unsupported",
            )
        source = self.compile(expr.source)
        array = self._array(source)
        if array is None:
            return self._null()
        initial_value = self.compile(expr.init)
        initial = self.to_json(initial_value)
        start = sa.select(self._const_int(0).label("n"), initial.label("acc"))
        steps = start.correlate_except(None).cte(self.fresh("reduce"), recursive=True, nesting=True)
        items, element, position = d.json_elements(array, self.fresh("reduce_el"))
        refs = source.refs or _holds_entities(initial_value)
        bindings = {
            expr.acc: Typed(steps.c.acc, S.DYNAMIC, refs=refs),
            expr.var: self._element_variable(source, expr, element),
        }
        with self.local(**bindings):
            step = self.to_json(self.compile(expr.expr))
        following = (
            sa.select(steps.c.n + 1, step)
            .select_from(steps.join(items, position == steps.c.n))
            .correlate_except(steps, items)
        )
        steps = steps.union_all(following)
        last = sa.select(steps.c.acc).order_by(steps.c.n.desc()).limit(1).scalar_subquery()
        return self._json(sa.case((array.is_not(None), last)))

    # -- functions -------------------------------------------------------------------------

    def _function(self, expr: ir.Func) -> Typed:
        spec = lookup(expr.name, len(expr.args), distinct=expr.distinct)
        if spec.postgres_only and not self.dialect.supports_postgres_only_cypher:
            raise CypherUnsupportedError(f"{expr.name}() needs Postgres.", reason="unsupported")
        if spec.min_sqlite is not None and not self.dialect.meets_sqlite_version(spec.min_sqlite):
            version = ".".join(map(str, spec.min_sqlite))
            raise CypherUnsupportedError(
                f"{expr.name}() needs SQLite {version} or newer.", reason="unsupported"
            )
        args = [self.compile(a) for a in expr.args]
        for position, arg in enumerate(args):
            if not spec.accepts(position, arg.type):
                if arg.type in RUNTIME_TYPE_ERRORS.get(expr.name, frozenset()):
                    return self._null()  # an error only when evaluated (rule 8)
                raise _type_error(f"{expr.name}() does not accept a {arg.type.value}")
        if expr.name in ("min", "max", "keys", "properties"):  # a node is not a map / orderable
            check_no_refs(args[0], f"{expr.name}()")
        result = FUNCTION_COMPILERS[expr.name](self, args, expr)
        if result.type in ENTITY_TYPES and (spec.entity or result.entity is not None):
            return result
        coerced = self._coerce(result.sql, result.type)
        return replace(coerced, refs=result.refs, element=result.element, items=result.items)

    def _count_star(self, expr: ir.CountStar) -> Typed:
        return Typed(sa.func.count(), S.INTEGER)

    def _subquery(self, expr: ir.Expr) -> Typed:
        return self.resolver.subquery(expr, self)


#: An operand with more SQL nodes than this is evaluated once (``_compile_sharing``).
_SHARE_ABOVE = 120

#: ``Binary`` operators whose SQL may repeat their operands (``AND``/``OR`` never do and
#: are lazy; the right side of ``IN`` is compiled by ``_in`` itself: lists and parameters).
_REPEATING_BINARY = frozenset(
    {"XOR", "+", "-", "*", "/", "%", "^", "||", "STARTS WITH", "ENDS WITH", "CONTAINS", "=~"}
)

#: Expressions whose sub-expressions are evaluated in another scope (``_substitute`` does
#: not look into them).
_SCOPES = (
    ir.ListComp,
    ir.ListPredicate,
    ir.Reduce,
    ir.ExistsSub,
    ir.CountSub,
    ir.CollectSub,
    ir.PatternComp,
)


def _shared_operands(expr: ir.Expr) -> list[ir.Expr]:
    """The sub-expressions of *expr* that its SQL may repeat and that are evaluated whenever
    *expr* is, in its scope (never the lazy ones: ``AND``/``OR``, ``coalesce`` arguments,
    ``CASE`` branches; never under an aggregate, which must see its argument row by row).

    For a ``CASE x WHEN > 1 ...`` (the extended forms, which the binder turns into the generic
    form with the *same* subject object in each condition) they are the outermost nodes of
    the first condition that another condition holds too (by identity)."""
    if isinstance(expr, ir.Binary):
        if expr.op in _REPEATING_BINARY:
            return _distinct_nodes([expr.left, expr.right])
        return [expr.left] if expr.op == "IN" else []
    if isinstance(expr, ir.Compare):
        return _distinct_nodes(list(expr.operands))
    if isinstance(expr, ir.Unary):
        return [expr.expr] if expr.op != "NOT" else []
    if isinstance(expr, ir.TypeTest):
        return [expr.expr]
    if isinstance(expr, ir.Prop):
        return [expr.expr]
    if isinstance(expr, ir.DynProp):
        return _distinct_nodes([expr.expr, expr.key_expr])
    if isinstance(expr, ir.Index):
        return _distinct_nodes([expr.expr, expr.index])
    if isinstance(expr, ir.Slice):
        return _distinct_nodes([e for e in (expr.expr, expr.start, expr.end) if e is not None])
    if isinstance(expr, ir.Func):
        if expr.name in ir.AGGREGATE_FUNCTIONS or expr.name == "coalesce":
            return []
        return _distinct_nodes(list(expr.args))
    if isinstance(expr, ir.ListComp | ir.ListPredicate):
        return [expr.source]  # the body is another scope: never shared
    if isinstance(expr, ir.Reduce):
        return _distinct_nodes([expr.init, expr.source])
    if isinstance(expr, ir.Case):
        if expr.subject is not None:
            return [expr.subject]
        if len(expr.whens) < 2:
            return []
        later = {id(n) for condition, _ in expr.whens[1:] for n in _same_scope(condition)}
        found: list[ir.Expr] = []
        stack: list[Any] = [expr.whens[0][0]]
        seen: set[int] = set()
        while stack:  # pre-order: the outermost shared nodes
            node = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            if id(node) in later and isinstance(node, ir.Expr):
                found.append(node)
            elif not isinstance(node, _SCOPES):
                stack.extend(reversed(list(ir.children(node))))
        return _distinct_nodes(found)
    return []


def _aggregates(node: Any) -> bool:
    """Whether *node* holds an aggregate of its own query level (not one of a subquery).

    Such an operand is never shared: in the derived table, an aggregate with no column in its
    argument (``count(*)``, ``sum(1)``, ``collect($p)``) would belong to that one-row
    ``SELECT`` and count its row, not the rows of the query."""
    stack, seen = [node], set()
    while stack:  # ``seen``: the IR is a DAG (the extended CASE repeats its subject object)
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, ir.CountStar) or (
            isinstance(current, ir.Func) and current.name in ir.AGGREGATE_FUNCTIONS
        ):
            return True
        if not isinstance(current, ir.ExistsSub | ir.CountSub | ir.CollectSub | ir.PatternComp):
            stack.extend(ir.children(current))
    return False


def _distinct_nodes(nodes: list[ir.Expr]) -> list[ir.Expr]:
    """*nodes* without repeated objects (``x + x`` shares one operand)."""
    unique: dict[int, ir.Expr] = {}
    for node in nodes:
        unique.setdefault(id(node), node)
    return list(unique.values())


def _same_scope(node: Any) -> Iterator[Any]:
    """*node* and the IR nodes below it evaluated in its scope (pre-order, each object
    once: the IR is a DAG)."""
    stack, seen = [node], set()
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        if not isinstance(current, _SCOPES):
            stack.extend(reversed(list(ir.children(current))))


def _substitute_operands(expr: ir.Expr, variables: dict[int, ir.Var]) -> ir.Expr:
    """*expr* with its shared operands replaced (:func:`_substitute`); of a comprehension
    or ``reduce`` only the operands evaluated outside its body (``source``, ``init``)."""
    if isinstance(expr, _SCOPES):
        changes = {
            name: variables[id(getattr(expr, name))]
            for name in ("source", "init")
            if hasattr(expr, name) and id(getattr(expr, name)) in variables
        }
        return dataclasses.replace(expr, **changes)
    return _substitute(expr, variables)


def _substitute(node: Any, variables: dict[int, ir.Var]) -> Any:
    """*node* with each sub-expression whose ``id`` is in *variables* replaced by its
    variable, in the scope of *node* only (identity, not equality: the same object)."""
    if id(node) in variables:
        return variables[id(node)]
    if isinstance(node, _SCOPES):
        return node
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        changes = {}
        for f in dataclasses.fields(node):
            if f.name == "type":
                continue
            value = getattr(node, f.name)
            new = _substitute(value, variables)
            if new is not value:
                changes[f.name] = new
        return dataclasses.replace(node, **changes) if changes else node
    if isinstance(node, tuple):
        items = tuple(_substitute(v, variables) for v in node)
        return items if any(a is not b for a, b in zip(items, node, strict=True)) else node
    return node


def _large(sql: Any) -> bool:
    """Whether the SQL expression *sql* has more than :data:`_SHARE_ABOVE` nodes (counted up
    to that bound: a shared sub-tree counts every time it appears, as in the SQL text)."""
    nodes = sa.sql.visitors.iterate(sql)
    return sum(1 for _ in itertools.islice(nodes, _SHARE_ABOVE + 1)) > _SHARE_ABOVE


def _embeds(expr: ir.Expr) -> bool:
    """Whether the result of *expr* may hold the entities compiled directly under it (a map
    projection marks itself: ``_map_projection``; a variable has the mark of its binding)."""
    if isinstance(expr, ir.Func):
        return expr.name in _EMBEDDING_FUNCTIONS
    return isinstance(expr, _EMBEDDING)


def _family(static_type: StaticType) -> str | None:
    """Group of scalar types that compare natively (``IN (...)``); ``None``: not scalar."""
    if static_type in NUMERIC_TYPES:
        return "number"
    if static_type is S.STRING:
        return "string"
    if static_type is S.BOOLEAN:
        return "boolean"
    if static_type is S.NULL:
        return "null"
    return None


_DISPATCH: dict[type, Callable[[ExpressionCompiler, Any], Typed]] = {
    ir.Lit: ExpressionCompiler._lit,
    ir.Param: ExpressionCompiler._param,
    ir.Var: ExpressionCompiler._var,
    ir.Prop: ExpressionCompiler._prop,
    ir.DynProp: ExpressionCompiler._dyn_prop,
    ir.Index: ExpressionCompiler._index,
    ir.Slice: ExpressionCompiler._slice,
    ir.Unary: ExpressionCompiler._unary,
    ir.Binary: ExpressionCompiler._binary,
    ir.Compare: ExpressionCompiler._compare_chain,
    ir.IsNull: ExpressionCompiler._is_null,
    ir.TypeTest: ExpressionCompiler._type_test,
    ir.LabelTest: ExpressionCompiler._label_test,
    ir.Case: ExpressionCompiler._case,
    ir.ListLit: ExpressionCompiler._list,
    ir.MapLit: ExpressionCompiler._map,
    ir.MapProjection: ExpressionCompiler._map_projection,
    ir.Func: ExpressionCompiler._function,
    ir.CountStar: ExpressionCompiler._count_star,
    ir.ListComp: ExpressionCompiler._list_comprehension,
    ir.ListPredicate: ExpressionCompiler._list_predicate,
    ir.Reduce: ExpressionCompiler._reduce,
    ir.ExistsSub: ExpressionCompiler._subquery,
    ir.CountSub: ExpressionCompiler._subquery,
    ir.CollectSub: ExpressionCompiler._subquery,
    ir.PatternComp: ExpressionCompiler._subquery,
}


# --------------------------------------------------------------------------------------------
# Function compilers (one per entry of functions.FUNCTIONS)
# --------------------------------------------------------------------------------------------

Args = Sequence[Typed]
FunctionCompiler = Callable[[ExpressionCompiler, Args, ir.Func], Typed]


def _null_of(static_type: StaticType) -> Typed:
    return Typed(sa.null(), static_type)


def _entity(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    spec = FUNCTIONS[call.name]
    if args[0].type is S.NULL:
        return _null_of(spec.result_type([a.type for a in args]))
    return cx.resolver.entity_function(call.name, args)


def _keys_or_properties(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    value = args[0]
    if value.type is S.NULL:
        return _null_of(S.LIST if call.name == "keys" else S.MAP)
    if value.type in (S.NODE, S.RELATIONSHIP):
        return cx.resolver.entity_function(call.name, args)
    mapping = cx.from_json(value, S.MAP).sql
    if call.name == "properties":
        return Typed(mapping, S.MAP)
    keys = cx.dialect.json_keys(mapping)
    return Typed(sa.case((mapping.is_not(None), keys)), S.LIST, items=S.STRING)


# -- aggregates ------------------------------------------------------------------------------


def _count(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    value = args[0]
    if value.type in ENTITY_TYPES:
        if call.distinct and len(value.identity) != 1:
            column = cx.dialect.json_embed(cx.to_json(value))
        else:
            column = value.identity[-1] if value.identity else value.sql
    elif value.type in JSON_TYPES and call.distinct:
        column = cx.dialect.json_embed(value.sql)
    else:
        column = value.sql
    argument = sa.distinct(column) if call.distinct else column
    return Typed(sa.func.count(argument), S.INTEGER)


def _distinct(value: Any, call: ir.Func) -> Any:
    return sa.distinct(value) if call.distinct else value


def _sum(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    d, value = cx.dialect, args[0]
    if value.type is S.NULL:
        return Typed(cx._const_int(0), S.INTEGER)
    if value.type is S.INTEGER:
        total = sa.cast(sa.func.sum(_distinct(value.sql, call)), sa.BigInteger)
        return Typed(sa.func.coalesce(total, cx._const_int(0)), S.INTEGER)
    if value.type is S.FLOAT:
        total = sa.func.sum(_distinct(value.sql, call), type_=sa.Float)
        return Typed(sa.func.coalesce(total, sa.literal(0.0, sa.Float)), S.FLOAT)
    v = value.sql
    integer, number = d.value_integer(v), sa.cast(d.value_number(v), sa.Float)
    integer_total = sa.cast(sa.func.sum(_distinct(integer, call)), sa.BigInteger)
    all_integers = sa.func.count(number) == sa.func.count(integer)
    result = sa.case(
        (
            all_integers,
            d.to_json_value(sa.func.coalesce(integer_total, cx._const_int(0)), "integer"),
        ),
        else_=d.to_json_value(sa.func.sum(_distinct(number, call), type_=sa.Float), "float"),
    )
    return cx._json(result)


def _avg(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    number = cx._float(args[0])
    if number is None:
        return _null_of(S.FLOAT)
    return Typed(sa.cast(sa.func.avg(_distinct(number, call)), sa.Float), S.FLOAT)


def _min_max(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    d, value = cx.dialect, args[0]
    aggregate = sa.func.min if call.name == "min" else sa.func.max
    t, v = value.type, value.sql
    if t is S.NULL:
        return _null_of(S.NULL)
    if t is S.STRING:
        return Typed(aggregate(_distinct(d.text_cmp(v), call), type_=sa.Text), S.STRING)
    if t in NUMERIC_TYPES:
        return Typed(aggregate(_distinct(v, call)), t)
    if t is S.BOOLEAN:
        as_int = aggregate(_distinct(sa.cast(v, sa.Integer), call))
        return Typed(sa.cast(as_int, sa.Boolean), S.BOOLEAN)
    # DYNAMIC: the smallest (largest) type of the global ordering, then the value (4.7).
    rank = d.kind_rank(v)
    best = sa.func.min(rank) if call.name == "min" else sa.func.max(rank)
    integer, number = d.value_integer(v), sa.cast(d.value_number(v), sa.Float)
    boolean = sa.cast(d.value_bool(v), sa.Integer)
    best_number = sa.case(
        (
            sa.func.count(number) == sa.func.count(integer),
            d.to_json_value(aggregate(_distinct(integer, call)), "integer"),
        ),
        else_=d.to_json_value(aggregate(_distinct(number, call)), "float"),
    )
    result = sa.case(
        (best == 7, best_number),
        (
            best == 6,
            d.to_json_value(sa.cast(aggregate(_distinct(boolean, call)), sa.Boolean), "boolean"),
        ),
        (
            best == 5,
            d.to_json_value(aggregate(_distinct(d.text_cmp(d.value_text(v)), call)), "string"),
        ),
    )
    return cx._json(result)


def _collect(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    """``collect(x)``: in the order of the input rows when the previous layer has one (4.3.2;
    rejected with ``reason="unsupported"`` by the dialect on SQLite < 3.44, D13)."""
    value = cx.to_json(args[0])
    aggregate = cx.dialect.json_agg(value, distinct=call.distinct, order_by=cx.aggregate_order)
    element = None
    if args[0].type in (S.NODE, S.RELATIONSHIP) and args[0].entity is not None:
        element = cx.resolver.element_template(args[0])
    return Typed(aggregate, S.LIST, refs=_holds_entities(args[0]), element=element)


# -- scalars ---------------------------------------------------------------------------------


def _coalesce(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    present = [a for a in args if a.type is not S.NULL]
    result_type = FUNCTIONS["coalesce"].result_type([a.type for a in args])
    if not present:
        return _null_of(S.NULL)
    if len(present) == 1 and result_type is present[0].type:
        return present[0]
    if result_type in JSON_TYPES:
        return Typed(sa.func.coalesce(*(cx.to_json(a) for a in present)), result_type)
    return Typed(sa.func.coalesce(*(a.sql for a in present)), result_type)


def _size(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    d, value = cx.dialect, args[0]
    if value.type is S.NULL:
        return _null_of(S.INTEGER)
    if value.type is S.STRING:
        return Typed(sa.func.length(value.sql), S.INTEGER)
    if value.type is S.LIST:
        return Typed(d.json_array_length(value.sql), S.INTEGER)
    kind = d.value_kind(value.sql)
    return Typed(
        sa.case(
            (kind == "string", sa.func.length(d.value_text(value.sql))),
            (kind == "array", d.json_array_length(value.sql)),
        ),
        S.INTEGER,
    )


def _head_last(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    array = cx._array(args[0])
    if array is None:
        return _null_of(S.DYNAMIC)
    position = cx._const_int(0 if call.name == "head" else -1)
    item = cx.dialect.json_index(array, position)
    if args[0].type is S.LIST and args[0].element is not None:  # a list of entities
        return cx.resolver.element_entity(args[0].element, item)
    return Typed(item, S.DYNAMIC)


def _tail(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    return cx._slice_of(args[0], Typed(cx._const_int(1), S.INTEGER), None)


def _is_empty(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    d, value = cx.dialect, args[0]
    t, v = value.type, value.sql
    if t is S.NULL:
        return _null_of(S.BOOLEAN)
    empty_map = d.json_equal(v, d.json_object([]))
    if t is S.STRING:
        return Typed(sa.func.length(v) == 0, S.BOOLEAN)
    if t is S.LIST:
        return Typed(d.json_array_length(v) == 0, S.BOOLEAN)
    if t is S.MAP:
        return Typed(empty_map, S.BOOLEAN)
    kind = d.value_kind(v)
    return Typed(
        sa.case(
            (kind == "string", sa.func.length(d.value_text(v)) == 0),
            (kind == "array", d.json_array_length(v) == 0),
            (kind == "object", empty_map),
        ),
        S.BOOLEAN,
    )


def _range(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    d = cx.dialect
    bounds = [cx._integer(a) for a in args]
    if any(b is None for b in bounds):
        return _null_of(S.LIST)
    start, end = bounds[0], bounds[1]
    step = bounds[2] if len(bounds) == 3 else cx._const_int(1)
    zero = cx._const_int(0)

    def within(value: Any) -> Any:
        return sa.or_(sa.and_(step > zero, value <= end), sa.and_(step < zero, value >= end))

    first = sa.select(start.label("v"), cx._const_int(0).label("i")).where(within(start))
    steps = first.correlate_except(None).cte(cx.fresh("range"), recursive=True, nesting=True)
    following = steps.c.v + step
    steps = steps.union_all(
        sa.select(following, steps.c.i + 1).where(within(following)).correlate_except(steps)
    )
    listed = d.json_agg_ordered(
        sa.select().select_from(steps), d.to_json_value(steps.c.v, "integer"), steps.c.i
    )
    present = sa.and_(*(b.is_not(None) for b in (start, end, step)))
    return Typed(sa.case((present, listed)), S.LIST)


# -- text ------------------------------------------------------------------------------------


def _text_args(cx: ExpressionCompiler, args: Args) -> list[Any] | None:
    texts = [cx._text(a) for a in args]
    return None if any(t is None for t in texts) else texts


def _case_change(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    texts = _text_args(cx, args)
    if texts is None:
        return _null_of(S.STRING)
    change = cx.dialect.text_lower if call.name == "tolower" else cx.dialect.text_upper
    return Typed(change(texts[0]), S.STRING)


def _trim(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    texts = _text_args(cx, args)
    if texts is None:
        return _null_of(S.STRING)
    characters = texts[1] if len(texts) == 2 else sa.literal(_WHITESPACE, sa.Text)
    function = {"trim": sa.func.trim, "btrim": sa.func.trim, "ltrim": sa.func.ltrim}.get(
        call.name, sa.func.rtrim
    )
    return Typed(function(texts[0], characters, type_=sa.Text), S.STRING)


def _replace(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    texts = _text_args(cx, args)
    if texts is None:
        return _null_of(S.STRING)
    return Typed(sa.func.replace(*texts, type_=sa.Text), S.STRING)


def _int_arg(cx: ExpressionCompiler, value: Typed) -> Any | None:
    integer = cx._integer(value)
    return None if integer is None else sa.cast(integer, sa.Integer)


def _substring(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    text = cx._text(args[0])
    numbers = [_int_arg(cx, a) for a in args[1:]]
    if text is None or any(n is None for n in numbers):
        return _null_of(S.STRING)
    start = numbers[0] + 1  # Cypher counts from 0
    if len(numbers) == 2:
        return Typed(sa.func.substr(text, start, numbers[1], type_=sa.Text), S.STRING)
    return Typed(sa.func.substr(text, start, type_=sa.Text), S.STRING)


def _left_right(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    text, count = cx._text(args[0]), _int_arg(cx, args[1])
    if text is None or count is None:
        return _null_of(S.STRING)
    if call.name == "left":
        return Typed(sa.func.substr(text, 1, count, type_=sa.Text), S.STRING)
    length = sa.func.length(text)
    tail = sa.func.substr(text, length - count + 1, type_=sa.Text)
    return Typed(sa.case((count >= length, text), else_=tail), S.STRING)


def _split(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    texts = _text_args(cx, args)
    if texts is None:
        return _null_of(S.LIST)
    return Typed(cx.dialect.text_split(texts[0], texts[1], cx.fresh("split")), S.LIST)


def _reverse_list(cx: ExpressionCompiler, array: Any) -> Any:
    items, element, position = cx.dialect.json_elements(array, cx.fresh("rev"))
    rows = sa.select().select_from(items).correlate_except(items)
    reversed_ = cx.dialect.json_agg_ordered(rows, element, -position)
    return sa.case((array.is_not(None), reversed_))


def _reverse(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    d, value = cx.dialect, args[0]
    if value.type is S.NULL:
        return _null_of(S.NULL)
    if value.type is S.STRING:
        return Typed(d.text_reverse(value.sql, cx.fresh("rev")), S.STRING)
    if value.type is S.LIST:
        return Typed(_reverse_list(cx, value.sql), S.LIST, element=value.element)
    v, kind = value.sql, d.value_kind(value.sql)
    text = d.to_json_value(d.text_reverse(d.value_text(v), cx.fresh("rev")), "string")
    return Typed(
        sa.case((kind == "string", text), (kind == "array", _reverse_list(cx, v))), S.DYNAMIC
    )


def _to_string(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    text = cx.to_text(args[0])
    return _null_of(S.STRING) if text is None else Typed(text, S.STRING)


# -- conversion ------------------------------------------------------------------------------


def _parse_integer(cx: ExpressionCompiler, text: Any) -> Any:
    d = cx.dialect
    return sa.case(
        (
            d.regex_match(text, sa.literal(_INTEGER_TEXT, sa.Text)),
            sa.cast(text, sa.BigInteger),
        ),
        (
            d.regex_match(text, sa.literal(_FLOAT_TEXT, sa.Text)),
            sa.cast(sa.func.trunc(sa.cast(text, sa.Float)), sa.BigInteger),
        ),
    )


def _parse_float(cx: ExpressionCompiler, text: Any) -> Any:
    d = cx.dialect
    return sa.case((d.regex_match(text, sa.literal(_FLOAT_TEXT, sa.Text)), sa.cast(text, sa.Float)))


def _parse_boolean(cx: ExpressionCompiler, text: Any) -> Any:
    lowered = cx.dialect.text_lower(text)
    return sa.case((lowered == "true", sa.true()), (lowered == "false", sa.false()))


def _truncated(number: Any) -> Any:
    return sa.cast(sa.func.trunc(sa.cast(number, sa.Float)), sa.BigInteger)


def _to_integer(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    d, value = cx.dialect, args[0]
    t, v = value.type, value.sql
    if t is S.INTEGER:
        return value
    if t is S.FLOAT:
        return Typed(_truncated(v), S.INTEGER)
    if t is S.STRING:
        return Typed(_parse_integer(cx, v), S.INTEGER)
    if t is S.BOOLEAN:
        return Typed(sa.case((v, cx._const_int(1)), (sa.not_(v), cx._const_int(0))), S.INTEGER)
    if t is not S.DYNAMIC:
        return _null_of(S.INTEGER)
    kind = d.value_kind(v)
    number = sa.func.coalesce(d.value_integer(v), _truncated(d.value_number(v)))
    flag = d.value_bool(v)
    return Typed(
        sa.case(
            (kind == "number", number),
            (kind == "string", _parse_integer(cx, d.value_text(v))),
            (kind == "boolean", sa.case((flag, cx._const_int(1)), else_=cx._const_int(0))),
        ),
        S.INTEGER,
    )


def _to_float(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    d, value = cx.dialect, args[0]
    t, v = value.type, value.sql
    if t in NUMERIC_TYPES:
        return Typed(sa.cast(v, sa.Float), S.FLOAT)
    if t is S.STRING:
        return Typed(_parse_float(cx, v), S.FLOAT)
    if t is not S.DYNAMIC:
        return _null_of(S.FLOAT)
    kind = d.value_kind(v)
    return Typed(
        sa.case(
            (kind == "number", sa.cast(d.value_number(v), sa.Float)),
            (kind == "string", _parse_float(cx, d.value_text(v))),
        ),
        S.FLOAT,
    )


def _to_boolean(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    d, value = cx.dialect, args[0]
    t, v = value.type, value.sql
    if t is S.BOOLEAN:
        return value
    if t is S.STRING:
        return Typed(_parse_boolean(cx, v), S.BOOLEAN)
    if t is S.INTEGER:
        return Typed(v != cx._const_int(0), S.BOOLEAN)
    if t is not S.DYNAMIC:
        return _null_of(S.BOOLEAN)
    kind = d.value_kind(v)
    return Typed(
        sa.case(
            (kind == "boolean", d.value_bool(v)),
            (kind == "string", _parse_boolean(cx, d.value_text(v))),
            (
                sa.and_(kind == "number", d.value_integer(v).is_not(None)),
                d.value_integer(v) != cx._const_int(0),
            ),
        ),
        S.BOOLEAN,
    )


# -- numeric ---------------------------------------------------------------------------------


def _abs(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    d, value = cx.dialect, args[0]
    if value.type is S.NULL:
        return _null_of(S.NULL)
    if value.type in NUMERIC_TYPES:
        return Typed(sa.func.abs(value.sql), value.type)
    integer, number = cx._numeric_parts(value)
    return cx._json(
        sa.case(
            (integer.is_not(None), d.to_json_value(sa.func.abs(integer), "integer")),
            (number.is_not(None), d.to_json_value(sa.func.abs(number), "float")),
        )
    )


def _float_function(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    number = cx._float(args[0])
    if number is None:
        return _null_of(S.FLOAT)
    function = {"ceil": sa.func.ceil, "floor": sa.func.floor, "sqrt": sa.func.sqrt}[call.name]
    return Typed(sa.cast(function(number), sa.Float), S.FLOAT)


def _round(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    if len(args) == 3:
        raise CypherUnsupportedError("round() with a rounding mode", reason="phase_b")
    number = cx._float(args[0])
    digits = _int_arg(cx, args[1]) if len(args) == 2 else None
    if number is None or (len(args) == 2 and digits is None):
        return _null_of(S.FLOAT)
    if digits is None:
        half = sa.literal(0.5, sa.Float)
        return Typed(sa.cast(sa.func.floor(number + half), sa.Float), S.FLOAT)
    return Typed(cx.dialect.round_to(number, digits), S.FLOAT)


def _sign(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    number = cx._float(args[0])
    if number is None:
        return _null_of(S.INTEGER)
    return Typed(sa.cast(sa.func.sign(number), sa.BigInteger), S.INTEGER)


def _phase_b(cx: ExpressionCompiler, args: Args, call: ir.Func) -> Typed:
    raise CypherUnsupportedError(f"{call.name}() is not supported yet.", reason="phase_b")


#: Lowercase Cypher name -> SQL compiler. Same keys as ``functions.FUNCTIONS`` (tested).
FUNCTION_COMPILERS: dict[str, FunctionCompiler] = {
    "count": _count,
    "sum": _sum,
    "avg": _avg,
    "min": _min_max,
    "max": _min_max,
    "collect": _collect,
    "percentilecont": _phase_b,
    "percentiledisc": _phase_b,
    "stdev": _phase_b,
    "stdevp": _phase_b,
    "coalesce": _coalesce,
    "size": _size,
    "length": _entity,
    "type": _entity,
    "labels": _entity,
    "keys": _keys_or_properties,
    "properties": _keys_or_properties,
    "startnode": _entity,
    "endnode": _entity,
    "nodes": _entity,
    "relationships": _entity,
    "elementid": _entity,
    "head": _head_last,
    "last": _head_last,
    "tail": _tail,
    "isempty": _is_empty,
    "range": _range,
    "tolower": _case_change,
    "toupper": _case_change,
    "trim": _trim,
    "ltrim": _trim,
    "rtrim": _trim,
    "btrim": _trim,
    "replace": _replace,
    "substring": _substring,
    "left": _left_right,
    "right": _left_right,
    "split": _split,
    "reverse": _reverse,
    "tostring": _to_string,
    "tostringornull": _to_string,
    "tointeger": _to_integer,
    "tointegerornull": _to_integer,
    "tofloat": _to_float,
    "tofloatornull": _to_float,
    "toboolean": _to_boolean,
    "tobooleanornull": _to_boolean,
    "abs": _abs,
    "ceil": _float_function,
    "floor": _float_function,
    "round": _round,
    "sign": _sign,
    "sqrt": _float_function,
}
