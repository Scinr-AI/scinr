"""
tests/sql/test_cypher_expressions.py -- Compiled Cypher expressions run on SQLite and Postgres (WP5).

Every expression is parsed, bound and compiled with ``cypher/compile/expressions.py``, then run
on both engines (Postgres: the disposable ``postgres-test`` container of ``tests/sql/README.md``;
without it the Postgres half is skipped, which does not count as passing, 00-maestro 6.1).

* closed expressions (``RETURN <expr>``), with literals and parameters of every type and ``NULL``;
* ``DYNAMIC`` values of every ``value_kind`` read from ``documents.props``;
* typed columns (``structure_nodes.title``, ``documents.version``...) through ``table_property``;
* D21: one compiled statement re-run with ``q`` of length 0, 2 and 6.
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import pytest
import sqlalchemy as sa

from scinr.newton.cypher import ir
from scinr.newton.cypher.binder import bind
from scinr.newton.cypher.compile.expressions import (
    ExpressionCompiler,
    Parameters,
    Typed,
    table_property,
)
from scinr.newton.cypher.functions import MIN_SQLITE_REDUCE_VERSION
from scinr.newton.cypher.parser import parse
from scinr.newton.cypher.types import StaticType, param_types
from scinr.newton.exceptions import CypherUnsupportedError
from scinr.newton.sql import tables
from scinr.newton.sql.dialect import Dialect, PostgresDialect, SqliteDialect
from scinr.newton.sql.migrations import runner
from tests.sql.conftest import WIPE_SCHEMA_PREFIX, _skip_unless_pg_wipeable, drop_pg_schema

S = StaticType

#: ``documents._key`` -> value of ``props.k`` (``_MISSING``: no ``k``).
_MISSING = object()
_KINDS: dict[str, Any] = {
    "string": "abc",
    "integer": 7,
    "float": 1.5,
    "boolean": True,
    "array": [1, "x"],
    "object": {"a": 1},
    "absent": _MISSING,
    "jsonnull": None,  # {"k": null}: a JSON null property is Cypher null
}

_TITLES = {"s1": "riesgo alto", "s2": "bajo riesgo", "s3": "", "s4": None, "s5": "riesgo"}


@dataclass
class Db:
    dialect: Dialect
    engine: sa.Engine

    @property
    def name(self) -> str:
        return self.dialect.name


def _make_engine(dialect: Dialect, url: str, schema: str | None) -> sa.Engine:
    engine = sa.create_engine(dialect.sync_url(url), **dialect.engine_kwargs(2))
    sa.event.listen(engine, "connect", lambda conn, _rec: dialect.on_connect(conn))
    sa.event.listen(engine, "begin", dialect.on_begin)
    if schema:
        engine = engine.execution_options(schema_translate_map=dialect.schema_translate_map(schema))
    return engine


def _load(db: Db, schema: str) -> None:
    with db.engine.begin() as connection:
        runner.apply_migrations(connection, db.dialect, schema=schema, fulltext_config="simple")
        documents = []
        for i, (key, value) in enumerate(_KINDS.items()):
            props = {} if value is _MISSING else {"k": value}
            documents.append(
                {
                    "_key": key,
                    "tenant_id": "t",
                    "path": f"/{key}",
                    "version": i + 1,
                    "name": f"doc {key}",
                    "latest": i % 2 == 0,
                    "props": props,
                }
            )
        connection.execute(db.dialect.insert(tables.documents), documents)
        nodes = [
            {"id": key, "tenant_id": "t", "role": "section", "title": title, "props": {}}
            for key, title in _TITLES.items()
        ]
        connection.execute(db.dialect.insert(tables.structure_nodes), nodes)


@pytest.fixture(scope="module", params=["sqlite", "postgres"])
def db(request, tmp_path_factory) -> Iterator[Db]:
    if request.param == "sqlite":
        url = f"sqlite:///{tmp_path_factory.mktemp('cypher_expr')}/newton.db"
        database = Db(SqliteDialect(), _make_engine(SqliteDialect(), url, None))
        _load(database, "newton")
        yield database
        database.engine.dispose()
        return
    url = _skip_unless_pg_wipeable()
    schema = f"{WIPE_SCHEMA_PREFIX}{os.getpid()}_expr"
    drop_pg_schema(url, schema)
    dialect = PostgresDialect()
    database = Db(dialect, _make_engine(dialect, url, schema))
    try:
        _load(database, schema)
        yield database
    finally:
        database.engine.dispose()
        drop_pg_schema(url, schema)


# ── Compiling and running ────────────────────────────────────────────────────


class TableScope:
    """A minimal resolver: each variable is a node of one table alias (WP6 does the real one)."""

    def __init__(self, dialect: Dialect, nodes: dict[str, tuple[Any, str, str]]) -> None:
        self.dialect = dialect
        self.nodes = nodes  # variable -> (alias, label, key column)

    def variable(self, var: ir.Var) -> Typed:
        alias, label, key = self.nodes[var.name]
        reference = self.dialect.json_array([self.dialect.to_json_value(alias.c[key], "string")])
        return Typed(reference, S.NODE, identity=(alias.c[key],), entity=var.name)

    def property(self, target: Typed, key: str) -> Typed:
        alias, label, _ = self.nodes[target.entity]
        return table_property(self.dialect, alias, label, key)

    def dynamic_property(self, target: Typed, key: Typed) -> Typed:
        raise NotImplementedError

    def entity_function(self, name: str, args: Sequence[Typed]) -> Typed:
        raise NotImplementedError

    def label_test(self, target: Typed, label_expr: ir.LabelExpr) -> Typed:
        raise NotImplementedError

    def subquery(self, expr: ir.Expr, compiler: ExpressionCompiler) -> Typed:
        raise NotImplementedError


def _return_expr(text: str) -> ir.Expr:
    query = bind(parse(text))
    assert isinstance(query, ir.Query)
    last = query.parts[-1]
    assert isinstance(last, ir.Return)
    return last.items[0].expr


@dataclass
class Compiled:
    statement: sa.Select
    params: Parameters
    typed: Typed

    def run(self, db: Db, values: dict[str, Any] | None = None) -> list[Any]:
        with db.engine.connect() as connection:
            rows = connection.execute(self.statement, self.params.values(values or {}))
            return [row[0] for row in rows]


def compile_closed(db: Db, expr: str, params: dict[str, Any] | None = None) -> Compiled:
    parameters = Parameters(db.dialect, param_types(params))
    typed = ExpressionCompiler(db.dialect, parameters).compile(_return_expr(f"RETURN {expr} AS v"))
    return Compiled(sa.select(typed.sql.label("v")), parameters, typed)


def value(db: Db, expr: str, params: dict[str, Any] | None = None) -> Any:
    """The value of a closed expression."""
    (result,) = compile_closed(db, expr, params).run(db, params)
    return result


def compile_on(
    db: Db, text: str, table: Any, label: str, key: str, params: dict[str, Any] | None = None
) -> Compiled:
    """``MATCH (n:<label>) RETURN <expr>`` over *table*, ordered by its key."""
    parameters = Parameters(db.dialect, param_types(params))
    alias = table.alias("n")
    scope = TableScope(db.dialect, {"n": (alias, label, key)})
    typed = ExpressionCompiler(db.dialect, parameters, scope).compile(_return_expr(text))
    statement = sa.select(typed.sql.label("v"), alias.c[key].label("key")).order_by(alias.c[key])
    return Compiled(statement, parameters, typed)


def by_document(db: Db, expr: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """``documents._key`` -> value of *expr* over ``n`` (a Document)."""
    compiled = compile_on(
        db, f"MATCH (n:Document) RETURN {expr} AS v", tables.documents, "Document", "_key", params
    )
    with db.engine.connect() as connection:
        rows = connection.execute(compiled.statement, compiled.params.values(params or {}))
        return {row.key: row.v for row in rows}


# ── Literals and parameters ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("expr", "expected", "static_type"),
    [
        ("'héllo'", "héllo", S.STRING),
        ("42", 42, S.INTEGER),
        ("-9223372036854775808", -(2**63), S.INTEGER),
        ("1.5", 1.5, S.FLOAT),
        ("true", True, S.BOOLEAN),
        ("false", False, S.BOOLEAN),
        ("null", None, S.NULL),
        ("[1, 'a', null, [true]]", [1, "a", None, [True]], S.LIST),
        ("[]", [], S.LIST),
        (
            "{a: 1, b: 'x', c: null, d: {e: [1]}}",
            {"a": 1, "b": "x", "c": None, "d": {"e": [1]}},
            S.MAP,
        ),
        ("{}", {}, S.MAP),
    ],
)
def test_literals(db: Db, expr: str, expected: Any, static_type: StaticType) -> None:
    compiled = compile_closed(db, expr)
    assert compiled.typed.type is static_type
    assert compiled.run(db) == [expected]


@pytest.mark.parametrize(
    "param",
    ["text", "", 0, -5, 2.25, True, False, None, [1, "a", None], [], {"k": [1, {"x": True}]}],
)
def test_parameters_round_trip(db: Db, param: Any) -> None:
    assert value(db, "$p", {"p": param}) == param


def test_literals_and_parameters_are_bound(db: Db) -> None:
    compiled = compile_closed(db, "$q + 'x' + $q + 'y'", {"q": "a"})
    sql = str(compiled.statement.compile(dialect=db.engine.dialect))
    assert "'x'" not in sql and "'y'" not in sql
    assert compiled.params.cypher_names == {"p0": "q"}  # one pN per Cypher parameter
    assert sorted(compiled.params.literals.values()) == ["x", "y"]
    assert compiled.run(db, {"q": "a"}) == ["axay"]


# ── Operators ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("1 + 2", 3),
        ("1 + 2.5", 3.5),
        ("7 / 2", 3),
        ("-7 / 2", -3),
        ("7.0 / 2", 3.5),
        ("7 % 3", 1),
        ("-7 % 3", -1),
        ("7.5 % 2", 1.5),
        ("2 ^ 3", 8.0),
        ("5 - 7", -2),
        ("3 * 1.5", 4.5),
        ("-(3)", -3),
        ("1 + null", None),
        ("null * 2", None),
        ("'a' + 'b'", "ab"),
        ("'a' + 1", "a1"),
        ("1.5 + 'a'", "1.5a"),
        ("'v' + 2.0", "v2.0"),
        ("'a' || 'b'", "ab"),
        ("[1] + [2, 'x']", [1, 2, "x"]),
        ("[1] + 2", [1, 2]),
        ("0 + [1]", [0, 1]),
        ("[1] || [[2]]", [1, [2]]),
        ("[] + []", []),
        ("[1] + null", None),
    ],
)
def test_arithmetic_and_concatenation(db: Db, expr: str, expected: Any) -> None:
    assert value(db, expr) == expected


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("1 < 2", True),
        ("2 <= 1", False),
        ("1 = 1.0", True),
        ("1 <> 2", True),
        ("'b' > 'a'", True),
        ("'Z' < 'a'", True),  # by code point
        ("'é' > 'z'", True),
        ("true > false", True),
        ("1 < 2 < 3", True),
        ("1 < 3 < 2", False),
        # Different types: = false, <> true, ordering null (Neo4j, checked in WP12).
        ("1 = 'a'", False),
        ("1 <> 'a'", True),
        ("'1' < 2", None),
        ("null = null", None),
        ("1 = null", None),
        ("[1, 2] = [1, 2]", True),
        ("[1, 2] <> [2, 1]", True),
        ("{a: 1} = {a: 1}", True),
        ("[1] = {a: 1}", False),
        ("[1] = [1.0]", True),  # numbers by value inside lists and maps (WP12)
        ("{a: 1, b: 2} = {b: 2.0, a: 1}", True),
        ("[1, null] = [1, null]", None),  # a null inside: null (Neo4j, WP12)
    ],
)
def test_comparisons(db: Db, expr: str, expected: Any) -> None:
    assert value(db, expr) == expected


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("true AND null", None),
        ("false AND null", False),
        ("true OR null", True),
        ("false OR null", None),
        ("true XOR true", False),
        ("true XOR false", True),
        ("null XOR true", None),
        ("NOT null", None),
        ("NOT false", True),
        ("NOT (1 = 'a')", True),  # different types are unequal (Neo4j, WP12)
    ],
)
def test_three_valued_logic(db: Db, expr: str, expected: Any) -> None:
    assert value(db, expr) == expected


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("'abc' STARTS WITH 'ab'", True),
        ("'abc' STARTS WITH ''", True),
        ("'abc' STARTS WITH 'abcd'", False),
        ("'abc' STARTS WITH 'B'", False),
        ("'abc' ENDS WITH 'bc'", True),
        ("'abc' ENDS WITH ''", True),
        ("'bc' ENDS WITH 'abc'", False),
        ("'abc' CONTAINS 'b'", True),
        ("'abc' CONTAINS ''", True),
        ("'abc' CONTAINS 'B'", False),
        ("'añb' CONTAINS 'ñ'", True),
        ("null STARTS WITH 'a'", None),
        ("'a' ENDS WITH null", None),
        ("1 CONTAINS '1'", None),  # only strings
        ("'abc' =~ 'a.c'", True),
        ("'abc' =~ 'b'", False),  # whole string
        ("'abc' =~ 'a|abc'", True),
        ("null =~ 'a'", None),
    ],
)
def test_string_predicates(db: Db, expr: str, expected: Any) -> None:
    assert value(db, expr) == expected


@pytest.mark.parametrize(
    ("expr", "params", "expected"),
    [
        ("2 IN [1, 2]", None, True),
        ("3 IN [1, 2]", None, False),
        ("3 IN [1, null]", None, None),
        ("null IN [1]", None, None),
        ("null IN []", None, False),
        ("1 IN []", None, False),
        ("'a' IN [1, 'a']", None, True),
        ("$x IN $l", {"x": "b", "l": ["a", "b"]}, True),
        ("$x IN $l", {"x": "c", "l": ["a", "b"]}, False),
        ("$x IN $l", {"x": "c", "l": []}, False),
        ("[1] IN [[1], 2]", None, True),
        ("2 IN [x IN [1, 2] | x]", None, True),
        ("2 IN $l", {"l": None}, None),
        # Expanding list with elements of other types (dropped before running, same SQL).
        ("2 IN $l", {"l": [1, "abc", [2], {"a": 2}]}, False),
        ("1 IN $l", {"l": [1.0, "1"]}, True),
        ("2 IN $l", {"l": [1.5, 2.5]}, False),
        ("2 IN $l", {"l": [1, None]}, None),
        ("1.0 IN $l", {"l": [1, "x"]}, True),
        ("true IN $l", {"l": [1, True]}, True),
        ("1 IN $l", {"l": [True]}, False),
        ("'1' IN $l", {"l": [1, 1.0]}, False),
    ],
)
def test_in(db: Db, expr: str, params: dict | None, expected: Any) -> None:
    assert value(db, expr, params) == expected


def test_in_list_parameter_is_expanding(db: Db) -> None:
    compiled = compile_closed(db, "$x IN $l", {"x": "a", "l": ["a"]})
    assert compiled.statement.compile().binds["p1"].expanding
    for names in (["a", "b"], ["b"], [], ["x"] * 50):
        assert compiled.run(db, {"x": "a", "l": names}) == ["a" in names]


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("[1, 2, 3][0]", 1),
        ("[1, 2, 3][-1]", 3),
        ("[1, 2, 3][3]", None),
        ("[1, 2, 3][-4]", None),
        ("[1, null][1]", None),
        ("[[1, 2]][0]", [1, 2]),
        ("[1, 2, 3, 4][1..3]", [2, 3]),
        ("[1, 2, 3, 4][1..]", [2, 3, 4]),
        ("[1, 2, 3, 4][..-1]", [1, 2, 3]),
        ("[1, 2, 3, 4][-2..]", [3, 4]),
        ("[1, 2, 3][5..9]", []),
        ("[1, 2, 3][1..null]", None),
        ("{a: 1, b: {c: [2]}}.b.c", [2]),
        ("{a: 1}['a']", 1),
        ("{a: 1}.z", None),
        ("{a: null}.a IS NULL", True),
        ("[x IN [1, 2, 3] WHERE x > 1 | x * 10]", [20, 30]),
        ("[x IN [1, 2, 3] WHERE x <> 2]", [1, 3]),
        ("[x IN [3, 1, 2] | toString(x)]", ["3", "1", "2"]),
        ("[x IN [] | x]", []),
        ("[x IN null | x]", None),
        ("[x IN [1, null] | x]", [1, None]),
        ("all(x IN [1, 2] WHERE x > 0)", True),
        ("all(x IN [1, null] WHERE x > 0)", None),
        ("all(x IN [1, -1, null] WHERE x > 0)", False),
        ("all(x IN [] WHERE x > 0)", True),
        ("any(x IN [1, 2] WHERE x > 1)", True),
        ("any(x IN [1, null] WHERE x > 1)", None),
        ("any(x IN [] WHERE x > 1)", False),
        ("none(x IN [1, 2] WHERE x > 5)", True),
        ("none(x IN [1, null] WHERE x > 5)", None),
        ("single(x IN [1, 2] WHERE x = 2)", True),
        ("single(x IN [2, 2] WHERE x = 2)", False),
        ("single(x IN [1, null] WHERE x = 1)", None),
        ("any(x IN null WHERE x > 1)", None),
    ],
)
def test_lists_and_maps(db: Db, expr: str, expected: Any) -> None:
    assert value(db, expr) == expected


def test_list_index_parameters(db: Db) -> None:
    compiled = compile_closed(db, "$l[$i]", {"l": [10, 20, 30], "i": 0})
    for index, expected in ((0, 10), (2, 30), (-1, 30), (-3, 10), (3, None), (-4, None)):
        assert compiled.run(db, {"l": [10, 20, 30], "i": index}) == [expected]
    assert value(db, "$m[$k]", {"m": {"a": 1, "b": 2}, "k": "b"}) == 2
    assert value(db, "$m[$k]", {"m": {"a": 1}, "k": 'a"'}) is None  # no quote in a key path


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("CASE WHEN 1 = 1 THEN 'y' ELSE 'n' END", "y"),
        ("CASE WHEN 1 = 2 THEN 'y' END", None),
        ("CASE WHEN null THEN 'y' ELSE 'n' END", "n"),
        ("CASE 2 WHEN 1 THEN 'a' WHEN 2 THEN 'b' END", "b"),
        ("CASE 'x' WHEN 1 THEN 'a' ELSE 'z' END", "z"),
        ("CASE WHEN true THEN 1 ELSE 2.5 END", 1),  # each branch keeps its type
        ("CASE WHEN false THEN 1 ELSE 2.5 END", 2.5),
        ("CASE WHEN true THEN [1] ELSE null END", [1]),
        ("CASE WHEN 1 > 0 THEN true ELSE false END", True),
    ],
)
def test_case(db: Db, expr: str, expected: Any) -> None:
    assert value(db, expr) == expected


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("1 IS :: INTEGER", True),
        ("1 IS :: FLOAT", False),
        ("1.0 IS :: FLOAT", True),
        ("'a' IS :: STRING", True),
        ("'a' IS NOT :: STRING", False),
        ("null IS :: STRING", True),
        ("null IS NOT :: BOOLEAN", False),
        ("{a: 1} IS :: MAP", True),
        ("[1] IS :: MAP", False),
        ("true IS :: BOOLEAN", True),
        ("1 IS :: NULL", False),
        ("null IS NULL", True),
        ("1 IS NOT NULL", True),
    ],
)
def test_type_tests(db: Db, expr: str, expected: Any) -> None:
    assert value(db, expr) == expected


# ── Functions ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("coalesce(null, 2)", 2),
        ("coalesce(null, null)", None),
        ("coalesce(null, 'a', 1)", "a"),
        ("coalesce(null, 1, 2.5)", 1),
        ("size('héllo')", 5),
        ("size([1, 2])", 2),
        ("size(null)", None),
        ("head([1, 2])", 1),
        ("head([])", None),
        ("last([1, 2])", 2),
        ("tail([1, 2, 3])", [2, 3]),
        ("tail([])", []),
        ("isEmpty('')", True),
        ("isEmpty('a')", False),
        ("isEmpty([])", True),
        ("isEmpty({})", True),
        ("isEmpty({a: 1})", False),
        ("isEmpty(null)", None),
        ("keys({a: 1, b: 2})", ["a", "b"]),
        ("properties({a: 1})", {"a": 1}),
        ("range(1, 4)", [1, 2, 3, 4]),
        ("range(0, 10, 3)", [0, 3, 6, 9]),
        ("range(5, 1, -2)", [5, 3, 1]),
        ("range(1, 0)", []),
        ("range(1, null)", None),
        ("toLower('ÁBC')", "ábc"),
        ("toUpper('ñandú')", "ÑANDÚ"),
        ("toLower(null)", None),
        ("trim('  a b  ')", "a b"),
        ("trim('\ta\n')", "a"),
        ("ltrim('  a ')", "a "),
        ("rtrim('  a ')", "  a"),
        ("trim(BOTH 'x' FROM 'xxaxx')", "a"),
        ("trim(LEADING 'x' FROM 'xxaxx')", "axx"),
        ("replace('banana', 'an', 'AN')", "bANANa"),
        ("substring('hello', 1, 3)", "ell"),
        ("substring('hello', 2)", "llo"),
        ("substring('hello', 0, 0)", ""),
        ("left('hello', 2)", "he"),
        ("left('hello', 0)", ""),
        ("right('hello', 2)", "lo"),
        ("right('hello', 0)", ""),
        ("right('hello', 9)", "hello"),
        ("split('a,b,,c', ',')", ["a", "b", "", "c"]),
        ("split('a,', ',')", ["a", ""]),
        ("split('', ',')", [""]),
        ("split('a--b', '--')", ["a", "b"]),
        ("split(null, ',')", None),
        ("reverse('abñ')", "ñba"),
        ("reverse('')", ""),
        ("reverse([1, 'a', null])", [None, "a", 1]),
        ("toString(1)", "1"),
        ("toString(1.0)", "1.0"),
        ("toString(-2.5)", "-2.5"),
        ("toString(true)", "true"),
        ("toString('x')", "x"),
        ("toString(null)", None),
        ("toStringOrNull([1])", None),
        ("toInteger('42')", 42),
        ("toInteger('-4.7')", -4),
        ("toInteger('x')", None),
        ("toInteger(3.9)", 3),
        ("toInteger(true)", 1),
        ("toIntegerOrNull([1])", None),
        ("toFloat('1e3')", 1000.0),
        ("toFloat('.5')", 0.5),
        ("toFloat(2)", 2.0),
        ("toFloat('x')", None),
        ("toBoolean('TRUE')", True),
        ("toBoolean('false')", False),
        ("toBoolean('yes')", None),
        ("toBoolean(0)", False),
        ("toBooleanOrNull(1.5)", None),
        ("abs(-2)", 2),
        ("abs(-2.5)", 2.5),
        ("ceil(1.1)", 2.0),
        ("floor(-1.1)", -2.0),
        ("round(2.4)", 2.0),
        ("round(2.5)", 3.0),
        ("round(2.345, 2)", 2.35),
        ("sign(-3.2)", -1),
        ("sign(0)", 0),
        ("sign(5)", 1),
        ("sqrt(16)", 4.0),
        ("abs(null)", None),
    ],
)
def test_scalar_functions(db: Db, expr: str, expected: Any) -> None:
    result = value(db, expr)
    assert result == expected
    if isinstance(expected, float):
        assert isinstance(result, float)


def test_reduce(db: Db) -> None:
    if db.name == "sqlite" and sqlite3.sqlite_version_info < MIN_SQLITE_REDUCE_VERSION:
        with pytest.raises(CypherUnsupportedError) as info:
            compile_closed(db, "reduce(acc = 0, x IN [1, 2, 3] | acc + x)")
        assert info.value.reason == "unsupported"
        return
    assert value(db, "reduce(acc = 0, x IN [1, 2, 3] | acc + x)") == 6
    assert value(db, "reduce(s = '', x IN ['a', 'b'] | s + x)") == "ab"
    assert value(db, "reduce(acc = 10, x IN [] | acc + x)") == 10
    assert value(db, "reduce(acc = 0, x IN null | acc + x)") is None
    assert value(db, "reduce(acc = [], x IN [1, 2] | acc + [x * 2])") == [2, 4]


# ── DYNAMIC values of every kind (documents.props.k) ─────────────────────────


def test_dynamic_values_of_every_kind(db: Db) -> None:
    assert by_document(db, "n.k") == {
        "string": "abc",
        "integer": 7,
        "float": 1.5,
        "boolean": True,
        "array": [1, "x"],
        "object": {"a": 1},
        "absent": None,
        "jsonnull": None,
    }
    assert by_document(db, "n.k IS NULL") == {k: k in ("absent", "jsonnull") for k in _KINDS}


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("n.k = 'abc'", {"string": True}),
        ("n.k = 7", {"integer": True}),
        ("n.k = 7.0", {"integer": True}),
        ("n.k > 1", {"integer": True, "float": True}),
        ("n.k = true", {"boolean": True}),
        ("n.k = [1, 'x']", {"array": True}),
        ("n.k = {a: 1}", {"object": True}),
        ("n.k STARTS WITH 'ab'", {"string": True}),
        ("n.k IS :: STRING", {"string": True, "absent": True, "jsonnull": True}),
        ("n.k IS :: INTEGER", {"integer": True, "absent": True, "jsonnull": True}),
        ("n.k IS :: FLOAT", {"float": True, "absent": True, "jsonnull": True}),
        ("n.k IS :: BOOLEAN", {"boolean": True, "absent": True, "jsonnull": True}),
        ("n.k IS :: MAP", {"object": True, "absent": True, "jsonnull": True}),
    ],
)
def test_dynamic_predicates(db: Db, expr: str, expected: dict[str, bool]) -> None:
    """True where the dict says; false or null elsewhere (a kind mismatch is null)."""
    results = by_document(db, expr)
    assert {k for k, v in results.items() if v} == set(expected)


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (
            "n.k + 1",
            {"string": "abc1", "integer": 8, "float": 2.5, "array": [1, "x", 1]},
        ),
        ("n.k * 2", {"integer": 14, "float": 3.0}),
        ("-n.k", {"integer": -7, "float": -1.5}),
        ("n.k / 2", {"integer": 3, "float": 0.75}),
        ("n.k + n.k", {"string": "abcabc", "integer": 14, "float": 3.0, "array": [1, "x", 1, "x"]}),
        ("toString(n.k)", {"string": "abc", "integer": "7", "float": "1.5", "boolean": "true"}),
        ("toInteger(n.k)", {"integer": 7, "float": 1, "boolean": 1}),
        ("toFloat(n.k)", {"integer": 7.0, "float": 1.5}),
        ("size(n.k)", {"string": 3, "array": 2}),
        ("n.k[0]", {"array": 1}),
        ("n.k[-1]", {"array": "x"}),
        ("n.k.a", {"object": 1}),
        ("n.k['a']", {"object": 1}),
        (
            "coalesce(n.k, 'none')",
            {
                "string": "abc",
                "integer": 7,
                "float": 1.5,
                "boolean": True,
                "array": [1, "x"],
                "object": {"a": 1},
                "absent": "none",
                "jsonnull": "none",
            },
        ),
        ("abs(n.k)", {"integer": 7, "float": 1.5}),
        ("[x IN n.k | x]", {"array": [1, "x"]}),
        ("reverse(n.k)", {"string": "cba", "array": ["x", 1]}),
        ("keys(n.k)", {"object": ["a"]}),
    ],
)
def test_dynamic_operations(db: Db, expr: str, expected: dict[str, Any]) -> None:
    """The value where the dict says; ``NULL`` for every other kind (4.1 rule 8)."""
    results = by_document(db, expr)
    assert {k: v for k, v in results.items() if v is not None} == expected
    for key, result in expected.items():
        assert type(results[key]) is type(result), (key, results[key])


def test_dynamic_order(db: Db) -> None:
    """``order_dynamic``: map < list < string < boolean < number, nulls last (asc) (4.7)."""
    d = db.dialect
    alias = tables.documents.alias("n")
    k = d.json_nullif(d.json_value(alias.c.props, "k"))
    for desc in (False, True):
        statement = sa.select(alias.c._key).order_by(*d.order_dynamic(k, desc=desc), alias.c._key)
        with db.engine.connect() as connection:
            keys = [row[0] for row in connection.execute(statement)]
        ranked = ["object", "array", "string", "boolean", "float", "integer"]
        expected = ranked + ["absent", "jsonnull"]
        if desc:
            expected = ["absent", "jsonnull", *reversed(ranked)]
        assert keys == expected


# ── Typed columns, aggregates ────────────────────────────────────────────────


def test_typed_columns(db: Db) -> None:
    assert by_document(db, "n.version")["integer"] == 2
    assert by_document(db, "n.latest") == {k: i % 2 == 0 for i, k in enumerate(_KINDS)}
    assert by_document(db, "n.name + '!'")["string"] == "doc string!"
    assert by_document(db, "n.version = 2 AND n.name ENDS WITH 'integer'")["integer"] is True


def _aggregate(db: Db, expr: str) -> Any:
    compiled = compile_on(
        db, f"MATCH (n:Document) RETURN {expr} AS v", tables.documents, "Document", "_key"
    )
    froms = compiled.statement.get_final_froms()
    statement = compiled.statement.with_only_columns(compiled.typed.sql).order_by(None)
    statement = statement.select_from(*froms)  # count(*) references no column
    with db.engine.connect() as connection:
        return connection.execute(statement, compiled.params.values({})).scalar()


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("count(n)", 8),
        ("count(n.k)", 6),
        ("count(DISTINCT n.latest)", 2),
        ("count(*)", 8),
        ("sum(n.version)", 36),
        ("sum(null)", 0),
        ("avg(n.version)", 4.5),
        ("min(n.version)", 1),
        ("max(n.name)", "doc string"),
        ("min(n.latest)", False),
        ("max(n.latest)", True),
        ("sum(CASE WHEN n.k IS :: INTEGER THEN n.k END)", 7),
        ("sum(n.k)", 8.5),
        ("max(n.k)", 7),  # numbers rank above strings, booleans and lists
        ("min(CASE WHEN n.k IS :: STRING THEN n.k END)", "abc"),
        ("collect(n.k IS NULL)", [False] * 6 + [True, True]),
        ("size(collect(n.k))", 6),
        ("size(collect(DISTINCT n.latest))", 2),
        ("collect(null)", []),
    ],
)
def test_aggregates(db: Db, expr: str, expected: Any) -> None:
    result = _aggregate(db, expr)
    if isinstance(expected, list) and expected and isinstance(expected[0], bool):
        assert sorted(result) == sorted(expected)  # order of collect: not guaranteed here
    else:
        assert result == expected


# ── D21: the SQL never depends on the value of a parameter ───────────────────


@pytest.mark.parametrize(
    ("operator", "matches"),
    [
        ("CONTAINS", lambda title, q: q in title),
        ("STARTS WITH", lambda title, q: title.startswith(q)),
        ("ENDS WITH", lambda title, q: title.endswith(q)),
    ],
)
def test_d21_one_statement_for_every_parameter_value(db: Db, operator: str, matches: Any) -> None:
    compiled = compile_on(
        db,
        f"MATCH (n:StructureNode) RETURN n.title {operator} $q AS v",
        tables.structure_nodes,
        "StructureNode",
        "id",
        {"q": "x"},
    )
    sql = str(compiled.statement.compile(dialect=db.engine.dialect))
    for q in ("", "ri", "riesgo"):  # lengths 0, 2 and 6, same statement object
        assert len(q) in (0, 2, 6)
        with db.engine.connect() as connection:
            rows = connection.execute(compiled.statement, compiled.params.values({"q": q}))
            got = {row.key: row.v for row in rows}
        expected = {
            key: (None if title is None else matches(title, q)) for key, title in _TITLES.items()
        }
        assert got == expected, q
        assert str(compiled.statement.compile(dialect=db.engine.dialect)) == sql


# ── Engine helpers ───────────────────────────────────────────────────────────


def test_newton_upper_is_registered(tmp_path) -> None:
    """SQLite ``upper()`` is ASCII only: ``toUpper`` uses ``newton_upper`` (registered on connect)."""
    dialect = SqliteDialect()
    engine = _make_engine(dialect, f"sqlite:///{tmp_path}/upper.db", None)
    with engine.connect() as connection:
        upper = sa.select(sa.func.newton_upper(sa.literal("ñandú")), sa.func.upper("ñ"))
        assert tuple(connection.execute(upper).one()) == ("ÑANDÚ", "ñ")
    engine.dispose()


@pytest.mark.parametrize(
    ("version", "supported"), [((3, 37, 2), False), ((3, 38, 0), True), ((3, 53, 1), True)]
)
def test_d22_sqlite_version_check(monkeypatch, version, supported) -> None:
    import sqlite3

    from scinr.newton.exceptions import UnsupportedOperationError

    monkeypatch.setattr(sqlite3, "sqlite_version_info", version)
    monkeypatch.setattr(sqlite3, "sqlite_version", ".".join(map(str, version)))
    if supported:
        SqliteDialect().check_cypher_support()
    else:
        with pytest.raises(UnsupportedOperationError, match="3.38.*found 3.37.2"):
            SqliteDialect().check_cypher_support()
    PostgresDialect().check_cypher_support()  # Postgres: never raises


@pytest.mark.parametrize(("version", "ordered"), [((3, 43, 2), False), ((3, 44, 0), True)])
def test_d13_ordered_aggregates_need_sqlite_3_44(monkeypatch, version, ordered) -> None:
    import sqlite3

    monkeypatch.setattr(sqlite3, "sqlite_version_info", version)
    assert SqliteDialect().cypher_ordered_aggregates() is ordered
    assert PostgresDialect().cypher_ordered_aggregates() is True


def test_async_read_only(db: Db, tmp_path) -> None:
    from sqlalchemy.ext.asyncio import create_async_engine

    url = db.engine.url.render_as_string(hide_password=False)
    async_url = db.dialect.async_url(url)
    options = db.engine.get_execution_options()

    async def run() -> None:
        engine = create_async_engine(async_url, **db.dialect.engine_kwargs(1))
        sa.event.listen(engine.sync_engine, "connect", lambda c, _r: db.dialect.on_connect(c))
        sa.event.listen(engine.sync_engine, "begin", db.dialect.on_begin)
        engine = engine.execution_options(**options)
        update = sa.update(tables.documents).values(name="changed")
        try:
            async with engine.connect() as connection:
                async with connection.begin():
                    async with db.dialect.async_read_only(connection):
                        count = await connection.execute(
                            sa.select(sa.func.count()).select_from(tables.documents)
                        )
                        assert count.scalar() == len(_KINDS)
                        with pytest.raises(sa.exc.DBAPIError):
                            await connection.execute(update)
        finally:
            await engine.dispose()

    asyncio.run(run())
