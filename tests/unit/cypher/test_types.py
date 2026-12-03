"""Tests of ``cypher/types.py`` and of the static types of compiled expressions (00-maestro 4.1).

No database: values are checked in ``tests/sql/test_cypher_expressions.py``.
"""

from __future__ import annotations

import datetime

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite

from scinr.newton.cypher.binder import bind
from scinr.newton.cypher.compile import ColumnKind, CompiledQuery, column_kind
from scinr.newton.cypher.compile.expressions import ExpressionCompiler, Parameters
from scinr.newton.cypher.parser import parse
from scinr.newton.cypher.types import (
    ENTITY_TYPES,
    JSON_TYPES,
    SCALAR_TYPES,
    TYPE_TEST_TYPES,
    StaticType,
    param_signature,
    param_type,
    param_types,
    unify,
)
from scinr.newton.exceptions import CypherSyntaxError, CypherUnsupportedError
from scinr.newton.sql.dialect import Dialect, PostgresDialect, SqliteDialect

S = StaticType
DIALECTS = [(PostgresDialect(), postgresql.psycopg.dialect()), (SqliteDialect(), sqlite.dialect())]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, S.NULL),
        (True, S.BOOLEAN),
        (False, S.BOOLEAN),
        (0, S.INTEGER),
        (2**63 - 1, S.INTEGER),
        (-(2**63), S.INTEGER),
        (1.5, S.FLOAT),
        (float("nan"), S.FLOAT),
        ("", S.STRING),
        ([], S.LIST),
        ((1, "a"), S.LIST),
        ({}, S.MAP),
        ({"a": [1]}, S.MAP),
    ],
)
def test_param_type(value, expected) -> None:
    assert param_type(value) is expected


@pytest.mark.parametrize(
    "value", [2**63, -(2**63) - 1, b"x", datetime.date(2026, 1, 1), {1: "a"}, object(), {1, 2}]
)
def test_param_type_unsupported(value) -> None:
    with pytest.raises(CypherUnsupportedError) as info:
        param_type(value)
    assert info.value.reason == "unsupported"


def test_param_signature_depends_on_types_only() -> None:
    assert param_signature({"b": 1, "a": "x"}) == (("a", S.STRING), ("b", S.INTEGER))
    assert param_signature({"q": ""}) == param_signature({"q": "riesgo"})
    assert param_signature({"l": []}) == param_signature({"l": [1, "a", None]})
    assert param_signature({"q": "a"}) != param_signature({"q": None})
    assert param_signature(None) == ()
    assert param_types({"x": 1.0}) == {"x": S.FLOAT}


def test_unify() -> None:
    assert unify([]) is S.NULL
    assert unify([S.NULL, S.NULL]) is S.NULL
    assert unify([S.STRING, S.NULL, S.STRING]) is S.STRING
    assert unify([S.INTEGER, S.FLOAT]) is S.DYNAMIC
    assert unify([S.LIST, S.MAP]) is S.DYNAMIC


def test_type_sets_partition() -> None:
    assert SCALAR_TYPES | JSON_TYPES | ENTITY_TYPES | {S.NULL} == set(StaticType)
    assert not (
        SCALAR_TYPES & JSON_TYPES or SCALAR_TYPES & ENTITY_TYPES or JSON_TYPES & ENTITY_TYPES
    )
    assert set(TYPE_TEST_TYPES.values()) <= set(StaticType)


def test_column_kind() -> None:
    assert column_kind(S.STRING) is ColumnKind.SCALAR
    assert column_kind(S.NULL) is ColumnKind.SCALAR
    assert column_kind(S.LIST) is ColumnKind.JSON
    assert column_kind(S.DYNAMIC) is ColumnKind.JSON
    assert column_kind(S.NODE) is ColumnKind.NODE
    assert column_kind(S.RELATIONSHIP) is ColumnKind.RELATIONSHIP
    assert column_kind(S.PATH) is ColumnKind.PATH
    query = CompiledQuery(sa.select(sa.literal(1)), {}, ("v",), (ColumnKind.SCALAR,), None)
    assert query.columns == ("v",)


# ── Static types of compiled expressions ─────────────────────────────────────


def _typed(dialect: Dialect, expr: str, params: dict | None = None):
    parameters = Parameters(dialect, param_types(params))
    query = bind(parse(f"RETURN {expr} AS v"))
    typed = ExpressionCompiler(dialect, parameters).compile(query.parts[-1].items[0].expr)
    return typed, parameters


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("1", S.INTEGER),
        ("1.0", S.FLOAT),
        ("'a'", S.STRING),
        ("true", S.BOOLEAN),
        ("null", S.NULL),
        ("[1]", S.LIST),
        ("{a: 1}", S.MAP),
        ("$i", S.INTEGER),
        ("$l", S.LIST),
        ("$m", S.MAP),
        ("$n", S.NULL),
        ("$m.k", S.DYNAMIC),
        ("$l[0]", S.DYNAMIC),
        ("$l[0..1]", S.LIST),
        ("1 + 2", S.INTEGER),
        ("1 + 2.0", S.FLOAT),
        ("7 / 2", S.INTEGER),
        ("2 ^ 2", S.FLOAT),
        ("'a' + 1", S.STRING),
        ("[1] + 1", S.LIST),
        ("$m.k + 1", S.DYNAMIC),
        ("1 < 2", S.BOOLEAN),
        ("$m.k = 1", S.BOOLEAN),
        ("NOT true", S.BOOLEAN),
        ("'a' STARTS WITH 'b'", S.BOOLEAN),
        ("1 IN $l", S.BOOLEAN),
        ("$m.k IS NULL", S.BOOLEAN),
        ("1 IS :: INTEGER", S.BOOLEAN),
        ("CASE WHEN true THEN 1 ELSE 2 END", S.INTEGER),
        ("CASE WHEN true THEN 1 ELSE 'a' END", S.DYNAMIC),
        ("CASE WHEN true THEN 1 END", S.INTEGER),
        ("[x IN $l | x]", S.LIST),
        ("all(x IN $l WHERE x > 1)", S.BOOLEAN),
        ("count(*)", S.INTEGER),
    ],
)
@pytest.mark.parametrize("dialect", [PostgresDialect(), SqliteDialect()], ids=lambda d: d.name)
def test_static_types(dialect: Dialect, expr: str, expected: StaticType) -> None:
    typed, _ = _typed(dialect, expr, {"i": 1, "l": [1], "m": {"k": 1}, "n": None})
    assert typed.type is expected


def test_missing_parameter() -> None:
    with pytest.raises(CypherSyntaxError, match="Expected parameter"):
        _typed(SqliteDialect(), "$q + 1")


@pytest.mark.parametrize(
    "expr", ["1 + true", "'a' - 1", "[1] * 2", "true < 'a' AND 1", "-'a'", "1 AND true"]
)
def test_type_errors(expr: str) -> None:
    with pytest.raises(CypherSyntaxError):
        _typed(SqliteDialect(), expr)


@pytest.mark.parametrize(("dialect", "sa_dialect"), DIALECTS, ids=lambda d: getattr(d, "name", ""))
def test_no_value_in_the_sql(dialect: Dialect, sa_dialect) -> None:
    """Literals and parameters are bound (4.1 rules 1-2); the SQL depends on types only (D21)."""
    expr = "$q + 'secret-literal' + toString(424242) + [x IN ['zz-in-list'] | x][0]"
    typed, parameters = _typed(dialect, expr, {"q": "first"})
    sql = str(sa.select(typed.sql).compile(dialect=sa_dialect))
    for value in ("secret-literal", "424242", "zz-in-list", "first"):
        assert value not in sql
    for q in ("", "ab", "riesgo"):
        again, _ = _typed(dialect, expr, {"q": q})
        assert str(sa.select(again.sql).compile(dialect=sa_dialect)) == sql
    assert parameters.values({"q": "x"})[next(iter(parameters.cypher_names))] == "x"
