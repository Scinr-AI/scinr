"""Tests of ``cypher/functions.py``: the explicit function table (00-maestro 4.4, 5.1.5, 5.1.6).

No database: the SQL is compiled to text with the SQLAlchemy dialects of both engines. The
results of running the functions are in ``tests/sql/test_cypher_expressions.py``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite

from scinr.newton.cypher import ir
from scinr.newton.cypher.binder import bind
from scinr.newton.cypher.compile.expressions import (
    FUNCTION_COMPILERS,
    ExpressionCompiler,
    Parameters,
)
from scinr.newton.cypher.functions import FORBIDDEN_SQL_FUNCTIONS, FUNCTIONS, lookup
from scinr.newton.cypher.parser import parse
from scinr.newton.cypher.types import StaticType, param_types
from scinr.newton.exceptions import CypherSyntaxError, CypherUnsupportedError
from scinr.newton.sql.dialect import Dialect, PostgresDialect, SqliteDialect

CYPHER_SOURCE = Path(__file__).resolve().parents[3] / "src" / "scinr" / "newton" / "cypher"

#: 00-maestro 4.4, "Contenido mínimo de la Fase A" (lowercase, as the binder writes them).
PHASE_A = {
    "count", "sum", "avg", "min", "max", "collect",
    "coalesce", "size", "length", "type", "labels", "keys", "properties", "startnode",
    "endnode", "nodes", "relationships", "head", "last", "tail", "isempty", "range",
    "tolower", "toupper", "trim", "ltrim", "rtrim", "replace", "substring", "left", "right",
    "split", "reverse", "tostring",
    "tointeger", "tofloat", "toboolean", "tointegerornull", "tofloatornull",
    "tobooleanornull", "tostringornull",
    "abs", "ceil", "floor", "round", "sign", "sqrt",
    "elementid",
}  # fmt: skip

#: One valid call of every function that compiles without a clause scope.
SAMPLE_CALLS = {
    "count": "count($x)",
    "sum": "sum($i)",
    "avg": "avg($f)",
    "min": "min($s)",
    "max": "max($d.k)",
    "collect": "collect(DISTINCT $d.k)",
    "coalesce": "coalesce($s, $i, $d.k)",
    "size": "size($l)",
    "keys": "keys($d)",
    "properties": "properties($d)",
    "head": "head($l)",
    "last": "last($l)",
    "tail": "tail($l)",
    "isempty": "isEmpty($d.k)",
    "range": "range($i, 10, 2)",
    "tolower": "toLower($s)",
    "toupper": "toUpper($s)",
    "trim": "trim($s)",
    "ltrim": "ltrim($s)",
    "rtrim": "rtrim($s)",
    "btrim": "trim(BOTH 'x' FROM $s)",
    "replace": "replace($s, 'a', 'b')",
    "substring": "substring($s, 1, 2)",
    "left": "left($s, 2)",
    "right": "right($s, 2)",
    "split": "split($s, ',')",
    "reverse": "reverse($d.k)",
    "tostring": "toString($d.k)",
    "tostringornull": "toStringOrNull($l)",
    "tointeger": "toInteger($d.k)",
    "tointegerornull": "toIntegerOrNull($s)",
    "tofloat": "toFloat($s)",
    "tofloatornull": "toFloatOrNull($d.k)",
    "toboolean": "toBoolean($s)",
    "tobooleanornull": "toBooleanOrNull($i)",
    "abs": "abs($d.k)",
    "ceil": "ceil($f)",
    "floor": "floor($i)",
    "round": "round($f, 2)",
    "sign": "sign($f)",
    "sqrt": "sqrt($i)",
}

PARAMS = {"x": None, "i": 1, "f": 1.5, "s": "a", "l": [1], "d": {"k": 1}}

DIALECTS = [(PostgresDialect(), postgresql.psycopg.dialect()), (SqliteDialect(), sqlite.dialect())]


def _return_expr(text: str) -> ir.Expr:
    query = bind(parse(text))
    return query.parts[-1].items[0].expr


def _compile(dialect: Dialect, expr: str) -> str:
    """The SQL text of ``RETURN <expr>`` (bound parameters as placeholders)."""
    parameters = Parameters(dialect, param_types(PARAMS))
    typed = ExpressionCompiler(dialect, parameters).compile(_return_expr(f"RETURN {expr} AS v"))
    sa_dialect = dict((type(d), s) for d, s in DIALECTS)[type(dialect)]
    return str(sa.select(typed.sql).compile(dialect=sa_dialect))


def _forbidden_pattern() -> re.Pattern[str]:
    names = [
        re.escape(name[:-1]) + r"\w*" if name.endswith("*") else re.escape(name) + r"\b"
        for name in FORBIDDEN_SQL_FUNCTIONS
    ]
    return re.compile(r"\b(?:" + "|".join(names) + ")", re.IGNORECASE)


# ── The table ────────────────────────────────────────────────────────────────


def test_every_function_has_a_compiler_and_nothing_else_does() -> None:
    assert set(FUNCTIONS) == set(FUNCTION_COMPILERS)


def test_aggregates_match_the_ir() -> None:
    aggregates = {name for name, spec in FUNCTIONS.items() if spec.aggregate}
    assert aggregates == set(ir.AGGREGATE_FUNCTIONS)


def test_phase_a_functions_are_present() -> None:
    assert PHASE_A <= set(FUNCTIONS)
    assert all(FUNCTIONS[name].phase == "A" for name in PHASE_A)


def test_names_are_lowercase_and_specs_consistent() -> None:
    for name, spec in FUNCTIONS.items():
        assert name == spec.name == name.lower()
        assert spec.min_args >= 1
        assert spec.max_args is None or spec.max_args >= spec.min_args
        assert spec.arg_types


def test_sample_calls_cover_every_scope_free_function() -> None:
    scope_free = {n for n, s in FUNCTIONS.items() if s.phase == "A" and not s.entity}
    assert set(SAMPLE_CALLS) == scope_free


# ── lookup ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["pg_sleep", "sleep", "apoc.text.join", "nextval", "foo"])
def test_unknown_functions_are_unsupported(name: str) -> None:
    with pytest.raises(CypherUnsupportedError) as info:
        lookup(name, 1, distinct=False)
    assert info.value.reason == "unsupported"


@pytest.mark.parametrize("name", ["percentilecont", "percentiledisc", "stdev", "stdevp"])
def test_phase_b_functions(name: str) -> None:
    spec = FUNCTIONS[name]
    with pytest.raises(CypherUnsupportedError) as info:
        lookup(name, spec.min_args, distinct=False)
    assert info.value.reason == "phase_b"


def test_arity_and_distinct() -> None:
    assert lookup("substring", 2, distinct=False).name == "substring"
    assert lookup("coalesce", 30, distinct=False).name == "coalesce"
    with pytest.raises(CypherSyntaxError):
        lookup("left", 1, distinct=False)
    with pytest.raises(CypherSyntaxError):
        lookup("tolower", 2, distinct=False)
    with pytest.raises(CypherSyntaxError):
        lookup("tolower", 1, distinct=True)
    assert lookup("count", 1, distinct=True).aggregate


@pytest.mark.parametrize(
    "expr",
    ["toUpper(1)", "abs('a')", "size(1)", "left('abc', 'x')", "range(1, 2.5)", "head('abc')"],
)
def test_argument_type_mismatch(expr: str) -> None:
    with pytest.raises(CypherSyntaxError, match="Type mismatch"):
        _compile(SqliteDialect(), expr)


def test_unknown_function_in_a_query_is_rejected() -> None:
    with pytest.raises(CypherUnsupportedError) as info:
        _compile(PostgresDialect(), "pg_sleep(1)")
    assert info.value.reason == "unsupported"


def test_round_with_mode_is_phase_b() -> None:
    with pytest.raises(CypherUnsupportedError) as info:
        _compile(PostgresDialect(), "round(1.5, 0, 'HALF_UP')")
    assert info.value.reason == "phase_b"


@pytest.mark.parametrize("dialect", [PostgresDialect(), SqliteDialect()], ids=lambda d: d.name)
def test_entity_functions_need_a_scope(dialect: Dialect) -> None:
    for name in ("labels", "type", "nodes", "elementid", "startnode", "length"):
        assert FUNCTIONS[name].entity
    with pytest.raises(CypherUnsupportedError):
        _compile(dialect, "labels($d.k)")
    assert _compile(dialect, "labels(null)")  # NULL in, NULL out: no scope needed


@pytest.mark.parametrize("dialect", [PostgresDialect(), SqliteDialect()], ids=lambda d: d.name)
def test_reduce_compiles_to_a_recursive_cte(dialect: Dialect) -> None:
    expr = "reduce(acc = 0, x IN $l | acc + x)"
    assert "RECURSIVE" in _compile(dialect, expr).upper()


def test_reduce_needs_a_recent_sqlite(monkeypatch: pytest.MonkeyPatch) -> None:
    """Older SQLite overflows its parser stack on the statements of real queries (WP12)."""
    import sqlite3

    expr = "reduce(acc = 0, x IN $l | acc + x)"
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 45, 3))
    with pytest.raises(CypherUnsupportedError, match=r"SQLite 3\.46") as info:
        _compile(SqliteDialect(), expr)
    assert info.value.reason == "unsupported"
    assert "RECURSIVE" in _compile(PostgresDialect(), expr).upper()
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 46, 0))
    assert "RECURSIVE" in _compile(SqliteDialect(), expr).upper()


# ── 5.1.6: forbidden SQL functions ───────────────────────────────────────────


def test_forbidden_pattern_matches_what_it_should() -> None:
    pattern = _forbidden_pattern()
    for sql in ("SELECT pg_sleep(1)", "lo_import(x)", "dblink_exec(a)", "TXID_CURRENT()"):
        assert pattern.search(sql), sql
    for sql in ("SELECT lower(x)", "flo_x", "json_each(v)", "slot(x)"):
        assert not pattern.search(sql), sql


def test_no_forbidden_function_is_in_the_table() -> None:
    pattern = _forbidden_pattern()
    assert not [name for name in FUNCTIONS if pattern.fullmatch(name)]


@pytest.mark.parametrize("dialect", [d for d, _ in DIALECTS], ids=lambda d: d.name)
@pytest.mark.parametrize("name", sorted(SAMPLE_CALLS))
def test_no_forbidden_function_in_the_compiled_sql(dialect: Dialect, name: str) -> None:
    sql = _compile(dialect, SAMPLE_CALLS[name])
    assert not _forbidden_pattern().search(sql), sql


@pytest.mark.parametrize("dialect", [d for d, _ in DIALECTS], ids=lambda d: d.name)
@pytest.mark.parametrize(
    "expr",
    [
        "[x IN $l WHERE x > 1 | x * 2]",
        "all(x IN $l WHERE x > 0)",
        "$d.k + 1 > $i",
        "$l[1..] + $l",
        "CASE $d.k WHEN 1 THEN 'a' ELSE $s END",
        "{a: $d.k, b: [1, $s]}.a",
        "$s =~ 'a.*' AND $s STARTS WITH 'a'",
        "$d.k IS :: STRING",
        "$i IN $l",
    ],
)
def test_no_forbidden_function_in_operators(dialect: Dialect, expr: str) -> None:
    sql = _compile(dialect, expr)
    assert not _forbidden_pattern().search(sql), sql


def test_no_forbidden_function_in_the_translator_source() -> None:
    pattern = _forbidden_pattern()
    offenders = []
    for path in sorted(CYPHER_SOURCE.rglob("*.py")):
        if path.name == "functions.py":
            continue  # the list itself
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line):
                offenders.append(f"{path.name}:{number}: {line.strip()}")
    assert not offenders


def test_no_function_name_comes_from_the_query() -> None:
    """00-maestro 4.4 rule 1 / 5.1.5: no ``getattr(sa.func, ...)`` or ``sa.func[...]``."""
    forbidden = re.compile(
        r"getattr\(\s*(?:sa\.)?func\b|(?:sa\.)?func\[|sa\.text\(|literal_column\("
    )
    offenders = [
        f"{path.relative_to(CYPHER_SOURCE)}:{number}"
        for path in sorted(CYPHER_SOURCE.rglob("*.py"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if forbidden.search(line)
    ]
    assert not offenders


def test_parameter_map_keys_are_rejected() -> None:
    """A map key like ``$n`` would forge an entity reference (4.6)."""
    with pytest.raises(CypherUnsupportedError):
        _compile(PostgresDialect(), "{`$n`: ['Document', 'k']}")


def test_static_result_types() -> None:
    dialect = SqliteDialect()
    parameters = Parameters(dialect, param_types(PARAMS))
    compiler = ExpressionCompiler(dialect, parameters)

    def type_of(expr: str) -> StaticType:
        return compiler.compile(_return_expr(f"RETURN {expr} AS v")).type

    assert type_of("toUpper($s)") is StaticType.STRING
    assert type_of("sum($i)") is StaticType.INTEGER
    assert type_of("sum($f)") is StaticType.FLOAT
    assert type_of("sum(null)") is StaticType.INTEGER
    assert type_of("abs($f)") is StaticType.FLOAT
    assert type_of("head($l)") is StaticType.DYNAMIC
    assert type_of("collect($s)") is StaticType.LIST
    assert type_of("coalesce($s, 'x')") is StaticType.STRING
    assert type_of("coalesce($s, 1)") is StaticType.DYNAMIC
    assert type_of("reverse($l)") is StaticType.LIST
    assert type_of("round($i)") is StaticType.FLOAT
