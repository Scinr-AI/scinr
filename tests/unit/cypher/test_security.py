"""
tests/unit/cypher/test_security.py -- Security of the Cypher -> SQL translator without a database
(plans/cypher-sql-translator WP11; 00-maestro 5).

The six points of WP11 at the ``translate()`` level, on the SQLAlchemy dialects of both engines
(the same points on real engines, and the structural test over the whole corpus, are in
``tests/sql/test_cypher_security.py``):

1. every write and administration clause is rejected (``reason="write"`` or ``"unsupported"``);
2. injection: quotes, comments, ``;``, backslashes, ``\\x00`` and unicode in string values,
   backtick property names, labels, relationship types, map keys, aliases, variables and
   parameters are either rejected or travel as bound parameters: the SQL text is the same as
   for a harmless value;
3. structural: no literal of the query is in the SQL text, all of them are in the parameters
   (00-maestro 12 examples and a sample of the corpus here; the whole corpus in ``tests/sql``);
4. ``translate`` only ever returns a ``Select``/``CompoundSelect``;
5. forbidden SQL functions (5.1.6) are never reachable, whatever the query calls;
6. read-only execution (needs an engine: ``tests/sql/test_cypher_security.py``).

Plus the limits of 5.4 that WP11 added: repeated expressions (CPU blow-up of nested extended
``CASE``, timing-bounded) and the depth of the path enumeration over tree types.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite

from scinr.newton.cypher import compile as compile_package
from scinr.newton.cypher import ir, translate
from scinr.newton.cypher.binder import _has_aggregate as binder_has_aggregate
from scinr.newton.cypher.binder import bind
from scinr.newton.cypher.compile import STATEMENT_TYPES, CompiledQuery, paths
from scinr.newton.cypher.compile.clauses import _has_aggregate as clauses_has_aggregate
from scinr.newton.cypher.functions import FORBIDDEN_SQL_FUNCTIONS, FUNCTIONS
from scinr.newton.cypher.limits import (
    CEILING_ENUMERATION_HOPS,
    CEILING_UNION_BRANCHES,
    DEFAULT_MAX_ENUMERATION_HOPS,
    DEFAULT_MAX_UNION_BRANCHES,
    MAX_REPEATED_NODES,
    MAX_TREE_ENUMERATION_HOPS,
)
from scinr.newton.cypher.parser import parse
from scinr.newton.exceptions import CypherSyntaxError, CypherUnsupportedError
from scinr.newton.navigation.sql._walk import UNBOUNDED_HOPS
from scinr.newton.sql import tables
from scinr.newton.sql.dialect import Dialect, PostgresDialect, SqliteDialect
from tests.unit.cypher.test_functions import PARAMS as FUNCTION_PARAMS
from tests.unit.cypher.test_functions import SAMPLE_CALLS
from tests.unit.cypher.test_validate import WRITES

DIALECTS = [
    pytest.param(PostgresDialect(), postgresql.psycopg.dialect(), id="postgres"),
    pytest.param(SqliteDialect(), sqlite.dialect(), id="sqlite"),
]

CORPUS = Path(__file__).resolve().parents[2] / "cypher" / "corpus"


def _sql(compiled: CompiledQuery, sa_dialect: Any) -> str:
    return str(compiled.statement.compile(dialect=sa_dialect))


def _flat(values: Any) -> list[Any]:
    """Every scalar inside *values* (lists, tuples and dicts opened, dict keys included)."""
    out: list[Any] = []
    stack = [values]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, list | tuple):
            stack.extend(item)
        else:
            out.append(item)
    return out


def _same(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, float) and math.isnan(a):
        return math.isnan(b)
    return a == b


# ── 1. Writes and administration ─────────────────────────────────────────────

#: More writes, on top of ``test_validate.WRITES`` (which this module reuses).
MORE_WRITES = {
    "LOAD CSV WITH HEADERS": "LOAD CSV WITH HEADERS FROM 'file:///x.csv' AS row CREATE (:A {v: row.v})",
    "SET inside CALL (n)": "MATCH (n) CALL (n) { SET n.x = 1 } RETURN n",
    "IN CONCURRENT TRANSACTIONS": (
        "UNWIND [1, 2] AS x CALL { CREATE (:A) } IN CONCURRENT TRANSACTIONS OF 1 ROW"
    ),
    "MERGE after WITH": "MATCH (n) WITH n MERGE (n)-[:T]->(:B)",
    "SET label RETURN": "MATCH (n:Document) SET n:Frozen RETURN n",
    "CREATE relationship": "MATCH (a), (b) CREATE (a)-[:T {k: 1}]->(b)",
    "DELETE in OPTIONAL CALL": "MATCH (n) OPTIONAL CALL (n) { DELETE n } RETURN 1 AS x",
    "SET += parameter": "MATCH (n) SET n += $props",
    "REMOVE two items": "MATCH (n) REMOVE n.x, n:Y",
    "DETACH DELETE RETURN": "MATCH (n) DETACH DELETE n RETURN count(*) AS c",
    "NODETACH DELETE": "MATCH (n) NODETACH DELETE n",
    "INSERT path": "INSERT (a:A)-[:T]->(b:B)",
    "FOREACH CREATE": "MATCH (n) FOREACH (x IN [1] | CREATE (:A))",
    "write inside COUNT": "MATCH (n) WHERE COUNT { CREATE (m) RETURN m } > 0 RETURN n",
    "write after ;": "MATCH (n) RETURN n; CREATE (m)",
    "write after NEXT": "MATCH (n) RETURN n NEXT CREATE (m)",
    "CREATE OR REPLACE DATABASE": "CREATE OR REPLACE DATABASE foo",
    "CREATE COMPOSITE DATABASE": "CREATE COMPOSITE DATABASE c",
    "ALTER CURRENT USER": "ALTER CURRENT USER SET PASSWORD FROM 'a' TO 'b'",
    "ALTER SERVER": "ALTER SERVER 'abc' SET OPTIONS {modeConstraint: 'PRIMARY'}",
    "DRYRUN REALLOCATE": "DRYRUN REALLOCATE DATABASES",
    "DROP ROLE": "DROP ROLE reader",
    "SHOW TRANSACTIONS": "SHOW TRANSACTIONS",
    "SHOW PROCEDURES": "SHOW PROCEDURES",
    "SHOW FUNCTIONS": "SHOW FUNCTIONS",
    "SHOW USERS": "SHOW USERS",
    "SHOW CURRENT USER": "SHOW CURRENT USER",
    "SHOW PRIVILEGES": "SHOW PRIVILEGES",
}

#: Procedures (which may write) and other ways around the read-only surface.
UNSUPPORTED = {
    "apoc create": "CALL apoc.create.node(['A'], {}) YIELD node RETURN node",
    "apoc runWrite": "CALL apoc.cypher.runWrite('CREATE (n)', {}) YIELD value RETURN value",
    "db procedure": "CALL db.createLabel('X')",
    "dbms procedure": "CALL dbms.killQuery('q-1')",
    "USE": "USE neo4j MATCH (n) RETURN n",
}

#: Prefixes Neo4j would run differently (D9): only ``CYPHER 25`` is accepted.
PREFIXES = [
    "EXPLAIN MATCH (n) RETURN n",
    "PROFILE MATCH (n) RETURN n",
    "CYPHER 5 MATCH (n) RETURN n",
    "CYPHER runtime=slotted MATCH (n) RETURN n",
]

ALL_WRITES = {**WRITES, **MORE_WRITES}


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
@pytest.mark.parametrize("query", ALL_WRITES.values(), ids=ALL_WRITES.keys())
def test_writes_and_administration_are_rejected(dialect: Dialect, sa_dialect, query) -> None:
    with pytest.raises(CypherUnsupportedError) as info:
        translate(query, {"props": {}}, dialect=dialect)
    assert info.value.reason == "write"


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
@pytest.mark.parametrize("query", UNSUPPORTED.values(), ids=UNSUPPORTED.keys())
def test_procedures_and_use_are_rejected(dialect: Dialect, sa_dialect, query) -> None:
    with pytest.raises(CypherUnsupportedError) as info:
        translate(query, {}, dialect=dialect)
    assert info.value.reason == "unsupported"


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
@pytest.mark.parametrize("query", PREFIXES)
def test_other_prefixes_are_rejected(dialect: Dialect, sa_dialect, query) -> None:
    with pytest.raises(CypherSyntaxError):
        translate(query, {}, dialect=dialect)


# ── 2. Injection ─────────────────────────────────────────────────────────────

#: Values that would break out of a SQL string, identifier, comment or statement if they were
#: pasted into the SQL text, and the placeholder syntax of both drivers.
PAYLOADS = [
    "'",
    '"',
    "' OR '1'='1",
    "x'; DROP TABLE documents; --",
    '"; DROP TABLE "edges"; --',
    "-- comment",
    "/* c */",
    "*/ SELECT 1 /*",
    ";",
    "\\",
    "\\'",
    "a\x00b",
    "ñ😀‮\u0000",
    "%(p1)s",
    ":p1",
    "?",
    "$1",
    "`",
    "a``b",
]
HARMLESS = "zz"


def cypher_string(value: str) -> str:
    """*value* as a Cypher string literal."""
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def cypher_name(value: str) -> str:
    """*value* as a backtick-quoted Cypher name."""
    return "`" + value.replace("`", "``") + "`"


#: Contexts where any value is valid Cypher: ``(query, params)`` for a value.
BOUND_CONTEXTS = {
    "string literal": lambda v: (
        f"MATCH (d:Document) WHERE d.name = {cypher_string(v)} "
        f"RETURN {cypher_string(v)} AS v, d.name STARTS WITH {cypher_string(v)} AS w",
        {},
    ),
    "string literal in a list": lambda v: (
        f"MATCH (d:Document) WHERE d.name IN [{cypher_string(v)}, 'x'] RETURN d.name AS v",
        {},
    ),
    "parameter value": lambda v: (
        "MATCH (m:ModelInstance) WHERE m.name = $p AND m.model_class = $p "
        "RETURN $p AS v, m[$p] AS w",
        {"p": v},
    ),
    "parameter list": lambda v: (
        "MATCH (d:Document) WHERE d.name IN $l RETURN d.name AS v",
        {"l": [v, v + v]},
    ),
    "parameter map key": lambda v: ("RETURN $m AS m, $m[$k] AS v", {"m": {v: v}, "k": v}),
    "parameter name": lambda v: (f"RETURN ${cypher_name(v)} AS v", {v: 1}),
    "label": lambda v: (f"MATCH (n:{cypher_name(v)}) RETURN n", {}),
    "label test": lambda v: (f"MATCH (n:Document) WHERE n:{cypher_name(v)} RETURN n", {}),
    "relationship type": lambda v: (
        f"MATCH (a)-[r:{cypher_name(v)}]->(b) RETURN count(r) AS c",
        {},
    ),
    "alias": lambda v: (f"RETURN 1 AS {cypher_name(v)}", {}),
    "variable": lambda v: (
        f"MATCH ({cypher_name(v)}:Document) RETURN {cypher_name(v)}.name AS n",
        {},
    ),
    "comment": lambda v: (
        f"MATCH (d:Document) /* {v.replace('*/', '')} */ RETURN d.name AS n // {v}\n",
        {},
    ),
}

#: Contexts that become SQL names or JSON paths: anything but an identifier is rejected.
NAME_CONTEXTS = {
    "property key": lambda v: f"MATCH (d:Document) RETURN d.{cypher_name(v)} AS v",
    "property key in a pattern": lambda v: f"MATCH (d:Document {{{cypher_name(v)}: 1}}) RETURN d",
    "property key on a value": lambda v: f"WITH {{a: 1}} AS m RETURN m.{cypher_name(v)} AS v",
    "map key": lambda v: f"RETURN {{{cypher_name(v)}: 1}} AS m",
    "map projection key": lambda v: f"MATCH (d:Document) RETURN d {{ {cypher_name(v)}: 1 }} AS m",
    "map projection property": lambda v: (
        f"MATCH (d:Document) RETURN d {{ .{cypher_name(v)} }} AS m"
    ),
    "literal key": lambda v: f"MATCH (d:Document) RETURN d[{cypher_string(v)}] AS v",
}


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
@pytest.mark.parametrize("context", BOUND_CONTEXTS)
def test_injected_values_are_bound_and_do_not_change_the_sql(
    dialect: Dialect, sa_dialect, context: str
) -> None:
    """The SQL text of every payload is the one of a harmless value (D21), and a value of
    the query is in the parameters, never in the text."""
    make = BOUND_CONTEXTS[context]
    query, params = make(HARMLESS)
    expected = _sql(translate(query, params, dialect=dialect), sa_dialect)
    for payload in PAYLOADS:
        query, params = make(payload)
        if context == "parameter map key" and payload.startswith("$"):
            with pytest.raises(CypherUnsupportedError, match="reserved"):  # 4.6.1
                translate(query, params, dialect=dialect)
            continue
        compiled = translate(query, params, dialect=dialect)
        assert isinstance(compiled.statement, STATEMENT_TYPES)
        assert _sql(compiled, sa_dialect) == expected, payload
        if context in {"string literal", "string literal in a list", "relationship type"}:
            assert payload in _flat(compiled.params), payload
        if context == "parameter value":
            assert payload in _flat(compiled.params), payload
        if context == "alias":
            assert compiled.columns == (payload,)


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
@pytest.mark.parametrize("context", NAME_CONTEXTS)
def test_injected_names_are_rejected(dialect: Dialect, sa_dialect, context: str) -> None:
    make = NAME_CONTEXTS[context]
    translate(make("ok_name"), {}, dialect=dialect)  # the context itself is supported
    for payload in PAYLOADS:
        with pytest.raises(CypherUnsupportedError) as info:
            translate(make(payload), {}, dialect=dialect)
        assert info.value.reason == "unsupported", payload


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
def test_reserved_map_keys_in_parameters_are_rejected(dialect: Dialect, sa_dialect) -> None:
    """A parameter map with a ``$`` key could pose as an entity reference (4.6.1)."""
    for key in ("$n", "$r", "$p", "$anything"):
        with pytest.raises(CypherUnsupportedError):
            translate("RETURN $m AS m", {"m": {"a": [{key: ["Document", "k"]}]}}, dialect=dialect)


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
def test_identifiers_of_the_sql_never_come_from_the_query(dialect: Dialect, sa_dialect) -> None:
    """5.1.3: names in the SQL are catalog names or generated ones, whatever the query calls
    its variables, aliases and labels."""
    query = (
        "MATCH (zqvar:Document)-[zqrel:HAS_STRUCTURE]->(zqnode:StructureNode) "
        "WITH zqvar, count(zqnode) AS zqcount "
        "RETURN zqvar.name AS zqalias, zqcount ORDER BY zqcount"
    )
    sql = _sql(translate(query, {}, dialect=dialect), sa_dialect)
    assert "zq" not in sql
    assert "Document" not in sql and "HAS_STRUCTURE" not in sql and "StructureNode" not in sql


# ── 3. Structural: literals ──────────────────────────────────────────────────


def _literals(query: str) -> list[Any]:
    """The non-null literals of *query* (``ir.Lit``, lists and maps included)."""
    return [
        node.value
        for node in ir.walk(bind(parse(query)))
        if isinstance(node, ir.Lit) and node.value is not None
    ]


#: Numbers the SQL text may hold that no query put there: SQLAlchemy writes ``SELECT 1`` in
#: ``EXISTS`` and SQLite renders the booleans of the compiler as ``0``/``1``.
FIXED_NUMBERS = {"0", "1"}


def check_literals(query: str, params: dict[str, Any], dialect: Dialect, sa_dialect) -> str:
    """Assert 5.1.2 and 5.1.4 for *query*: a ``SELECT``, no literal in the SQL text, every
    literal in the params. Returns the SQL text."""
    compiled = translate(query, params, dialect=dialect)
    assert isinstance(compiled.statement, STATEMENT_TYPES)
    sql = _sql(compiled, sa_dialect)
    assert "'" not in sql, f"a string literal in the SQL of {query!r}"
    # Numbers outside placeholders, names and quoted names.
    rest = re.sub(r'%\(\w+\)s|:\w+|"[^"]*"|[A-Za-z_][\w$]*', " ", sql)
    numbers = set(re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", rest))
    bound = _flat(compiled.params)
    for value in _literals(query):
        assert any(_same(value, b) for b in bound), f"{value!r} not bound in {query!r}"
        if isinstance(value, int | float) and not isinstance(value, bool):
            assert str(value) not in numbers - FIXED_NUMBERS, f"{value!r} inline in {query!r}"
    return sql


#: 00-maestro 12 (input and guard output) and constructions with many literal kinds.
LITERAL_QUERIES = [
    (
        "MATCH (d:Document {latest: true})-[:HAS_STRUCTURE]->(s:StructureNode) "
        "WHERE s.title CONTAINS 'riesgo' "
        "RETURN d.name AS doc, count(s) AS n ORDER BY n DESC LIMIT 10",
        {},
    ),
    (
        "CYPHER 25 MATCH (d:Document {latest: true} WHERE d.tenant_id IN $__scope_tenants)\n"
        "  -[:HAS_STRUCTURE]->(s:StructureNode WHERE s.tenant_id IN $__scope_tenants)\n"
        "WHERE s.title CONTAINS $__scope_s0\n"
        "RETURN d.name AS doc, count(s) AS n ORDER BY n DESC LIMIT 10",
        {"__scope_tenants": ["acme", "__public__"], "__scope_s0": "riesgo"},
    ),
    (
        "MATCH (s:StructureNode)(()-[:IS_COMPOSED_OF]->()){1,3}(c) RETURN s.title, c.title LIMIT 5",
        {},
    ),
    (
        "MATCH (mi:ModelInstance)-[:HAS_ENTITY]->(e) WHERE toLower(e.value) = 'acme' RETURN mi.uid",
        {},
    ),
    (
        "UNWIND [12345, 2.5e10, -7, 'tx', true, false, null, [987, 'ly']] AS x "
        "WITH x, {k: 4242, s: 'mapv'} AS m "
        "RETURN x, m.k + 31337 AS k, substring('abcdef', 3, 2) AS s, "
        "CASE x WHEN 55 THEN 'five' WHEN > 66 THEN 'big' ELSE 'other' END AS c, "
        "range(1000, 1010, 3) AS r, round(3.14159, 3) AS p "
        "ORDER BY k SKIP 2 LIMIT 77",
        {},
    ),
    (
        "MATCH (d:Document) WHERE d.version >= 98765 AND d.name =~ 'a.*b' "
        "AND EXISTS { MATCH (d)-[:HAS_STRUCTURE]->(s) WHERE s.title = 'sub' } "
        "RETURN COUNT { (d)-->() } + 4040 AS c, [x IN [11, 22, 33] WHERE x > 15 | x * 99] AS l",
        {},
    ),
]


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
@pytest.mark.parametrize("index", range(len(LITERAL_QUERIES)))
def test_no_literal_in_the_sql_text(dialect: Dialect, sa_dialect, index: int) -> None:
    query, params = LITERAL_QUERIES[index]
    check_literals(query, params, dialect, sa_dialect)


def _corpus_sample(name: str, every: int) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()
    with (CORPUS / f"{name}.jsonl").open(encoding="utf-8") as lines:
        for line in lines:
            record = json.loads(line)
            if record["query"] not in seen:
                seen.add(record["query"])
                if len(seen) % every == 0:
                    out.append((record["query"], record.get("params") or {}))
    return out


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
def test_no_literal_in_the_sql_text_corpus_sample(dialect: Dialect, sa_dialect) -> None:
    """One query in 40 of each corpus file (all of them: ``tests/sql/test_cypher_security.py``)."""
    checked = 0
    for name in ("library", "guard", "fuzz"):
        for query, params in _corpus_sample(name, 40):
            try:
                check_literals(query, params, dialect, sa_dialect)
            except (CypherSyntaxError, CypherUnsupportedError):
                continue
            checked += 1
    assert checked >= 50


# ── 4. Only SELECT ───────────────────────────────────────────────────────────


def test_the_statement_types_are_select_only() -> None:
    assert STATEMENT_TYPES == (sa.Select, sa.CompoundSelect)


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
@pytest.mark.parametrize(
    "statement",
    [
        sa.insert(tables.documents).values(_key="k"),
        sa.update(tables.documents).values(name="x"),
        sa.delete(tables.documents),
        sa.text("SELECT 1"),
        sa.text("DELETE FROM documents"),
        sa.schema.DropTable(tables.documents),
        sa.select(sa.literal(1)).subquery(),
        sa.select(sa.literal(1)).cte("c"),
    ],
    ids=["insert", "update", "delete", "text select", "text delete", "ddl", "subquery", "cte"],
)
def test_translate_refuses_anything_but_a_select(
    dialect: Dialect, sa_dialect, statement, monkeypatch
) -> None:
    """5.1.2: even a compiler that went wrong cannot hand out another statement."""
    real = compile_package.compile_query

    def broken(plan, dl, params):
        compiled = real(plan, dl, params)
        return CompiledQuery(statement, compiled.params, compiled.columns, compiled.hydration, None)

    monkeypatch.setattr(compile_package, "compile_query", broken)
    with pytest.raises(CypherUnsupportedError, match="read-only") as info:
        translate("MATCH (d:Document) RETURN d.name AS n", {}, dialect=dialect)
    assert info.value.reason == "unsupported"


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
def test_unions_and_subqueries_are_selects(dialect: Dialect, sa_dialect) -> None:
    for query in (
        "RETURN 1 AS x UNION RETURN 2 AS x",
        "MATCH (d:Document) CALL (d) { MATCH (d)-->(s) RETURN count(s) AS c } RETURN c",
        "MATCH (d:Document) RETURN COLLECT { MATCH (d)-->(s) RETURN s.title } AS t",
        "MATCH p = (a:StructureNode)-[:HAS_CHILD*1..3]->(b) RETURN p",
        "MATCH ANY SHORTEST (a:ModelInstance)-[:R]->+(b:ModelInstance) RETURN a, b",
        "MATCH (d:Document) FINISH",
    ):
        compiled = translate(query, {}, dialect=dialect)
        assert isinstance(compiled.statement, STATEMENT_TYPES), query


# ── 5. Forbidden SQL functions ───────────────────────────────────────────────


def forbidden_pattern() -> re.Pattern[str]:
    names = [
        re.escape(name[:-1]) + r"\w*" if name.endswith("*") else re.escape(name) + r"\b"
        for name in FORBIDDEN_SQL_FUNCTIONS
    ]
    return re.compile(r"\b(?:" + "|".join(names) + ")", re.IGNORECASE)


def test_the_forbidden_list_is_the_one_of_the_plan() -> None:
    assert set(FORBIDDEN_SQL_FUNCTIONS) == {
        "pg_sleep",
        "set_config",
        "current_setting",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "lo_*",
        "dblink*",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "nextval",
        "setval",
        "txid_*",
        "load_extension",
    }


CALLS_OF_FORBIDDEN = [
    "pg_sleep(1)",
    "PG_SLEEP(1)",
    "`pg_sleep`(1)",
    "set_config('a', 'b', false)",
    "current_setting('x')",
    "pg_read_file('/etc/passwd')",
    "pg_read_binary_file('/etc/passwd')",
    "pg_ls_dir('/')",
    "lo_import('/etc/passwd')",
    "lo_export(1, '/tmp/x')",
    "dblink('a', 'b')",
    "dblink_exec('a', 'b')",
    "pg_terminate_backend(1)",
    "pg_cancel_backend(1)",
    "nextval('s')",
    "setval('s', 1)",
    "txid_current()",
    "load_extension('x')",
    "sleep(1)",
    "randomblob(10)",
    "apoc.util.sleep(1)",
    "db.labels()",
]


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
@pytest.mark.parametrize("call", CALLS_OF_FORBIDDEN)
def test_a_forbidden_function_cannot_be_called(dialect: Dialect, sa_dialect, call: str) -> None:
    with pytest.raises(CypherUnsupportedError) as info:
        translate(f"RETURN {call} AS x", {}, dialect=dialect)
    assert info.value.reason == "unsupported"


#: A call of every function of the table (entity functions on a path ``p = (n)-[r]->(s)``).
ENTITY_CALLS = {
    "labels": "labels(n)",
    "type": "type(r)",
    "startnode": "startNode(r)",
    "endnode": "endNode(r)",
    "nodes": "nodes(p)",
    "relationships": "relationships(p)",
    "length": "length(p)",
    "elementid": "elementId(n)",
    "percentilecont": "percentileCont($f, 0.5)",
    "percentiledisc": "percentileDisc($i, 0.5)",
    "stdev": "stdev($f)",
    "stdevp": "stdevP($f)",
}


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
def test_no_function_of_the_table_emits_a_forbidden_function(dialect: Dialect, sa_dialect) -> None:
    calls = {**SAMPLE_CALLS, **ENTITY_CALLS}
    assert set(FUNCTIONS) <= set(calls)
    pattern = forbidden_pattern()
    phase_b = {name for name, spec in FUNCTIONS.items() if spec.phase == "B"}
    skipped: set[str] = set()
    compiled_any = 0
    for name, call in calls.items():
        query = f"MATCH p = (n:Document)-[r:HAS_STRUCTURE]->(s) RETURN {call} AS v"
        try:
            sql = _sql(translate(query, FUNCTION_PARAMS, dialect=dialect), sa_dialect)
        except CypherUnsupportedError as exc:
            # Only a Phase B function may give no SQL (WP12: never skip one silently; once
            # it is compiled, its SQL is scanned like the others).
            assert name in phase_b and exc.reason == "phase_b", (name, exc.reason, str(exc))
            skipped.add(name)
            continue
        compiled_any += 1
        assert not pattern.search(sql), (name, sql)
    assert skipped == phase_b & set(calls)
    assert compiled_any >= len(SAMPLE_CALLS)


# ── Limits (5.4) added by WP11: repeated expressions ─────────────────────────


def nested_case(levels: int, conditions: int = 3, subject: str = "d.n") -> str:
    """``CASE <CASE ... END> WHEN > 0 THEN 0 WHEN > 1 THEN 1 ... ELSE -1 END``, *levels* deep:
    each level repeats its subject in each of its *conditions* (extended CASE)."""
    expr = subject
    for _ in range(levels):
        alternatives = " ".join(f"WHEN > {j} THEN {j}" for j in range(conditions))
        expr = f"CASE {expr} {alternatives} ELSE -1 END"
    return expr


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
@pytest.mark.parametrize("levels", [10, 12, 20, 40])
def test_nested_extended_case_is_rejected_quickly(dialect: Dialect, sa_dialect, levels) -> None:
    """Before WP11, 12 levels took 8.5 s (x3 per level) before reaching the SQL. 40 levels
    were too deep for the LL parser (``RecursionError`` -> ``limits`` too); the SLL stage of
    the parser (WP14) reaches the binder, whose budget rejects them the same way."""
    query = f"MATCH (d:Document) RETURN {nested_case(levels)} AS x"
    start = time.perf_counter()
    message = (
        "nests expressions too deeply|repeats expressions"
        if levels == 40
        else "repeats expressions"
    )
    with pytest.raises(CypherUnsupportedError, match=message) as info:
        translate(query, {}, dialect=dialect)
    assert info.value.reason == "limits"
    assert time.perf_counter() - start < 2.0


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
def test_nested_extended_case_within_the_limit_still_translates(dialect, sa_dialect) -> None:
    for query in (
        f"MATCH (d:Document) RETURN {nested_case(6)} AS x",
        f"MATCH (d:Document) RETURN {nested_case(2, 20, 'd.n + d.m * 2 - size(d.name)')} AS x",
        f"MATCH (d:Document) WITH d, {nested_case(5)} AS v RETURN v ORDER BY {nested_case(5)}",
    ):
        start = time.perf_counter()
        compiled = translate(query, {}, dialect=dialect)
        _sql(compiled, sa_dialect)
        assert time.perf_counter() - start < 2.0


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
def test_repeated_expressions_are_counted_over_the_whole_query(dialect, sa_dialect) -> None:
    """Each item is under the limit; together they are not (the budget is per query)."""
    one = f"MATCH (d:Document) RETURN {nested_case(6)} AS x0"
    translate(one, {}, dialect=dialect)
    items = ", ".join(f"{nested_case(6)} AS x{i}" for i in range(12))
    start = time.perf_counter()
    with pytest.raises(CypherUnsupportedError) as info:
        translate(f"MATCH (d:Document) RETURN {items}", {}, dialect=dialect)
    assert info.value.reason == "limits"
    assert time.perf_counter() - start < 2.0


def test_the_simple_case_form_does_not_repeat_its_subject() -> None:
    """``CASE x WHEN 1 ... WHEN 2 ...`` keeps one subject: no limit however deep."""
    expr = "d.n"
    for i in range(30):
        expr = f"CASE {expr} WHEN {i} THEN {i} WHEN {i + 1} THEN 0 ELSE -1 END"
    translate(f"MATCH (d:Document) RETURN {expr} AS x", {}, dialect=SqliteDialect())


def _shared_dag(levels: int, bottom: ir.Expr) -> ir.Expr:
    """A ``Case`` DAG whose expanded tree has ``2 ** levels`` copies of *bottom*."""
    expr = bottom
    for _ in range(levels):
        expr = ir.Case(
            None,
            (
                (ir.Compare((expr, ir.Lit(1)), (">",)), ir.Lit(1)),
                (ir.Compare((expr, ir.Lit(2)), ("<",)), ir.Lit(2)),
            ),
            None,
        )
    return expr


@pytest.mark.parametrize("has_aggregate", [binder_has_aggregate, clauses_has_aggregate])
def test_has_aggregate_looks_at_each_shared_node_once(has_aggregate) -> None:
    """2 ** 200 paths: only a traversal that visits each node once finishes."""
    start = time.perf_counter()
    assert has_aggregate(_shared_dag(200, ir.Var("d", ir.VarKind.NODE))) is False
    assert has_aggregate(_shared_dag(200, ir.Func("count", (ir.Var("d"),)))) is True
    assert time.perf_counter() - start < 1.0


def test_the_repeated_nodes_limit() -> None:
    assert MAX_REPEATED_NODES == 50_000


# ── Limits (5.4) added by WP11: enumeration over tree types ──────────────────


def test_the_tree_enumeration_limit_is_the_walk_stand_in() -> None:
    assert MAX_TREE_ENUMERATION_HOPS == UNBOUNDED_HOPS == 64
    # WP12 (owner's decision of 2026-12-02): D14 is a configurable default, with a ceiling.
    assert DEFAULT_MAX_ENUMERATION_HOPS == 12 and DEFAULT_MAX_UNION_BRANCHES == 96
    assert CEILING_ENUMERATION_HOPS == MAX_TREE_ENUMERATION_HOPS
    assert CEILING_UNION_BRANCHES == 256


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
def test_tree_enumeration_depth_limits(dialect: Dialect, sa_dialect) -> None:
    """A named path over tree types is enumerated (one trail per reached node) up to 64 hops
    when directed; above, or undirected beyond 12, it is rejected (``limits``)."""
    accepted = [
        "MATCH p = (s:StructureNode)-[:HAS_CHILD*1..64]->(c) RETURN p",
        "MATCH p = (s:StructureNode)-[:HAS_CHILD*]->(c) RETURN p",
        "MATCH p = (s:StructureNode)<-[:HAS_CHILD*]-(c) RETURN p",
        "MATCH p = (d:Document)-[:HAS_STRUCTURE|HAS_CHILD*1..]->(c) RETURN p",
        "MATCH p = (s:StructureNode)-[:HAS_CHILD*1..12]-(c) RETURN p",
        # Not enumerated (reach, UNION): any bound, any direction (with option A of WP14,
        # on since 2026-12-02, only when the rows do not count).
        "MATCH (s:StructureNode)-[:HAS_CHILD*]-(c) RETURN DISTINCT c",
        "MATCH (d:Document)-[:HAS_STRUCTURE|HAS_CHILD*1..1000]->(c) RETURN DISTINCT c",
        "MATCH (d:Document) WHERE EXISTS { (d)-[:HAS_STRUCTURE|HAS_CHILD*1..1000]->(c) } RETURN d",
    ]
    counted = [
        ("MATCH (s:StructureNode)-[:HAS_CHILD*]-(c) RETURN c", "directed"),
        ("MATCH (d:Document)-[:HAS_STRUCTURE|HAS_CHILD*1..1000]->(c) RETURN c", "64"),
    ]
    if not paths._TREE_REACH_ONLY_WHEN_FREE:
        accepted += [query for query, _ in counted]
    rejected = [
        ("MATCH p = (s:StructureNode)-[:HAS_CHILD*1..65]->(c) RETURN p", "64"),
        ("MATCH p = (s:StructureNode)-[:HAS_CHILD*1..1000000]->(c) RETURN p", "64"),
        ("MATCH (s:StructureNode)-[r:HAS_CHILD*1..100]->(c) RETURN size(r)", "64"),
        ("MATCH p = (s:StructureNode)-[:HAS_CHILD*1..13]-(c) RETURN p", "directed"),
        ("MATCH p = (s:StructureNode)-[:HAS_CHILD*]-(c) RETURN p", "directed"),
        ("MATCH (s:StructureNode)-[r:HAS_CHILD*]-(c) RETURN r", "directed"),
    ]
    if paths._TREE_REACH_ONLY_WHEN_FREE:
        # The rows count: trails (option A), so the enumeration limits apply.
        rejected += counted
    for query in accepted:
        translate(query, {}, dialect=dialect)
    for query, hint in rejected:
        with pytest.raises(CypherUnsupportedError, match=hint) as info:
            translate(query, {}, dialect=dialect)
        assert info.value.reason == "limits", query
