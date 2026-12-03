"""
tests/sql/test_cypher_security.py -- Security of ``execute_cypher`` on the SQL engines
(plans/cypher-sql-translator WP11; 00-maestro 5).

On a SQLite file and a disposable Postgres schema (``sql_backend``; no test here is skipped on
either engine):

1. writes and administration are refused by ``execute_cypher`` and nothing changes;
2. injection: quotes, comments, ``;``, backslashes, ``\\x00`` and unicode in string literals,
   parameters, labels, relationship types and map keys reach the engine as bound values: the
   query returns exactly what it should (a stored value equal to the payload is found, nothing
   else), or is refused;
3. structural, over the **whole** corpus (``library``, ``guard``, ``fuzz``) and the SQLAlchemy
   dialects of both engines: no literal of a query in its SQL text, every literal in its
   parameters (no database needed);
4. every translation of the corpus is a ``Select``/``CompoundSelect``; a translation that is
   not (a compiler gone wrong) cannot write either (point 6);
5. no SQL of the corpus calls a forbidden function (5.1.6), and calling one is refused;
6. the transaction ``cypher/run.py`` runs in is read-only: an ``INSERT`` (and ``UPDATE``,
   ``DELETE``, DDL) compiled by hand fails inside ``dl.async_read_only(conn)``, and also when
   it reaches ``run_compiled`` as the statement of a translation.

Plus the safety net of the enumeration over tree types (WP11): a cycle in ``HAS_CHILD`` data
does not multiply the trails of a directed path.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite

import scinr.newton.cypher as cypher
from scinr.newton.cypher import cache as cypher_cache
from scinr.newton.cypher.compile import CompiledQuery
from scinr.newton.cypher.values import CypherPath
from scinr.newton.exceptions import CypherSyntaxError, CypherUnsupportedError, NavigationError
from scinr.newton.navigation.sql.navigator import SqlGraphNavigator
from scinr.newton.sql import tables as T
from scinr.newton.sql.dialect import Dialect, PostgresDialect, SqliteDialect
from scinr.newton.sql.engine import get_async_engine, get_sync_engine
from scinr.newton.sql.schema import ensure_schema
from tests.unit.cypher.test_security import (
    PAYLOADS,
    check_literals,
    cypher_name,
    cypher_string,
    forbidden_pattern,
)

MI = "ModelInstance"
SN = "StructureNode"
CORPUS = Path(__file__).resolve().parents[1] / "cypher" / "corpus"

#: Payloads an engine can store (Postgres ``text``/``jsonb`` cannot hold ``\x00``).
STORABLE = [p for p in PAYLOADS if "\x00" not in p]


def _uid(i: int) -> str:
    return f"m{i}"


@pytest.fixture
async def nav(sql_backend) -> Iterator[SqlGraphNavigator]:
    """One ``ModelInstance`` per storable payload (``model_class`` and ``name`` = payload),
    chained by relationships whose type is the payload, plus ``plain`` and a ``HAS_CHILD``
    ring of structure nodes (``s0 -> ... -> s4 -> s0``, a leaf ``l<i>`` under each)."""
    ensure_schema()
    instances = [
        {"uid": _uid(i), "tenant_id": "t", "model_class": p, "props": {"name": p}}
        for i, p in enumerate(STORABLE)
    ] + [{"uid": "plain", "tenant_id": "t", "model_class": "C", "props": {"name": "plain"}}]
    edges = [
        {
            "tenant_id": "t",
            "type": p,
            "src_label": MI,
            "src_key": _uid(i),
            "dst_label": MI,
            "dst_key": "plain",
            "_ident": "",
            "props": {},
        }
        for i, p in enumerate(STORABLE)
    ]
    ring = [f"s{i}" for i in range(RING)]
    nodes = [{"id": key, "tenant_id": "t", "role": "section", "props": {}} for key in ring]
    nodes += [
        {"id": f"l{i}", "tenant_id": "t", "role": "section", "props": {}} for i in range(RING)
    ]
    children = [(ring[i], ring[(i + 1) % RING]) for i in range(RING)]
    children += [(ring[i], f"l{i}") for i in range(RING)]
    edges += [
        {
            "tenant_id": "t",
            "type": "HAS_CHILD",
            "src_label": SN,
            "src_key": a,
            "dst_label": SN,
            "dst_key": b,
            "_ident": "",
            "props": {},
        }
        for a, b in children
    ]
    with get_sync_engine().begin() as connection:
        connection.execute(sa.insert(T.model_instances), instances)
        connection.execute(sa.insert(T.structure_nodes), nodes)
        connection.execute(sa.insert(T.edges), edges)
    cypher_cache.clear_cache()
    navigator = SqlGraphNavigator()
    await navigator.connect()
    try:
        yield navigator
    finally:
        await navigator.close()
        cypher_cache.clear_cache()


RING = 5


def _counts() -> dict[str, int]:
    """Rows of the tables a write could touch (read on a connection of their own)."""
    with get_sync_engine().connect() as connection:
        return {
            table.name: connection.execute(sa.select(sa.func.count()).select_from(table)).scalar()
            for table in (T.model_instances, T.edges, T.structure_nodes, T.documents)
        }


# ── 1. Writes and administration ─────────────────────────────────────────────

WRITES = [
    "MATCH (m:ModelInstance) SET m.name = 'w' RETURN m",
    "MATCH (m:ModelInstance) DETACH DELETE m",
    "CREATE (m:ModelInstance {uid: 'w', tenant_id: 't'})",
    "MERGE (m:ModelInstance {uid: 'w'}) RETURN m",
    "MATCH (m:ModelInstance) REMOVE m.name",
    "MATCH (a:ModelInstance), (b:ModelInstance) CREATE (a)-[:W]->(b)",
    "MATCH (m:ModelInstance) CALL (m) { SET m.x = 1 } RETURN m",
    "MATCH (m:ModelInstance) FOREACH (x IN [1] | SET m.x = x)",
    "LOAD CSV FROM 'file:///etc/passwd' AS row RETURN row",
    "CALL { MATCH (m) DELETE m } IN TRANSACTIONS",
    "DROP DATABASE neo4j",
    "CREATE INDEX FOR (n:ModelInstance) ON (n.name)",
    "SHOW DATABASES",
    "CALL apoc.cypher.runWrite('MATCH (m) DELETE m', {}) YIELD value RETURN value",
    "CALL db.createLabel('X')",
]


async def test_writes_are_refused_and_nothing_changes(nav) -> None:
    before = _counts()
    for query in WRITES:
        with pytest.raises(CypherUnsupportedError) as info:
            await nav.execute_cypher(query)
        assert info.value.reason in {"write", "unsupported"}, query
    assert _counts() == before
    assert (await nav.execute_cypher("MATCH (m:ModelInstance) RETURN count(m)")).rows == [
        (len(STORABLE) + 1,)
    ]


# ── 2. Injection ─────────────────────────────────────────────────────────────


async def _rows(nav, query: str, params: dict[str, Any] | None = None) -> list[tuple[Any, ...]]:
    return (await nav.execute_cypher(query, params)).rows


async def test_injected_values_round_trip(nav, sql_backend) -> None:
    """A literal and a parameter come back exactly as sent (or, for ``\\x00`` on Postgres,
    whose text type cannot hold it, the engine refuses the value)."""
    before = _counts()
    for payload in PAYLOADS:
        query = (
            f"RETURN {cypher_string(payload)} AS a, $p AS b, [$p, {cypher_string(payload)}] AS c"
        )
        if "\x00" in payload and sql_backend.backend == "postgres":
            with pytest.raises(NavigationError):
                await _rows(nav, query, {"p": payload})
            continue
        assert await _rows(nav, query, {"p": payload}) == [(payload, payload, [payload, payload])]
    assert _counts() == before


async def test_injected_values_match_only_themselves(nav) -> None:
    """Equality on a typed column (``model_class``) and on a JSON property (``name``), with
    a literal, a parameter and an ``IN`` list: exactly the node that stores the payload."""
    before = _counts()
    for i, payload in enumerate(STORABLE):
        literal = cypher_string(payload)
        for query, params in (
            (f"MATCH (m:ModelInstance) WHERE m.model_class = {literal} RETURN m.uid", {}),
            (f"MATCH (m:ModelInstance) WHERE m.name = {literal} RETURN m.uid", {}),
            ("MATCH (m:ModelInstance) WHERE m.model_class = $p RETURN m.uid", {"p": payload}),
            ("MATCH (m:ModelInstance) WHERE m.name = $p RETURN m.uid", {"p": payload}),
            ("MATCH (m:ModelInstance) WHERE m.name IN $l RETURN m.uid", {"l": [payload, "zz"]}),
            ("MATCH (m:ModelInstance {name: $p}) RETURN m.uid", {"p": payload}),
        ):
            assert await _rows(nav, query, params) == [(_uid(i),)], (payload, query)
        # A string that only starts like the payload matches nothing.
        assert (
            await _rows(
                nav, "MATCH (m:ModelInstance) WHERE m.name = $p RETURN m.uid", {"p": payload + "x"}
            )
            == []
        )
    assert _counts() == before


async def test_injected_names_are_bound_or_refused(nav) -> None:
    """Relationship types and labels travel as bound values: a type equal to the payload
    finds its relationship and nothing else; an unknown label finds nothing. Property and
    map keys that are not identifiers are refused."""
    before = _counts()
    for i, payload in enumerate(STORABLE):
        name = cypher_name(payload)
        assert await _rows(nav, f"MATCH (a)-[r:{name}]->(b) RETURN a.uid, b.uid, type(r)") == [
            (_uid(i), "plain", payload)
        ], payload
        assert await _rows(nav, f"MATCH (n:{name}) RETURN count(n) AS c") == [(0,)], payload
        assert await _rows(nav, f"MATCH (n:ModelInstance) WHERE n:{name} RETURN n.uid") == []
        for query in (
            f"MATCH (m:ModelInstance) RETURN m.{name} AS v",
            f"RETURN {{{name}: 1}} AS m",
            f"MATCH (m:ModelInstance) RETURN m {{ .{name} }} AS v",
        ):
            with pytest.raises(CypherUnsupportedError):
                await nav.execute_cypher(query)
    assert _counts() == before


async def test_dynamic_keys_cannot_reach_another_path(nav, sql_backend) -> None:
    """``$m[$k]`` with a key that looks like a JSON path (``a"."b``) or holds a payload reads
    that key: never the decoy ``m.a.b``, never an engine error. SQLite builds a JSON path from
    the key, and looks a key it cannot write in one (a double quote, a backslash, a NUL) up
    among the members of the map (WP12: Neo4j reads every such key); Postgres reads any key
    (but its ``jsonb`` cannot hold a NUL)."""
    keys = ['a"."b', 'a"]', "a.b", "a.*", "a\\b", "a\nb", *PAYLOADS]
    for key in keys:
        params = {"m": {"a": {"b": "WRONG"}, "a.b": "plain dot", key: "right"}, "k": key}
        if key.startswith("$"):  # a reserved map key (4.6.1)
            with pytest.raises(CypherUnsupportedError, match="reserved"):
                await _rows(nav, "RETURN $m[$k] AS v", params)
            continue
        if "\x00" in key and sql_backend.backend == "postgres":
            with pytest.raises(NavigationError):
                await _rows(nav, "RETURN $m[$k] AS v", params)
            continue
        ((value,),) = await _rows(nav, "RETURN $m[$k] AS v", params)
        assert value == "right", key


#: A value of each kind, as ``$m[$k]`` must give it back (WP12, checked against Neo4j).
MEMBER_VALUES = ['x"y', 7, 1.5, True, False, [1, "a", {"q": 2}], {"z": None, "w": [True]}, "", 0]


@pytest.mark.parametrize("key", ['a"b', "a\\b", "a\x00b", "plain"])
async def test_dynamic_keys_read_every_kind_of_value(nav, sql_backend, key) -> None:
    """The member lookup of SQLite (keys with ``"``, ``\\``, NUL) gives every kind of value
    back as the JSON path does: strings, numbers, booleans, lists, maps; ``null`` for a
    ``null`` member and for a missing key; and the comparison of the value works."""
    if "\x00" in key and sql_backend.backend == "postgres":
        pytest.skip("jsonb cannot hold a NUL")
    m = {"a": {"b": "WRONG"}, "other": 1, key: None}
    rows = await _rows(nav, "RETURN $m[$k] AS v, $m['missing'] AS w", {"m": m, "k": key})
    assert rows == [(None, None)]
    for value in MEMBER_VALUES:
        m = {"a": {"b": "WRONG"}, key: value}
        rows = await _rows(
            nav, "RETURN $m[$k] AS v, $m[$k] = $v AS same", {"m": m, "k": key, "v": value}
        )
        # A null inside a list or map makes = null (Neo4j, WP12): {"z": None, ...} here.
        same = None if isinstance(value, dict) and None in value.values() else True
        assert rows == [(value, same)], (key, value)


# ── 3, 4, 5. The whole corpus: literals bound, only SELECT, no forbidden function ─────


def _corpus() -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()
    for name in ("library", "guard", "fuzz"):
        with (CORPUS / f"{name}.jsonl").open(encoding="utf-8") as lines:
            for line in lines:
                record = json.loads(line)
                if record["query"] not in seen:
                    seen.add(record["query"])
                    out.append((record["query"], record.get("params") or {}))
    return out


@pytest.mark.parametrize(
    "dialect, sa_dialect",
    [
        pytest.param(PostgresDialect(), postgresql.psycopg.dialect(), id="postgres"),
        pytest.param(SqliteDialect(), sqlite.dialect(), id="sqlite"),
    ],
)
def test_the_whole_corpus_binds_every_literal(dialect: Dialect, sa_dialect) -> None:
    """For every query of the corpus that translates: the statement is a ``Select`` or a
    ``CompoundSelect`` (4), no literal is in the SQL text and all of them are bound (3), and
    the SQL calls no forbidden function (5). About 2.5 minutes per engine (4,558 queries)."""
    pattern = forbidden_pattern()
    outcome: Counter[str] = Counter()
    offenders: list[str] = []
    for query, params in _corpus():
        try:
            sql = check_literals(query, params, dialect, sa_dialect)  # also: a SELECT (4)
        except (CypherSyntaxError, CypherUnsupportedError) as exc:
            outcome[getattr(exc, "reason", "syntax")] += 1
            continue
        except AssertionError as exc:
            offenders.append(str(exc))
            continue
        outcome["ok"] += 1
        if pattern.search(sql):
            offenders.append(f"forbidden function: {query}")
    assert not offenders, offenders[:5]
    # The corpus translates (WP8 figures: library 1585/1735 on Postgres): the test checks
    # thousands of queries, not a handful.
    assert outcome["ok"] >= 3000, outcome


async def test_a_forbidden_function_is_refused_before_the_engine(nav) -> None:
    start = time.perf_counter()
    for call in ("pg_sleep(5)", "load_extension('x')", "current_setting('is_superuser')"):
        with pytest.raises(CypherUnsupportedError):
            await nav.execute_cypher(f"RETURN {call} AS x")
    assert time.perf_counter() - start < 2.0


# ── 6. Read-only transaction ─────────────────────────────────────────────────


def _writes() -> list[Any]:
    return [
        sa.insert(T.model_instances).values(uid="w", tenant_id="t", model_class="C", props={}),
        sa.update(T.model_instances).values(model_class="W"),
        sa.delete(T.edges),
        sa.schema.CreateTable(sa.Table("wp11_new", sa.MetaData(), sa.Column("x", sa.Integer))),
        sa.schema.DropTable(T.documents),
    ]


async def test_a_write_fails_inside_async_read_only(nav) -> None:
    """The plan's point 6: what ``cypher/run.py`` does (``async_read_only`` around the
    statement) with an ``INSERT`` compiled by hand, and other writes: Postgres refuses them
    in its ``READ ONLY`` transaction, SQLite with ``query_only``."""
    before = _counts()
    for statement in _writes():
        async with get_async_engine().connect() as connection:
            async with nav._dl.async_read_only(connection):
                with pytest.raises(sa.exc.DBAPIError, match="(?i)read.only|readonly"):
                    await connection.execute(statement)
            await connection.rollback()
    assert _counts() == before


@pytest.mark.parametrize(
    "statement",
    [
        pytest.param(lambda: _writes()[0], id="insert"),
        pytest.param(
            lambda: (
                sa.insert(T.model_instances)
                .values(uid="w", tenant_id="t", model_class="C", props={})
                .returning(T.model_instances.c.uid)
            ),
            id="insert returning",
        ),
        pytest.param(lambda: _writes()[1], id="update"),
        pytest.param(lambda: _writes()[2], id="delete"),
        pytest.param(lambda: _writes()[3], id="create table"),
        pytest.param(lambda: _writes()[4], id="drop table"),
    ],
)
async def test_a_translation_that_writes_cannot_write(
    nav, sql_backend, monkeypatch, statement
) -> None:
    """Even if ``translate`` handed out a write (it cannot: point 4), ``run_compiled`` cannot
    run it: SQLite refuses it with ``query_only``; Postgres streams through a server-side
    cursor (``DECLARE ... CURSOR FOR``), which only takes a query, so the statement does not
    even parse (and the transaction is ``READ ONLY`` anyway: the previous test and
    :func:`test_a_select_that_writes_cannot_write`). ``execute_cypher`` raises and nothing
    changes."""
    before = _counts()
    cypher_cache.clear_cache()

    def compromised(query, params, *, dialect):
        return CompiledQuery(statement(), {}, ("x",), (), None)

    monkeypatch.setattr(cypher, "translate", compromised)
    refusal = "read-only" if sql_backend.backend == "sqlite" else "syntax error"
    with pytest.raises(NavigationError, match=refusal):
        await nav.execute_cypher("MATCH (m:ModelInstance) RETURN m.uid AS x")
    monkeypatch.undo()
    cypher_cache.clear_cache()
    assert _counts() == before
    assert (await _rows(nav, "MATCH (m:ModelInstance) RETURN count(m)")) == [(len(STORABLE) + 1,)]


# ── The enumeration over tree types on cyclic data (WP11) ────────────────────


def _trails(edges: list[tuple[str, str]], start: str, max_hops: int) -> Counter[str]:
    """Ends of the directed trails (no relationship twice) of 1..max_hops hops from *start*."""
    ends: Counter[str] = Counter()
    stack: list[tuple[str, frozenset[int], int]] = [(start, frozenset(), 0)]
    while stack:
        node, used, depth = stack.pop()
        if depth == max_hops:
            continue
        for index, (a, b) in enumerate(edges):
            if a == node and index not in used:
                ends[b] += 1
                stack.append((b, used | {index}, depth + 1))
    return ends


async def test_a_cycle_in_a_tree_type_does_not_multiply_the_trails(nav) -> None:
    """``HAS_CHILD`` is a tree type: a named path over it is enumerated up to 64 hops. With a
    cycle in the data (``s0 -> ... -> s4 -> s0``, every node with one parent) each node is
    reached at most twice per start (once more after the trail comes back to its start), as
    the Python enumeration of the trails says; an undirected path is refused."""
    ring = [(f"s{i}", f"s{(i + 1) % RING}") for i in range(RING)]
    edges = ring + [(f"s{i}", f"l{i}") for i in range(RING)]
    start = time.perf_counter()
    result = await nav.execute_cypher(
        "MATCH p = (a:StructureNode {id: 's0'})-[:HAS_CHILD*]->(b) RETURN b.id AS b, p"
    )
    assert time.perf_counter() - start < 5.0
    got = Counter(row[0] for row in result.rows)
    assert got == _trails(edges, "s0", 64)
    assert max(got.values()) == 2 and sum(got.values()) == 2 * RING + 1
    assert all(isinstance(row[1], CypherPath) for row in result.rows)
    counts = await _rows(nav, "MATCH p = (a:StructureNode)-[:HAS_CHILD*]->(b) RETURN count(p) AS n")
    assert counts == [
        (sum(sum(_trails(edges, a, 64).values()) for a in {x for e in edges for x in e}),)
    ]
    with pytest.raises(CypherUnsupportedError) as info:
        await nav.execute_cypher("MATCH p = (a:StructureNode)-[:HAS_CHILD*]-(b) RETURN count(p)")
    assert info.value.reason == "limits"


async def test_a_select_that_writes_cannot_write(nav, sql_backend, monkeypatch) -> None:
    """A ``SELECT`` with a side effect reaches the engine through ``run_compiled``: Postgres
    refuses it in the ``READ ONLY`` transaction (``lo_create`` writes a large object); SQLite
    has no such function (``load_extension`` is disabled, 5.3)."""
    cypher_cache.clear_cache()
    statement = sa.select(sa.func.lo_create(0).label("x"))

    def compromised(query, params, *, dialect):
        return CompiledQuery(statement, {}, ("x",), (), None)

    monkeypatch.setattr(cypher, "translate", compromised)
    refusal = "read-only" if sql_backend.backend == "postgres" else "no such function"
    with pytest.raises(NavigationError, match=refusal):
        await nav.execute_cypher("RETURN 1 AS x")
    monkeypatch.undo()
    cypher_cache.clear_cache()
