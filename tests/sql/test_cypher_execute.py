"""
tests/sql/test_cypher_execute.py -- ``execute_cypher`` on the SQL navigators (plans/cypher-sql-translator
WP10; 00-maestro 3.2, 5.3, 5.4, D18, D19, D21).

``SqlGraphNavigator.execute_cypher`` -> ``cypher/cache.py`` -> ``translate`` ->
``cypher/run.py`` (one ``AsyncConnection``: ``SHORTEST``, statement, hydration), on a SQLite
file and a disposable Postgres schema (``sql_backend``):

* typed results (nodes, relationships, paths, scalars) and ``data()``; ``max_rows``;
* ``SHORTEST`` end to end (the plan's ``find_paths`` and the statement share the connection);
* the read-only guarantee of the transaction, the refusal of writes and the scoped navigator;
* the compile cache: one translation per query and parameter types, new values on every call;
* negative ``SKIP``/``LIMIT`` parameters (an error, never ``LIMIT -1`` = no limit), the
  ``limits`` errors (SQLAlchemy recursion, bound-parameter count) and the SQLite version guard.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import pytest
import sqlalchemy as sa

from scinr.newton.cypher import cache as cypher_cache
from scinr.newton.cypher.values import CypherNode, CypherPath, CypherRelationship, CypherResult
from scinr.newton.exceptions import (
    CypherSyntaxError,
    CypherUnsupportedError,
    NavigationError,
    UnsupportedOperationError,
)
from scinr.newton.navigation.sql._bfs import path_token
from scinr.newton.navigation.sql._walk import LABEL_SEP
from scinr.newton.navigation.sql.navigator import SqlGraphNavigator
from scinr.newton.sql import tables as T
from scinr.newton.sql.engine import get_async_engine, get_sync_engine
from scinr.newton.sql.schema import ensure_schema

MI = "ModelInstance"
CHAIN = 5  # m0 -R-> m1 -R-> ... -R-> m4, plus m0 -S-> m4


@pytest.fixture
async def nav(sql_backend) -> Iterator[SqlGraphNavigator]:
    """A connected navigator over a small graph: a chain of ``R`` and a shortcut ``S``."""
    ensure_schema()
    rows = [
        {
            "tenant_id": "t",
            "type": rel,
            "src_label": MI,
            "src_key": f"m{a}",
            "dst_label": MI,
            "dst_key": f"m{b}",
            "_ident": "",
            "props": {"k": a},
        }
        for rel, a, b in [("R", i, i + 1) for i in range(CHAIN - 1)] + [("S", 0, CHAIN - 1)]
    ]
    with get_sync_engine().begin() as connection:
        connection.execute(
            sa.insert(T.model_instances),
            [
                {"uid": f"m{i}", "tenant_id": "t", "model_class": "C", "props": {"n": i}}
                for i in range(CHAIN)
            ],
        )
        connection.execute(sa.insert(T.edges), rows)
    cypher_cache.clear_cache()
    navigator = SqlGraphNavigator()
    await navigator.connect()
    try:
        yield navigator
    finally:
        await navigator.close()


# ── Typed results ────────────────────────────────────────────────────────────


async def test_entities_scalars_and_data(nav) -> None:
    result = await nav.execute_cypher(
        "MATCH (a:ModelInstance)-[r:R]->(b:ModelInstance) "
        "RETURN a, r, b.n AS n, a.n >= 2 AS late, b.uid ORDER BY n"
    )
    assert isinstance(result, CypherResult)
    assert result.columns == ("a", "r", "n", "late", "b.uid")
    assert result.missing == ()
    assert [row[2] for row in result.rows] == [1, 2, 3, 4]
    assert [row[3] for row in result.rows] == [False, False, True, True]  # real booleans
    a, r, _n, _late, uid = result.rows[1]
    assert isinstance(a, CypherNode) and isinstance(r, CypherRelationship)
    assert (a.label, a.key) == (MI, "m1")
    assert a.element_id == path_token((MI, "m1"))
    assert a.labels == frozenset({MI}) and a["n"] == 1
    assert r.type == "R" and r.element_id.startswith("e" + LABEL_SEP)
    assert r.start_node == a and r.end_node.key == "m2" and uid == "m2"
    data = result.data()
    assert data[1]["a"]["uid"] == "m1" and data[1]["r"][1] == "R"
    assert data[1]["n"] == 2 and data[1]["late"] is False


async def test_paths_and_lists_of_entities(nav) -> None:
    result = await nav.execute_cypher(
        "MATCH p = (a:ModelInstance {uid: $u})-[:R]->(b)-[:R]->(c) "
        "RETURN p, [a, c] AS ends, size(nodes(p)) AS k",
        {"u": "m1"},
    )
    ((path, ends, k),) = result.rows
    assert isinstance(path, CypherPath) and len(path) == 2 and k == 3
    assert [n.key for n in path.nodes] == ["m1", "m2", "m3"]
    assert [x.key for x in ends] == ["m1", "m3"]
    assert ends[0] is path.nodes[0]  # one object per entity
    assert [p for p in result.data()[0]["p"] if isinstance(p, str)] == ["R", "R"]


async def test_max_rows_reads_one_more_than_the_cap(nav) -> None:
    query = "MATCH (a:ModelInstance) RETURN a.uid AS u ORDER BY u"
    assert [r[0] for r in (await nav.execute_cypher(query, max_rows=2)).rows] == ["m0", "m1", "m2"]
    assert len((await nav.execute_cypher(query, max_rows=5)).rows) == 5
    assert len((await nav.execute_cypher(query, max_rows=0)).rows) == 1
    assert len((await nav.execute_cypher(query)).rows) == 5
    with pytest.raises(NavigationError):
        await nav.execute_cypher(query, max_rows=-1)
    with pytest.raises(NavigationError):
        await nav.execute_cypher(query, timeout_seconds=0)


async def test_an_empty_query_and_the_cypher_prefix(nav) -> None:
    with pytest.raises(NavigationError):
        await nav.execute_cypher("   ")
    result = await nav.execute_cypher("CYPHER 25 MATCH (a:ModelInstance) RETURN count(a) AS c")
    assert result.rows == [(CHAIN,)]


async def test_concurrent_calls_share_nothing(nav) -> None:
    queries = [
        ("MATCH (a:ModelInstance) WHERE a.n = $n RETURN a.uid", {"n": i}) for i in range(CHAIN)
    ]
    results = await asyncio.gather(*(nav.execute_cypher(q, p) for q, p in queries))
    assert [r.rows for r in results] == [[(f"m{i}",)] for i in range(CHAIN)]


async def test_the_timeout_is_accepted(nav) -> None:
    result = await nav.execute_cypher("RETURN 1 AS one", timeout_seconds=5)
    assert result.rows == [(1,)]


# ── SHORTEST end to end (WP8 plan + WP10 runner) ─────────────────────────────


async def test_shortest_path_end_to_end(nav) -> None:
    query = (
        "MATCH p = ANY SHORTEST (a:ModelInstance {uid: $u})-[r:R|S]->+(b:ModelInstance {uid: $v}) "
        "RETURN p, length(p) AS hops, size(r) AS rels, b.uid"
    )
    # m0 -S-> m4 is one hop; with R only the chain is four.
    result = await nav.execute_cypher(query, {"u": "m0", "v": "m4"})
    ((path, hops, rels, uid),) = result.rows
    assert [n.key for n in path.nodes] == ["m0", "m4"]
    assert [r.type for r in path.relationships] == ["S"]
    assert (hops, rels, uid) == (1, 1, "m4")
    result = await nav.execute_cypher(
        query.replace("R|S", "R"),
        {"u": "m0", "v": "m4"},
    )
    ((path, hops, _rels, _uid),) = result.rows
    assert [n.key for n in path.nodes] == [f"m{i}" for i in range(CHAIN)] and hops == 4
    # No path: no rows. Against the direction: no path either.
    assert (await nav.execute_cypher(query, {"u": "m4", "v": "m0"})).rows == []
    # The path stays hydrated when later clauses use it.
    result = await nav.execute_cypher(
        "MATCH p = ANY SHORTEST (a:ModelInstance {uid: $u})-[:R]->+(b:ModelInstance {uid: $v}) "
        "RETURN [x IN nodes(p) | x.n] AS ns, nodes(p) AS nodes",
        {"u": "m1", "v": "m3"},
    )
    ((ns, nodes),) = result.rows
    assert ns == [1, 2, 3] and [n.key for n in nodes] == ["m1", "m2", "m3"]


async def test_shortest_with_equal_ends_is_rejected_at_run_time(nav) -> None:
    with pytest.raises(CypherUnsupportedError) as info:
        await nav.execute_cypher(
            "MATCH ANY SHORTEST (a:ModelInstance {uid: $u})-[:R|S]-+(b:ModelInstance {uid: $u}) "
            "RETURN b",
            {"u": "m1"},
        )
    assert info.value.reason == "phase_b"


# ── Read only ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "query",
    [
        "CREATE (n:ModelInstance {uid: 'x'})",
        "MATCH (n:ModelInstance) SET n.n = 9",
        "MATCH (n:ModelInstance) DETACH DELETE n",
        "MERGE (n:ModelInstance {uid: 'x'})",
        "CALL db.labels()",
    ],
)
async def test_writes_are_refused(nav, query) -> None:
    with pytest.raises(CypherUnsupportedError):
        await nav.execute_cypher(query)
    assert (await nav.execute_cypher("MATCH (a:ModelInstance) RETURN count(a)")).rows == [(CHAIN,)]


async def test_the_transaction_is_read_only(nav) -> None:
    """The connection ``run_compiled`` uses refuses an INSERT (what WP11 point 6 relies on)."""
    insert = sa.insert(T.model_instances).values(uid="w", tenant_id="t", model_class="C", props={})
    async with get_async_engine().connect() as connection:
        async with nav._dl.async_read_only(connection):
            with pytest.raises(Exception, match="(?i)read.only|readonly"):
                await connection.execute(insert)
        await connection.rollback()
    assert (await nav.execute_cypher("MATCH (a:ModelInstance) RETURN count(a)")).rows == [(CHAIN,)]


async def test_a_scoped_navigator_refuses_execute_cypher(nav) -> None:
    scoped = nav.scoped(tenant_id="t")
    with pytest.raises(NavigationError, match="scoped"):
        await scoped.execute_cypher("MATCH (a:ModelInstance) RETURN a")
    with pytest.raises(NavigationError, match="scoped"):
        await scoped.execute_raw("SELECT 1")


# ── The compile cache ────────────────────────────────────────────────────────


@pytest.fixture
def translations(monkeypatch) -> list[str]:
    """The queries ``translate`` is called with (the cache calls it on a miss)."""
    import scinr.newton.cypher as cypher

    seen: list[str] = []
    real = cypher.translate

    def counting(query, params, *, dialect):
        seen.append(query)
        return real(query, params, dialect=dialect)

    monkeypatch.setattr(cypher, "translate", counting)
    return seen


async def test_the_same_signature_reuses_the_translation(nav, translations) -> None:
    query = "MATCH (a:ModelInstance) WHERE a.n >= $lo RETURN a.uid AS u ORDER BY u LIMIT $k"
    first = await nav.execute_cypher(query, {"lo": 1, "k": 2})
    second = await nav.execute_cypher(query, {"lo": 3, "k": 1})
    third = await nav.execute_cypher(query, {"k": 5, "lo": 0})
    assert len(translations) == 1
    # Every call has the values of its own parameters.
    assert [r[0] for r in first.rows] == ["m1", "m2"]
    assert [r[0] for r in second.rows] == ["m3"]
    assert [r[0] for r in third.rows] == [f"m{i}" for i in range(CHAIN)]


async def test_another_type_or_name_is_another_translation(nav, translations) -> None:
    query = "MATCH (a:ModelInstance) WHERE a.n = $v RETURN a.uid AS u"
    assert (await nav.execute_cypher(query, {"v": 1})).rows == [("m1",)]
    assert (await nav.execute_cypher(query, {"v": 2})).rows == [("m2",)]
    assert len(translations) == 1
    assert (await nav.execute_cypher(query, {"v": 1.0})).rows == [("m1",)]  # float: new
    assert len(translations) == 2
    assert (await nav.execute_cypher(query, {"v": "x"})).rows == []  # str: new
    assert (await nav.execute_cypher(query, {"v": True})).rows == []  # bool is not int
    assert len(translations) == 4
    other = "MATCH (a:ModelInstance) WHERE a.n IN $v RETURN a.uid AS u ORDER BY u"
    assert (await nav.execute_cypher(other, {"v": [1, 3]})).rows == [("m1",), ("m3",)]
    assert (await nav.execute_cypher(other, {"v": [2]})).rows == [("m2",)]
    assert len(translations) == 5  # the int lists share one translation
    assert (await nav.execute_cypher(other, {"v": []})).rows == []  # no element type: new
    assert len(translations) == 6


async def test_a_failed_translation_is_not_cached(nav, translations) -> None:
    for _ in range(2):
        with pytest.raises(CypherSyntaxError):
            await nav.execute_cypher("MATCH (a RETURN a")
    assert len(translations) == 2


async def test_a_cached_translation_checks_the_new_values(nav) -> None:
    query = "MATCH (a:ModelInstance) RETURN a.uid AS u, $x AS x"
    assert (await nav.execute_cypher(query, {"x": {"k": 1}})).rows[0][1] == {"k": 1}
    with pytest.raises(CypherUnsupportedError, match="reserved"):  # same signature: a hit
        await nav.execute_cypher(query, {"x": {"$n": ["ModelInstance", "m0"]}})
    with pytest.raises(CypherSyntaxError, match="Expected parameter"):
        await nav.execute_cypher(query, {"y": 1})


# ── Negative SKIP / LIMIT parameters ─────────────────────────────────────────


@pytest.mark.parametrize("clause", ["SKIP", "LIMIT"])
async def test_a_negative_bound_is_an_error_not_no_limit(nav, clause) -> None:
    query = f"MATCH (a:ModelInstance) RETURN a.uid AS u ORDER BY u {clause} $k"
    ok = await nav.execute_cypher(query, {"k": 2})  # populates the cache
    assert len(ok.rows) == (2 if clause == "LIMIT" else CHAIN - 2)
    for value in (-1, -100):
        with pytest.raises(CypherSyntaxError, match=f"{clause} must be a non-negative"):
            await nav.execute_cypher(query, {"k": value})  # a cache hit
    cypher_cache.clear_cache()
    with pytest.raises(CypherSyntaxError, match=f"{clause} must be a non-negative"):
        await nav.execute_cypher(query, {"k": -1})  # a miss
    assert len((await nav.execute_cypher(query, {"k": 0})).rows) == (
        0 if clause == "LIMIT" else CHAIN
    )


async def test_bounds_that_are_not_a_plain_parameter_are_refused_or_checked(nav) -> None:
    with pytest.raises(CypherSyntaxError):
        await nav.execute_cypher("MATCH (a:ModelInstance) RETURN a LIMIT -1")
    with pytest.raises(CypherSyntaxError):
        await nav.execute_cypher("MATCH (a:ModelInstance) RETURN a LIMIT $k", {"k": "2"})
    with pytest.raises(CypherUnsupportedError) as info:
        await nav.execute_cypher("MATCH (a:ModelInstance) RETURN a LIMIT $k - 5", {"k": 2})
    assert info.value.reason == "phase_b"
    both = await nav.execute_cypher(
        "MATCH (a:ModelInstance) RETURN a.uid AS u ORDER BY u SKIP $s LIMIT $s", {"s": 1}
    )
    assert both.rows == [("m1",)]


# ── Limits and engine guards ─────────────────────────────────────────────────


async def test_sqlalchemy_recursion_is_a_limits_error(nav) -> None:
    query = "WITH $x AS x RETURN " + " + ".join(["x"] * 150)
    assert len(query) < 20_000
    with pytest.raises(CypherUnsupportedError) as info:
        await nav.execute_cypher(query, {"x": 1})
    assert info.value.reason == "limits"
    # the navigator is fine afterwards
    assert (await nav.execute_cypher("RETURN 1 AS one")).rows == [(1,)]


async def test_too_many_bound_parameters_is_a_limits_error(nav, sql_backend) -> None:
    limit = 32_766 if sql_backend.backend == "sqlite" else 65_535
    # ``a.uid`` is a real column: the list is an expanding ``IN`` and weighs its elements.
    query = "MATCH (a:ModelInstance) WHERE a.uid IN $ns RETURN count(a) AS c"
    uids = [f"m{i}" for i in range(CHAIN)]
    ok = await nav.execute_cypher(query, {"ns": uids + [f"x{i}" for i in range(limit - 100)]})
    assert ok.rows == [(CHAIN,)]
    with pytest.raises(CypherUnsupportedError) as info:
        await nav.execute_cypher(query, {"ns": [f"x{i}" for i in range(limit + 1)]})
    assert info.value.reason == "limits"
    # A list that is one JSON parameter (``UNWIND``) does not weigh its elements.
    big = await nav.execute_cypher(
        "UNWIND $ns AS x RETURN count(x) AS c", {"ns": list(range(limit + 1))}
    )
    assert big.rows == [(limit + 1,)]


async def test_old_sqlite_is_refused_before_translating(nav, sql_backend, monkeypatch) -> None:
    if sql_backend.backend != "sqlite":
        pytest.skip("SQLite only")
    import sqlite3

    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 37, 2))
    monkeypatch.setattr(sqlite3, "sqlite_version", "3.37.2")
    with pytest.raises(UnsupportedOperationError, match="3.38"):
        await nav.execute_cypher("RETURN 1 AS one")


async def test_sqlite_cannot_load_extensions(nav, sql_backend) -> None:
    """00-maestro 5.3: the driver connection runs with extension loading disabled."""
    if sql_backend.backend != "sqlite":
        pytest.skip("SQLite only")
    with pytest.raises(NavigationError, match="(?i)not authorized|no such function"):
        await nav.execute_raw("SELECT load_extension('nothing')")


async def test_a_statement_over_the_timeout_is_a_query_timeout_error(nav, sql_backend) -> None:
    """Postgres cancels the statement (``statement_timeout``); the navigator keeps working."""
    if sql_backend.backend != "postgres":
        pytest.skip("Postgres only")
    from scinr.newton.exceptions import QueryTimeoutError

    big = (
        "UNWIND range(1, 3000) AS a UNWIND range(1, 3000) AS b UNWIND range(1, 3000) AS c "
        "RETURN count(*) AS n"
    )
    with pytest.raises(QueryTimeoutError):
        await nav.execute_cypher(big, timeout_seconds=0.05)
    assert (await nav.execute_cypher("RETURN 1 AS one")).rows == [(1,)]


def test_every_dialect_has_a_parameter_limit() -> None:
    from scinr.newton.cypher.limits import MAX_SQL_PARAMETERS
    from scinr.newton.sql.dialect import PostgresDialect, SqliteDialect

    assert {PostgresDialect.name, SqliteDialect.name} <= set(MAX_SQL_PARAMETERS)


async def test_execute_raw_with_cypher_dialect_returns_data(nav) -> None:
    """``execute_raw(dialect="cypher")`` is ``execute_cypher(...).data()``."""
    query = "MATCH (n) RETURN count(n) AS n"
    assert (
        await nav.execute_raw(query, dialect="cypher") == (await nav.execute_cypher(query)).data()
    )
