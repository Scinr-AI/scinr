"""
tests/sql/test_cypher_hardening.py -- hardening pass of the Cypher -> SQL translator after the
review of WP10-WP12 (plans/cypher-sql-translator, progreso.md "Pasada de endurecimiento").

On a SQLite file and a disposable Postgres schema (``sql_backend``), through
``SqlGraphNavigator.execute_cypher``:

* finding 1: ``=~`` on SQLite cannot freeze the process (``re`` holds the GIL while it
  backtracks) and ``timeout_seconds`` is a real deadline on SQLite too;
* finding 2: ``SHORTEST`` has a ceiling of end pairs (``cypher_max_shortest_pairs``) and the
  whole run has one deadline (``timeout_seconds``), not one per statement;
* finding 3: entity references cannot be forged by stored data: a map shaped like
  ``{"$n": [label, key]}`` in ``props`` comes back as the map at every position (property
  map, list element, ``UNION`` branch, ``UNWIND`` of a stored list, ``collect``) and the
  entity it names (another tenant's) is never read;
* finding 7: on Postgres an unbalanced ``=~`` pattern fails like Neo4j instead of breaking
  the anchoring of the full match;
* finding 8: engine and non-engine errors of ``execute_cypher`` are wrapped with a neutral
  message.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Iterator
from typing import Any

import pytest
import sqlalchemy as sa

from scinr.newton import cypher
from scinr.newton.cypher import cache as cypher_cache
from scinr.newton.cypher.compile import CompiledQuery
from scinr.newton.cypher.compile.paths import ShortestPlan
from scinr.newton.cypher.values import CypherNode, CypherPath, CypherRelationship
from scinr.newton.exceptions import (
    CypherUnsupportedError,
    NavigationError,
    QueryTimeoutError,
)
from scinr.newton.navigation.sql.navigator import SqlGraphNavigator
from scinr.newton.sql import tables as T
from scinr.newton.sql.engine import get_sync_engine
from scinr.newton.sql.schema import ensure_schema

MI = "ModelInstance"
SECRET_EDGE = 900  # id of the other tenant's relationship
FORGED_NODE = {"$n": [MI, "secret"]}
FORGED_DOCUMENT = {"$n": ["Document", "doc-b"]}
FORGED_REL = {"$r": ["e", SECRET_EDGE]}
FORGED_PATH = {"$p": [[MI, "secret"], ["e", SECRET_EDGE], [MI, "secret2"]]}
FORGED = [FORGED_NODE, FORGED_DOCUMENT, FORGED_REL, FORGED_PATH]
SECRETS = {"secret", "secret2", "doc-b"}


@pytest.fixture
async def nav(sql_backend) -> Iterator[SqlGraphNavigator]:
    """Tenant ``a``: ``m0 -R-> m1 -R-> m2 -R-> m3``, ``m0`` holding forged references in its
    properties; tenant ``b``: ``secret -R-> secret2`` (relationship ``SECRET_EDGE``) and the
    document ``doc-b``."""
    ensure_schema()
    props = {
        "n": 0,
        "meta": FORGED_NODE,
        "doc": FORGED_DOCUMENT,
        "metas": FORGED,
        "mm": {"k": FORGED_NODE, "l": [FORGED_REL]},
    }
    instances = [
        {
            "uid": f"m{i}",
            "tenant_id": "a",
            "model_class": "C",
            "props": props if i == 0 else {"n": i},
        }
        for i in range(4)
    ] + [
        {"uid": "secret", "tenant_id": "b", "model_class": "C", "props": {"pin": "s3cr3t"}},
        {"uid": "secret2", "tenant_id": "b", "model_class": "C", "props": {"pin": "s3cr3t"}},
    ]

    def edge(src: str, dst: str, tenant: str = "a", **extra: Any) -> dict[str, Any]:
        return {
            "tenant_id": tenant,
            "type": "R",
            "src_label": MI,
            "src_key": src,
            "dst_label": MI,
            "dst_key": dst,
            "_ident": "",
            "props": {},
            **extra,
        }

    with get_sync_engine().begin() as connection:
        connection.execute(sa.insert(T.model_instances), instances)
        connection.execute(sa.insert(T.edges), [edge(f"m{i}", f"m{i + 1}") for i in range(3)])
        connection.execute(sa.insert(T.edges), [edge("secret", "secret2", "b", id=SECRET_EDGE)])
        connection.execute(
            sa.insert(T.documents),
            [{"_key": "doc-b", "tenant_id": "b", "path": "/b", "version": 1, "props": {}}],
        )
    cypher_cache.clear_cache()
    navigator = SqlGraphNavigator()
    await navigator.connect()
    try:
        yield navigator
    finally:
        await navigator.close()


def _entities(value: Any) -> Iterator[Any]:
    """Every hydrated entity inside *value*."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, CypherPath):
            stack.extend(item.nodes)
            stack.extend(item.relationships)
        elif isinstance(item, CypherRelationship):
            yield item
            stack.extend((item.start_node, item.end_node))
        elif isinstance(item, CypherNode):
            yield item
        elif isinstance(item, list | tuple):
            stack.extend(item)
        elif isinstance(item, dict):
            stack.extend(item.values())


def _assert_no_secret(result: Any) -> None:
    for row in result.rows:
        for entity in _entities(row):
            if isinstance(entity, CypherNode):
                assert entity.key not in SECRETS, entity
                assert "pin" not in entity.properties, entity
            else:
                assert not entity.element_id.endswith(str(SECRET_EDGE)), entity
    assert not set(result.missing) & {f"{MI}\x1fsecret"}


# ── Finding 3: forged references ─────────────────────────────────────────────


FORGED_QUERIES = [
    pytest.param(
        "MATCH (n:ModelInstance {uid: 'm0'}) RETURN [n, n.meta] AS v",
        lambda v: v[1] == FORGED_NODE,
        id="property-map-in-list",
    ),
    pytest.param(
        "MATCH (n:ModelInstance {uid: 'm0'}) RETURN [n, n.doc] AS v",
        lambda v: v[1] == FORGED_DOCUMENT,
        id="review-attack-document",
    ),
    pytest.param(
        "MATCH (n:ModelInstance {uid: 'm0'}) RETURN [n] + n.metas AS v",
        lambda v: v[1:] == FORGED,
        id="stored-list-elements",
    ),
    pytest.param(
        "MATCH (n:ModelInstance {uid: 'm0'}) RETURN {a: n, b: n.meta, c: n.mm} AS v",
        lambda v: v["b"] == FORGED_NODE and v["c"] == {"k": FORGED_NODE, "l": [FORGED_REL]},
        id="nested-map",
    ),
    pytest.param(
        "MATCH (n:ModelInstance {uid: 'm0'}) WITH n, collect(n) AS c RETURN c + n.metas AS v",
        lambda v: v[1:] == FORGED,
        id="collect-plus-stored-list",
    ),
    pytest.param(
        "MATCH (n:ModelInstance {uid: 'm0'}) RETURN collect(n.meta) + collect(n) AS v",
        lambda v: v[0] == FORGED_NODE,
        id="collect-of-stored-map",
    ),
]


@pytest.mark.parametrize("query, check", FORGED_QUERIES)
async def test_a_stored_map_shaped_like_a_reference_is_data(nav, query, check) -> None:
    result = await nav.execute_cypher(query)
    ((value,),) = result.rows
    _assert_no_secret(result)
    assert check(value), value
    assert result.missing == ()


async def test_a_union_branch_with_a_stored_map_is_data(nav) -> None:
    result = await nav.execute_cypher(
        "MATCH (n:ModelInstance {uid: 'm0'}) RETURN n AS x "
        "UNION ALL MATCH (n:ModelInstance {uid: 'm0'}) RETURN n.meta AS x "
        "UNION ALL MATCH (n:ModelInstance {uid: 'm0'}) RETURN n.metas AS x"
    )
    _assert_no_secret(result)
    values = [row[0] for row in result.rows]
    assert any(isinstance(v, CypherNode) and v.key == "m0" for v in values)
    assert FORGED_NODE in values and FORGED in values


async def test_unwind_of_a_stored_list_gives_data(nav) -> None:
    result = await nav.execute_cypher(
        "MATCH (n:ModelInstance {uid: 'm0'}) UNWIND [n] + n.metas AS x RETURN x"
    )
    _assert_no_secret(result)
    values = [row[0] for row in result.rows]
    assert isinstance(values[0], CypherNode) and values[0].key == "m0"
    assert values[1:] == FORGED
    result = await nav.execute_cypher(
        "MATCH (n:ModelInstance {uid: 'm0'}) WITH n, collect(n) AS c WITH c + n.metas AS l "
        "UNWIND l AS x RETURN x"
    )
    _assert_no_secret(result)
    assert [row[0] for row in result.rows][1:] == FORGED


@pytest.mark.parametrize(
    "query",
    [
        "MATCH (n:ModelInstance {uid: 'm0'}) UNWIND [n] + n.metas AS x RETURN x.pin AS p",
        "MATCH (n:ModelInstance {uid: 'm0'}) RETURN [x IN [n] + n.metas | x.pin] AS p",
        "MATCH (n:ModelInstance {uid: 'm0'}) WITH n, collect(n) AS c WITH c + n.metas AS l "
        "UNWIND l AS x MATCH (x)-[:R]->(y) RETURN y.pin AS p",
        "MATCH (n:ModelInstance {uid: 'm0'}) WITH n, collect(n) AS c WITH c + n.metas AS l "
        "RETURN [x IN l | x.pin] AS p",
        "MATCH (n:ModelInstance {uid: 'm0'}) WITH n, collect(n) AS c "
        "UNWIND c + n.metas AS x RETURN x.pin AS p",
    ],
)
async def test_sql_never_reads_the_entity_of_a_forged_reference(nav, query) -> None:
    """Reading a property of an element in SQL (``entity_of_reference``) does not follow a
    forged reference either (or the translator refuses the read)."""
    try:
        result = await nav.execute_cypher(query)
    except CypherUnsupportedError:
        return
    assert "s3cr3t" not in repr(result.rows)
    _assert_no_secret(result)


async def test_real_entities_still_round_trip(nav) -> None:
    """The references the translator builds are still hydrated everywhere."""
    result = await nav.execute_cypher(
        "MATCH p = (a:ModelInstance {uid: 'm0'})-[r:R]->(b) "
        "WITH a, r, b, p, collect(b) AS bs UNWIND bs AS u "
        "RETURN a, r, p, [a, b] AS l, {x: a} AS m, u, nodes(p) AS ns, relationships(p) AS rs"
    )
    ((a, r, p, listed, mapped, u, ns, rs),) = result.rows
    assert isinstance(a, CypherNode) and a.key == "m0"
    assert isinstance(r, CypherRelationship) and r.end_node.key == "m1"
    assert isinstance(p, CypherPath) and [n.key for n in p.nodes] == ["m0", "m1"]
    assert [n.key for n in listed] == ["m0", "m1"] and mapped["x"].key == "m0"
    assert u.key == "m1" and [n.key for n in ns] == ["m0", "m1"] and rs[0].type == "R"
    result = await nav.execute_cypher(
        "MATCH p = ANY SHORTEST (a:ModelInstance {uid: 'm0'})-[:R]-+(b:ModelInstance {uid: 'm3'}) "
        "RETURN p, nodes(p) AS ns"
    )
    ((p, ns),) = result.rows
    assert [n.key for n in p.nodes] == ["m0", "m1", "m2", "m3"] and len(ns) == 4


async def test_each_execution_has_its_own_reference_keys(nav) -> None:
    """The keys of the references are a nonce bound per execution: the SQL is the same."""
    first = cypher_cache.cached_translate("MATCH (n:ModelInstance) RETURN n", None, dialect=nav._dl)
    second = cypher_cache.cached_translate(
        "MATCH (n:ModelInstance) RETURN n", None, dialect=nav._dl
    )
    assert str(first.statement) == str(second.statement)
    assert first.nonce != second.nonce


# ── Finding 1: =~ on SQLite ──────────────────────────────────────────────────


async def _max_loop_gap(coro: Any) -> tuple[Any, float]:
    """Run *coro* while a ticker measures the longest stall of the event loop."""
    gaps: list[float] = []
    done = asyncio.Event()

    async def ticker() -> None:
        last = time.perf_counter()
        while not done.is_set():
            await asyncio.sleep(0.005)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    task = asyncio.create_task(ticker())
    try:
        try:
            result: Any = await coro
        except Exception as exc:  # returned to the caller
            result = exc
    finally:
        done.set()
        await task
    return result, max(gaps, default=0.0)


@pytest.mark.parametrize(
    "value, pattern",
    [
        ("a" * 40 + "!", "(a|aa)+"),
        ("a" * 60 + "!", "(a+)+"),
        ("a" * 3000 + "!", ".*a.*a.*a.*a.*a.*b"),
        ("x" * 20000, "(?i).*needle.*"),
    ],
)
async def test_a_catastrophic_regex_does_not_freeze_the_process(nav, value, pattern) -> None:
    start = time.perf_counter()
    result, gap = await _max_loop_gap(
        nav.execute_cypher("RETURN $v =~ $p AS m", {"v": value, "p": pattern}, timeout_seconds=5)
    )
    elapsed = time.perf_counter() - start
    assert elapsed < 6, elapsed
    assert gap < 1.0, gap
    if isinstance(result, Exception):  # refused or out of time, never a freeze
        assert isinstance(result, QueryTimeoutError | CypherUnsupportedError), result
    else:
        assert result.rows == [(False,)]


async def test_regex_results_are_unchanged(nav) -> None:
    cases = [
        ("abc", "a.c", True),
        ("ABC", "(?i)abc", True),
        ("a\n", "a", False),
        ("a\nb", "(?s)a.b", True),
        ("a\nb", "a.b", False),
        ("x" * 5000 + "needle" + "y" * 5000, "(?i).*NEEDLE.*", True),
        ("aaaa", "(a|aa)+", True),
        ("2026-12-02", r"\d{4}-\d{2}-\d{2}", True),
    ]
    for value, pattern, expected in cases:
        result = await nav.execute_cypher("RETURN $v =~ $p AS m", {"v": value, "p": pattern})
        assert result.rows == [(expected,)], (value[:20], pattern)


async def test_the_timeout_is_a_deadline_on_sqlite_too(nav, sql_backend) -> None:
    """``timeout_seconds`` stops a long statement on both engines (SQLite: progress handler)."""
    big = (
        "UNWIND range(1, 3000) AS a UNWIND range(1, 3000) AS b UNWIND range(1, 3000) AS c "
        "RETURN count(*) AS n"
    )
    start = time.perf_counter()
    with pytest.raises(QueryTimeoutError):
        await nav.execute_cypher(big, timeout_seconds=0.3)
    assert time.perf_counter() - start < 3
    assert (await nav.execute_cypher("RETURN 1 AS one")).rows == [(1,)]
    # The pooled connection has no deadline left: a slower statement without a timeout runs.
    result = await nav.execute_cypher(
        "UNWIND range(1, 300) AS a UNWIND range(1, 300) AS b RETURN count(*) AS n"
    )
    assert result.rows == [(90_000,)]


# ── Finding 7: unbalanced =~ pattern on Postgres ─────────────────────────────


@pytest.mark.parametrize("pattern", ["a)|(b", "a))|((b", "(a"])
async def test_an_unbalanced_regex_is_an_error(nav, pattern) -> None:
    with pytest.raises(NavigationError):
        await nav.execute_cypher("RETURN $v =~ $p AS m", {"v": "axyz", "p": pattern})
    with pytest.raises((NavigationError, CypherUnsupportedError)):
        await nav.execute_cypher(f"RETURN 'axyz' =~ '{pattern}' AS m")


async def test_a_balanced_regex_still_anchors(nav) -> None:
    for value, pattern, expected in [("axyz", "a|b", False), ("b", "(a)|(b)", True)]:
        result = await nav.execute_cypher("RETURN $v =~ $p AS m", {"v": value, "p": pattern})
        assert result.rows == [(expected,)]


# ── Finding 2: SHORTEST pairs and one deadline ───────────────────────────────

SHORTEST = (
    "MATCH p = ANY SHORTEST (a:ModelInstance)-[:R]-+(b:ModelInstance) WHERE a <> b "
    "RETURN count(p) AS n"
)


async def test_shortest_has_a_ceiling_of_pairs(nav) -> None:
    from scinr.newton import configure
    from scinr.newton.config import get_config

    assert (await nav.execute_cypher(SHORTEST)).rows == [(14,)]  # ordered: 12 in tenant a, 2 in b
    cfg = get_config()
    configure(
        graph_backend=cfg.graph_backend,
        storage_backend=cfg.storage_backend,
        freeze_backend=cfg.freeze_backend,
        sql_url=cfg.sql_url,
        sql_schema=cfg.sql_schema,
        cypher_max_shortest_pairs=10,
    )
    with pytest.raises(CypherUnsupportedError) as info:
        await nav.execute_cypher(SHORTEST)  # 6 x 5 = 30 pairs
    assert info.value.reason == "limits"
    assert "CYPHER_MAX_SHORTEST_PAIRS" in str(info.value)
    one = (
        "MATCH p = ANY SHORTEST (a:ModelInstance {uid: 'm0'})-[:R]-+(b:ModelInstance) "
        "WHERE a <> b RETURN count(p) AS n"
    )
    assert (await nav.execute_cypher(one)).rows == [(3,)]


async def test_the_whole_run_has_one_deadline(nav, monkeypatch) -> None:
    """The deadline covers ``find_paths`` (many statements) and the rest: per-statement
    timeouts cannot add up."""
    calls = 0
    original = ShortestPlan.find_paths

    async def slow(self, connection, params, **kw):
        nonlocal calls
        calls += 1
        await asyncio.sleep(5)
        return await original(self, connection, params, **kw)

    monkeypatch.setattr(ShortestPlan, "find_paths", slow)
    start = time.perf_counter()
    with pytest.raises(QueryTimeoutError):
        await nav.execute_cypher(SHORTEST, timeout_seconds=0.3)
    assert calls == 1 and time.perf_counter() - start < 2
    monkeypatch.undo()
    assert (await nav.execute_cypher(SHORTEST)).rows == [(14,)]


# ── Finding 8: errors ────────────────────────────────────────────────────────


async def test_a_refused_write_names_execute_cypher(nav, sql_backend, monkeypatch) -> None:
    cypher_cache.clear_cache()
    statement = sa.insert(T.model_instances).values(uid="w", tenant_id="a", props={})

    def compromised(query, params, *, dialect):
        return CompiledQuery(statement, {}, ("x",), (), None)

    monkeypatch.setattr(cypher, "translate", compromised)
    with pytest.raises(NavigationError) as info:
        await nav.execute_cypher("RETURN 1 AS x")
    assert "execute_raw" not in str(info.value)
    monkeypatch.undo()
    cypher_cache.clear_cache()


async def test_an_internal_error_of_shortest_is_wrapped(nav, monkeypatch) -> None:
    async def broken(self, connection, params, **kw):
        raise RuntimeError("SHORTEST: a frontier batch of no single side")

    monkeypatch.setattr(ShortestPlan, "find_paths", broken)
    with pytest.raises(NavigationError) as info:
        await nav.execute_cypher(SHORTEST)
    assert "SHORTEST" in str(info.value)


async def test_the_sql_is_logged_at_debug_for_the_engine(nav, sql_backend, caplog) -> None:
    query = "MATCH (n:ModelInstance) WHERE n.uid = $u RETURN n.uid AS u"
    with caplog.at_level(logging.INFO, logger="scinr.newton.cypher.run"):
        await nav.execute_cypher(query, {"u": "m1"})
    assert not [r for r in caplog.records if "cypher SQL" in r.getMessage()]
    with caplog.at_level(logging.DEBUG, logger="scinr.newton.cypher.run"):
        await nav.execute_cypher(query, {"u": "m1"})
    (logged,) = [r.getMessage() for r in caplog.records if "cypher SQL" in r.getMessage()]
    assert ("%(p" in logged) if sql_backend.backend == "postgres" else ("?" in logged)


# ── Owner's decisions of 2026-12-02: default deadline, execute_raw on SQLite ──

BIG = (
    "UNWIND range(1, 3000) AS a UNWIND range(1, 3000) AS b UNWIND range(1, 3000) AS c "
    "RETURN count(*) AS n"
)


def _reconfigure(**settings: Any) -> None:
    from scinr.newton import configure
    from scinr.newton.config import get_config

    cfg = get_config()
    configure(
        graph_backend=cfg.graph_backend,
        storage_backend=cfg.storage_backend,
        freeze_backend=cfg.freeze_backend,
        sql_url=cfg.sql_url,
        sql_schema=cfg.sql_schema,
        **settings,
    )


async def test_a_call_without_timeout_gets_the_default_deadline(nav) -> None:
    _reconfigure(cypher_default_timeout_seconds=0.3)
    start = time.perf_counter()
    with pytest.raises(QueryTimeoutError, match="CYPHER_DEFAULT_TIMEOUT_SECONDS"):
        await nav.execute_cypher(BIG)
    assert time.perf_counter() - start < 3
    # an explicit timeout_seconds wins over the default (and names timeout_seconds)
    with pytest.raises(QueryTimeoutError) as info:
        await nav.execute_cypher(BIG, timeout_seconds=0.2)
    assert "CYPHER_DEFAULT_TIMEOUT_SECONDS" not in str(info.value)
    assert (await nav.execute_cypher("RETURN 1 AS one")).rows == [(1,)]


async def test_a_default_deadline_of_zero_is_no_deadline(nav, monkeypatch) -> None:
    from scinr.newton.cypher import run as cypher_run

    seen: list[Any] = []
    original = cypher_run.run_compiled

    async def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append((kwargs.get("timeout_ms"), kwargs.get("default_timeout")))
        return await original(*args, **kwargs)

    monkeypatch.setattr(cypher_run, "run_compiled", spy)
    _reconfigure(cypher_default_timeout_seconds=0)
    assert (await nav.execute_cypher("RETURN 1 AS one")).rows == [(1,)]
    _reconfigure(cypher_default_timeout_seconds=2.5)
    assert (await nav.execute_cypher("RETURN 1 AS one")).rows == [(1,)]
    assert (await nav.execute_cypher("RETURN 1 AS one", timeout_seconds=4)).rows == [(1,)]
    assert seen == [(None, True), (2500, True), (4000, False)]


async def test_execute_raw_stops_at_its_timeout_on_both_engines(nav) -> None:
    """SQLite has no statement_timeout: the progress handler interrupts the statement."""
    endless = (
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 1000000000) "
        "SELECT count(*) AS n FROM c"
    )
    start = time.perf_counter()
    with pytest.raises(QueryTimeoutError):
        await nav.execute_raw(endless, timeout_seconds=0.3)
    assert time.perf_counter() - start < 3
    # the pooled connection keeps no deadline
    short = endless.replace("1000000000", "200000")
    assert await nav.execute_raw(short) == [{"n": 200_000}]
    assert await nav.execute_raw(short, timeout_seconds=30) == [{"n": 200_000}]


async def test_execute_raw_regexp_is_bounded_on_sqlite(nav, sql_backend) -> None:
    if sql_backend.backend != "sqlite":
        pytest.skip("REGEXP is SQLite's operator (Postgres uses ~, bounded by its timeout)")
    query = "SELECT :v REGEXP :p AS m"
    # results of ordinary patterns are re.search's, as before
    for value, pattern, expected in [
        ("abc", "b", 1),
        ("abc", "^b", 0),
        ("été", r"\wt\w", 1),
        ("x" * 20_000 + "needle", "(?i)NEEDLE", 1),
    ]:
        assert await nav.execute_raw(query, {"v": value, "p": pattern}) == [{"m": expected}]
    # catastrophic backtracking: answered by the automaton without freezing the loop
    rows, gap = await _max_loop_gap(
        nav.execute_raw(query, {"v": "a" * 40 + "!", "p": "(a|aa)+$"}, timeout_seconds=5)
    )
    assert rows == [{"m": 0}] and gap < 1.0
    # a pattern whose cost cannot be bounded is refused, not run
    with pytest.raises(NavigationError, match="REGEXP") as info:
        await nav.execute_raw(query, {"v": "a" * 300 + "!", "p": r"(?:a|aa)+(a)\1"})
    assert not isinstance(info.value, QueryTimeoutError)
    # the deadline stops a long automaton run
    with pytest.raises(QueryTimeoutError):  # one REGEXP per row (not a constant)
        await nav.execute_raw(
            "SELECT count(*) AS n FROM (WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL "
            "SELECT x + 1 FROM c WHERE x < 100000000) SELECT x FROM c) "
            "WHERE (:v || x) REGEXP '(a|aa)+x'",
            {"v": "a" * 2000},
            timeout_seconds=0.3,
        )
    assert await nav.execute_raw(query, {"v": "abc", "p": "c$"}) == [{"m": 1}]
