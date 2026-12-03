"""
tests/cypher/test_differential.py -- The Cypher -> SQL translator gives what Neo4j gives
(plans/cypher-sql-translator WP12, 05-verificacion-cierre.md).

For each golden scenario (``s1`` ... ``s9``, ``s8_tenants`` the principal one) the scenario is
loaded on Neo4j + MongoDB (the disposable containers of the golden harness, wiped first), on a
SQLite file and on a disposable Postgres schema; every query of the WP0 corpora assigned to
the scenario (``_differential.load_cases``) runs through ``execute_cypher`` of each navigator
and the results are compared (``_differential.compare``). ``test_report`` writes
``tests/cypher/report.md`` and checks the thresholds of WP12:

* 100 % of ``library.jsonl`` and ``guard.jsonl`` supported and equal (the only allowed
  exception: SQLite rejections with ``reason="unsupported"`` that 00-maestro 4.3 foresees);
* >= 90 % of ``fuzz.jsonl`` supported (denominator in ``_differential.summarize``) and every
  supported query equal.

Needs the golden containers (00-maestro 13.2) **and** Postgres (13.1); without them every test
is skipped, which does not count as passing::

    SCINR_GOLDEN_ALLOW_WIPE=1 PYTHONHASHSEED=0 SCINR_SQL_ALLOW_WIPE=1 \\
        SCINR_SQL_PG_URL=postgresql://newton_admin:newton_admin@127.0.0.1:55432/newton_test \\
        .venv/bin/python -m pytest tests/cypher/test_differential.py -q

``SCINR_DIFF_SCENARIOS`` (comma-separated) and ``SCINR_DIFF_CORPORA`` restrict a run while
developing; the report then says what ran, and ``test_report`` does not check thresholds.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa

from scinr.newton.cypher.values import CypherNode, CypherRelationship
from scinr.newton.exceptions import CypherSyntaxError, CypherUnsupportedError, QueryTimeoutError
from tests.cypher import _differential as D
from tests.golden import _runner
from tests.golden._scenarios import SCENARIOS

pytestmark = pytest.mark.integration

SCENARIO_NAMES = tuple(SCENARIOS)
ENGINES = ("sqlite", "postgres")

#: Per query and engine. A query that needs longer is reported (``timeout``).
TIMEOUT_SECONDS = 60.0
MAX_ROWS = 10_000
#: Runs slower than this are printed (``-s``) as they happen.
SLOW_SECONDS = 5.0
#: Generated SQL longer than this is not sent to Postgres (a planner that hangs on a huge
#: statement cannot be cancelled, WP7); the run is reported as ``skipped``.
PG_SQL_LIMIT = 2_000_000


def _selected(name: str, default: Sequence[str]) -> tuple[str, ...]:
    value = os.getenv(name)
    return tuple(v.strip() for v in value.split(",") if v.strip()) if value else tuple(default)


RUN_SCENARIOS = _selected("SCINR_DIFF_SCENARIOS", SCENARIO_NAMES)
RUN_CORPORA = _selected("SCINR_DIFF_CORPORA", D.CORPORA)
FULL_RUN = RUN_SCENARIOS == SCENARIO_NAMES and RUN_CORPORA == D.CORPORA

_RECORDS: list[D.Record] = []
_SHAPES: dict[str, D.Shape] = {}
_RAN: list[str] = []


# ── SQLite has no statement timeout: interrupt it from a timer ───────────────


class _SqliteWatchdog:
    """Keeps the raw ``sqlite3`` connections of the run and interrupts them on demand."""

    def __init__(self) -> None:
        self.connections: list[Any] = []
        self.fired = False

    def on_connect(self, dbapi_connection: Any, _record: Any) -> None:
        driver = getattr(dbapi_connection, "driver_connection", None)
        raw = getattr(driver, "_conn", None)
        if raw is not None and hasattr(raw, "interrupt"):
            self.connections.append(raw)

    @contextmanager
    def deadline(self, seconds: float) -> Iterator[None]:
        self.fired = False

        def fire() -> None:
            self.fired = True
            for connection in list(self.connections):
                try:
                    connection.interrupt()
                except Exception:  # noqa: BLE001 - closed connection
                    pass

        timer = threading.Timer(seconds, fire)
        timer.start()
        try:
            yield
        finally:
            timer.cancel()


@contextmanager
def _watchdog() -> Iterator[_SqliteWatchdog]:
    watchdog = _SqliteWatchdog()
    sa.event.listen(sa.engine.Engine, "connect", watchdog.on_connect)
    try:
        yield watchdog
    finally:
        sa.event.remove(sa.engine.Engine, "connect", watchdog.on_connect)


# ── Running the queries on the navigator of the configured engine ────────────


async def _normalizer(nav: Any) -> D.Normalizer:
    """The element ids and ObjectIds of the scenario on this engine."""
    normalizer = D.Normalizer()
    nodes = (await nav.execute_cypher("MATCH (n) RETURN n")).rows
    rels = (await nav.execute_cypher("MATCH ()-[r]->() RETURN r")).rows
    found: set[str] = set()
    for (node,) in nodes:
        assert isinstance(node, CypherNode)
        for value in node.properties.values():
            for text in value if isinstance(value, list) else [value]:
                if isinstance(text, str):
                    found.update(D._OBJECT_ID_RE.findall(D._TIMESTAMP_RE.sub("", text)))
    normalizer.object_ids = {oid: f"<oid:{n}>" for n, oid in enumerate(sorted(found))}
    for (node,) in nodes:
        normalizer.element_ids[node.element_id] = ["N", *normalizer.node_identity(node)]
    for (rel,) in rels:
        assert isinstance(rel, CypherRelationship)
        normalizer.element_ids[rel.element_id] = normalizer.relationship(rel)
    return normalizer


async def run_queries(
    nav: Any,
    cases: Sequence[D.Case],
    *,
    engine: str,
    watchdog: _SqliteWatchdog | None = None,
) -> dict[str, D.Outcome]:
    """Every case on the navigator *nav* (engine ``neo4j``, ``sqlite`` or ``postgres``)."""
    normalizer = await _normalizer(nav)
    outcomes: dict[str, D.Outcome] = {}
    for case in cases:
        outcome = await _run_one(nav, case, engine, normalizer, watchdog)
        outcomes[case.ident] = outcome
        if outcome.seconds > SLOW_SECONDS or outcome.kind == "timeout":
            print(
                f"  slow {engine} {case.ident}: {outcome.kind} {outcome.seconds:.1f}s", flush=True
            )
    return outcomes


async def _run_one(
    nav: Any,
    case: D.Case,
    engine: str,
    normalizer: D.Normalizer,
    watchdog: _SqliteWatchdog | None,
) -> D.Outcome:
    if engine == "postgres":
        size = _pg_sql_size(nav, case)
        if size is not None and size > PG_SQL_LIMIT:
            return D.Outcome("skipped", message=f"generated SQL has {size} characters")
    started = time.perf_counter()
    try:
        if watchdog is not None:
            with watchdog.deadline(TIMEOUT_SECONDS):
                result = await nav.execute_cypher(case.query, case.params, max_rows=MAX_ROWS)
        else:
            result = await nav.execute_cypher(
                case.query, case.params, timeout_seconds=TIMEOUT_SECONDS, max_rows=MAX_ROWS
            )
    except CypherUnsupportedError as exc:
        return D.Outcome("rejected", reason=exc.reason, message=str(exc))
    except QueryTimeoutError as exc:
        return D.Outcome("timeout", reason="timeout", message=str(exc)[:300])
    except Exception as exc:  # noqa: BLE001 - every error is part of the outcome
        seconds = time.perf_counter() - started
        if watchdog is not None and watchdog.fired:
            return D.Outcome("timeout", reason="timeout", message="interrupted", seconds=seconds)
        code = getattr(exc, "code", None) or getattr(exc, "reason", None) or ""
        reason = f"{type(exc).__name__}{' ' + code if code else ''}"
        if isinstance(exc, CypherSyntaxError):
            reason = "CypherSyntaxError"
        return D.Outcome("error", reason=reason, message=str(exc)[:500], seconds=seconds)
    seconds = time.perf_counter() - started
    rows = result.rows
    truncated = len(rows) > MAX_ROWS
    return D.Outcome(
        "ok",
        columns=tuple(result.columns),
        rows=normalizer.rows(rows[:MAX_ROWS]),
        missing=tuple(result.missing),
        truncated=truncated,
        seconds=seconds,
    )


def _pg_sql_size(nav: Any, case: D.Case) -> int | None:
    """Length of the SQL the translator generates for *case* (``None``: not translated)."""
    from sqlalchemy.dialects import postgresql

    from scinr.newton.cypher.cache import cached_translate

    try:
        compiled = cached_translate(case.query, case.params, dialect=nav._dl)
        return len(str(compiled.statement.compile(dialect=postgresql.dialect())))
    except Exception:  # noqa: BLE001 - execute_cypher reports it
        return None


# ── Loading a scenario on each engine ────────────────────────────────────────


async def neo4j_outcomes(scenario: str, cases: Sequence[D.Case]) -> dict[str, D.Outcome]:
    """Load *scenario* on Neo4j + MongoDB and run *cases* there."""
    from scinr.newton.navigation import graph_navigator

    await _runner.run_scenario(scenario, with_trace=False)
    async with graph_navigator() as nav:
        return await run_queries(nav, cases, engine="neo4j")


def sql_settings(engine: str, folder: Path) -> tuple[dict[str, Any], Any]:
    """``configure_harness`` settings of an empty database of *engine*, and its dump."""
    from tests.sql._dump import dump_sql

    if engine == "sqlite":
        folder.mkdir(parents=True, exist_ok=True)
        database = folder / "newton.db"
        if database.exists():
            database.unlink()
        url, schema, dump_schema = f"sqlite:///{database}", "newton", None
    else:
        from tests.sql.conftest import WIPE_SCHEMA_PREFIX, _skip_unless_pg_wipeable, drop_pg_schema

        url = _skip_unless_pg_wipeable()
        schema = f"{WIPE_SCHEMA_PREFIX}{os.getpid()}_diff"
        drop_pg_schema(url, schema)
        dump_schema = schema
    settings = {
        "graph_backend": engine,
        "storage_backend": engine,
        "freeze_backend": engine,
        "sql_url": url,
        "sql_schema": schema,
    }
    return settings, (lambda: dump_sql(url, dump_schema))


async def sql_outcomes(
    engine: str, scenario: str, cases: Sequence[D.Case], folder: Path
) -> dict[str, D.Outcome]:
    """Load *scenario* on a fresh database of *engine* and run *cases* there."""
    from scinr.newton.cypher.cache import clear_cache
    from scinr.newton.navigation import graph_navigator
    from scinr.newton.sql.engine import reset_engines

    settings, dump = sql_settings(engine, folder)
    try:
        await _runner.run_scenario(scenario, settings=settings, dump=dump, with_trace=False)
        clear_cache()
        with _watchdog() as watchdog:
            async with graph_navigator() as nav:
                return await run_queries(
                    nav, cases, engine=engine, watchdog=watchdog if engine == "sqlite" else None
                )
    finally:
        reset_engines()
        if engine == "postgres":
            from tests.sql.conftest import drop_pg_schema

            drop_pg_schema(settings["sql_url"], settings["sql_schema"])


# ── Fixed cases (WP12 point 5): a self-loop, ``Record.data()`` ──────────────

#: A small graph no golden scenario has: a relationship from a node to itself.
_FIXED_NEO4J = (
    "CREATE (m0:ModelInstance {uid: 'm0', tenant_id: 't', model_class: 'C', n: 0}), "
    "(m1:ModelInstance {uid: 'm1', tenant_id: 't', model_class: 'C', n: 1}), "
    "(m0)-[:R {k: 0}]->(m1), (m0)-[:LOOP {k: 9}]->(m0)"
)
_FIXED_EDGES = (("R", "m0", "m1", 0), ("LOOP", "m0", "m0", 9))

#: 00-maestro 4.7: how a self-loop matches an undirected pattern (once or once per direction).
SELF_LOOP_QUERIES = (
    "MATCH (a:ModelInstance)-[r]-(b) RETURN a.uid AS a, type(r) AS t, b.uid AS b",
    "MATCH (a:ModelInstance {uid: 'm0'})-[r:LOOP]-(b) RETURN count(*) AS c",
    "MATCH (a:ModelInstance {uid: 'm0'})-[r]-(a) RETURN type(r) AS t",
    "MATCH (a:ModelInstance)<-[r:LOOP]-(b) RETURN a.uid AS a, b.uid AS b",
    "MATCH (a:ModelInstance)-[r]-(b) RETURN count(DISTINCT r) AS c, count(r) AS n",
    "MATCH p = (a:ModelInstance {uid: 'm0'})-[*1..3]-(b) "
    "RETURN [x IN nodes(p) | x.uid] AS ns, [x IN relationships(p) | type(x)] AS ts",
    "MATCH (a:ModelInstance {uid: 'm0'})-[*1..3]-(b) RETURN DISTINCT b.uid AS b",
    "MATCH (a:ModelInstance {uid: 'm0'})-[*0..2]-(b) RETURN b.uid AS b, count(*) AS n",
)

#: 00-maestro 4.6.6: ``CypherResult.data()`` against the driver's ``Record.data()``.
DATA_QUERIES = (
    "MATCH p = (a:ModelInstance {uid: 'm0'})-[r:R]->(b) "
    "RETURN a, r, b, p, [r, a] AS l, {r: r, n: a, x: [p]} AS m",
    "MATCH p = (a:ModelInstance {uid: 'm0'})-[:LOOP]-(a) RETURN p",
    "MATCH p = (b:ModelInstance {uid: 'm1'})<-[:R]-(a) RETURN p, nodes(p) AS ns",
    "MATCH (a:ModelInstance {uid: 'm0'}) RETURN a.n AS n, [a.uid] AS l, {k: a.uid} AS m",
)


async def _fixed_on_neo4j() -> tuple[list[Any], list[Any], dict[str, D.Outcome]]:
    """``(execute_raw rows, execute_cypher().data(), outcomes)`` of the fixed queries."""
    from scinr.newton.navigation.neo4j.navigator import Neo4jGraphNavigator

    _runner.wipe_databases()
    _runner.configure_harness()
    nav = Neo4jGraphNavigator()
    await nav.connect()
    try:
        driver = nav._live_driver()
        async with driver.session(database=_runner.NEO4J_DATABASE) as session:
            await (await session.run(_FIXED_NEO4J)).consume()
        raw = [await nav.execute_raw(q) for q in DATA_QUERIES]
        data = [(await nav.execute_cypher(q)).data() for q in DATA_QUERIES]
        cases = [D.Case("fixed", i, q, {}, ()) for i, q in enumerate(SELF_LOOP_QUERIES)]
        outcomes = await run_queries(nav, cases, engine="neo4j")
    finally:
        await nav.close()
    return raw, data, outcomes


async def _fixed_on_sql(engine: str, folder: Path) -> tuple[list[Any], dict[str, D.Outcome]]:
    from scinr.newton.cypher.cache import clear_cache
    from scinr.newton.navigation import graph_navigator
    from scinr.newton.sql import tables as T
    from scinr.newton.sql.engine import get_sync_engine, reset_engines
    from scinr.newton.sql.schema import ensure_schema

    settings, _ = sql_settings(engine, folder)
    try:
        _runner.configure_harness(**settings)
        ensure_schema()
        with get_sync_engine().begin() as connection:
            connection.execute(
                sa.insert(T.model_instances),
                [
                    {"uid": f"m{i}", "tenant_id": "t", "model_class": "C", "props": {"n": i}}
                    for i in range(2)
                ],
            )
            connection.execute(
                sa.insert(T.edges),
                [
                    {
                        "tenant_id": "t",
                        "type": rel,
                        "src_label": "ModelInstance",
                        "src_key": src,
                        "dst_label": "ModelInstance",
                        "dst_key": dst,
                        "_ident": "",
                        "props": {"k": k},
                    }
                    for rel, src, dst, k in _FIXED_EDGES
                ],
            )
        clear_cache()
        async with graph_navigator() as nav:
            data = [(await nav.execute_cypher(q)).data() for q in DATA_QUERIES]
            cases = [D.Case("fixed", i, q, {}, ()) for i, q in enumerate(SELF_LOOP_QUERIES)]
            outcomes = await run_queries(nav, cases, engine=engine)
    finally:
        reset_engines()
        if engine == "postgres":
            from tests.sql.conftest import drop_pg_schema

            drop_pg_schema(settings["sql_url"], settings["sql_schema"])
    return data, outcomes


# ── Tests ────────────────────────────────────────────────────────────────────


@pytest.fixture
def golden_available() -> None:
    try:
        _runner.guard()
        _runner.wipe_databases()
    except _runner.GoldenUnavailable as exc:
        pytest.skip(f"Neo4j + MongoDB golden containers unavailable: {exc}")
    from tests.sql.conftest import _skip_unless_pg_wipeable

    _skip_unless_pg_wipeable()


@pytest.mark.parametrize("scenario", RUN_SCENARIOS)
async def test_scenario(scenario: str, golden_available: None, tmp_path: Path) -> None:
    """Every case of *scenario*: same result on Neo4j, SQLite and Postgres."""
    cases = [c for c in D.load_cases(RUN_CORPORA, SCENARIO_NAMES) if scenario in c.scenarios]
    for case in cases:
        if case.ident not in _SHAPES:
            _SHAPES[case.ident] = D.classify(case.query)
    neo = await neo4j_outcomes(scenario, cases)
    bad: list[str] = []
    for engine in ENGINES:
        sql = await sql_outcomes(engine, scenario, cases, tmp_path / engine)
        for case in cases:
            verdict, detail = D.judge(
                case, scenario, neo[case.ident], sql[case.ident], _SHAPES[case.ident]
            )
            _RECORDS.append(
                D.Record(
                    case,
                    scenario,
                    engine,
                    verdict,
                    detail,
                    neo[case.ident].seconds,
                    sql[case.ident].seconds,
                )
            )
            if verdict in ("different", "sql_error", "timeout", "skipped"):
                bad.append(f"{case.ident} {engine}: {verdict} {detail[:300]}")
    _RAN.append(scenario)
    assert not bad, f"{len(bad)} runs differ on {scenario}:\n" + "\n".join(bad[:30])


async def test_fixed_cases(golden_available: None, tmp_path: Path) -> None:
    """A self-loop in undirected patterns (4.7) and ``data()`` of nodes, relationships and
    paths (4.6.6) give what Neo4j and its driver give, on both SQL engines."""
    raw, neo_data, neo = await _fixed_on_neo4j()
    assert neo_data == raw, "CypherResult.data() on Neo4j differs from Record.data()"
    problems: list[str] = []
    for engine in ENGINES:
        data, sql = await _fixed_on_sql(engine, tmp_path / engine)
        for query, want, got in zip(DATA_QUERIES, raw, data, strict=True):
            if want != got:
                problems.append(f"{engine} data() {query}\n  neo4j={want}\n  sql={got}")
        for i, query in enumerate(SELF_LOOP_QUERIES):
            ident = f"fixed:{i}"
            verdict, detail = D.compare(neo[ident], sql[ident], D.classify(query))
            if verdict not in ("equal", "equal_unordered"):
                problems.append(f"{engine} {query}\n  {verdict} {detail}")
    assert not problems, "\n".join(problems)


def test_report() -> None:
    """Write ``report.md``; on a full run, check the thresholds of WP12."""
    if not _RECORDS:
        pytest.skip("no scenario ran (see the skips of test_scenario)")
    summary = D.write_report(_RECORDS, _SHAPES, scenarios=_RAN, engines=ENGINES)
    if not FULL_RUN or tuple(_RAN) != SCENARIO_NAMES:
        pytest.skip(f"partial run ({', '.join(_RAN)}; {', '.join(RUN_CORPORA)}): no thresholds")
    problems: list[str] = []
    for (corpus, engine), e in summary.items():
        bad = e["different"] + e["sql_error"] + e["timeout"] + e["skipped"]
        if bad:
            problems.append(f"{corpus}/{engine}: {bad} supported queries not equal")
        if corpus in ("library", "guard"):
            rejected = dict(e["rejected"])
            allowed = rejected.pop("unsupported", 0) if engine == "sqlite" else 0
            if rejected:
                problems.append(f"{corpus}/{engine}: rejected {rejected}")
            if allowed:
                problems.append(
                    f"{corpus}/{engine}: {allowed} SQLite 'unsupported' rejections "
                    "(00-maestro 4.3; the owner must be asked, WP12)"
                )
        elif e["denominator"] and e["supported"] < 0.9 * e["denominator"]:
            problems.append(
                f"fuzz/{engine}: {e['supported']}/{e['denominator']} supported (< 90 %)"
            )
    assert not problems, "\n".join(problems)
