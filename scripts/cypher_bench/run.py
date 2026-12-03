"""Benchmark of the Cypher -> SQL translator (plans/cypher-sql-translator WP14).

    SCINR_GOLDEN_ALLOW_WIPE=1 PYTHONHASHSEED=0 SCINR_SQL_ALLOW_WIPE=1 \\
        SCINR_SQL_PG_URL=postgresql://newton_admin:newton_admin@127.0.0.1:55432/newton_test \\
        .venv/bin/python scripts/cypher_bench/run.py --out scripts/cypher_bench/results.json

Phases (``--phases``, all by default; see README.md):

``translate``
    Every query of the WP0 corpora (``tests/cypher/corpus``), both SQL dialects, no database:
    ``translate`` without cache (median of ``--translate-reps`` runs per query) and with cache
    (``cached_translate`` hits), the SQLAlchemy compilation to text, and the size of the
    generated SQL (characters, ``UNION`` keywords). p50 / p95 over the queries.
``golden``
    The golden scenario ``--scenario`` (the largest one by default) loaded on Neo4j + MongoDB,
    on a SQLite file and on a disposable Postgres schema. For every query of the corpora that
    runs on that scenario: the planning cost of its SQL (Postgres ``EXPLAIN (SUMMARY)``
    planning time, under a statement timeout and only below ``--pg-max-chars`` characters:
    a planner stuck on a huge statement cannot be cancelled; SQLite ``EXPLAIN``: preparation
    time and VM opcodes, under an interrupt timer) and the time of ``execute_cypher`` on the
    three engines (warm translation cache, median of ``--reps`` runs), with the SQL / Neo4j
    ratio.
``synthetic``
    The synthetic corpus of ``scripts/sql_bench/corpus.py`` (``--synthetic-nodes`` nodes)
    written through ``GraphStore`` on the three engines, and a fixed set of read queries in the
    shape the graphApi guard produces (:data:`SYNTHETIC_QUERIES`), each with
    ``--synthetic-samples`` parameter samples: p50 / p95 per engine.
``memory``
    On the synthetic SQLite and Postgres databases: peak of live Python memory
    (``tracemalloc``, as ``scripts/memory_bench``) of ``execute_cypher`` returning 1 000 to
    10 000 nodes / paths with ``max_rows=10_000``, to check that hydration is linear in rows.

Targets (05-verificacion-cierre WP14): ``translate`` p95 < 15 ms uncached and < 1 ms cached;
no query more than 5x slower on SQL than on Neo4j without an explanation; hydration linear in
rows. The script reports; it does not assert (the SQL size budget is watched by
``tests/sql/test_cypher_budget.py``).

Safety: the golden phase wipes the golden containers (Neo4j 7698, MongoDB 27028) through the
harness guard (``SCINR_GOLDEN_ALLOW_WIPE=1``); Postgres schemas are ``newton_test_<pid>_*`` in a
database whose name contains ``test`` (``SCINR_SQL_ALLOW_WIPE=1``), dropped at the end. Never run
it together with the golden, contract or differential suites (they share the databases).
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import platform
import random
import re
import statistics
import sys
import tempfile
import threading
import time
import tracemalloc
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "sql_bench"))

DEFAULT_SCENARIO = "s7_freeze_restore"  # the largest golden scenario (454 rows in SQLite)
ENGINES = ("sqlite", "postgres")
UNION_RE = re.compile(r"\bUNION\b")
PLANNING_RE = re.compile(r"Planning Time: ([\d.]+) ms")
MIB = 1024 * 1024


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (``q`` in 0..100) of *values*; ``nan`` when empty."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, round(q / 100 * (len(ordered) - 1))))
    return ordered[rank]


def summary(values: Sequence[float]) -> dict[str, float]:
    return {
        "n": len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": max(values) if values else float("nan"),
        "mean": statistics.fmean(values) if values else float("nan"),
    }


def timed(fn: Callable[[], Any], reps: int) -> tuple[float, Any]:
    """Median seconds of *reps* calls of *fn* and the result of the last one."""
    times = []
    result = None
    for _ in range(reps):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times), result


def dialects() -> dict[str, Any]:
    from sqlalchemy.dialects import postgresql, sqlite

    from scinr.newton.sql.dialect import PostgresDialect, SqliteDialect

    return {
        "postgres": (PostgresDialect(), postgresql.psycopg.dialect()),
        "sqlite": (SqliteDialect(), sqlite.dialect()),
    }


def load_cases(corpora: Sequence[str], sample: int, ids: str | None = None) -> list[Any]:
    from tests.cypher import _differential as D
    from tests.golden._scenarios import SCENARIOS

    cases = D.load_cases(tuple(corpora), tuple(SCENARIOS))
    if ids:
        wanted = {i.strip() for i in ids.split(",")}
        cases = [c for c in cases if c.ident in wanted]
    return cases[::sample] if sample > 1 else cases


# ---------------------------------------------------------------------------
# Phase: translate
# ---------------------------------------------------------------------------


def sql_text(compiled: Any, sa_dialect: Any) -> str:
    return str(compiled.statement.compile(dialect=sa_dialect))


def phase_translate(args: argparse.Namespace, cases: list[Any]) -> dict[str, Any]:
    from scinr.newton.cypher import translate
    from scinr.newton.cypher.cache import cached_translate, clear_cache
    from scinr.newton.exceptions import CypherSyntaxError, CypherUnsupportedError

    out: dict[str, Any] = {}
    # Warm-up: the first parse imports ANTLR and fills its DFA cache (~0.3 s, not per query).
    translate("MATCH (n:Document) RETURN n.name", {}, dialect=dialects()["sqlite"][0])
    for engine, (dl, sa_dialect) in dialects().items():
        rows: dict[str, Any] = {}
        log(f"translate {engine}: {len(cases)} queries")
        for case in cases:
            row: dict[str, Any] = {}
            try:
                seconds, compiled = timed(
                    lambda c=case, d=dl: translate(c.query, c.params, dialect=d),
                    args.translate_reps,
                )
                row["status"] = "ok"
            except (CypherUnsupportedError, CypherSyntaxError) as exc:
                row["status"] = getattr(exc, "reason", None) or "syntax"
                rows[case.ident] = row
                continue
            row["translate_ms"] = seconds * 1000
            clear_cache()
            cached_translate(case.query, case.params, dialect=dl)
            hit, _ = timed(
                lambda c=case, d=dl: cached_translate(c.query, c.params, dialect=d),
                args.cached_reps,
            )
            row["cached_ms"] = hit * 1000
            start = time.perf_counter()
            text = sql_text(compiled, sa_dialect)
            row["sa_compile_ms"] = (time.perf_counter() - start) * 1000
            row["sql_chars"] = len(text)
            row["unions"] = len(UNION_RE.findall(text))
            rows[case.ident] = row
        clear_cache()
        ok = [r for r in rows.values() if r["status"] == "ok"]
        out[engine] = {
            "status": dict(Counter(r["status"] for r in rows.values())),
            "translate_ms": summary([r["translate_ms"] for r in ok]),
            "cached_ms": summary([r["cached_ms"] for r in ok]),
            "sa_compile_ms": summary([r["sa_compile_ms"] for r in ok]),
            "sql_chars": summary([r["sql_chars"] for r in ok]),
            "sql_chars_total": sum(r["sql_chars"] for r in ok),
            "unions": summary([r["unions"] for r in ok]),
            "queries": rows,
        }
    return out


# ---------------------------------------------------------------------------
# Planning cost of the generated SQL
# ---------------------------------------------------------------------------


@contextmanager
def interrupt_after(dbapi_connection: Any, seconds: float) -> Iterator[dict[str, bool]]:
    """SQLite has no statement timeout: interrupt *dbapi_connection* from a timer."""
    state = {"fired": False}

    def fire() -> None:
        state["fired"] = True
        try:
            dbapi_connection.interrupt()
        except Exception:  # noqa: BLE001 - closed connection
            pass

    timer = threading.Timer(seconds, fire)
    timer.start()
    try:
        yield state
    finally:
        timer.cancel()


def explain_costs(
    engine: str, cases: list[Any], args: argparse.Namespace, schema: str
) -> dict[str, Any]:
    """Planning cost of the SQL of every case, on the configured database of *engine*.

    Postgres: ``EXPLAIN (SUMMARY)`` (plans, does not run) under ``statement_timeout``; SQL
    longer than ``--pg-max-chars`` is not sent. SQLite: ``EXPLAIN`` prepares the statement
    and lists its VM program: the time and the number of opcodes.
    """
    import sqlalchemy as sa

    from scinr.newton.cypher.cache import cached_translate
    from scinr.newton.exceptions import CypherSyntaxError, CypherUnsupportedError
    from scinr.newton.sql.dialect import get_dialect
    from scinr.newton.sql.engine import get_sync_engine

    sa_engine = get_sync_engine()
    dl = get_dialect(str(sa_engine.url))
    sa_dialect = dialects()[engine][1]
    prefix = "EXPLAIN (SUMMARY) " if engine == "postgres" else "EXPLAIN "
    explaining = {"on": False}

    def rewrite(conn, cursor, statement, parameters, context, executemany):  # noqa: ANN001
        if explaining["on"]:
            return prefix + statement, parameters
        return statement, parameters

    sa.event.listen(sa_engine, "before_cursor_execute", rewrite, retval=True)
    out: dict[str, Any] = {}
    try:
        for case in cases:
            try:
                compiled = cached_translate(case.query, case.params, dialect=dl)
            except (CypherUnsupportedError, CypherSyntaxError):
                continue
            chars = len(sql_text(compiled, sa_dialect))
            row: dict[str, Any] = {"sql_chars": chars}
            if engine == "postgres" and chars > args.pg_max_chars:
                row["skipped"] = "too_large"
                out[case.ident] = row
                continue
            with sa_engine.connect() as conn:
                transaction = conn.begin()
                try:
                    dl.use_schema(conn, schema)
                    if engine == "postgres":
                        dl.set_statement_timeout(conn, int(args.plan_timeout * 1000))
                    raw = conn.connection.dbapi_connection
                    explaining["on"] = True
                    start = time.perf_counter()
                    with (
                        interrupt_after(raw, args.plan_timeout)
                        if engine == "sqlite"
                        else (_nullcontext())
                    ):
                        try:
                            result = conn.execute(compiled.statement, compiled.params).fetchall()
                        except Exception as exc:  # noqa: BLE001 - reported per query
                            row["error"] = type(exc).__name__
                            result = []
                    seconds = time.perf_counter() - start
                finally:
                    explaining["on"] = False
                    transaction.rollback()
            row["explain_ms"] = seconds * 1000
            if engine == "postgres":
                text = "\n".join(str(r[0]) for r in result)
                found = PLANNING_RE.search(text)
                if found:
                    row["planning_ms"] = float(found.group(1))
            else:
                row["opcodes"] = len(result)
            out[case.ident] = row
    finally:
        sa.event.remove(sa_engine, "before_cursor_execute", rewrite)
    return out


@contextmanager
def _nullcontext() -> Iterator[None]:
    yield None


def phase_plan(args: argparse.Namespace, cases: list[Any]) -> dict[str, Any]:
    """Planning cost of every case on existing databases (``--plan-sqlite`` file,
    ``--plan-pg-schema`` in ``SCINR_SQL_PG_URL``); read only, nothing is wiped."""
    from scinr.newton.config import configure
    from scinr.newton.cypher.cache import clear_cache
    from scinr.newton.sql.engine import reset_engines

    out: dict[str, Any] = {}
    targets = []
    if args.plan_sqlite:
        targets.append(("sqlite", f"sqlite:///{args.plan_sqlite}", "newton"))
    if args.plan_pg_schema:
        targets.append(("postgres", os.environ["SCINR_SQL_PG_URL"], args.plan_pg_schema))
    for engine, url, schema in targets:
        configure(graph_backend=engine, sql_url=url, sql_schema=schema, log_level="ERROR")
        clear_cache()
        try:
            log(f"plan {engine}: {len(cases)} queries")
            out[engine] = explain_costs(engine, cases, args, schema)
        finally:
            reset_engines()
    return out


# ---------------------------------------------------------------------------
# Running queries on a navigator
# ---------------------------------------------------------------------------


async def time_queries(
    nav: Any,
    cases: Sequence[tuple[str, str, dict[str, Any]]],
    *,
    engine: str,
    reps: int,
    timeout_s: float,
    skip: set[str] = frozenset(),  # type: ignore[assignment]
) -> dict[str, Any]:
    """``execute_cypher`` of every ``(ident, query, params)``: one warm-up call (translation
    cache, connection pool), then the median of *reps* calls."""
    from scinr.newton.exceptions import CypherSyntaxError, CypherUnsupportedError

    out: dict[str, Any] = {}
    for ident, query, params in cases:
        if ident in skip:
            out[ident] = {"status": "skipped"}
            continue
        kwargs: dict[str, Any] = {"max_rows": 10_000}
        if engine != "sqlite":
            kwargs["timeout_seconds"] = timeout_s
        try:
            result = await nav.execute_cypher(query, params, **kwargs)
            times = []
            for _ in range(reps):
                start = time.perf_counter()
                result = await nav.execute_cypher(query, params, **kwargs)
                times.append(time.perf_counter() - start)
            out[ident] = {
                "status": "ok",
                "ms": statistics.median(times) * 1000,
                "rows": len(result.rows),
            }
        except CypherUnsupportedError as exc:
            out[ident] = {"status": exc.reason}
        except CypherSyntaxError:
            out[ident] = {"status": "syntax"}
        except Exception as exc:  # noqa: BLE001 - reported per query
            out[ident] = {"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    return out


@contextmanager
def sqlite_watchdog(seconds: float) -> Iterator[None]:
    """Interrupt any SQLite connection of the run that is still busy after *seconds*.

    Arms a timer around every ``execute`` of the engines (SQLite has no statement timeout).
    """
    import sqlalchemy as sa

    timers: dict[int, threading.Timer] = {}

    def before(conn, cursor, statement, parameters, context, executemany):  # noqa: ANN001
        raw = conn.connection.dbapi_connection
        driver = getattr(raw, "driver_connection", raw)
        target = getattr(driver, "_conn", driver)
        if hasattr(target, "interrupt"):
            timer = threading.Timer(seconds, target.interrupt)
            timer.start()
            timers[id(cursor)] = timer

    def after(conn, cursor, statement, parameters, context, executemany):  # noqa: ANN001
        timer = timers.pop(id(cursor), None)
        if timer is not None:
            timer.cancel()

    sa.event.listen(sa.engine.Engine, "before_cursor_execute", before)
    sa.event.listen(sa.engine.Engine, "after_cursor_execute", after)
    try:
        yield
    finally:
        sa.event.remove(sa.engine.Engine, "before_cursor_execute", before)
        sa.event.remove(sa.engine.Engine, "after_cursor_execute", after)
        for timer in timers.values():
            timer.cancel()


# ---------------------------------------------------------------------------
# Phase: golden scenario
# ---------------------------------------------------------------------------


def pg_base_url() -> str:
    url = os.environ.get("SCINR_SQL_PG_URL", "")
    if os.environ.get("SCINR_SQL_ALLOW_WIPE") != "1" or not url:
        raise SystemExit(
            "the golden/synthetic phases need SCINR_SQL_PG_URL and SCINR_SQL_ALLOW_WIPE=1"
        )
    from urllib.parse import urlparse

    parsed = urlparse(url)
    if parsed.hostname not in ("127.0.0.1", "localhost", "::1") or "test" not in parsed.path:
        raise SystemExit(f"refusing to use a non-disposable Postgres database: {parsed.path}")
    return url


def drop_schema(url: str, schema: str) -> None:
    from tests.sql.conftest import drop_pg_schema

    drop_pg_schema(url, schema)


def sql_settings(engine: str, folder: Path, tag: str) -> dict[str, Any]:
    if engine == "sqlite":
        folder.mkdir(parents=True, exist_ok=True)
        database = folder / f"{tag}.db"
        for suffix in ("", "-wal", "-shm"):
            Path(f"{database}{suffix}").unlink(missing_ok=True)
        return {
            "graph_backend": "sqlite",
            "storage_backend": "sqlite",
            "freeze_backend": "sqlite",
            "sql_url": f"sqlite:///{database}",
            "sql_schema": "newton",
        }
    url = pg_base_url()
    schema = f"newton_test_{os.getpid()}_{tag}"
    drop_schema(url, schema)
    return {
        "graph_backend": "postgres",
        "storage_backend": "postgres",
        "freeze_backend": "postgres",
        "sql_url": url,
        "sql_schema": schema,
    }


async def phase_golden(args: argparse.Namespace, cases: list[Any], folder: Path) -> dict[str, Any]:
    from scinr.newton.cypher.cache import clear_cache
    from scinr.newton.navigation import graph_navigator
    from scinr.newton.sql.engine import reset_engines
    from tests.golden import _runner
    from tests.sql._dump import dump_sql

    _runner.guard()
    scenario = args.scenario
    selected = [c for c in cases if scenario in c.scenarios]
    work = [(c.ident, c.query, c.params) for c in selected]
    log(f"golden {scenario}: {len(work)} queries; loading Neo4j")
    await _runner.run_scenario(scenario, with_trace=False)
    async with graph_navigator() as nav:
        neo = await time_queries(
            nav, work, engine="neo4j", reps=args.reps, timeout_s=args.exec_timeout
        )
    result: dict[str, Any] = {"scenario": scenario, "neo4j": neo}
    for engine in ENGINES:
        settings = sql_settings(engine, folder, f"golden_{scenario}")
        try:
            log(f"golden {scenario}: loading {engine}")
            dump_schema = settings["sql_schema"] if engine == "postgres" else None
            await _runner.run_scenario(
                scenario,
                settings=settings,
                dump=lambda s=settings, d=dump_schema: dump_sql(s["sql_url"], d),
                with_trace=False,
            )
            clear_cache()
            log(f"golden {scenario}: planning cost of every corpus query on {engine}")
            plans = explain_costs(engine, cases, args, settings["sql_schema"])
            result.setdefault("plans", {})[engine] = plans
            skip = {i for i, r in plans.items() if r.get("skipped") or r.get("error")}
            log(f"golden {scenario}: executing on {engine}")
            with sqlite_watchdog(args.exec_timeout) if engine == "sqlite" else _nullcontext():
                async with graph_navigator() as nav:
                    runs = await time_queries(
                        nav,
                        work,
                        engine=engine,
                        reps=args.reps,
                        timeout_s=args.exec_timeout,
                        skip=skip,
                    )
            for ident, row in runs.items():
                row.update(plans.get(ident, {}))
            result[engine] = runs
        finally:
            reset_engines()
            if engine == "postgres":
                drop_schema(settings["sql_url"], settings["sql_schema"])
    result["comparison"] = compare_engines(result, ENGINES, args.worst)
    return result


def compare_engines(result: dict[str, Any], engines: Sequence[str], worst: int) -> dict[str, Any]:
    """Per engine: execution p50/p95 of the queries both engines ran, the SQL/Neo4j ratio and
    the worst queries by ratio (with what may explain them: SQL size, planning cost)."""
    neo = result["neo4j"]
    out: dict[str, Any] = {}
    for engine in engines:
        runs = result[engine]
        both = [
            i
            for i, r in runs.items()
            if r.get("status") == "ok" and neo.get(i, {}).get("status") == "ok"
        ]
        ratios = {i: runs[i]["ms"] / max(neo[i]["ms"], 1e-6) for i in both}
        ordered = sorted(ratios, key=lambda i: -ratios[i])
        out[engine] = {
            "queries": len(both),
            "neo4j_ms": summary([neo[i]["ms"] for i in both]),
            "sql_ms": summary([runs[i]["ms"] for i in both]),
            "ratio": summary(list(ratios.values())),
            "over_5x": len([i for i in both if ratios[i] > 5]),
            "over_5x_and_10ms": len(
                [i for i in both if ratios[i] > 5 and runs[i]["ms"] - neo[i]["ms"] > 10]
            ),
            "status": dict(Counter(r.get("status") for r in runs.values())),
            "worst": [
                {
                    "ident": i,
                    "ratio": ratios[i],
                    "sql_ms": runs[i]["ms"],
                    "neo4j_ms": neo[i]["ms"],
                    "sql_chars": runs[i].get("sql_chars"),
                    "planning_ms": runs[i].get("planning_ms"),
                    "explain_ms": runs[i].get("explain_ms"),
                    "opcodes": runs[i].get("opcodes"),
                    "rows": runs[i].get("rows"),
                }
                for i in ordered[:worst]
            ],
        }
        plan_key = "planning_ms" if engine == "postgres" else "explain_ms"
        planned = [r[plan_key] for r in runs.values() if plan_key in r]
        out[engine]["plan_ms"] = summary(planned)
        if engine == "sqlite":
            out[engine]["opcodes"] = summary(
                [r["opcodes"] for r in runs.values() if "opcodes" in r]
            )
    return out


# ---------------------------------------------------------------------------
# Phase: synthetic corpus (scripts/sql_bench/corpus.py)
# ---------------------------------------------------------------------------

#: Read queries in the shape the graphApi guard produces (tenant filter on every node), over
#: the synthetic corpus. ``$t``: the tenants in scope (one tenant and the public one).
SYNTHETIC_QUERIES: dict[str, str] = {
    "instance_by_key": ("MATCH (m:ModelInstance {uid: $uid}) WHERE m.tenant_id IN $t RETURN m"),
    "instance_neighbours": (
        "MATCH (m:ModelInstance {uid: $uid})-[r]-(x) WHERE m.tenant_id IN $t "
        "AND (x.tenant_id IN $t OR (x.tenant_id IS NULL AND x:CatalogModel)) "
        "RETURN type(r) AS type, labels(x) AS labels, x.uid AS uid"
    ),
    "instance_depth_2": (
        "MATCH (m:ModelInstance {uid: $uid})-[:SUPPLIED_BY|RELATED_TO]->{1,2}(x:ModelInstance) "
        "WHERE m.tenant_id IN $t AND x.tenant_id IN $t RETURN DISTINCT x.uid AS uid"
    ),
    "instance_paths_3": (
        "MATCH p = (m:ModelInstance {uid: $uid})-[:SUPPLIED_BY|RELATED_TO*1..3]->(x) "
        "WHERE m.tenant_id IN $t RETURN length(p) AS len, x.uid AS uid"
    ),
    "shortest_path": (
        "MATCH p = ANY SHORTEST (a:ModelInstance {uid: $uid})"
        "-[:SUPPLIED_BY|RELATED_TO]-{1,14}(b:ModelInstance {uid: $uid2}) "
        "WHERE a.tenant_id IN $t RETURN length(p) AS len"
    ),
    "structure_subtree": (
        "MATCH (d:Document {path: $path})-[:HAS_STRUCTURE]->(r:StructureNode) "
        "WHERE d.tenant_id IN $t MATCH (r)-[:HAS_CHILD*0..]->(s:StructureNode) "
        "RETURN s.title AS title, s.appearance_order AS o ORDER BY o"
    ),
    "node_info_units": (
        "MATCH (s:StructureNode {id: $node})-[:HAS_INFO_UNIT]->(i:InfoUnit) "
        "WHERE s.tenant_id IN $t RETURN i ORDER BY i.order"
    ),
    "units_per_document": (
        "MATCH (d:Document)-[:HAS_STRUCTURE]->(:StructureNode)-[:HAS_CHILD*0..]->"
        "(:StructureNode)-[:HAS_INFO_UNIT]->(i:InfoUnit) WHERE d.tenant_id IN $t "
        "RETURN d.path AS path, count(i) AS n ORDER BY n DESC, path LIMIT 10"
    ),
    "count_by_tenant": (
        "MATCH (i:InfoUnit) WHERE i.tenant_id IN $t RETURN i.tenant_id AS t, count(*) AS n"
    ),
    "text_contains": (
        "MATCH (i:InfoUnit) WHERE i.tenant_id IN $t AND i.description CONTAINS $word "
        "RETURN i.uid AS uid ORDER BY uid LIMIT 25"
    ),
    "exists_subquery": (
        "MATCH (e:ExtractionResult) WHERE e.tenant_id IN $t AND EXISTS { "
        "MATCH (e)-[:HAS_ITEM]->(m:ModelInstance) WHERE m.tenant_id IN $t } "
        "RETURN count(e) AS n"
    ),
    "with_rejoin": (
        "MATCH (e:ExtractionResult)-[:HAS_ITEM]->(m:ModelInstance) WHERE e.tenant_id IN $t "
        "WITH e, count(m) AS n ORDER BY n DESC, e.uid LIMIT 20 "
        "MATCH (s:StructureNode)-[:HAS_EXTRACTION]->(e) RETURN e.uid AS uid, n, s.title AS title"
    ),
    "optional_match": (
        "MATCH (m:ModelInstance) WHERE m.tenant_id IN $t "
        "OPTIONAL MATCH (m)-[:RELATED_TO]->(x:ModelInstance) WHERE x.tenant_id IN $t "
        "RETURN m.uid AS m, x.uid AS x ORDER BY m LIMIT 200"
    ),
    "entity_triples": (
        "MATCH (s:Entity)-[r:SELLS]->(o:Entity) WHERE s.tenant_id IN $t AND o.tenant_id IN $t "
        "RETURN s.value AS s, o.value AS o ORDER BY s LIMIT 50"
    ),
    "untyped_anchor_expand": (
        "MATCH (n {uid: $uid}) WHERE n.tenant_id IN $t MATCH (n)-[r]-(m) "
        "WHERE m.tenant_id IN $t OR m.tenant_id IS NULL "
        "RETURN type(r) AS type, labels(m) AS labels, count(*) AS n"
    ),
}


def synthetic_params(docs: int, samples: int) -> list[dict[str, Any]]:
    """*samples* deterministic parameter sets (one document each) for every query."""
    import corpus

    rng = random.Random(corpus.SEED + 14)
    out = []
    for index in rng.sample(range(docs), min(samples, docs)):
        spec = corpus.build_document(index)
        k = rng.randrange(spec.instances)
        out.append(
            {
                "t": [spec.stored_tenant, "__public__"],
                "uid": spec.instance_uid(k),
                "uid2": spec.instance_uid((k + 7) % spec.instances),
                "path": spec.doc_path,
                "node": spec.node_full_id(spec.node_paths[rng.randrange(len(spec.node_paths))]),
                "word": corpus.search_terms(1, rng.randrange(10**6))[0],
            }
        )
    return out


def configure_engine(engine: str, settings: dict[str, Any] | None, folder: Path) -> None:
    from scinr.newton.config import configure
    from tests.golden import _runner

    if engine == "neo4j":
        freeze = folder / "neo4j_freeze.db"
        for suffix in ("", "-wal", "-shm"):
            Path(f"{freeze}{suffix}").unlink(missing_ok=True)
        configure(
            graph_backend="neo4j",
            neo4j_uri=_runner.NEO4J_URI,
            neo4j_user=_runner.NEO4J_USER,
            neo4j_password=_runner.NEO4J_PASSWORD,
            neo4j_database=_runner.NEO4J_DATABASE,
            storage_backend="none",
            freeze_backend="sqlite",
            sql_url=f"sqlite:///{freeze}",
            log_level="ERROR",
        )
        return
    assert settings is not None
    configure(**settings, log_level="ERROR")


async def load_synthetic(docs: int) -> None:
    import corpus

    from scinr.newton.graph import get_graph_store

    store = get_graph_store()
    store.schema.setup()
    await corpus.write_catalog(store)
    for index in range(docs):
        spec = corpus.build_document(index)
        await asyncio.to_thread(corpus.write_structure, store, spec)
        await corpus.write_extractions(store, spec)


async def phase_synthetic(args: argparse.Namespace, folder: Path) -> dict[str, Any]:
    import corpus

    from scinr.newton.cypher.cache import clear_cache
    from scinr.newton.navigation import graph_navigator
    from scinr.newton.sql.engine import reset_engines
    from tests.golden import _runner

    _runner.guard()
    docs = corpus.documents_for(args.synthetic_nodes)
    samples = synthetic_params(docs, args.synthetic_samples)
    work = [
        (f"{name}#{i}", query, params)
        for name, query in SYNTHETIC_QUERIES.items()
        for i, params in enumerate(samples)
    ]
    result: dict[str, Any] = {"documents": docs, "nodes": docs * corpus.nodes_per_document()}
    for engine in ("neo4j", *ENGINES):
        settings = None if engine == "neo4j" else sql_settings(engine, folder, "synthetic")
        try:
            if engine == "neo4j":
                _runner.wipe_databases()
            configure_engine(engine, settings, folder)
            log(f"synthetic: ingest {docs} documents on {engine}")
            start = time.perf_counter()
            await load_synthetic(docs)
            log(f"synthetic: ingest on {engine} took {time.perf_counter() - start:.0f}s")
            clear_cache()
            with sqlite_watchdog(args.exec_timeout) if engine == "sqlite" else _nullcontext():
                async with graph_navigator() as nav:
                    runs = await time_queries(
                        nav, work, engine=engine, reps=args.reps, timeout_s=args.exec_timeout
                    )
            result[engine] = runs
            if engine != "neo4j" and "memory" in args.phases:
                log(f"memory: hydration peaks on {engine}")
                result.setdefault("memory", {})[engine] = await hydration_memory(args)
        finally:
            reset_engines()
            if engine == "postgres" and settings is not None and not args.keep:
                drop_schema(settings["sql_url"], settings["sql_schema"])
    result["by_query"] = synthetic_table(result)
    return result


def synthetic_table(result: dict[str, Any]) -> dict[str, Any]:
    """p50 / p95 per query and engine, and whether the row counts agree with Neo4j."""
    table: dict[str, Any] = {}
    for name in SYNTHETIC_QUERIES:
        entry: dict[str, Any] = {}
        neo_rows = {
            i: r.get("rows") for i, r in result["neo4j"].items() if i.startswith(f"{name}#")
        }
        for engine in ("neo4j", *ENGINES):
            runs = {i: r for i, r in result[engine].items() if i.startswith(f"{name}#")}
            ok = [r["ms"] for r in runs.values() if r.get("status") == "ok"]
            entry[engine] = {
                "p50": percentile(ok, 50),
                "p95": percentile(ok, 95),
                "status": dict(Counter(r.get("status") for r in runs.values())),
            }
            if engine != "neo4j":
                entry[engine]["same_row_counts"] = all(
                    runs[i].get("rows") == neo_rows.get(i) for i in runs
                )
        entry["ratio_p50"] = {
            e: entry[e]["p50"] / max(entry["neo4j"]["p50"], 1e-6) for e in ENGINES
        }
        table[name] = entry
    return table


# ---------------------------------------------------------------------------
# Phase: memory of the hydration
# ---------------------------------------------------------------------------

MEMORY_QUERIES = {
    "nodes": "MATCH (i:InfoUnit) RETURN i ORDER BY i.uid LIMIT $n",
    "paths": (
        "MATCH p = (s:StructureNode)-[:HAS_INFO_UNIT]->(i:InfoUnit) "
        "RETURN p ORDER BY i.uid LIMIT $n"
    ),
}
MEMORY_ROWS = (1_000, 2_500, 5_000, 10_000)


async def hydration_memory(args: argparse.Namespace) -> dict[str, Any]:
    """Peak of live Python memory of ``execute_cypher`` per number of returned rows."""
    from scinr.newton.navigation import graph_navigator

    out: dict[str, Any] = {}
    async with graph_navigator() as nav:
        for name, query in MEMORY_QUERIES.items():
            peaks = {}
            for rows in MEMORY_ROWS:
                await nav.execute_cypher(query, {"n": rows}, max_rows=10_000)  # warm
                gc.collect()
                tracemalloc.start()
                result = await nav.execute_cypher(query, {"n": rows}, max_rows=10_000)
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                peaks[rows] = {"rows": len(result.rows), "peak_mib": peak / MIB}
                del result
            first, last = peaks[MEMORY_ROWS[0]], peaks[MEMORY_ROWS[-1]]
            out[name] = {
                "peaks": peaks,
                "bytes_per_row": (last["peak_mib"] - first["peak_mib"])
                * MIB
                / max(last["rows"] - first["rows"], 1),
                "growth": last["peak_mib"] / max(first["peak_mib"], 1e-9),
                "rows_growth": last["rows"] / max(first["rows"], 1),
            }
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def worst_sql(translated: dict[str, Any], count: int) -> dict[str, list[dict[str, Any]]]:
    out = {}
    for engine, data in translated.items():
        ok = [(i, r) for i, r in data["queries"].items() if r["status"] == "ok"]
        ok.sort(key=lambda item: -item[1]["sql_chars"])
        out[engine] = [{"ident": i, **r} for i, r in ok[:count]]
    return out


def print_report(results: dict[str, Any]) -> None:
    def fmt(s: dict[str, float]) -> str:
        return f"p50 {s['p50']:.2f} | p95 {s['p95']:.2f} | max {s['max']:.1f}"

    translated = results.get("translate")
    if translated:
        print("\n## translate (ms)\n")
        for engine, data in translated.items():
            print(f"- {engine} {data['status']}")
            print(f"  - uncached: {fmt(data['translate_ms'])}")
            print(f"  - cached:   {fmt(data['cached_ms'])}")
            print(f"  - SQLAlchemy compile: {fmt(data['sa_compile_ms'])}")
            s = data["sql_chars"]
            print(
                f"  - SQL chars: p50 {s['p50']:.0f} | p95 {s['p95']:.0f} | max {s['max']:.0f} | "
                f"total {data['sql_chars_total'] / 1e6:.1f} MB; UNION max {data['unions']['max']:.0f}"
            )
        for engine, rows in results.get("worst_sql", {}).items():
            print(f"\n### largest SQL ({engine})\n")
            for r in rows:
                print(
                    f"  {r['ident']:14s} {r['sql_chars']:>8} chars {r['unions']:>4} UNION "
                    f"translate {r['translate_ms']:6.1f} ms"
                )
    golden = results.get("golden")
    if golden:
        print(f"\n## golden {golden['scenario']}: execute_cypher (ms)\n")
        for engine, c in golden["comparison"].items():
            print(
                f"- {engine}: {c['queries']} queries; neo4j {fmt(c['neo4j_ms'])}; "
                f"sql {fmt(c['sql_ms'])}; ratio {fmt(c['ratio'])}; >5x: {c['over_5x']} "
                f"(>5x and >10 ms slower: {c['over_5x_and_10ms']}); plan {fmt(c['plan_ms'])}"
            )
            for w in c["worst"][:10]:
                print(
                    f"    {w['ident']:14s} x{w['ratio']:.1f} sql {w['sql_ms']:.1f} neo4j "
                    f"{w['neo4j_ms']:.1f} chars {w['sql_chars']} plan "
                    f"{w['planning_ms'] or w['explain_ms']}"
                )
    synthetic = results.get("synthetic")
    if synthetic:
        print(f"\n## synthetic ({synthetic['nodes']} nodes): p50 / p95 ms\n")
        for name, e in synthetic["by_query"].items():
            cells = " | ".join(
                f"{eng} {e[eng]['p50']:.1f}/{e[eng]['p95']:.1f}" for eng in ("neo4j", *ENGINES)
            )
            same = all(e[eng].get("same_row_counts", True) for eng in ENGINES)
            print(f"  {name:24s} {cells} {'' if same else 'ROW COUNTS DIFFER'}")
        for engine, data in synthetic.get("memory", {}).items():
            for name, m in data.items():
                peaks = ", ".join(f"{r}: {p['peak_mib']:.1f} MiB" for r, p in m["peaks"].items())
                print(f"  memory {engine} {name}: {peaks}; {m['bytes_per_row']:.0f} B/row")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--phases", default="translate,golden,synthetic,memory", help="comma-separated phases"
    )
    parser.add_argument("--corpora", default="library,guard,fuzz")
    parser.add_argument("--sample", type=int, default=1, help="every N-th corpus query")
    parser.add_argument("--ids", help="only these cases (comma-separated, e.g. library:1463)")
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO)
    parser.add_argument("--translate-reps", type=int, default=3)
    parser.add_argument("--cached-reps", type=int, default=5)
    parser.add_argument("--reps", type=int, default=3, help="timed execute_cypher calls")
    parser.add_argument("--exec-timeout", type=float, default=30.0, help="seconds")
    parser.add_argument("--plan-timeout", type=float, default=30.0, help="seconds")
    parser.add_argument("--pg-max-chars", type=int, default=2_000_000)
    parser.add_argument("--synthetic-nodes", type=int, default=20_000)
    parser.add_argument("--synthetic-samples", type=int, default=10)
    parser.add_argument("--worst", type=int, default=25)
    parser.add_argument("--keep", action="store_true", help="keep the synthetic Postgres schema")
    parser.add_argument("--plan-sqlite", help="phase plan: an existing SQLite file (read only)")
    parser.add_argument("--plan-pg-schema", help="phase plan: an existing schema (read only)")
    args = parser.parse_args()
    args.phases = {p.strip() for p in args.phases.split(",") if p.strip()}
    return args


def machine() -> dict[str, Any]:
    import sqlite3

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpus": os.cpu_count(),
        "sqlite": sqlite3.sqlite_version,
        "date": time.strftime("%Y-%m-%d %H:%M"),
    }


async def amain(args: argparse.Namespace) -> dict[str, Any]:
    results: dict[str, Any] = {
        "meta": {
            **machine(),
            "args": {**vars(args), "out": str(args.out), "phases": sorted(args.phases)},
        }
    }
    cases = load_cases([c.strip() for c in args.corpora.split(",")], args.sample, args.ids)
    folder = Path(tempfile.mkdtemp(prefix="cypher_bench_"))
    if "translate" in args.phases:
        results["translate"] = phase_translate(args, cases)
        results["worst_sql"] = worst_sql(results["translate"], args.worst)
    if "golden" in args.phases:
        results["golden"] = await phase_golden(args, cases, folder)
    if "plan" in args.phases:  # development: an already loaded database, nothing is wiped
        results["plans"] = phase_plan(args, cases)
    if "synthetic" in args.phases or "memory" in args.phases:
        results["synthetic"] = await phase_synthetic(args, folder)
    return results


def main() -> None:
    args = parse_args()
    results = asyncio.run(amain(args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print_report(results)
    log(f"written {args.out}")


if __name__ == "__main__":
    main()
