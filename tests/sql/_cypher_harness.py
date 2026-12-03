"""
tests/sql/_cypher_harness.py -- Harness of the Cypher -> SQL translator tests on SQL engines.

Two parts (plans/cypher-sql-translator/03-compilador.md, "Arnés de tests"):

* loading of the golden scenarios (WP2): each golden scenario (``tests/golden/_scenarios.py``,
  ``s1`` to ``s9``) runs through the public API with the scripted LLM on a SQL engine, so no
  Neo4j or MongoDB is needed (``golden_sqlite``: every scenario in SQLite);
* the translation runner (WP6a): the fixture ``cypher_s8`` loads ``s8_tenants`` in SQLite and
  in Postgres (the disposable ``postgres-test`` container of ``tests/sql/README.md``; without
  it the Postgres half is skipped, which does not count as passing) and returns a
  :class:`CypherDatabase` with the normalized ``graph`` that ``run_scenario`` returned, the
  source of every expected result, and :meth:`CypherDatabase.run_cypher`: ``translate()`` plus
  the ``Select`` run on a read-only connection, **without** hydration (entities come back as
  their JSON reference, ``{"$n": [label, key]}``). ``execute_cypher`` only arrives in WP10.
  The keys of the references carry the nonce of the execution (``"$n:<nonce>"``, hardening
  pass after WP14); the runner removes it (:func:`plain_references`), so the expected values
  keep the plain ``"$n"``.

Import the fixtures from a test module::

    from tests.sql._cypher_harness import cypher_s8, golden_sqlite  # noqa: F401
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa

from scinr.newton.cypher import translate
from scinr.newton.cypher.compile import CompiledQuery
from scinr.newton.sql import tables
from scinr.newton.sql.dialect import (
    SQLITE_DEFERRED_OPTION,
    Dialect,
    get_dialect,
    reference_key,
)
from tests.golden import _runner
from tests.golden._scenarios import SCENARIOS
from tests.sql._dump import dump_sql, reader

#: Schema name the SQLite scenarios are configured with (SQLite ignores schemas).
SQLITE_SCHEMA = "newton"

#: The scenario of the translator tests: two tenants plus ``__public__`` and the catalog.
CYPHER_SCENARIO = "s8_tenants"


@dataclass(frozen=True)
class GoldenDatabase:
    """The SQL database that one golden scenario left behind."""

    scenario: str
    url: str
    schema: str
    extras: dict[str, Any]
    backend: str = "sqlite"

    @property
    def settings(self) -> dict[str, Any]:
        """The ``configure_harness()`` arguments that point the library at this database."""
        return {
            "graph_backend": self.backend,
            "storage_backend": self.backend,
            "freeze_backend": self.backend,
            "sql_url": self.url,
            "sql_schema": self.schema,
        }


def _run_scenario(database: GoldenDatabase) -> dict[str, Any]:
    """Run the scenario of *database* on it and return the normalized graph."""
    from scinr.newton.sql.engine import reset_engines

    dump_schema = database.schema if database.backend == "postgres" else None
    try:
        _, graph = asyncio.run(
            _runner.run_scenario(
                database.scenario,
                settings=database.settings,
                dump=lambda: dump_sql(database.url, dump_schema),
                with_trace=False,
            )
        )
    finally:
        reset_engines()
    return graph


def load_golden_scenario(name: str, folder: Path) -> GoldenDatabase:
    """Run golden scenario *name* on a new SQLite database in *folder* and return it."""
    url = f"sqlite:///{folder}/{name}.db"
    graph = _run_scenario(GoldenDatabase(name, url, SQLITE_SCHEMA, {}))
    return GoldenDatabase(name, url, SQLITE_SCHEMA, graph.get("extras") or {})


def load_golden_scenarios(
    folder: Path, names: tuple[str, ...] | None = None
) -> dict[str, GoldenDatabase]:
    """Every golden scenario (or those in *names*) loaded into SQLite, by scenario name."""
    return {name: load_golden_scenario(name, folder) for name in names or tuple(SCENARIOS)}


@pytest.fixture(scope="session")
def golden_sqlite(tmp_path_factory: pytest.TempPathFactory) -> dict[str, GoldenDatabase]:
    """All the golden scenarios loaded into SQLite databases (once per test session)."""
    return load_golden_scenarios(tmp_path_factory.mktemp("cypher_golden"))


def read_edges(database: GoldenDatabase) -> list[sa.RowMapping]:
    """Every relationship of *database* (``edges`` and ``catalog_edges``, via ``all_edges``)."""
    with reader(database.url, None) as connection:
        return list(connection.execute(sa.select(tables.all_edges)).mappings())


# ── Translation runner (WP6a) ────────────────────────────────────────────────


def plain_references(value: Any, nonce: str | None) -> Any:
    """*value* with the reference keys of *nonce* (``"$n:<nonce>"``) as the plain tags
    (``"$n"``), in decoded JSON and in JSON text alike."""
    if nonce is None:
        return value
    keys = {reference_key(tag, nonce): tag for tag in ("$n", "$r", "$p")}
    if isinstance(value, str):
        for key, tag in keys.items():
            value = value.replace(key, tag)
        return value
    if isinstance(value, dict):
        return {keys.get(k, k): plain_references(v, nonce) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(plain_references(v, nonce) for v in value)
    return value


def neo4j_labels(node: Mapping[str, Any]) -> list[str]:
    """``labels(n)`` of a node of the normalized graph as Neo4j gives it (WP12): the label
    of its table (the first part of its ``key``) first, then the others (the role label)."""
    primary = node["key"].split("|", 1)[0]
    return [primary, *sorted(label for label in node["labels"] if label != primary)]


@dataclass
class CypherDatabase:
    """A golden scenario loaded in one SQL engine, ready to run translated Cypher."""

    database: GoldenDatabase
    dialect: Dialect
    engine: sa.Engine
    #: The normalized graph of ``run_scenario``: ``nodes`` (``key``, ``labels``, ``props``)
    #: and ``relationships`` (``type``, ``from``, ``to``, ``props``).
    graph: dict[str, Any]

    @property
    def backend(self) -> str:
        return self.database.backend

    def translate(self, query: str, params: Mapping[str, Any] | None = None) -> CompiledQuery:
        """``translate()`` for this engine."""
        return translate(query, params, dialect=self.dialect)

    def execute(self, compiled: CompiledQuery) -> list[tuple[Any, ...]]:
        """Run *compiled* in a read-only transaction; rows as tuples, not hydrated."""
        with self.engine.connect() as connection:
            with self.dialect.read_only(connection):
                result = connection.execute(compiled.statement, compiled.params)
                rows = [plain_references(tuple(row), compiled.nonce) for row in result]
            connection.rollback()
        return rows

    def run_cypher(
        self, query: str, params: Mapping[str, Any] | None = None
    ) -> list[tuple[Any, ...]]:
        """``translate()`` + run (see the module docstring)."""
        return self.execute(self.translate(query, params))

    @contextmanager
    def with_edges(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> Iterator[Callable[[str, Mapping[str, Any] | None], list[tuple[Any, ...]]]]:
        """Insert *rows* into ``edges`` in a transaction that is rolled back on exit.

        Yields a ``run(query, params)`` that translates and runs on that transaction (for
        data the golden scenario lacks, such as a self-loop). Nothing is ever committed.
        """
        with self.engine.connect() as connection:
            try:
                connection.execute(tables.edges.insert(), [dict(r) for r in rows])

                def run(
                    query: str, params: Mapping[str, Any] | None = None
                ) -> list[tuple[Any, ...]]:
                    compiled = self.translate(query, params)
                    return [
                        plain_references(tuple(r), compiled.nonce)
                        for r in connection.execute(compiled.statement, compiled.params)
                    ]

                yield run
            finally:
                connection.rollback()

    # -- expected results, from the normalized graph --------------------------------------

    def nodes(self, label: str, where: Callable[[dict[str, Any]], bool] | None = None) -> list:
        """The nodes of ``graph`` with *label* (and *where* on their properties)."""
        return [
            n
            for n in self.graph["nodes"]
            if label in n["labels"] and (where is None or where(n["props"]))
        ]

    def node(self, key: str) -> dict[str, Any]:
        """The node of ``graph`` whose normalized key is *key*."""
        (found,) = [n for n in self.graph["nodes"] if n["key"] == key]
        return found

    def relationships(self, rel_type: str) -> list[dict[str, Any]]:
        """The relationships of ``graph`` of *rel_type*."""
        return [r for r in self.graph["relationships"] if r["type"] == rel_type]


def run_cypher(
    database: CypherDatabase, query: str, params: Mapping[str, Any] | None = None
) -> list[tuple[Any, ...]]:
    """``translate()`` + execution of the ``Select`` on *database*, without hydration."""
    return database.run_cypher(query, params)


def _engine(dialect: Dialect, url: str, schema: str) -> sa.Engine:
    engine = sa.create_engine(dialect.sync_url(url), **dialect.engine_kwargs(2))
    sa.event.listen(engine, "connect", lambda conn, _rec: dialect.on_connect(conn))
    sa.event.listen(engine, "begin", dialect.on_begin)
    return engine.execution_options(
        schema_translate_map=dialect.schema_translate_map(schema),
        **{SQLITE_DEFERRED_OPTION: True},
    )


@pytest.fixture(scope="session", params=["sqlite", "postgres"])
def cypher_s8(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[CypherDatabase]:
    """``s8_tenants`` loaded in SQLite and in Postgres (once per session and engine)."""
    if request.param == "sqlite":
        folder = tmp_path_factory.mktemp("cypher_s8")
        database = GoldenDatabase(
            CYPHER_SCENARIO, f"sqlite:///{folder}/{CYPHER_SCENARIO}.db", SQLITE_SCHEMA, {}
        )
        drop = None
    else:
        from tests.sql.conftest import WIPE_SCHEMA_PREFIX, _skip_unless_pg_wipeable, drop_pg_schema

        url = _skip_unless_pg_wipeable()
        schema = f"{WIPE_SCHEMA_PREFIX}{os.getpid()}_cypher"
        drop_pg_schema(url, schema)
        database = GoldenDatabase(CYPHER_SCENARIO, url, schema, {}, backend="postgres")

        def drop() -> None:
            drop_pg_schema(url, schema)

    try:
        graph = _run_scenario(database)
        dialect = get_dialect(database.url)
        engine = _engine(dialect, database.url, database.schema)
        try:
            yield CypherDatabase(database, dialect, engine, graph)
        finally:
            engine.dispose()
    finally:
        if drop is not None:
            drop()
