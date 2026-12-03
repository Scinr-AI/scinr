"""
tests/sql/test_cypher_budget.py -- Budget of the SQL the Cypher translator generates (WP14).

WP14 point 4 ("Crecimiento del SQL generado", 05-verificacion-cierre.md): the SQL of a query
can grow much faster than the query (a guarded ``(o)-[*1..1]->(s)`` was 400 KB of SQL and
took 12 s for SQLite to prepare). These tests watch it over every query of the corpora
(``tests/cypher/corpus``), so that a change of the compiler that makes it grow again fails
here instead of in production:

* the size of the SQL text and the number of ``UNION`` of every query, on both dialects
  (translation only, no database);
* the cost of preparing the largest ones: SQLite ``EXPLAIN`` (number of VM instructions,
  which does not depend on the data) on an empty database with the schema, and Postgres
  planning time (``EXPLAIN (SUMMARY)``, under a statement timeout: a planner that hangs
  cannot be cancelled otherwise) on the disposable ``postgres-test`` container.

The budgets are the values measured when WP14 ended plus a margin (see ``progreso.md``); a
change that needs more must say why and raise them there.
"""

from __future__ import annotations

import json
import re
import time
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite

from scinr.newton.cypher import translate
from scinr.newton.exceptions import CypherSyntaxError, CypherUnsupportedError
from scinr.newton.sql.dialect import PostgresDialect, SqliteDialect, get_dialect
from scinr.newton.sql.engine import get_sync_engine
from scinr.newton.sql.schema import ensure_schema

CORPUS = Path(__file__).resolve().parents[1] / "cypher" / "corpus"
CORPORA = ("library", "guard", "fuzz")

#: Largest SQL text of one corpus query (characters) and sum over the corpus. WP14 end:
#: Postgres 123 KB / 57 MB, SQLite 146 KB / 64 MB (before WP14: 400 KB / 113 MB and
#: 628 KB / 199 MB).
MAX_CHARS = {"postgres": 160_000, "sqlite": 190_000}
TOTAL_CHARS = {"postgres": 70_000_000, "sqlite": 80_000_000}
#: Most ``UNION`` keywords in the SQL of one query (both: 106/107 at WP14 end).
MAX_UNIONS = 130
#: How many of the largest queries the planning tests prepare.
LARGEST = 25
#: Also prepared: the most expensive to prepare on SQLite before and after WP14 (not the
#: largest: SQLite copies a subquery into each branch of a ``UNION ALL`` it flattens, so the
#: cost of preparing is not the size of the text).
HEAVY = (
    "library:1444",  # neighbors, incoming: 12 s / 7M instructions before WP14
    "library:1463",
    "library:1517",
    "fuzz:1519",  # COUNT {} over all labels after a quantified pattern: 7 s before WP14
    "fuzz:1298",
    "fuzz:1786",
    "fuzz:1680",  # the most instructions at WP14 end (0.87M)
    "fuzz:438",
    "fuzz:26",
    "fuzz:540",
    "fuzz:341",
    "fuzz:1934",
)
#: SQLite ``EXPLAIN`` rows (VM instructions) of one of them. WP14 end: 0.87M at most over the
#: whole corpus (7M before).
MAX_SQLITE_OPCODES = 1_100_000
#: Postgres planning time of one of them, and the statement timeout of each ``EXPLAIN``.
MAX_PG_PLANNING_MS = 1_000.0
PG_TIMEOUT_MS = 10_000

_UNION = re.compile(r"\bUNION\b")
_PLANNING = re.compile(r"Planning Time: ([0-9.]+) ms")


def _cases() -> list[tuple[str, str, dict[str, Any]]]:
    out = []
    for corpus in CORPORA:
        for i, line in enumerate((CORPUS / f"{corpus}.jsonl").read_text().splitlines()):
            entry = json.loads(line)
            out.append((f"{corpus}:{i}", entry["query"], entry.get("params") or {}))
    return out


_DIALECTS = {
    "postgres": (PostgresDialect(), postgresql.dialect()),
    "sqlite": (SqliteDialect(), sqlite.dialect()),
}


@cache
def _sizes(dialect_name: str) -> dict[str, tuple[int, int]]:
    """ident -> (SQL characters, ``UNION`` count) of every corpus query the dialect accepts.

    Only the numbers are kept: the texts and the translations of the whole corpus take
    gigabytes.
    """
    dialect, sa_dialect = _DIALECTS[dialect_name]
    out: dict[str, tuple[int, int]] = {}
    for ident, query, params in _cases():
        try:
            compiled = translate(query, params, dialect=dialect)
        except (CypherUnsupportedError, CypherSyntaxError):
            continue
        sql = str(compiled.statement.compile(dialect=sa_dialect))
        out[ident] = (len(sql), len(_UNION.findall(sql)))
    return out


@pytest.mark.parametrize("dialect_name", ["postgres", "sqlite"])
def test_sql_size_budget(dialect_name: str) -> None:
    measured = _sizes(dialect_name)
    assert len(measured) > 4_000  # the corpora, not a fraction of them
    sizes = {ident: chars for ident, (chars, _) in measured.items()}
    largest = max(sizes, key=sizes.__getitem__)
    assert sizes[largest] <= MAX_CHARS[dialect_name], (largest, sizes[largest])
    assert sum(sizes.values()) <= TOTAL_CHARS[dialect_name], sum(sizes.values())
    unions = {ident: count for ident, (_, count) in measured.items()}
    most = max(unions, key=unions.__getitem__)
    assert unions[most] <= MAX_UNIONS, (most, unions[most])


def _targets(dialect_name: str) -> list[tuple[str, Any]]:
    """The :data:`LARGEST` largest SQL texts and the :data:`HEAVY` queries."""
    measured = _sizes(dialect_name)
    ranked = sorted(measured, key=lambda ident: measured[ident][0], reverse=True)
    chosen = dict.fromkeys([*ranked[:LARGEST], *(i for i in HEAVY if i in measured)])
    cases = {ident: (query, params) for ident, query, params in _cases()}
    dialect = _DIALECTS[dialect_name][0]
    return [(ident, translate(*cases[ident], dialect=dialect)) for ident in chosen]


def _explain(statement_prefix: str, compiled: Any, schema: str | None) -> list[Any]:
    """``<prefix> <SQL>`` of *compiled* on the configured engine (rolled back)."""
    engine = get_sync_engine()
    dialect = get_dialect(str(engine.url))

    def rewrite(conn, cursor, statement, parameters, context, executemany):  # noqa: ANN001
        return statement_prefix + statement, parameters

    with engine.connect() as connection:
        transaction = connection.begin()
        try:
            if schema is not None:
                dialect.use_schema(connection, schema)
                dialect.set_statement_timeout(connection, PG_TIMEOUT_MS)
            sa.event.listen(connection, "before_cursor_execute", rewrite, retval=True)
            try:
                return connection.execute(compiled.statement, compiled.params).fetchall()
            finally:
                sa.event.remove(connection, "before_cursor_execute", rewrite)
        finally:
            transaction.rollback()


def test_planning_budget(sql_backend) -> None:
    """The largest and the formerly heaviest queries of the corpora prepare within the budget
    on an empty database."""
    ensure_schema()
    over: list[str] = []
    started = time.perf_counter()
    for ident, compiled in _targets(sql_backend.backend):
        if sql_backend.backend == "sqlite":
            opcodes = len(_explain("EXPLAIN ", compiled, None))
            if opcodes > MAX_SQLITE_OPCODES:
                over.append(f"{ident}: {opcodes} instructions")
        else:
            rows = _explain("EXPLAIN (SUMMARY) ", compiled, sql_backend.schema)
            found = _PLANNING.search("\n".join(str(r[0]) for r in rows))
            assert found, ident
            if float(found.group(1)) > MAX_PG_PLANNING_MS:
                over.append(f"{ident}: planned in {found.group(1)} ms")
    assert not over, over
    assert time.perf_counter() - started < 120
