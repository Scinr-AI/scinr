"""
tests/unit/test_query_wait_timeout_retry.py -- PgBouncer's ``query_wait_timeout`` is a transient
error, and ``with_sql_retry`` / ``with_sql_retry_sync`` accept a total time budget (``max_elapsed``).

``query_wait_timeout`` reaches the client as SQLSTATE 08P01 (``psycopg.errors.ProtocolViolation``),
the generic "protocol violation" code: only that message is transient, any other 08P01 is not.
"""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest
import sqlalchemy as sa

from scinr.newton import configure
from scinr.newton.sql import retry
from scinr.newton.sql.dialect import PostgresDialect

PG = PostgresDialect("simple")


def test_query_wait_timeout_is_transient() -> None:
    psycopg = pytest.importorskip("psycopg")
    error = psycopg.errors.ProtocolViolation("query_wait_timeout")
    assert PG.classify_error(error) == "transient"
    wrapped = sa.exc.OperationalError("INSERT INTO newton.documents", {}, error)
    assert PG.classify_error(wrapped) == "transient"


def test_any_other_protocol_violation_is_still_a_connection_error() -> None:
    psycopg = pytest.importorskip("psycopg")
    assert (
        PG.classify_error(psycopg.errors.ProtocolViolation("invalid message format"))
        == "connection"
    )
    assert PG.classify_error(psycopg.errors.ProtocolViolation("")) == "connection"


# ── max_elapsed ──────────────────────────────────────────────────────────────


class _Clock:
    """A fake ``time`` module: ``sleep`` advances ``monotonic`` and nothing really waits."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch, sqlite_url):
    configure(graph_backend="sqlite", sql_url=sqlite_url)
    fake = _Clock()
    monkeypatch.setattr(retry, "time", SimpleNamespace(monotonic=fake.monotonic, sleep=fake.sleep))

    async def asleep(seconds: float) -> None:
        fake.sleep(seconds)

    monkeypatch.setattr(retry.asyncio, "sleep", asleep)
    return fake


def _busy(clock: _Clock, *, takes: float = 0.0, attempts: list[int] | None = None):
    def fn() -> None:
        if attempts is not None:
            attempts.append(1)
        clock.now += takes  # time the attempt itself waited (a queue in PgBouncer)
        raise sqlite3.OperationalError("database is locked")

    return fn


PLATEAU = {"exp_retries": 0, "plateau_retries": 12, "max_delay_exp": 100.0}


def test_sync_gives_up_when_the_next_wait_would_pass_the_budget(clock) -> None:
    attempts: list[int] = []
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        retry.with_sql_retry_sync(_busy(clock, attempts=attempts), max_elapsed=250.0, **PLATEAU)
    assert len(attempts) == 3  # t=0, t=100, t=200; a wait of 100 s more would end at 300 > 250
    assert clock.sleeps == [100.0, 100.0]


def test_sync_attempts_that_take_time_use_up_the_budget(clock) -> None:
    attempts: list[int] = []
    with pytest.raises(sqlite3.OperationalError):
        retry.with_sql_retry_sync(
            _busy(clock, takes=300.0, attempts=attempts), max_elapsed=300.0, **PLATEAU
        )
    assert len(attempts) == 1  # one queue wait of 300 s is already the whole budget
    assert clock.sleeps == []


def test_sync_without_a_budget_the_policy_is_unchanged(clock) -> None:
    attempts: list[int] = []
    with pytest.raises(sqlite3.OperationalError):
        retry.with_sql_retry_sync(_busy(clock, takes=300.0, attempts=attempts), **PLATEAU)
    assert len(attempts) == 1 + 12
    assert clock.sleeps == [100.0] * 12


async def test_async_gives_up_when_the_budget_is_spent(clock) -> None:
    attempts: list[int] = []

    async def always_busy() -> None:
        attempts.append(1)
        clock.now += 100.0
        raise sqlite3.OperationalError("database is locked")

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        await retry.with_sql_retry(
            always_busy, max_elapsed=250.0, exp_retries=0, plateau_retries=12, max_delay_exp=0.0
        )
    assert len(attempts) == 3  # t=100, 200, 300: the third attempt ends past 250


async def test_async_without_a_budget_the_policy_is_unchanged(clock) -> None:
    attempts: list[int] = []

    async def always_busy() -> None:
        attempts.append(1)
        clock.now += 100.0
        raise sqlite3.OperationalError("database is locked")

    with pytest.raises(sqlite3.OperationalError):
        await retry.with_sql_retry(always_busy, exp_retries=0, plateau_retries=4, max_delay_exp=0.0)
    assert len(attempts) == 5


def test_a_non_transient_error_is_raised_at_once_with_a_budget(clock) -> None:
    attempts: list[int] = []

    def broken() -> None:
        attempts.append(1)
        raise sqlite3.OperationalError("no such table: x")

    with pytest.raises(sqlite3.OperationalError):
        retry.with_sql_retry_sync(broken, max_elapsed=300.0, **PLATEAU)
    assert attempts == [1]


@pytest.mark.parametrize("kind", ["raw", "model"])
async def test_the_tabular_writer_retries_with_the_300_second_budget(tmp_path, monkeypatch, kind):
    from scinr.newton.graph.sql import extraction, tabular
    from tests.unit.helpers.tabular_graph_snapshot import ingest_csv

    budgets: list[float | None] = []
    # The model path retries a whole row (one shared transaction): ``graph_mapper`` imports it lazily.
    for module in (tabular, extraction, retry):
        real = module.with_sql_retry

        def spy(fn, *, _real=real, **kwargs):
            budgets.append(kwargs.get("max_elapsed"))
            return _real(fn, **kwargs)

        monkeypatch.setattr(module, "with_sql_retry", spy)

    snapshot = await ingest_csv(tmp_path, kind, n_rows=3)

    assert snapshot.result.success
    assert budgets and set(budgets) == {retry.TABULAR_RETRY_BUDGET}
