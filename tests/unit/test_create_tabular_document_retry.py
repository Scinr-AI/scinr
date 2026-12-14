"""
tests/unit/test_create_tabular_document_retry.py -- P-5: ``create_tabular_document`` is idempotent,
so it is retried (``retry=True``, budget of ``TABULAR_RETRY_BUDGET``).

Idempotence is what matters when an attempt COMMITTED but the client saw an error (the connection
dropped at COMMIT): the retry runs the whole transaction again on the committed state. Every step is
a MERGE or a set-by-value (folder upserts, ``insert_document``, ``handle_versioning``,
``link_leaf_to_folder``), so the second run must leave the graph as the first did. SQLite, no Neo4j.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

from scinr.newton import configure
from scinr.newton.graph import get_graph_store
from scinr.newton.graph.sql import documents as documents_module
from scinr.newton.sql import retry
from scinr.newton.sql.engine import reset_engines
from tests.unit.helpers.tabular_graph_snapshot import dump_graph

ARGS = dict(
    document_name="a.csv",
    doc_path="F/G/a.csv",
    raw_file_id="raw-1",
    tenant="t1",
    created_by_user_id="u1",
    job_id="j1",
)


@pytest.fixture
def store(tmp_path):
    reset_engines()
    db = tmp_path / "g.db"
    configure(
        graph_backend="sqlite",
        storage_backend="sqlite",
        freeze_backend="sqlite",
        sql_url=f"sqlite:///{db}",
        sql_schema="newton",
    )
    graph_store = get_graph_store()
    graph_store.schema.setup()
    yield graph_store, db
    reset_engines()


def _graph(db) -> dict[str, list[str]]:
    """``dump_graph`` with the ``props`` JSON parsed (SQLite writes it with other spacing on a re-merge)."""
    dump = dump_graph(db)
    for lines in dump.values():
        for i, line in enumerate(lines):
            row = json.loads(line)
            if isinstance(row.get("props"), str):
                row["props"] = json.loads(row["props"])
            lines[i] = json.dumps(row, sort_keys=True)
        lines.sort()
    return dump


def _fast_retry(monkeypatch) -> None:
    monkeypatch.setattr(retry.time, "sleep", lambda _s: None)


def test_running_it_twice_on_committed_state_changes_nothing(store) -> None:
    graph_store, db = store
    graph_store.documents.create_tabular_document(version=1, **ARGS)
    graph_store.documents.create_tabular_document(version=2, **ARGS)
    once = _graph(db)

    graph_store.documents.create_tabular_document(version=2, **ARGS)  # the retry of a committed run

    assert _graph(db) == once
    assert once["documents"], "the fixture must have written documents"


def test_a_transient_failure_midway_is_retried_and_leaves_the_same_graph(
    store, monkeypatch
) -> None:
    graph_store, db = store
    graph_store.documents.create_tabular_document(version=1, **ARGS)
    reference = _graph(db)
    graph_store.documents.create_tabular_document(version=2, **ARGS)
    expected = _graph(db)

    # Same two runs, on a fresh database, with a lock error after the folders and the leaf.
    reset_engines()
    fresh = db.with_name("fresh.db")
    configure(graph_backend="sqlite", sql_url=f"sqlite:///{fresh}", sql_schema="newton")
    fresh_store = get_graph_store()
    fresh_store.schema.setup()
    fresh_store.documents.create_tabular_document(version=1, **ARGS)
    assert _graph(fresh) == reference

    _fast_retry(monkeypatch)
    real = documents_module.handle_versioning
    calls: list[int] = []

    def flaky(*args, **kwargs):
        calls.append(1)
        real(*args, **kwargs)
        if len(calls) == 3:  # the leaf's own versioning, after folders and leaf were written
            raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(documents_module, "handle_versioning", flaky)

    fresh_store.documents.create_tabular_document(version=2, **ARGS)

    assert len(calls) > 3  # it did retry
    assert _graph(fresh) == expected


def test_it_is_retried_with_the_tabular_budget(store, monkeypatch) -> None:
    graph_store, _ = store
    seen: dict = {}
    real = retry.with_sql_retry_sync

    def spy(fn, **kwargs):
        seen.update(kwargs)
        return real(fn, **kwargs)

    monkeypatch.setattr("scinr.newton.graph.sql._common.with_sql_retry_sync", spy)

    graph_store.documents.create_tabular_document(version=1, **ARGS)

    assert seen == {"max_elapsed": retry.TABULAR_RETRY_BUDGET}
    assert retry.TABULAR_RETRY_BUDGET == 300.0
