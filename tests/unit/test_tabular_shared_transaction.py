"""
tests/unit/test_tabular_shared_transaction.py -- F6: a row with a model is ONE transaction.

``write_extraction_subgraph(shared_transaction=True)`` (what the tabular writer passes) writes the
ExtractionResult and everything under it atomically and repeats the whole row on a transient
error. The graph must be the one of the per-statement writer, with one transaction per row.
SQLite, fake LLM, no Neo4j.
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from scinr.newton.exceptions import TransientGraphError
from scinr.newton.graph import reset_graph_store, set_graph_store
from scinr.newton.graph.sql.extraction import SqlExtractionSink
from scinr.newton.sql import retry
from scinr.newton.tabular import graph_writer
from tests.unit.helpers.tabular_graph_snapshot import ingest_csv

_UID = re.compile(r'"uid": "[0-9a-f]{16}"')


def _per_statement(monkeypatch) -> None:
    """The row writer as it was: ``write_extraction_subgraph`` without the shared transaction."""
    original = graph_writer.write_extraction_subgraph

    async def write(**kwargs):
        kwargs.pop("shared_transaction", None)
        return await original(**kwargs)

    monkeypatch.setattr(graph_writer, "write_extraction_subgraph", write)


def _comparable(graph: dict[str, list[str]]) -> dict[str, list[str]]:
    """The graph with the random uid of keyless ModelInstances masked and ``props`` parsed."""
    result = {}
    for name, lines in graph.items():
        rows = []
        for line in lines:
            row = json.loads(line)
            if isinstance(row.get("props"), str):
                row["props"] = json.loads(row["props"])
            text = json.dumps(row, sort_keys=True)
            rows.append(_UID.sub('"uid": "<uid>"', text) if name == "model_instances" else text)
        result[name] = sorted(rows)
    return result


CASES = {
    "eight rows": dict(n_rows=8),
    "one row": dict(n_rows=1),
    "repeated values and duplicate rows": dict(n_rows=8, duplicates=True),
    "more than one batch of 500": dict(n_rows=600),
}


@pytest.mark.parametrize("case", CASES)
async def test_the_shared_transaction_graph_is_the_per_statement_graph(tmp_path, monkeypatch, case):
    shared = await ingest_csv(tmp_path / "shared", "model", **CASES[case])
    with monkeypatch.context() as m:
        _per_statement(m)
        old = await ingest_csv(tmp_path / "old", "model", **CASES[case])

    assert shared.graph == old.graph
    assert shared.graph["extraction_results"] and shared.graph["model_instances"]
    assert shared.transactions < old.transactions


async def test_a_rewrite_over_a_loaded_graph_gives_the_per_statement_graph(tmp_path, monkeypatch):
    await ingest_csv(tmp_path / "shared", "model", n_rows=8)
    shared = await ingest_csv(tmp_path / "shared", "model", n_rows=8, update_mode=True)
    with monkeypatch.context() as m:
        _per_statement(m)
        await ingest_csv(tmp_path / "old", "model", n_rows=8)
        old = await ingest_csv(tmp_path / "old", "model", n_rows=8, update_mode=True)

    assert _comparable(shared.graph) == _comparable(old.graph)


async def test_a_row_costs_one_transaction(tmp_path):
    small = await ingest_csv(tmp_path / "small", "model", n_rows=8)
    large = await ingest_csv(tmp_path / "large", "model", n_rows=48)

    assert large.transactions - small.transactions == 40  # 40 more rows, one transaction each


# ── Atomicity ────────────────────────────────────────────────────────────────


def _fail_after_the_extraction_result(monkeypatch, row_suffix: str, error: Exception, times=None):
    """``create_extraction_result`` of one row writes it and then raises *error* (``times`` times)."""
    original = SqlExtractionSink.create_extraction_result
    state = {"calls": 0}

    async def create(self, node_full_id, *args, **kwargs):
        await original(self, node_full_id, *args, **kwargs)
        if node_full_id.endswith(row_suffix):
            state["calls"] += 1
            if times is None or state["calls"] <= times:
                raise error

    monkeypatch.setattr(SqlExtractionSink, "create_extraction_result", create)
    return state


def _rows_with_an_extraction_result(graph: dict[str, list[str]]) -> set[str]:
    return {
        json.loads(line)["node_full_id"].rsplit("/", 1)[1] for line in graph["extraction_results"]
    }


async def test_a_row_that_fails_midway_leaves_nothing_written(tmp_path, monkeypatch):
    _fail_after_the_extraction_result(monkeypatch, "/row_3", RuntimeError("boom"))

    snapshot = await ingest_csv(tmp_path, "model", n_rows=8)

    (document,) = snapshot.result.documents
    assert document.nodes_failed == 1
    assert _rows_with_an_extraction_result(snapshot.graph) == {f"row_{i}" for i in range(1, 9)} - {
        "row_3"
    }


async def test_the_per_statement_writer_left_that_row_half_written(tmp_path, monkeypatch):
    """The behaviour F6 replaces: the ExtractionResult of the failed row stayed behind."""
    _per_statement(monkeypatch)
    _fail_after_the_extraction_result(monkeypatch, "/row_3", RuntimeError("boom"))

    snapshot = await ingest_csv(tmp_path, "model", n_rows=8)

    assert "row_3" in _rows_with_an_extraction_result(snapshot.graph)


# ── Retry of the whole row ───────────────────────────────────────────────────


async def test_a_transient_error_rewrites_the_whole_row(tmp_path, monkeypatch):
    monkeypatch.setattr(retry, "_delay_for", lambda *args: 0.0)
    clean = await ingest_csv(tmp_path / "clean", "model", n_rows=8)
    deadlock = sqlite3.OperationalError("database is locked")  # transient for the SQLite dialect
    state = _fail_after_the_extraction_result(monkeypatch, "/row_5", deadlock, times=1)

    retried = await ingest_csv(tmp_path / "retried", "model", n_rows=8)

    assert state["calls"] == 2  # failed once, written again whole
    assert retried.result.success is True
    assert _comparable(retried.graph) == _comparable(clean.graph)


async def test_a_transient_error_that_does_not_go_away_loses_the_row_and_nothing_else(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(retry, "_delay_for", lambda *args: 0.0)
    monkeypatch.setattr(retry, "TOTAL_RETRIES", 2)
    deadlock = sqlite3.OperationalError("database is locked")
    _fail_after_the_extraction_result(monkeypatch, "/row_5", deadlock)

    snapshot = await ingest_csv(tmp_path, "model", n_rows=8)

    (document,) = snapshot.result.documents
    assert document.nodes_failed == 1
    assert "row_5" not in _rows_with_an_extraction_result(snapshot.graph)
    assert len(_rows_with_an_extraction_result(snapshot.graph)) == 7


# ── Stores without the mode ──────────────────────────────────────────────────


async def test_a_store_without_the_mode_is_written_as_before():
    from scinr.newton.entity_extraction.graph_mapper import write_extraction_subgraph

    opened: list[dict] = []

    class Sink:
        async def read_node_provenance(self, node_full_id):
            return None  # stops the write right after opening the sink

    @asynccontextmanager
    async def sink(**kwargs):
        opened.append(kwargs)
        yield Sink()

    set_graph_store(SimpleNamespace(extraction=SimpleNamespace(sink=sink)))
    try:
        with pytest.raises(RuntimeError, match="not found"):
            await write_extraction_subgraph(
                "n", object(), "M", [], "doc", "uid", shared_transaction=True
            )
    finally:
        reset_graph_store()

    assert opened == [{}]  # no shared_transaction asked of a store that does not support it


def test_the_neo4j_sink_refuses_the_shared_transaction():
    from scinr.newton.graph.neo4j.extraction import Neo4jExtractionOps

    with pytest.raises(ValueError, match="shared-transaction"):
        Neo4jExtractionOps().sink(shared_transaction=True)
    assert Neo4jExtractionOps.supports_shared_transaction is False


def test_a_translated_transient_error_counts_as_transient_for_the_retry():
    assert retry._is_transient_error(TransientGraphError("lost leader")) is True
