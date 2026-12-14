"""
tests/unit/test_tabular_raw_batching.py -- F5: rows without a model are written in batches.

The graph must be the one the per-row writer made, with far fewer transactions. The "old" side
of each comparison is the default loop (the sink without its batch methods, i.e. the per-row
SQL methods that stay in the sink): the Neo4j path. SQLite, fake LLM, no Neo4j.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from scinr.newton import configure
from scinr.newton.graph import get_graph_store
from scinr.newton.graph.sinks import link_raw_column_values, replace_raw_extraction_results
from scinr.newton.graph.sql.tabular import SqlTabularSink
from scinr.newton.graph.types import Provenance, RawColumnLink, RawExtractionRow
from scinr.newton.sql.engine import reset_engines
from tests.unit.helpers.tabular_graph_snapshot import dump_graph, ingest_csv

PROV = Provenance(tenant_id="t1", created_by_user_id="u1", job_id="j1")


def _per_row(monkeypatch) -> None:
    """The sink as the Neo4j one is: no batch methods, so the default loop runs."""
    monkeypatch.delattr(SqlTabularSink, "replace_raw_extraction_results_many")
    monkeypatch.delattr(SqlTabularSink, "link_raw_column_values_many")


def _comparable(snapshot):
    """The graph with ``props`` parsed: SQLite spaces the JSON of a re-merge differently."""
    graph = {}
    for name, lines in snapshot.graph.items():
        rows = []
        for line in lines:
            row = json.loads(line)
            if isinstance(row.get("props"), str):
                row["props"] = json.loads(row["props"])
            rows.append(json.dumps(row, sort_keys=True))
        graph[name] = sorted(rows)
    return graph


CASES = {
    "eight rows": dict(n_rows=8),
    "one row batch": dict(n_rows=1),
    "repeated values and duplicate rows": dict(n_rows=8, duplicates=True),
    "more than one batch of 500": dict(n_rows=600),
}


@pytest.mark.parametrize("case", CASES)
async def test_the_batched_graph_is_the_per_row_graph(tmp_path, monkeypatch, case):
    batched = await ingest_csv(tmp_path / "batched", "raw", **CASES[case])
    with monkeypatch.context() as m:
        _per_row(m)
        per_row = await ingest_csv(tmp_path / "per_row", "raw", **CASES[case])

    assert batched.graph == per_row.graph
    assert batched.graph["entities"], "the fixture must write entities"
    assert batched.transactions < per_row.transactions
    assert batched.statements < per_row.statements


async def test_a_rewrite_over_a_loaded_graph_gives_the_per_row_graph(tmp_path, monkeypatch):
    await ingest_csv(tmp_path / "batched", "raw", n_rows=8)
    batched = await ingest_csv(tmp_path / "batched", "raw", n_rows=8, update_mode=True)
    with monkeypatch.context() as m:
        _per_row(m)
        await ingest_csv(tmp_path / "per_row", "raw", n_rows=8)
        per_row = await ingest_csv(tmp_path / "per_row", "raw", n_rows=8, update_mode=True)

    assert _comparable(batched) == _comparable(per_row)


async def test_replacing_a_row_deletes_its_previous_extraction_result(tmp_path):
    from scinr.newton.sql.engine import reset_engines as reset

    snapshot = await ingest_csv(tmp_path, "raw", n_rows=3)
    row_id = "tenant_test::ventas.csv::1::table_1/row_2"
    reset()
    configure(
        graph_backend="sqlite",
        storage_backend="sqlite",
        freeze_backend="sqlite",
        sql_url=f"sqlite:///{tmp_path / 'newton.db'}",
        sql_schema="newton",
    )
    try:
        (result,) = await SqlTabularSink().replace_raw_extraction_results_many(
            [RawExtractionRow(row_id, "er-new", "doc", "2026-01-01T00:00:00+00:00")]
        )
        graph = dump_graph(tmp_path / "newton.db")
    finally:
        reset()

    assert result == Provenance(tenant_id="tenant_test", created_by_user_id=None, job_id=None)
    assert len(snapshot.graph["extraction_results"]) == 3
    assert len(graph["extraction_results"]) == 3
    assert any('"uid": "er-new"' in line for line in graph["extraction_results"])


async def test_the_transactions_of_a_sheet_do_not_grow_with_its_rows(tmp_path):
    small = await ingest_csv(tmp_path / "small", "raw", n_rows=8)
    large = await ingest_csv(tmp_path / "large", "raw", n_rows=400)

    # The per-row writer needed 2 + columns transactions per row; the batch needs a fixed few.
    assert large.transactions - small.transactions <= 3


async def test_a_batch_that_fails_as_a_whole_loses_every_row(tmp_path, monkeypatch):
    async def boom(self, links):
        raise ConnectionError("down")

    monkeypatch.setattr(SqlTabularSink, "link_raw_column_values_many", boom)

    snapshot = await ingest_csv(tmp_path, "raw", n_rows=8)

    (document,) = snapshot.result.documents
    assert document.nodes_failed == 8
    assert snapshot.result.success is False
    assert "ConnectionError" in snapshot.result.errors[0]


# ── The Entity provenance of the batch method ────────────────────────────────


@pytest.fixture
def sql_store(tmp_path):
    reset_engines()
    db = tmp_path / "g.db"
    configure(
        graph_backend="sqlite",
        storage_backend="sqlite",
        freeze_backend="sqlite",
        sql_url=f"sqlite:///{db}",
        sql_schema="newton",
    )
    get_graph_store().schema.setup()
    yield db
    reset_engines()


def _entities(db) -> dict[str, dict]:
    rows = (json.loads(line) for line in dump_graph(db).get("entities", []))
    return {r["uid"]: r for r in rows}


async def test_the_same_entity_twice_in_a_batch_is_written_once_with_each_provenance(sql_store):
    other = Provenance(tenant_id="t1", created_by_user_id="u2", job_id="j2")
    links = [
        RawColumnLink("er1", "HAS_A", "e-yes", "Yes", "yes", PROV),
        RawColumnLink("er2", "HAS_A", "e-yes", "Yes", "yes", PROV),
        RawColumnLink("er3", "HAS_B", "e-yes", "Yes", "yes", other),
        RawColumnLink("er3", "HAS_C", "e-zero", "0", "0", PROV),
    ]

    errors = await SqlTabularSink().link_raw_column_values_many(links)

    assert errors == [None] * 4
    entities = _entities(sql_store)
    assert sorted(entities) == ["e-yes", "e-zero"]
    assert sorted(json.loads(entities["e-yes"]["job_ids"])) == ["j1", "j2"]
    assert sorted(json.loads(entities["e-yes"]["created_by_user_ids"])) == ["u1", "u2"]
    # A later batch appends to what is there, without repeating a value already present.
    await SqlTabularSink().link_raw_column_values_many(
        [RawColumnLink("er9", "HAS_A", "e-yes", "Yes", "yes", PROV)]
    )
    assert sorted(json.loads(_entities(sql_store)["e-yes"]["job_ids"])) == ["j1", "j2"]


async def test_an_empty_batch_writes_nothing(sql_store):
    assert await SqlTabularSink().link_raw_column_values_many([]) == []
    assert await SqlTabularSink().replace_raw_extraction_results_many([]) == []


async def test_a_row_that_does_not_exist_is_none(sql_store):
    rows = [RawExtractionRow("nope/row_1", "er", "doc", "2026-01-01T00:00:00+00:00")]

    assert await SqlTabularSink().replace_raw_extraction_results_many(rows) == [None]


# ── The default loop (what the Neo4j sink gets) ──────────────────────────────


class _LoopSink:
    """Only the per-row methods, like the Neo4j sink; ``__getattr__`` must not give it batch ones."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.in_flight = 0
        self.max_in_flight = 0

    async def replace_raw_extraction_result(self, row_id, uid, document_name, timestamp):
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(0.01)
        self.in_flight -= 1
        self.calls.append(("replace", row_id))
        if row_id.endswith("bad"):
            raise RuntimeError("boom")
        return None if row_id.endswith("missing") else PROV

    async def link_raw_column_value(self, er_uid, rel_type, *rest):
        self.calls.append(("link", er_uid, rel_type))
        if rel_type == "HAS_BAD":
            raise ValueError("bad column")

    def __getattr__(self, name):
        raise AttributeError(name)


async def test_the_default_loop_calls_the_per_row_methods_and_isolates_failures():
    sink = _LoopSink()
    rows = [
        RawExtractionRow(row_id, f"er-{row_id}", "doc", "ts")
        for row_id in ("a", "b-bad", "c-missing", "d")
    ]

    results = await replace_raw_extraction_results(sink, rows, concurrency=10)

    assert results[0] is PROV and results[3] is PROV
    assert isinstance(results[1], RuntimeError)
    assert results[2] is None
    assert sorted(c[1] for c in sink.calls) == ["a", "b-bad", "c-missing", "d"]


async def test_the_default_loop_bounds_the_rows_in_flight():
    sink = _LoopSink()
    rows = [RawExtractionRow(f"r{i}", f"er{i}", "doc", "ts") for i in range(12)]

    await replace_raw_extraction_results(sink, rows, concurrency=3)

    assert sink.max_in_flight == 3


async def test_the_default_loop_links_the_columns_of_a_row_in_order_and_isolates_failures():
    sink = _LoopSink()
    links = [
        RawColumnLink("er1", "HAS_A", "e1", "x", "x", PROV),
        RawColumnLink("er1", "HAS_BAD", "e2", "y", "y", PROV),
        RawColumnLink("er1", "HAS_C", "e3", "z", "z", PROV),
        RawColumnLink("er2", "HAS_A", "e1", "x", "x", PROV),
    ]

    errors = await link_raw_column_values(sink, links, concurrency=10)

    assert errors[0] is None and errors[2] is None and errors[3] is None
    assert isinstance(errors[1], ValueError)
    er1 = [c[2] for c in sink.calls if c[1] == "er1"]
    assert er1 == ["HAS_A", "HAS_BAD", "HAS_C"]


async def test_a_sink_with_batch_methods_gets_them_called_once():
    calls = []

    class Batched:
        async def replace_raw_extraction_results_many(self, rows):
            calls.append(("replace", len(rows)))
            return [PROV] * len(rows)

        async def link_raw_column_values_many(self, links):
            calls.append(("link", len(links)))
            return [None] * len(links)

    rows = [RawExtractionRow(f"r{i}", f"er{i}", "doc", "ts") for i in range(5)]
    links = [RawColumnLink("er0", "HAS_A", "e", "x", "x", PROV)] * 3

    assert await replace_raw_extraction_results(Batched(), rows, concurrency=1) == [PROV] * 5
    assert await link_raw_column_values(Batched(), links, concurrency=1) == [None] * 3
    assert calls == [("replace", 5), ("link", 3)]
