"""
tests/unit/test_tabular_graph_snapshot_harness.py -- smoke test of the parity harness
(``tests/unit/helpers/tabular_graph_snapshot.py``): SQLite, fake LLM, no Neo4j.

The harness is only useful as a baseline if two ingests of the same CSV dump the same graph.
"""

from __future__ import annotations

import pytest

from tests.unit.helpers.tabular_graph_snapshot import ingest_csv

N_ROWS = 8


@pytest.mark.parametrize("kind", ["model", "raw"])
async def test_two_ingests_of_the_same_csv_dump_the_same_graph(tmp_path, kind):
    first = await ingest_csv(tmp_path / "a", kind, n_rows=N_ROWS)
    second = await ingest_csv(tmp_path / "b", kind, n_rows=N_ROWS)

    assert first.result.success and second.result.success
    assert first.graph == second.graph
    assert first.by_table["extraction_results"] == N_ROWS
    assert first.by_table["edges"] > N_ROWS


@pytest.mark.parametrize("kind", ["model", "raw"])
async def test_the_counters_see_the_transactions_and_statements(tmp_path, kind):
    snapshot = await ingest_csv(tmp_path, kind, n_rows=N_ROWS)

    assert snapshot.transactions > N_ROWS
    assert snapshot.statements > snapshot.transactions


async def test_the_raw_path_writes_entities_and_the_model_path_writes_instances(tmp_path):
    model = await ingest_csv(tmp_path / "m", "model", n_rows=N_ROWS)
    raw = await ingest_csv(tmp_path / "r", "raw", n_rows=N_ROWS)

    assert "model_instances" in model.by_table
    assert "entities" in raw.by_table
    assert "model_instances" not in raw.by_table
