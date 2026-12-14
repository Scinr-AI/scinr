"""
tests/unit/test_tabular_failures_count.py -- rows, columns and files the tabular stage could not
write are counted (``DocumentResult.nodes_failed``) and reported in ``StageResult.errors`` with
counts and the error TYPE only, never with file names or the text of the error.

End to end on the parity harness (SQLite, fake LLM, no Neo4j): the real ``run_tabular_pipeline``
with one failing sink method.
"""

from __future__ import annotations

from scinr.newton.graph.sql.documents import SqlDocumentOps
from scinr.newton.graph.sql.tabular import SqlTabularSink
from tests.unit.helpers.tabular_graph_snapshot import ingest_csv

N_ROWS = 8
SECRET = "secret-cell-content-4711"


def _fail_rows(monkeypatch, row_numbers: set[int]) -> None:
    original = SqlTabularSink.replace_raw_extraction_results_many

    def lost(row) -> bool:
        return int(row.row_id.rsplit("row_", 1)[1]) in row_numbers

    async def replace(self, rows):
        # The batch method answers per row: the lost rows get the error, the others are written.
        written = iter(await original(self, [row for row in rows if not lost(row)]))
        return [RuntimeError(SECRET) if lost(row) else next(written) for row in rows]

    monkeypatch.setattr(SqlTabularSink, "replace_raw_extraction_results_many", replace)


async def test_a_healthy_csv_reports_no_failure(tmp_path):
    snapshot = await ingest_csv(tmp_path, "raw", n_rows=N_ROWS)

    (document,) = snapshot.result.documents
    assert snapshot.result.success is True
    assert document.nodes_failed == 0 and document.errors == []
    assert snapshot.result.errors == []


async def test_lost_rows_count_as_failed_and_fail_the_stage(tmp_path, monkeypatch):
    _fail_rows(monkeypatch, {3, 5})

    snapshot = await ingest_csv(tmp_path, "raw", n_rows=N_ROWS)

    (document,) = snapshot.result.documents
    assert document.nodes_processed == 1  # the table is there
    assert document.nodes_failed == 2  # the two rows that were not written
    assert snapshot.result.success is False
    assert snapshot.result.total_failed == 2
    assert snapshot.result.total_processed == 1
    (message,) = snapshot.result.errors
    assert "2 of 8 rows" in message and "RuntimeError" in message


async def test_a_failed_column_makes_its_row_count_as_lost(tmp_path, monkeypatch):
    original = SqlTabularSink.link_raw_column_values_many

    async def link(self, links):
        # Answers per link: the NOTAS links fail, the others are written.
        written = iter(await original(self, [k for k in links if k.rel_type != "HAS_NOTAS"]))
        return [ValueError(SECRET) if k.rel_type == "HAS_NOTAS" else next(written) for k in links]

    monkeypatch.setattr(SqlTabularSink, "link_raw_column_values_many", link)

    snapshot = await ingest_csv(tmp_path, "raw", n_rows=N_ROWS)

    (document,) = snapshot.result.documents
    assert document.nodes_failed == N_ROWS
    assert snapshot.result.success is False
    (message,) = snapshot.result.errors
    assert f"{N_ROWS} of {N_ROWS} rows" in message
    assert f"{N_ROWS} columns" in message and "ValueError" in message


async def test_a_file_whose_document_cannot_be_created_is_failed_with_counts_only(
    tmp_path, monkeypatch
):
    def boom(self, **kwargs):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(SqlDocumentOps, "create_tabular_document", boom)

    snapshot = await ingest_csv(tmp_path, "raw", n_rows=N_ROWS)

    (document,) = snapshot.result.documents
    assert (document.nodes_processed, document.nodes_failed) == (0, 1)
    assert snapshot.result.success is False
    assert snapshot.result.errors, "the stage must carry a summary of the failed file"
    for message in snapshot.result.errors:
        assert SECRET not in message
        assert "ventas" not in message  # no file name
    assert any("RuntimeError" in m and "1 of 1" in m for m in snapshot.result.errors)


async def test_no_message_says_after_retries_without_a_retry(tmp_path, monkeypatch, caplog):
    original = SqlTabularSink.link_raw_column_values_many

    async def link(self, links):
        written = iter(await original(self, [k for k in links if k.rel_type != "HAS_NOTAS"]))
        return [ValueError("down") if k.rel_type == "HAS_NOTAS" else next(written) for k in links]

    monkeypatch.setattr(SqlTabularSink, "link_raw_column_values_many", link)
    with caplog.at_level("WARNING"):
        await ingest_csv(tmp_path, "raw", n_rows=2)

    assert "after retries" not in caplog.text


async def test_lost_rows_on_the_model_path_count_too(tmp_path, monkeypatch):
    from scinr.newton.tabular import graph_writer

    original = graph_writer.write_extraction_subgraph

    async def write(*, node_full_id, **kwargs):
        if node_full_id.endswith(("/row_2", "/row_7")):
            raise ConnectionError(SECRET)
        return await original(node_full_id=node_full_id, **kwargs)

    monkeypatch.setattr(graph_writer, "write_extraction_subgraph", write)

    snapshot = await ingest_csv(tmp_path, "model", n_rows=N_ROWS)

    (document,) = snapshot.result.documents
    assert document.nodes_failed == 2
    assert snapshot.result.success is False
    (message,) = snapshot.result.errors
    assert "2 of 8 rows" in message and "ConnectionError x2" in message
    assert SECRET not in message


def test_the_summary_of_a_lost_file_names_its_position_and_no_content():
    from scinr.newton.stages.tabular import _failure_summary, _FileLoss

    lost = _FileLoss(written=False, sheet_errors=1, error_types={"ProtocolViolation": 1})
    assert (
        _failure_summary(14, 19, lost)
        == "file 14 of 19: no table written; 1 sheet error(s); error types: ProtocolViolation x1"
    )
