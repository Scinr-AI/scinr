"""Parity: the instances of dry_run_tabular are those the tabular ingest writes for the same rows.

The ingest side is the real ``write_tabular_subgraph`` over the same file (streamed with
``iter_sheet_batches``), with a fake graph store and ``write_extraction_subgraph`` replaced by a
recorder of the ``composite_instance`` of each row. Both sides use the same fake LLM (decision,
mapping and normalization answers), configuration and theme.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from scinr.newton.annotation.models import AnnotationDecision
from scinr.newton.graph import reset_graph_store, set_graph_store
from scinr.newton.graph.types import Provenance
from scinr.newton.spec.tabular_dry_run import dry_run_tabular
from scinr.newton.tabular import graph_writer
from scinr.newton.tabular.models import ColumnFieldMapping, ColumnMapping
from scinr.newton.tabular.reader import iter_sheet_batches, preview_to_markdown, scan_tabular_file
from tests.unit.spec._tabular_fake_llm import Script
from tests.unit.spec.test_dry_run_tabular import (
    _clean_cache,  # noqa: F401  (autouse fixture)
    decision,
    sales_spec,
    setup,
    upper_city,
    write_csv,
)

N_ROWS = 10
TOTAL_ROWS = 30

FULL_MAPPING = ColumnMapping(
    mappings=[
        ColumnFieldMapping(column_name="Id", model_field_name="order_id"),
        ColumnFieldMapping(column_name="Cliente", model_field_name="customer_name"),
        ColumnFieldMapping(column_name="Cliente", model_field_name="name", target_model="Customer"),
        ColumnFieldMapping(column_name="Cantidad", model_field_name="quantity", confidence="medium"),
        ColumnFieldMapping(column_name="Direccion", model_field_name="address_raw"),
        ColumnFieldMapping(
            column_name="Notas", model_field_name="channel", target_model="supplementary"
        ),
        ColumnFieldMapping(column_name="Notas", model_field_name="vat", target_model="Customer", confidence="low"),
    ]
)  # fmt: skip


class _Sink:
    async def replace_raw_extraction_result(self, *args):
        return Provenance(tenant_id="acme", created_by_user_id=None, job_id=None)

    def __getattr__(self, name):
        async def _record(*args):
            return None

        return _record


@pytest.fixture
def ingest(monkeypatch):
    """Run the real write path; return ``{row_index: composite_instance}`` it would write."""
    written: dict[int, object] = {}

    async def record(*, node_full_id, composite_instance, **kwargs):
        written[int(node_full_id.rsplit("/row_", 1)[1]) - 1] = composite_instance

    monkeypatch.setattr(graph_writer, "write_extraction_subgraph", record)

    @asynccontextmanager
    async def _open():
        yield _Sink()

    store = SimpleNamespace(
        tabular=SimpleNamespace(sink=_open, delete_tabular_subgraph=AsyncMock()),
        annotation=SimpleNamespace(write_annotation=AsyncMock()),
    )
    # configure() (called by each test) resets the process-wide store: the write path gets the
    # fake directly, and any attempt to open a real Neo4j driver fails the test.
    set_graph_store(store)
    monkeypatch.setattr(graph_writer, "get_graph_store", lambda: store)

    def no_neo4j(*args, **kwargs):
        raise AssertionError("the parity test must not open a Neo4j driver")

    monkeypatch.setattr("scinr.newton.graph.neo4j.driver.get_async_driver", no_neo4j)
    monkeypatch.setattr("scinr.newton.graph.neo4j.driver.get_driver", no_neo4j, raising=False)

    async def run(path: Path, decision_: AnnotationDecision, mapping: ColumnMapping):
        (scan,) = scan_tabular_file(path)
        sheet = {
            "file_path": str(path),
            "sheet_name": scan["sheet_name"],
            "headers": scan["headers"],
            "total_rows": scan["total_rows"],
            "preview": scan["preview"],
            "preview_markdown": preview_to_markdown(scan["preview"]),
        }
        await graph_writer.write_tabular_subgraph(
            doc_path=path.name,
            document_name=path.name,
            resolved_version=1,
            sheet=sheet,
            row_batches=lambda size: iter_sheet_batches(path, scan["sheet_name"], size),
            sheet_index=0,
            decision=decision_,
            mapping=mapping,
            tenant_id="acme",
        )
        return written

    try:
        yield run
    finally:
        reset_graph_store()


@pytest.mark.parametrize(
    ("normalization_enabled", "spec_normalization"),
    [(True, True), (False, True), (True, False)],
    ids=["with-normalization", "normalization-disabled", "no-normalizable-field"],
)
async def test_the_first_n_instances_are_the_ingest_ones(
    tmp_path, ingest, normalization_enabled, spec_normalization
):
    the_decision = decision(comps=["Customer"], supp=["channel"])
    script = Script(decision=the_decision, mapping=FULL_MAPPING, normalize=upper_city)
    setup(
        script,
        sales_spec(normalization=spec_normalization),
        normalization_enabled=normalization_enabled,
        normalization_batch_size=2,
    )
    path = write_csv(tmp_path / "ventas.csv", TOTAL_ROWS)

    written = await ingest(path, the_decision, FULL_MAPPING)
    result = await dry_run_tabular("sales", path, rows_per_sheet=N_ROWS)

    assert sorted(written) == list(range(TOTAL_ROWS))
    (sheet,) = result.sheets
    assert sheet.error is None
    assert len(sheet.rows) == N_ROWS
    for row in sheet.rows:
        expected = written[row.row_index]
        assert row.instance is not None
        assert type(row.instance).model_fields.keys() == type(expected).model_fields.keys()
        assert row.instance.model_dump(warnings=False) == expected.model_dump(warnings=False)
        assert row.extraction == expected.model_dump(mode="json", warnings=False)
    if spec_normalization:
        normalized = [r.instance.order.address for r in sheet.rows]
        if normalization_enabled:
            assert sheet.normalization_applied is True
            assert normalized[0] == written[0].order.address
            assert normalized[0].city == "CALLE 0"
            assert normalized[3] is None  # row 3 has no address: no key, plain instance
        else:
            assert sheet.normalization_applied is False
            assert normalized == [None] * N_ROWS
    else:
        assert sheet.normalization_applied is False
    # supplementary and complementary values reach both sides; the low-confidence one does not
    assert sheet.rows[2].instance.channel == "nota 2"
    assert sheet.rows[2].instance.customer.name == "cliente 0"
    assert getattr(sheet.rows[2].instance.customer, "vat", None) is None


async def test_a_sheet_without_model_writes_raw_rows_on_both_sides(tmp_path, ingest):
    no_match = AnnotationDecision(matched_model_class=None, rationale="Nothing fits.")
    script = Script(decision=no_match)
    setup(script)
    path = write_csv(tmp_path / "ventas.csv", 5)
    synthetic = ColumnMapping(
        mappings=[
            ColumnFieldMapping(column_name=h, model_field_name="__extra__", confidence="low")
            for h in ["Id", "Cliente", "Cantidad", "Direccion", "Notas"]
        ]
    )

    written = await ingest(path, no_match, synthetic)
    result = await dry_run_tabular("sales", path, rows_per_sheet=5)

    assert written == {}  # the ingest writes them raw, not through write_extraction_subgraph
    assert [r.extraction for r in result.sheets[0].rows] == [None] * 5
