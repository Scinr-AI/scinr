"""
tests/unit/test_tabular_event_loop.py -- the tabular write path must not block the event loop.

``create_tabular_document`` and ``schema.setup()`` are synchronous graph-store calls; made from a
coroutine without ``asyncio.to_thread`` they stall every other file's row writes while they wait
for a connection (incident of 2026-12-13). The heartbeat helper measures the longest stall.
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from scinr.newton.stages import tabular as tabular_stage
from scinr.newton.tabular import agent as tabular_agent
from tests.unit.helpers.loop_heartbeat import max_heartbeat_gap

BLOCK_SECONDS = 0.3
MAX_ALLOWED_GAP = 0.1


def _block(*_args, **_kwargs) -> None:
    time.sleep(BLOCK_SECONDS)


async def test_run_tabular_agent_does_not_block_the_loop_in_create_tabular_document(
    tmp_path, monkeypatch, fake_graph_store
):
    fake_graph_store.documents.create_tabular_document.side_effect = _block
    graph = MagicMock()
    graph.ainvoke = AsyncMock(return_value={"errors": [], "ingested_table_node_ids": ["t-1"]})
    monkeypatch.setattr(tabular_agent, "tabular_graph", graph)

    gap = await max_heartbeat_gap(
        tabular_agent.run_tabular_agent(
            file_path=tmp_path / "data.csv",
            document_name="data.csv",
            doc_path="data.csv",
            resolved_version=1,
        )
    )

    fake_graph_store.documents.create_tabular_document.assert_called_once()
    assert gap < MAX_ALLOWED_GAP


@pytest.fixture
def stage_env(monkeypatch, fake_graph_store):
    async def _noop(*_a, **_k):
        return None

    fake_graph_store.documents.resolve_batch_version.return_value = 1
    monkeypatch.setattr(
        tabular_stage, "get_config", lambda: SimpleNamespace(tabular_parallel_files=None)
    )
    monkeypatch.setattr("scinr.newton.annotation.catalog.ensure_catalog_models_once", _noop)
    monkeypatch.setattr("scinr.newton.annotation.catalog.ensure_theme_structure_once", _noop)
    monkeypatch.setattr("scinr.newton.utils.theme_registry.get_theme_registry", lambda: object())
    raw_repo = MagicMock()
    raw_repo.store_file = AsyncMock(return_value="raw-1")
    monkeypatch.setattr("scinr.newton.storage.factory.get_storage", lambda: (raw_repo, None))
    agent = AsyncMock(return_value={"errors": [], "ingested_table_node_ids": ["t-1"]})
    monkeypatch.setattr("scinr.newton.tabular.agent.run_tabular_agent", agent)
    return fake_graph_store


async def test_run_tabular_pipeline_does_not_block_the_loop_in_schema_setup(tmp_path, stage_env):
    Path(tmp_path / "data.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    stage_env.schema.setup.side_effect = _block

    gap = await max_heartbeat_gap(tabular_stage.run_tabular_pipeline(str(tmp_path)))

    stage_env.schema.setup.assert_called_once()
    assert gap < MAX_ALLOWED_GAP
