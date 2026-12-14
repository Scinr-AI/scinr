"""
tests/unit/test_tabular_write_concurrency.py -- the two bounds of the tabular write path:

* ``tabular_row_writers``: row writes in flight per sheet (``write_tabular_subgraph``);
* ``tabular_parallel_files``: files processed at once (``run_tabular_pipeline``), by default
  the ``parallel_docs`` of the caller.

``graph_concurrency`` / ``graph_sync_concurrency`` do not bound the tabular writes.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from scinr.newton.config import configure, get_config
from scinr.newton.exceptions import ConfigurationError
from scinr.newton.graph import reset_graph_store, set_graph_store
from scinr.newton.graph.types import Provenance
from scinr.newton.stages import tabular as tabular_stage
from scinr.newton.tabular import graph_writer
from scinr.newton.tabular.graph_writer import write_tabular_subgraph

_PROV = Provenance(tenant_id="acme", created_by_user_id="u1", job_id="j1")
_DECISION = SimpleNamespace(
    matched_model_class=None, complementary_models=[], supplementary_fields=[]
)
_ENV_NAMES = ("TABULAR_ROW_WRITERS", "TABULAR_PARALLEL_FILES")
_HOLD_SECONDS = 0.02


def _configure(**kwargs):
    from langchain_core.language_models import BaseChatModel

    class _MockLLM(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "mock"

        def _generate(self, *args, **kwargs):
            pass

    return configure(
        llm=_MockLLM(),
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="pw",
        neo4j_database="neo4j",
        **kwargs,
    )


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


# ── configuration: defaults, explicit values, env, validation ────────────────


def test_defaults_keep_the_current_behaviour():
    cfg = _configure()

    assert cfg.tabular_row_writers == 10
    assert cfg.tabular_parallel_files is None  # None = the caller's parallel_docs


def test_explicit_values_reach_the_config():
    cfg = _configure(tabular_row_writers=3, tabular_parallel_files=2)

    assert (get_config().tabular_row_writers, get_config().tabular_parallel_files) == (3, 2)
    assert cfg is get_config()


def test_env_variables(monkeypatch):
    monkeypatch.setenv("TABULAR_ROW_WRITERS", "4")
    monkeypatch.setenv("TABULAR_PARALLEL_FILES", "6")

    cfg = _configure()

    assert (cfg.tabular_row_writers, cfg.tabular_parallel_files) == (4, 6)


def test_explicit_argument_wins_over_env(monkeypatch):
    monkeypatch.setenv("TABULAR_ROW_WRITERS", "4")

    assert _configure(tabular_row_writers=7).tabular_row_writers == 7


@pytest.mark.parametrize("name", ["tabular_row_writers", "tabular_parallel_files"])
@pytest.mark.parametrize("value", [0, -1])
def test_invalid_values_are_configuration_errors(name, value):
    with pytest.raises(ConfigurationError, match=name):
        _configure(**{name: value})


@pytest.mark.parametrize("env", _ENV_NAMES)
def test_invalid_env_values_are_configuration_errors(monkeypatch, env):
    monkeypatch.setenv(env, "0")

    with pytest.raises(ConfigurationError, match=env.lower()):
        _configure()


# ── tabular_row_writers: concurrent row writes inside one sheet ──────────────


class _CountingSink:
    """Raw-row sink that records the highest number of row writes in flight."""

    def __init__(self) -> None:
        self.in_flight = 0
        self.max_in_flight = 0
        self.store: SimpleNamespace  # set by the fixture

    async def replace_raw_extraction_result(self, *args):
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(_HOLD_SECONDS)
        self.in_flight -= 1
        return _PROV

    async def link_raw_column_value(self, *args):
        return None

    def __getattr__(self, name):
        async def _record(*args):
            return None

        return _record


@pytest.fixture
def counting_sink(monkeypatch):
    sink = _CountingSink()

    @asynccontextmanager
    async def _open():
        yield sink

    sink.store = SimpleNamespace(
        tabular=SimpleNamespace(sink=_open, delete_tabular_subgraph=AsyncMock()),
        annotation=SimpleNamespace(write_annotation=AsyncMock()),
    )
    registry = SimpleNamespace(catalog_tenant_for_class=lambda name: "__global__")
    monkeypatch.setattr("scinr.newton.utils.theme_registry.get_theme_registry", lambda: registry)
    try:
        yield sink
    finally:
        reset_graph_store()  # configure() resets the store too: each test installs it after it


async def _write_rows(sink: _CountingSink, n_rows: int) -> None:
    set_graph_store(sink.store)
    rows = [[f"n{i}", f"c{i}"] for i in range(n_rows)]

    def row_batches(batch_size):
        for i in range(0, len(rows), batch_size):
            yield rows[i : i + batch_size]

    await write_tabular_subgraph(
        doc_path="F/sheet",
        document_name="sheet",
        resolved_version=1,
        sheet={
            "sheet_name": "s",
            "headers": ["name", "city"],
            "total_rows": n_rows,
        },
        row_batches=row_batches,
        sheet_index=0,
        decision=_DECISION,
        mapping=None,
        tenant_id="acme",
    )


async def test_row_writes_per_sheet_are_bounded_by_tabular_row_writers(counting_sink):
    _configure(tabular_row_writers=3, normalization_enabled=False)

    await _write_rows(counting_sink, 20)

    assert counting_sink.max_in_flight == 3


async def test_row_writers_default_is_ten(counting_sink):
    _configure(normalization_enabled=False)

    await _write_rows(counting_sink, 30)

    assert counting_sink.max_in_flight == 10


async def test_a_single_row_writer_writes_rows_one_at_a_time(counting_sink):
    _configure(tabular_row_writers=1, normalization_enabled=False)

    await _write_rows(counting_sink, 5)

    assert counting_sink.max_in_flight == 1


def test_the_row_writer_bound_is_read_at_the_point_of_use():
    # No module constant is left to import: the value comes from the configuration.
    assert not hasattr(graph_writer, "_PARALLEL_ROW_WRITES")


# ── tabular_parallel_files: files processed at once ─────────────────────────


@pytest.fixture
def stage_env(monkeypatch, fake_graph_store, tmp_path):
    """run_tabular_pipeline with the agent mocked; ``state['max']`` = most files in flight."""
    state = {"in_flight": 0, "max": 0}

    async def _noop(*_a, **_k):
        return None

    async def agent(*_a, **_k):
        state["in_flight"] += 1
        state["max"] = max(state["max"], state["in_flight"])
        await asyncio.sleep(_HOLD_SECONDS)
        state["in_flight"] -= 1
        return {"errors": [], "ingested_table_node_ids": ["t-1"]}

    fake_graph_store.documents.resolve_batch_version.return_value = 1
    monkeypatch.setattr("scinr.newton.annotation.catalog.ensure_catalog_models_once", _noop)
    monkeypatch.setattr("scinr.newton.annotation.catalog.ensure_theme_structure_once", _noop)
    monkeypatch.setattr("scinr.newton.utils.theme_registry.get_theme_registry", lambda: object())
    raw_repo = MagicMock()
    raw_repo.store_file = AsyncMock(return_value="raw-1")
    monkeypatch.setattr("scinr.newton.storage.factory.get_storage", lambda: (raw_repo, None))
    monkeypatch.setattr("scinr.newton.tabular.agent.run_tabular_agent", agent)
    for i in range(8):
        Path(tmp_path / f"f{i}.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    return state


async def test_files_in_flight_are_bounded_by_tabular_parallel_files(
    stage_env, fake_graph_store, tmp_path
):
    _configure(tabular_parallel_files=2)
    set_graph_store(fake_graph_store)

    await tabular_stage.run_tabular_pipeline(str(tmp_path), parallel_docs=5)

    assert stage_env["max"] == 2


async def test_without_tabular_parallel_files_parallel_docs_applies(
    stage_env, fake_graph_store, tmp_path
):
    _configure()
    set_graph_store(fake_graph_store)

    await tabular_stage.run_tabular_pipeline(str(tmp_path), parallel_docs=3)

    assert stage_env["max"] == 3


async def test_tabular_parallel_files_can_exceed_parallel_docs(
    stage_env, fake_graph_store, tmp_path
):
    _configure(tabular_parallel_files=6)
    set_graph_store(fake_graph_store)

    await tabular_stage.run_tabular_pipeline(str(tmp_path), parallel_docs=1)

    assert stage_env["max"] == 6
