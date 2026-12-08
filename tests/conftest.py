"""
tests/conftest.py — Shared fixtures for the scinr-ingest test suite.

All module-level statements here run before pytest collects any test file.
"""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# Step 1: Patch dotenv.load_dotenv to a no-op BEFORE any scinr.newton import
# ---------------------------------------------------------------------------

try:
    import dotenv as _dotenv_module
    _dotenv_module.load_dotenv = lambda *a, **kw: None
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Step 2: Clear environment variables that trigger Bedrock LLM construction
# ---------------------------------------------------------------------------

os.environ.pop("MODEL_ID", None)
os.environ.pop("REPAIR_MODEL_ID", None)
os.environ.pop("STORAGE_BACKEND", None)


# ---------------------------------------------------------------------------
# Config isolation — reset global _config after every test
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _default_neo4j_database(monkeypatch):
    """`configure()` requires NEO4J_DATABASE. Provide a default for every test
    via the environment so the ~70 existing `configure(...)` call sites keep
    working; a test that exercises the "database missing" path can still
    `monkeypatch.delenv("NEO4J_DATABASE", raising=False)` in its own body.
    """
    monkeypatch.setenv("NEO4J_DATABASE", "neo4j")


@pytest.fixture(autouse=True)
def clean_config():
    """Reset the global scinr.newton config singleton after each test."""
    import scinr.newton.config as cfg_module

    original_config = cfg_module._config
    original_semaphore = cfg_module._llm_semaphore
    yield
    cfg_module._config = original_config
    cfg_module._llm_semaphore = original_semaphore

    # Also reset the theme registry so it doesn't bleed between tests
    try:
        from scinr.newton.utils.theme_registry import reset_theme_registry

        reset_theme_registry()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Graph store
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_graph_store():
    """Install a ``FakeGraphStore`` as the process-wide graph store.

    The store is discarded when the test ends, so no test sees another's fake.
    """
    from scinr.newton.graph import reset_graph_store, set_graph_store
    from tests.unit._graph_fakes import FakeGraphStore

    store = FakeGraphStore()
    set_graph_store(store)
    try:
        yield store
    finally:
        reset_graph_store()


# ---------------------------------------------------------------------------
# CSV / XLSX file factories
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_csv_file(tmp_path):
    """Factory fixture: returns a callable make_csv(content, name) -> Path."""

    def make_csv(content: str, name: str = "test.csv") -> Path:
        p = tmp_path / name
        p.write_text(content, encoding="utf-8")
        return p

    return make_csv


@pytest.fixture
def tmp_xlsx_file(tmp_path):
    """Factory fixture: returns a callable make_xlsx(rows, name) -> Path.

    rows: list of lists (first row = headers).
    Skips if openpyxl is not installed.
    """
    openpyxl = pytest.importorskip("openpyxl")

    def make_xlsx(rows: list[list], name: str = "test.xlsx") -> Path:
        wb = openpyxl.Workbook()
        ws = wb.active
        for row in rows:
            ws.append(row)
        p = tmp_path / name
        wb.save(str(p))
        return p

    return make_xlsx


# ---------------------------------------------------------------------------
# Mock LLM
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_llm():
    """Return a MagicMock that satisfies BaseChatModel duck-typing."""
    try:
        from langchain_core.language_models import BaseChatModel

        class _MockLLM(BaseChatModel):
            @property
            def _llm_type(self) -> str:
                return "mock"

            def _generate(self, *args, **kwargs):
                pass

        return _MockLLM()
    except Exception:
        llm = MagicMock()
        llm.with_structured_output = MagicMock()
        return llm
