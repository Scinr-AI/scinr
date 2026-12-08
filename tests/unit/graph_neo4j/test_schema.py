"""
tests/unit/graph_neo4j/test_schema.py — ``ensure_indexes`` and ``Neo4jSchemaOps``
(``store.schema``) against a fake driver.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from scinr.newton.graph import reset_graph_store, set_graph_store
from scinr.newton.graph.neo4j import driver as driver_mod
from scinr.newton.graph.neo4j import schema as schema_mod
from scinr.newton.graph.neo4j.store import Neo4jGraphStore
from scinr.newton.ingest import restore


class TestEnsureIndexes:
    class _Session:
        def __init__(self, outer) -> None:
            self.outer = outer

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute_write(self, fn):
            return fn(self)

        def run(self, query, **params):
            outer = self.outer
            if outer.error is not None:
                raise outer.error
            outer.queries.append((query, params))
            added = 1 if query.startswith("CREATE INDEX") and outer.missing else 0
            return SimpleNamespace(
                consume=lambda: SimpleNamespace(counters=SimpleNamespace(indexes_added=added))
            )

    class _Driver:
        def __init__(self, missing: bool, error: Exception | None = None) -> None:
            self.missing = missing
            self.error = error
            self.queries: list[tuple[str, dict]] = []

        def session(self, **kwargs):
            return TestEnsureIndexes._Session(self)

    def test_existing_indexes_do_not_wait(self):
        from scinr.newton.graph.neo4j.schema import ensure_indexes

        driver = self._Driver(missing=False)
        assert ensure_indexes(driver, restore._RESTORE_INDEXES, database="neo4j") == 0
        assert len(driver.queries) == len(restore._RESTORE_INDEXES)
        assert all(q.startswith("CREATE INDEX") and "IF NOT EXISTS" in q for q, _ in driver.queries)

    def test_created_indexes_are_awaited(self):
        from scinr.newton.graph.neo4j.schema import ensure_indexes

        driver = self._Driver(missing=True)
        created = ensure_indexes(driver, ("idx_model_decision_uid",), database="neo4j")
        assert created == 1
        assert driver.queries[-1] == ("CALL db.awaitIndexes($timeout)", {"timeout": 300})

    def test_failure_is_logged_not_raised(self, caplog):
        from scinr.newton.graph.neo4j.schema import ensure_indexes

        driver = self._Driver(missing=True, error=RuntimeError("no schema privilege"))
        assert ensure_indexes(driver, ("idx_model_decision_uid",), database="neo4j") == 0
        assert "Could not ensure indexes" in caplog.text

    def test_unknown_name_is_rejected(self):
        from scinr.newton.graph.neo4j.schema import ensure_indexes

        with pytest.raises(ValueError, match="Unknown index"):
            ensure_indexes(self._Driver(missing=False), ("nope",), database="neo4j")


class TestSchemaOps:
    @pytest.fixture(autouse=True)
    def _store(self, monkeypatch):
        monkeypatch.setattr(
            schema_mod, "get_config", lambda: SimpleNamespace(neo4j_database="graphdb")
        )
        set_graph_store(Neo4jGraphStore())
        yield
        reset_graph_store()

    def test_ensure_indexes_uses_the_scope_driver_and_the_configured_database(self, monkeypatch):
        databases: list[str] = []
        driver = TestEnsureIndexes._Driver(missing=False)
        original_session = driver.session
        driver.session = lambda **kw: (databases.append(kw["database"]), original_session())[1]
        driver.close = lambda: None
        opened: list[int] = []
        monkeypatch.setattr(driver_mod, "get_driver", lambda: (opened.append(1), driver)[1])

        store = Neo4jGraphStore()
        with store.sync_scope():
            assert store.schema.ensure_indexes(("idx_model_decision_uid",)) == 0
            assert store.schema.ensure_indexes(("idx_catalog_model_name",)) == 0

        assert opened == [1]  # one driver for the whole scope
        assert set(databases) == {"graphdb"}

    def test_ensure_indexes_outside_a_scope_opens_and_closes_its_own_driver(self, monkeypatch):
        closed: list[int] = []
        driver = TestEnsureIndexes._Driver(missing=False)
        driver.close = lambda: closed.append(1)
        monkeypatch.setattr(driver_mod, "get_driver", lambda: driver)

        Neo4jGraphStore().schema.ensure_indexes(restore._RESTORE_INDEXES)

        assert closed == [1]
        assert len(driver.queries) == len(restore._RESTORE_INDEXES)

    def test_ensure_indexes_accepts_any_iterable_of_names(self, monkeypatch):
        driver = TestEnsureIndexes._Driver(missing=False)
        driver.close = lambda: None
        monkeypatch.setattr(driver_mod, "get_driver", lambda: driver)

        Neo4jGraphStore().schema.ensure_indexes(iter(["idx_model_decision_uid"]))

        assert len(driver.queries) == 1


class TestCatalogTenantSchema:
    """Backfill, constraints and indexes of the catalog with tenant."""

    class _Session:
        def __init__(self, queries: list[str]) -> None:
            self.queries = queries

        def execute_write(self, fn):
            return fn(self)

        def run(self, query, **params):
            self.queries.append(" ".join(query.split()))

    def test_statements_backfill_first_then_drop_then_create(self):
        queries: list[str] = []

        schema_mod.ensure_catalog_tenant_schema(self._Session(queries))

        assert queries[0] == (
            "MATCH (n) WHERE (n:CatalogModel OR n:ModelField OR n:EntityLabel OR n:Theme) "
            "AND n.tenant_id IS NULL SET n.tenant_id = '__global__'"
        )
        assert queries[1:3] == [
            "DROP CONSTRAINT constraint_model_field_name_model IF EXISTS",
            "DROP CONSTRAINT constraint_entity_label_label IF EXISTS",
        ]
        creates = queries[3:]
        assert any(
            "FOR (mf:ModelField) REQUIRE (mf.tenant_id, mf.name, mf.model) IS UNIQUE" in q
            for q in creates
        )
        assert any(
            "FOR (el:EntityLabel) REQUIRE (el.tenant_id, el.label) IS UNIQUE" in q for q in creates
        )
        # CatalogModel and Theme only get an index: they never had a uniqueness constraint
        assert not any("CatalogModel" in q and "CONSTRAINT" in q for q in creates)
        assert not any("Theme" in q and "CONSTRAINT" in q for q in creates)
        assert all("IF NOT EXISTS" in q for q in creates)

    def test_the_old_single_tenant_constraints_are_no_longer_created_by_setup(self):
        names = [name for name, _ in schema_mod._UNIQUE_CONSTRAINTS]
        assert "constraint_model_field_name_model" not in names
        assert "constraint_entity_label_label" not in names

    async def test_the_async_variant_emits_the_same_statements(self):
        queries: list[str] = []

        class _AsyncSession:
            async def run(self, query):
                queries.append(" ".join(query.split()))
                return SimpleNamespace(consume=_consume)

        async def _consume():
            return None

        await schema_mod.aensure_catalog_tenant_schema(_AsyncSession())

        expected: list[str] = []
        schema_mod.ensure_catalog_tenant_schema(self._Session(expected))
        assert queries == expected

    async def test_once_per_process_and_base_and_reset(self, monkeypatch):
        cfg = SimpleNamespace(neo4j_uri="bolt://x", neo4j_database="db")
        monkeypatch.setattr(schema_mod, "get_config", lambda: cfg)
        monkeypatch.setattr(schema_mod, "_catalog_schema_ready", set())
        runs: list[int] = []

        async def _fake(session):
            runs.append(1)

        monkeypatch.setattr(schema_mod, "aensure_catalog_tenant_schema", _fake)

        await schema_mod.aensure_catalog_tenant_schema_once(object())
        await schema_mod.aensure_catalog_tenant_schema_once(object())
        assert runs == [1]

        cfg.neo4j_database = "other"
        await schema_mod.aensure_catalog_tenant_schema_once(object())
        assert runs == [1, 1]

        schema_mod.reset_catalog_schema_memo()
        await schema_mod.aensure_catalog_tenant_schema_once(object())
        assert runs == [1, 1, 1]

    def test_sync_ensure_runs_once_per_base(self, monkeypatch):
        cfg = SimpleNamespace(neo4j_uri="bolt://x", neo4j_database="db")
        monkeypatch.setattr(schema_mod, "get_config", lambda: cfg)
        monkeypatch.setattr(schema_mod, "_catalog_schema_ready", set())
        queries: list[str] = []

        class _SessionCtx:
            def __enter__(self):
                return TestCatalogTenantSchema._Session(queries)

            def __exit__(self, *exc):
                return False

        class _Driver:
            def session(self, **kwargs):
                return _SessionCtx()

            def close(self):
                pass

        monkeypatch.setattr(driver_mod, "get_driver", lambda: _Driver())
        store = Neo4jGraphStore()
        with store.sync_scope():
            store.schema.ensure_catalog_tenant()
            first = len(queries)
            store.schema.ensure_catalog_tenant()
        assert first > 0 and len(queries) == first
