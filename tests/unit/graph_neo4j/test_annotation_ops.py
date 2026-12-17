"""
tests/unit/graph_neo4j/test_annotation_ops.py — ``store.annotation`` over Neo4j.

The Cypher that used to live in the old annotation Cypher module is exercised through
``Neo4jGraphStore`` with a fake async driver that records every statement:
the ``(tenant_id, <key>)`` instance-key indexes (moved from
``tests/unit/test_instance_key_indexes.py``), the catalog and theme setup, the
readers and the autocommit writers. Tenancy of the readers and of
``write_manual_annotation`` is in ``test_document_tenancy.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, Field

from scinr.newton.annotation import catalog as catalog_mod
from scinr.newton.annotation.models import (
    AnnotationDecision,
    ComplementaryModel,
    ProposedField,
)
from scinr.newton.exceptions import GraphConstraintError
from scinr.newton.graph import reset_graph_store, set_graph_store
from scinr.newton.graph.neo4j import annotation as annotation_mod
from scinr.newton.graph.neo4j import driver as driver_mod
from scinr.newton.graph.neo4j import schema as schema_mod
from scinr.newton.graph.neo4j.annotation import (
    _ensure_instance_key_indexes,
    instance_key_index_name,
)
from scinr.newton.graph.neo4j.store import Neo4jGraphStore

# ---------------------------------------------------------------------------
# Recording fakes
# ---------------------------------------------------------------------------


class _Result:
    def __init__(self, single=None, data=None):
        self._single = single
        self._data = data or []

    async def single(self):
        return self._single

    async def data(self):
        return self._data

    async def consume(self):
        return None


class _Session:
    def __init__(self, driver):
        self.driver = driver

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def run(self, query, **params):
        self.driver.calls.append((" ".join(query.split()), params))
        return self.driver.respond(query, params)


class _Driver:
    def __init__(self, respond=None):
        self.calls: list[tuple[str, dict]] = []
        self.respond = respond or (lambda q, p: _Result())

    def session(self, **kwargs):
        return _Session(self)


_CONFIG = SimpleNamespace(
    neo4j_uri="bolt://test", neo4j_database="neo4j", full_docstring=False
)


@pytest.fixture(autouse=True)
def _store(monkeypatch):
    monkeypatch.setattr(annotation_mod, "get_config", lambda: _CONFIG)
    monkeypatch.setattr(schema_mod, "get_config", lambda: _CONFIG)
    monkeypatch.setattr(catalog_mod, "get_config", lambda: SimpleNamespace(full_docstring=False))
    # The tenant schema was ensured: the statements of these tests are only the sink's own
    monkeypatch.setattr(schema_mod, "_catalog_schema_ready", {("bolt://test", "neo4j")})
    set_graph_store(Neo4jGraphStore())
    try:
        yield
    finally:
        reset_graph_store()


def _use(monkeypatch, respond=None) -> _Driver:
    driver = _Driver(respond)
    monkeypatch.setattr(driver_mod, "get_async_driver", lambda: driver)
    return driver


def _annotation_ops():
    from scinr.newton.graph import get_graph_store

    return get_graph_store().annotation


# ---------------------------------------------------------------------------
# Instance-key indexes
# ---------------------------------------------------------------------------


def test_identifier_names_map_directly():
    assert instance_key_index_name("code") == "idx_mi_key_code"
    assert instance_key_index_name("variation_code") == "idx_mi_key_variation_code"


def test_non_identifier_names_are_sanitised_with_hash_suffix():
    a = instance_key_index_name("a-b")
    b = instance_key_index_name("a b")
    assert a.startswith("idx_mi_key_a_b_") and b.startswith("idx_mi_key_a_b_")
    assert a != b
    assert all(ch.isalnum() or ch == "_" for ch in a)


async def test_one_index_per_distinct_key_property():
    session = AsyncMock()
    await _ensure_instance_key_indexes(session, {"code", "variation_code"})
    queries = [c.args[0] for c in session.run.call_args_list]
    assert queries == [
        "CREATE INDEX idx_mi_key_code IF NOT EXISTS "
        "FOR (mi:ModelInstance) ON (mi.tenant_id, mi.`code`)",
        "CREATE INDEX idx_mi_key_variation_code IF NOT EXISTS "
        "FOR (mi:ModelInstance) ON (mi.tenant_id, mi.`variation_code`)",
    ]


async def test_property_backticks_are_escaped():
    session = AsyncMock()
    await _ensure_instance_key_indexes(session, {"we`ird"})
    assert "mi.`we``ird`" in session.run.call_args_list[0].args[0]


async def test_index_failure_does_not_raise(caplog):
    session = AsyncMock()
    session.run.side_effect = RuntimeError("no schema privilege")
    await _ensure_instance_key_indexes(session, {"code"})
    assert "Could not create index idx_mi_key_code" in caplog.text


# ---------------------------------------------------------------------------
# Catalog and theme setup: the domain traversal over the Neo4j catalog sink
# ---------------------------------------------------------------------------


async def _ensure_catalog(registry):
    async with _annotation_ops().catalog_sink() as sink:
        await catalog_mod.ensure_catalog_models(registry, sink)


async def _ensure_themes(registry):
    async with _annotation_ops().catalog_sink() as sink:
        await catalog_mod.ensure_theme_structure(registry, sink)


class _Child(BaseModel):
    """A nested model."""

    label: str = Field(default="", json_schema_extra={"entity_label": "Label"})


class _Parent(BaseModel):
    """A model with a key, an entity label and a nested model."""

    code: str = Field(json_schema_extra={"instance_key": True, "entity_label": "Code"})
    child: _Child | None = None
    others: list[_Child] = Field(default_factory=list)


def _registry():
    theme = SimpleNamespace(models=[_Parent], source="models", path="default")
    return SimpleNamespace(
        _themes={"default": theme},
        theme_for_class=lambda name: None,
        theme_tenant=lambda path: None,
        theme_version=lambda path: None,
    )


class TestCatalogSchemaOnce:
    """The sink backfills the tenant before its first write (memoized per process and base)."""

    async def test_first_sink_ensures_the_tenant_schema_then_never_again(self, monkeypatch):
        monkeypatch.setattr(schema_mod, "_catalog_schema_ready", set())
        driver = _use(monkeypatch)

        async with _annotation_ops().catalog_sink() as sink:
            await sink.merge_theme("__global__", "a", "A")
        first = [q for q, _ in driver.calls]
        async with _annotation_ops().catalog_sink() as sink:
            await sink.merge_theme("__global__", "a", "A")
        second = [q for q, _ in driver.calls[len(first):]]

        assert first[0].startswith("MATCH (n) WHERE (n:CatalogModel OR n:ModelField")
        assert "SET n.tenant_id = '__global__'" in first[0]
        assert first[1:3] == [
            "DROP CONSTRAINT constraint_model_field_name_model IF EXISTS",
            "DROP CONSTRAINT constraint_entity_label_label IF EXISTS",
        ]
        assert any("constraint_model_field_tenant_name_model" in q for q in first)
        assert any("constraint_entity_label_tenant_label" in q for q in first)
        assert len(second) == 1 and second[0].startswith("MERGE (t:Theme")


class TestEnsureCatalog:
    async def test_statements_in_the_order_of_the_old_function(self, monkeypatch):
        driver = _use(monkeypatch)

        await _ensure_catalog(_registry())

        queries = [q for q, _ in driver.calls]
        # CatalogModel nodes (parent first, then the discovered nested model) ...
        assert queries[0].startswith(
            "MERGE (cm:CatalogModel {tenant_id: $tenant_id, name: $name})"
        )
        assert {p["tenant_id"] for q, p in driver.calls[:2]} == {"__global__"}
        assert [p["name"] for q, p in driver.calls[:2]] == ["_Parent", "_Child"]
        # ... then HAS_FIELD, AGGREGATES, Pass A, A', B.
        first_of = {
            tag: next(i for i, q in enumerate(queries) if tag in q)
            for tag in (
                "HAS_FIELD",
                "AGGREGATES",
                "SET mf.is_instance_key",
                "CREATE INDEX",
                "PRODUCES_ENTITY",
            )
        }
        assert list(first_of.values()) == sorted(first_of.values())
        assert any("idx_mi_key_code" in q for q in queries)

    async def test_aggregates_carry_is_list_and_required(self, monkeypatch):
        driver = _use(monkeypatch)

        await _ensure_catalog(_registry())

        aggregates = {
            p["field_name"]: (p["is_list"], p["required"])
            for q, p in driver.calls
            if "AGGREGATES" in q
        }
        assert aggregates == {"child": (False, False), "others": (True, False)}

    async def test_index_failure_does_not_stop_the_catalog(self, monkeypatch):
        def respond(q, p):
            if "CREATE INDEX" in q:
                raise RuntimeError("no schema privilege")
            return _Result()

        driver = _use(monkeypatch, respond)

        await _ensure_catalog(_registry())

        assert any("PRODUCES_ENTITY" in q for q, _ in driver.calls)


class TestEnsureThemes:
    async def test_themes_subtopics_and_models(self, monkeypatch):
        driver = _use(monkeypatch)
        registry = SimpleNamespace(
            get_neo4j_theme_structure=lambda: [
                {
                    "path": "a", "name": "a", "parent_path": None, "model_names": ["M1"],
                    "tenant_id": "__global__", "theme_version": None, "spec_hash": None,
                },
                {
                    "path": "a/b", "name": "b", "parent_path": "a", "model_names": [],
                    "tenant_id": "__global__", "theme_version": None, "spec_hash": None,
                },
            ]
        )

        await _ensure_themes(registry)

        assert [q.split(" ", 2)[0] for q, _ in driver.calls] == [
            "MERGE",
            "MERGE",
            "MATCH",
            "MERGE",
        ]
        assert driver.calls[0][1] == {"tenant_id": "__global__", "path": "a", "name": "a"}
        assert driver.calls[2][1] == {
            "tenant_id": "__global__", "parent_path": "a", "child_path": "a/b"
        }
        assert driver.calls[3][1] == {
            "tenant_id": "__global__", "model_name": "M1", "path": "a"
        }


class TestCatalogSinkStatements:
    """Each sink method is one autocommit statement with the Cypher of the old function."""

    async def _emit(self, monkeypatch, call):
        driver = _use(monkeypatch)
        async with _annotation_ops().catalog_sink() as sink:
            await call(sink)
        assert len(driver.calls) == 1
        return driver.calls[0]

    async def test_merge_catalog_model(self, monkeypatch):
        q, p = await self._emit(
            monkeypatch, lambda s: s.merge_catalog_model("__global__", "M", "desc", True)
        )
        assert q.startswith("MERGE (cm:CatalogModel {tenant_id: $tenant_id, name: $name}) SET")
        assert "cm.tenant_id" not in q
        assert p == {
            "tenant_id": "__global__", "name": "M", "description": "desc", "selectable": True
        }

    async def test_merge_catalog_model_of_a_spec_theme_records_theme_version_and_active(
        self, monkeypatch
    ):
        q, p = await self._emit(
            monkeypatch,
            lambda s: s.merge_catalog_model(
                "acme", "M", "d", True, theme_path="t", theme_version=3, spec_hash="h"
            ),
        )
        assert "cm.theme_path = $theme_path" in q and "cm.active = $active" in q
        assert "cm.tenant_id" not in q
        assert p["theme_version"] == 3 and p["spec_hash"] == "h" and p["active"] is True

    async def test_merge_model_field(self, monkeypatch):
        q, p = await self._emit(
            monkeypatch, lambda s: s.merge_model_field("__global__", "M", "f", "str", "d", True)
        )
        assert "MERGE (mf:ModelField {tenant_id: $tenant_id, name: $field_name, model: $model_name})" in q
        assert "ON CREATE SET mf.type = $type" in q
        assert "MATCH (cm:CatalogModel {tenant_id: $tenant_id, name: $model_name})" in q
        assert "MERGE (cm)-[r:HAS_FIELD]->(mf)" in q
        assert p == {
            "tenant_id": "__global__",
            "field_name": "f",
            "type": "str",
            "model_name": "M",
            "description": "d",
            "required": True,
        }

    async def test_merge_model_field_of_a_spec_theme_follows_the_version(self, monkeypatch):
        q, p = await self._emit(
            monkeypatch,
            lambda s: s.merge_model_field(
                "acme", "M", "f", "int", "d", True, theme_path="t", theme_version=2, spec_hash="h"
            ),
        )
        assert "ON CREATE SET" not in q
        assert "mf.type = $type" in q and "mf.active = $active" in q
        assert p["type"] == "int" and p["theme_version"] == 2 and p["active"] is True

    async def test_merge_aggregates(self, monkeypatch):
        q, p = await self._emit(
            monkeypatch,
            lambda s: s.merge_aggregates("__global__", "A", "__global__", "B", "f", True, False),
        )
        assert "MATCH (src:CatalogModel {tenant_id: $src_tenant_id, name: $src_name})" in q
        assert "MATCH (tgt:CatalogModel {tenant_id: $tgt_tenant_id, name: $tgt_name})" in q
        assert "MERGE (src)-[r:AGGREGATES {field_name: $field_name}]->(tgt)" in q
        assert p == {
            "src_tenant_id": "__global__",
            "src_name": "A",
            "tgt_tenant_id": "__global__",
            "tgt_name": "B",
            "field_name": "f",
            "is_list": True,
            "required": False,
        }

    async def test_merge_aggregates_of_a_tenant_towards_a_global_model_is_allowed(
        self, monkeypatch
    ):
        _, p = await self._emit(
            monkeypatch,
            lambda s: s.merge_aggregates("acme", "A", "__global__", "B", "f", False, True),
        )
        assert p["src_tenant_id"] == "acme" and p["tgt_tenant_id"] == "__global__"

    async def test_merge_aggregates_between_two_tenants_is_refused(self, monkeypatch):
        driver = _use(monkeypatch)
        async with _annotation_ops().catalog_sink() as sink:
            with pytest.raises(GraphConstraintError):
                await sink.merge_aggregates("acme", "A", "other", "B", "f", False, True)
            with pytest.raises(GraphConstraintError):
                await sink.merge_aggregates("__global__", "A", "acme", "B", "f", False, True)
        assert driver.calls == []

    async def test_set_field_metadata(self, monkeypatch):
        q, p = await self._emit(
            monkeypatch, lambda s: s.set_field_metadata("acme", "M", "f", True, None)
        )
        assert "MERGE (mf:ModelField {tenant_id: $tenant_id, name: $field_name, model: $model_name})" in q
        assert "SET mf.is_instance_key = $is_instance_key, mf.entity_label = $entity_label" in q
        assert p == {
            "tenant_id": "acme",
            "field_name": "f",
            "model_name": "M",
            "is_instance_key": True,
            "entity_label": None,
        }

    async def test_link_produces_entity(self, monkeypatch):
        q, p = await self._emit(
            monkeypatch, lambda s: s.link_produces_entity("acme", "M", "f", "Label")
        )
        assert "MERGE (el:EntityLabel {tenant_id: $tenant_id, label: $entity_label})" in q
        assert "MATCH (cm:CatalogModel {tenant_id: $tenant_id, name: $model_name})" in q
        assert "MERGE (cm)-[:PRODUCES_ENTITY {field_name: $field_name}]->(el)" in q
        assert p == {
            "tenant_id": "acme", "entity_label": "Label", "model_name": "M", "field_name": "f"
        }

    async def test_merge_field_relationship_interpolates_the_type_in_backticks(self, monkeypatch):
        q, p = await self._emit(
            monkeypatch,
            lambda s: s.merge_field_relationship("__global__", "HAS_X", "L1", "L2", "M", "from_f", "to_f"),
        )
        assert "MERGE (el_src:EntityLabel {tenant_id: $tenant_id, label: $source_label})" in q
        assert (
            "MERGE (el_src)-[r:`HAS_X` {via_model: $via_model, from_field: $from_field, "
            "to_field: $to_field}]->(el_tgt)" in q
        )
        assert p == {
            "tenant_id": "__global__",
            "source_label": "L1",
            "target_label": "L2",
            "via_model": "M",
            "from_field": "from_f",
            "to_field": "to_f",
        }

    async def test_merge_instance_relationship_interpolates_the_type_in_backticks(self, monkeypatch):
        q, p = await self._emit(
            monkeypatch,
            lambda s: s.merge_instance_relationship(
                "__global__", "HAS_Y", "A", "__global__", "B", "f", '{"a": "b"}', False
            ),
        )
        assert (
            "MERGE (src)-[r:`HAS_Y` {via_field: $via_field, join_via: $join_via_json}]->(tgt) "
            "SET r.composite = $is_composite" in q
        )
        assert "MERGE (src:CatalogModel {tenant_id: $src_tenant_id, name: $src_name})" in q
        assert p == {
            "src_tenant_id": "__global__",
            "src_name": "A",
            "tgt_tenant_id": "__global__",
            "tgt_name": "B",
            "via_field": "f",
            "join_via_json": '{"a": "b"}',
            "is_composite": False,
        }

    async def test_merge_theme_link_subtopic_and_link_model_to_theme(self, monkeypatch):
        driver = _use(monkeypatch)
        async with _annotation_ops().catalog_sink() as sink:
            await sink.merge_theme("__global__", "a", "A")
            await sink.link_subtopic("__global__", "a", "a/b")
            await sink.link_model_to_theme("__global__", "M", "a")
        assert [q.split(" ", 1)[0] for q, _ in driver.calls] == ["MERGE", "MATCH", "MERGE"]
        assert driver.calls[0][1] == {"tenant_id": "__global__", "path": "a", "name": "A"}
        assert "t.tenant_id" not in driver.calls[0][0]
        assert "HAS_SUBTOPIC" in driver.calls[1][0]
        assert "BELONGS_TO_THEME" in driver.calls[2][0]

    async def test_merge_theme_of_a_spec_records_version_and_hash(self, monkeypatch):
        q, p = await self._emit(
            monkeypatch,
            lambda s: s.merge_theme("acme", "t", "T", theme_version=4, spec_hash="h"),
        )
        assert "t.theme_version = $theme_version" in q and "t.spec_hash = $spec_hash" in q
        assert p["theme_version"] == 4

    async def test_tenant_is_validated_before_any_statement(self, monkeypatch):
        driver = _use(monkeypatch)
        async with _annotation_ops().catalog_sink() as sink:
            for bad in ("__public__", ""):
                with pytest.raises(GraphConstraintError):
                    await sink.merge_theme(bad, "t", "T")
            with pytest.raises(GraphConstraintError):
                await sink.merge_catalog_model("acme", "[M]", "d", True)
        assert driver.calls == []

    async def test_read_theme_version(self, monkeypatch):
        driver = _use(
            monkeypatch,
            lambda q, p: _Result(data=[{"theme_version": 2}, {"theme_version": None}]),
        )
        async with _annotation_ops().catalog_sink() as sink:
            assert await sink.read_theme_version("acme", "t") == 2
        q, p = driver.calls[0]
        assert "MATCH (t:Theme {tenant_id: $tenant_id, path: $path})" in q
        assert p == {"tenant_id": "acme", "path": "t"}

    async def test_read_theme_version_none_when_never_written(self, monkeypatch):
        _use(monkeypatch, lambda q, p: _Result(data=[]))
        async with _annotation_ops().catalog_sink() as sink:
            assert await sink.read_theme_version("acme", "t") is None

    async def test_deactivate_missing_marks_models_and_fields_of_the_theme(self, monkeypatch):
        driver = _use(monkeypatch)
        async with _annotation_ops().catalog_sink() as sink:
            await sink.deactivate_missing("acme", "t", {"B", "A"}, {("A", "y"), ("A", "x")})
        (q1, p1), (q2, p2) = driver.calls
        assert "MATCH (cm:CatalogModel {tenant_id: $tenant_id, theme_path: $theme_path})" in q1
        assert "NOT cm.name IN $keep_models" in q1 and "SET cm.active = false" in q1
        assert p1 == {"tenant_id": "acme", "theme_path": "t", "keep_models": ["A", "B"]}
        assert "MATCH (mf:ModelField {tenant_id: $tenant_id, theme_path: $theme_path})" in q2
        assert "NOT [mf.model, mf.name] IN $keep_fields" in q2
        assert p2["keep_fields"] == [["A", "x"], ["A", "y"]]

    async def test_ensure_instance_key_indexes_is_best_effort(self, monkeypatch, caplog):
        def respond(q, p):
            raise RuntimeError("no schema privilege")

        driver = _use(monkeypatch, respond)
        async with _annotation_ops().catalog_sink() as sink:
            await sink.ensure_instance_key_indexes({"code"})
        assert len(driver.calls) == 1
        assert "Could not create index idx_mi_key_code" in caplog.text

    async def test_one_session_is_shared_by_every_call(self, monkeypatch):
        sessions = []
        driver = _use(monkeypatch)
        original = driver.session
        driver.session = lambda **kw: sessions.append(1) or original(**kw)
        async with _annotation_ops().catalog_sink() as sink:
            await sink.merge_theme("__global__", "a", "A")
            await sink.merge_theme("__global__", "b", "B")
        assert sessions == [1]


def test_set_clause_refuses_the_tenant():
    from scinr.newton.graph.neo4j.annotation import _set_clause

    assert _set_clause("cm", {"description": "d", "active": True}) == (
        "cm.description = $description, cm.active = $active"
    )
    with pytest.raises(ValueError, match="tenant_id"):
        _set_clause("cm", {"tenant_id": "x"})


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


class TestReaders:
    async def test_only_unannotated_adds_the_decision_filter(self, monkeypatch):
        driver = _use(monkeypatch)
        ops = _annotation_ops()

        await ops.fetch_nodes_to_annotate(tenant_id="A", doc_path="d")
        await ops.fetch_nodes_to_annotate(tenant_id="A", doc_path="d", only_unannotated=True)

        assert "NOT (n)-[:HAS_MODEL_DECISION]->()" not in driver.calls[0][0]
        assert "NOT (n)-[:HAS_MODEL_DECISION]->()" in driver.calls[1][0]

    async def test_fetch_node_context_uses_one_session_and_stops_at_max_depth(self, monkeypatch):
        sessions = []

        class _CountingDriver(_Driver):
            def session(self, **kwargs):
                sessions.append(1)
                return super().session(**kwargs)

        def respond(q, p):
            if "HAS_INFO_UNIT" in q:
                return _Result(data=[{"info_unit_id": "u", "title": "t"}])
            if "HAS_CHILD" in q:
                return _Result(data=[{"full_id": f"{p['node_id']}/c", "node_id": "c"}])
            return _Result()

        driver = _CountingDriver(respond)
        monkeypatch.setattr(driver_mod, "get_async_driver", lambda: driver)

        ctx = await _annotation_ops().fetch_node_context("root", "root", max_depth=2)

        assert len(sessions) == 1
        assert ctx["depth"] == 0 and not ctx["depth_limit_reached"]
        assert ctx["children"][0]["children"][0]["depth_limit_reached"] is True

    async def test_context_instructions_none_without_a_record(self, monkeypatch):
        _use(monkeypatch)

        assert (
            await _annotation_ops().fetch_document_context_instructions(
                tenant_id=None, doc_path="d"
            )
            is None
        )

    async def test_context_instructions_value(self, monkeypatch):
        _use(monkeypatch, lambda q, p: _Result(single={"context_instructions": "be brief"}))

        assert (
            await _annotation_ops().fetch_document_context_instructions(
                tenant_id="A", doc_path="d"
            )
            == "be brief"
        )


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------


def _decision(**kw) -> AnnotationDecision:
    base = {
        "matched_model_class": "Product",
        "confidence": "high",
        "rationale": "r",
        "coverage_gaps": [],
        "propose_new_model": False,
        "complementary_models": [],
    }
    base.update(kw)
    return AnnotationDecision(**base)


class TestWriteAnnotation:
    async def test_missing_structure_node_raises_before_any_write(self, monkeypatch):
        driver = _use(monkeypatch, lambda q, p: _Result(single={"cnt": 0, "tenant_id": None}))

        with pytest.raises(RuntimeError, match="StructureNode not found"):
            await _annotation_ops().write_annotation(
                "t::d::1::n", _decision(), "d", catalog_tenants={}
            )

        assert len(driver.calls) == 1

    async def test_matched_decision_statements(self, monkeypatch):
        driver = _use(monkeypatch, lambda q, p: _Result(single={"cnt": 1, "tenant_id": "acme"}))
        decision = _decision(
            complementary_models=[ComplementaryModel(model_class="Other", coverage_note="n")]
        )

        await _annotation_ops().write_annotation(
            "t::d::1::n", decision, "d", catalog_tenants={"Product": "acme", "Other": "__global__"}
        )

        queries = [q for q, _ in driver.calls]
        # guard, 5 stale-delete queries, decision, MATCHED_MODEL, complementary
        assert queries[0].startswith("MATCH (n:StructureNode {id: $node_id}) RETURN count(n)")
        assert "MERGE (cat:CatalogModel {tenant_id: $catalog_tenant, name: $model_name})" in queries[7]
        assert driver.calls[7][1]["catalog_tenant"] == "acme"
        assert driver.calls[8][1]["catalog_tenant"] == "__global__"
        assert all("DETACH DELETE" in q for q in queries[1:6])
        assert "CREATE (md:ModelDecision" in queries[6]
        assert "MATCHED_MODEL" in queries[7]
        assert "HAS_COMPLEMENTARY_MATCH" in queries[8]
        assert len(queries) == 9
        decision_params = driver.calls[6][1]
        assert decision_params["node_id"] == "t::d::1::n"
        assert decision_params["matched_model_class"] == "Product"

    async def test_decision_properties_are_set_on_the_model_decision(self, monkeypatch):
        driver = _use(monkeypatch, lambda q, p: _Result(single={"cnt": 1, "tenant_id": "acme"}))
        properties = {"column_mapping": '{"a": []}', "unmapped_columns": ["a"]}

        await _annotation_ops().write_annotation(
            "t::d::1::n", _decision(), "d", catalog_tenants={}, decision_properties=properties
        )

        query, params = next((q, p) for q, p in driver.calls if "CREATE (md:ModelDecision" in q)
        assert "SET md += $decision_properties" in query
        assert params["decision_properties"] == properties

    async def test_without_decision_properties_nothing_extra_is_set(self, monkeypatch):
        driver = _use(monkeypatch, lambda q, p: _Result(single={"cnt": 1, "tenant_id": "acme"}))

        await _annotation_ops().write_annotation("t::d::1::n", _decision(), "d", catalog_tenants={})

        params = next(p for q, p in driver.calls if "CREATE (md:ModelDecision" in q)
        assert params["decision_properties"] == {}

    async def test_unmatched_decision_writes_the_proposed_model(self, monkeypatch):
        driver = _use(monkeypatch, lambda q, p: _Result(single={"cnt": 1, "tenant_id": "acme"}))
        decision = _decision(
            matched_model_class=None,
            propose_new_model=True,
            proposed_schema_name="NewModel",
            proposed_schema_fields=[
                ProposedField(
                    field_name="f", field_type="str", description="d", required=True
                )
            ],
        )

        await _annotation_ops().write_annotation(
            "t::d::1::n", decision, "d", catalog_tenants={}
        )

        queries = [q for q, _ in driver.calls]
        assert not any("MATCHED_MODEL" in q for q in queries)
        assert any("HAS_PROPOSED_MODEL]->(pm)" in q for q in queries)
        assert any("CREATE (f:ProposedField" in q for q in queries)


class TestWriteAnnotationTenantLink:
    async def test_a_decision_of_a_tenant_node_cannot_link_another_tenants_catalog(
        self, monkeypatch
    ):
        driver = _use(monkeypatch, lambda q, p: _Result(single={"cnt": 1, "tenant_id": "acme"}))

        with pytest.raises(GraphConstraintError):
            await _annotation_ops().write_annotation(
                "t::d::1::n", _decision(), "d", catalog_tenants={"Product": "other"}
            )

        assert len(driver.calls) == 1  # the guard read; nothing written

    async def test_a_class_not_in_the_map_is_global(self, monkeypatch):
        driver = _use(monkeypatch, lambda q, p: _Result(single={"cnt": 1, "tenant_id": "acme"}))

        await _annotation_ops().write_annotation("t::d::1::n", _decision(), "d", catalog_tenants={})

        matched = next(p for q, p in driver.calls if "MATCHED_MODEL" in q)
        assert matched["catalog_tenant"] == "__global__"


class TestWriteManualAnnotation:
    async def test_no_qualifying_nodes_returns_zero_without_writing(self, monkeypatch):
        driver = _use(monkeypatch)

        count = await _annotation_ops().write_manual_annotation(
            "d", "Product", tenant_id=None, doc_path="d", catalog_tenant_id="__global__"
        )

        assert count == 0
        assert len(driver.calls) == 1

    async def test_per_node_statements(self, monkeypatch):
        def respond(q, p):
            if "RETURN DISTINCT n.id AS full_node_id" in q:
                return _Result(data=[{"full_node_id": "n1"}, {"full_node_id": "n2"}])
            return _Result()

        driver = _use(monkeypatch, respond)

        count = await _annotation_ops().write_manual_annotation(
            "d", "Product", tenant_id="A", doc_path="d", catalog_tenant_id="A"
        )

        assert count == 2
        queries = [q for q, _ in driver.calls]
        # reader, then per node: extraction purge, 5 decision deletes, create, link
        assert len(queries) == 1 + 2 * 8
        assert "HAS_EXTRACTION" in queries[1]
        assert "CREATE (md:ModelDecision" in queries[7]
        assert "source: 'manual'" in queries[7]
        assert "MATCHED_MODEL" in queries[8]
        assert driver.calls[8][1]["catalog_tenant"] == "A"

    async def test_another_tenants_catalog_is_refused_before_reading(self, monkeypatch):
        driver = _use(monkeypatch)

        with pytest.raises(GraphConstraintError):
            await _annotation_ops().write_manual_annotation(
                "d", "Product", tenant_id="A", doc_path="d", catalog_tenant_id="B"
            )

        assert driver.calls == []
