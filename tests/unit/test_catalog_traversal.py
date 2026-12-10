"""
tests/unit/test_catalog_traversal.py — domain traversal of the catalog and themes.

``ensure_catalog_models`` / ``ensure_theme_structure`` (``annotation/catalog.py``)
are driven with a recording sink: no engine, no Cypher. What is asserted is the
sequence of sink calls, which is the order the Neo4j statements have always
been emitted in (the graph-store golden trace depends on it).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

from scinr.newton.annotation import catalog as catalog_mod


class _RecordingSink:
    """A :class:`CatalogSink` that appends ``(method, args)`` to ``calls``."""

    def __init__(self, stored_versions: dict[tuple[str, str], int] | None = None) -> None:
        self.calls: list[tuple] = []
        self.stored_versions = stored_versions or {}

    async def read_theme_version(self, tenant_id: str, path: str):
        self.calls.append(("read_theme_version", (tenant_id, path)))
        return self.stored_versions.get((tenant_id, path))

    def __getattr__(self, name: str):
        async def _record(*args, **kwargs):
            # a call with keyword arguments (the theme trace) carries them as a third item
            self.calls.append((name, args, kwargs) if kwargs else (name, args))

        return _record


class _Child(BaseModel):
    """A nested model."""

    label: str = Field(default="", json_schema_extra={"entity_label": "Label"})


class _Parent(BaseModel):
    """A model with a key, an entity label, a nested model and relationships."""

    code: str = Field(json_schema_extra={"instance_key": True, "entity_label": "Code"})
    name: str = Field(
        default="",
        json_schema_extra={
            "entity_label": "Name",
            "field_relationships": [
                {"to_field": "code", "rel_type": "IDENTIFIED_BY"},
                {"to_field": "code", "rel_type": "bad type"},
                {"to_field": "missing", "rel_type": "IGNORED"},
            ],
        },
    )
    child: _Child | None = Field(
        default=None,
        description="the child",
        json_schema_extra={
            "instance_relationships": [
                {
                    "target_model": "_Child",
                    "rel_type": "HAS_CHILD",
                    "join_via": {"a": "b", "c": "d"},
                },
                {"target_model": "Unknown", "rel_type": "HAS_UNKNOWN", "join_via": {"a": "b"}},
                {"target_model": "_Child", "rel_type": "lower", "join_via": {"a": "b"}},
            ]
        },
    )
    others: list[_Child] = Field(default_factory=list)


G = "__global__"


def _registry(models=(_Parent,), **owners):
    """A registry whose classes are global unless *owners* maps a class name to a tenant.

    ``owners`` values are ``(tenant, theme_path, version, spec_hash)``.
    """
    node = SimpleNamespace(models=list(models), path="default", source="models", spec_hash=None)
    nodes = {"default": node}
    by_class: dict[str, SimpleNamespace] = {}
    tenants: dict[str, str] = {}
    versions: dict[str, int | None] = {}
    for name, (tenant, path, version, spec_hash) in owners.items():
        spec = nodes.setdefault(
            path,
            SimpleNamespace(models=[], path=path, source="spec", spec_hash=spec_hash),
        )
        by_class[name] = spec
        tenants[path] = tenant
        versions[path] = version
    return SimpleNamespace(
        _themes=nodes,
        theme_for_class=lambda name: by_class.get(name),
        theme_tenant=lambda path: tenants.get(path),
        theme_version=lambda path: versions.get(path),
    )


@pytest.fixture(autouse=True)
def _config(monkeypatch):
    monkeypatch.setattr(catalog_mod, "get_config", lambda: SimpleNamespace(full_docstring=False))


class TestEnsureCatalogModels:
    async def test_emits_the_statements_in_the_order_of_the_old_function(self):
        sink = _RecordingSink()

        await catalog_mod.ensure_catalog_models(_registry(), sink)

        assert sink.calls == [
            # CatalogModel nodes: seeds first, then the discovered models
            (
                "merge_catalog_model",
                (
                    G,
                    "_Parent",
                    "A model with a key, an entity label, a nested model and relationships.",
                    True,
                ),
            ),
            ("merge_catalog_model", (G, "_Child", "A nested model.", False)),
            # HAS_FIELD, model by model, field by field
            ("merge_model_field", (G, "_Parent", "code", "str", "", True)),
            ("merge_model_field", (G, "_Parent", "name", "str", "", False)),
            (
                "merge_model_field",
                (G, "_Parent", "child", f"{__name__}._Child | None", "the child", False),
            ),
            ("merge_model_field", (G, "_Parent", "others", f"list[{__name__}._Child]", "", False)),
            ("merge_model_field", (G, "_Child", "label", "str", "", False)),
            # AGGREGATES
            ("merge_aggregates", (G, "_Parent", G, "_Child", "child", False, False)),
            ("merge_aggregates", (G, "_Parent", G, "_Child", "others", True, False)),
            # Pass A, then A' (once, with the set of keys)
            ("set_field_metadata", (G, "_Parent", "code", True, "Code")),
            ("set_field_metadata", (G, "_Parent", "name", False, "Name")),
            ("set_field_metadata", (G, "_Child", "label", False, "Label")),
            ("ensure_instance_key_indexes", ({"code"},)),
            # Pass B
            ("link_produces_entity", (G, "_Parent", "code", "Code")),
            ("link_produces_entity", (G, "_Parent", "name", "Name")),
            ("link_produces_entity", (G, "_Child", "label", "Label")),
            # Pass C: the invalid and unresolvable relationships are skipped
            (
                "merge_field_relationship",
                (G, "IDENTIFIED_BY", "Name", "Code", "_Parent", "name", "code"),
            ),
            # Pass D: unknown target and invalid type are skipped
            (
                "merge_instance_relationship",
                (G, "HAS_CHILD", "_Parent", G, "_Child", "child", '{"a": "b", "c": "d"}', True),
            ),
        ]

    async def test_homonymous_classes_are_reported_in_the_log(self, caplog):
        """Two different classes with one name collapse into one catalog node: say so (do not fail)."""

        def make(doc):
            return type(
                "Twin",
                (BaseModel,),
                {"__doc__": doc, "__module__": "theme_a" if doc == "a" else "theme_b"},
            )

        first, second = make("a"), make("b")
        registry = _registry(models=[first, second])
        sink = _RecordingSink()

        with caplog.at_level("WARNING", logger=catalog_mod.log.name):
            await catalog_mod.ensure_catalog_models(registry, sink)

        messages = [r.getMessage() for r in caplog.records]
        assert any("Twin" in m and "theme_a" in m and "theme_b" in m for m in messages)
        assert [c for c in sink.calls if c[0] == "merge_catalog_model"]  # still writes (no error)

    async def test_the_same_class_twice_is_not_reported(self, caplog):
        registry = _registry(models=[_Child, _Child])
        with caplog.at_level("WARNING", logger=catalog_mod.log.name):
            await catalog_mod.ensure_catalog_models(registry, _RecordingSink())
        assert not [r for r in caplog.records if "homonym" in r.getMessage().lower()]

    async def test_instance_key_indexes_are_requested_once_even_without_keys(self):
        sink = _RecordingSink()
        registry = _registry(models=[_Child])

        await catalog_mod.ensure_catalog_models(registry, sink)

        assert [c for c in sink.calls if c[0] == "ensure_instance_key_indexes"] == [
            ("ensure_instance_key_indexes", (set(),))
        ]


def _item(path, parent, models, tenant=G, version=None, spec_hash=None):
    return {
        "path": path,
        "name": path.rsplit("/", 1)[-1],
        "parent_path": parent,
        "model_names": models,
        "tenant_id": tenant,
        "theme_version": version,
        "spec_hash": spec_hash,
    }


class TestEnsureThemeStructure:
    async def test_themes_then_subtopics_then_models(self):
        sink = _RecordingSink()
        registry = SimpleNamespace(
            get_neo4j_theme_structure=lambda: [
                _item("a", None, ["M1", "M2"]),
                _item("a/b", "a", ["M3"]),
            ]
        )

        await catalog_mod.ensure_theme_structure(registry, sink)

        assert sink.calls == [
            ("merge_theme", (G, "a", "a")),
            ("merge_theme", (G, "a/b", "b")),
            ("link_subtopic", (G, "a", "a/b")),
            ("link_model_to_theme", (G, "M1", "a")),
            ("link_model_to_theme", (G, "M2", "a")),
            ("link_model_to_theme", (G, "M3", "a/b")),
        ]


class TestMemoizedWrappers:
    @pytest.fixture
    def store(self, monkeypatch):
        sinks: list[_RecordingSink] = []

        class _Annotation:
            @asynccontextmanager
            async def catalog_sink(self):
                sink = _RecordingSink()
                sinks.append(sink)
                yield sink

        monkeypatch.setattr(
            catalog_mod, "get_graph_store", lambda: SimpleNamespace(annotation=_Annotation())
        )
        catalog_mod.reset_catalog_memoization()
        yield sinks
        catalog_mod.reset_catalog_memoization()

    async def test_each_setup_opens_its_own_sink_once_per_process(self, store):
        registry = _registry(models=[_Child])
        registry.get_neo4j_theme_structure = lambda: [_item("a", None, [])]

        for _ in range(3):
            await catalog_mod.ensure_catalog_models_once(registry)
            await catalog_mod.ensure_theme_structure_once(registry)

        assert len(store) == 2
        assert store[0].calls[0][0] == "merge_catalog_model"
        assert store[1].calls == [("merge_theme", (G, "a", "a"))]


# ---------------------------------------------------------------------------
# Tenant, version and traceability
# ---------------------------------------------------------------------------


def _spec_registry(version=2, tenant="acme"):
    """``_Parent`` is global; ``_Child`` belongs to the specification theme ``acme/t``."""
    return _registry(_Child=(tenant, "acme/t", version, "hash"))


def _calls(sink, name):
    return [c for c in sink.calls if c[0] == name]


class TestCatalogTenants:
    async def test_a_class_of_a_spec_theme_is_written_under_its_tenant_with_the_trace(self):
        sink = _RecordingSink()

        await catalog_mod.ensure_catalog_models(_spec_registry(), sink)

        trace = {"theme_path": "acme/t", "theme_version": 2, "spec_hash": "hash"}
        [child] = [c for c in _calls(sink, "merge_catalog_model") if c[1][1] == "_Child"]
        assert child[1][0] == "acme" and child[2] == trace
        [parent] = [c for c in _calls(sink, "merge_catalog_model") if c[1][1] == "_Parent"]
        assert parent[1][0] == G and len(parent) == 2  # global: no theme_* arguments
        [field] = _calls(sink, "merge_model_field")[-1:]
        assert field[1][:2] == ("acme", "_Child") and field[2] == trace

    async def test_the_aggregate_edge_carries_each_ends_tenant(self):
        sink = _RecordingSink()

        await catalog_mod.ensure_catalog_models(_spec_registry(), sink)

        assert (
            "merge_aggregates",
            (G, "_Parent", "acme", "_Child", "child", False, False),
        ) in sink.calls

    async def test_entity_labels_and_set_metadata_go_under_the_tenant_of_their_model(self):
        sink = _RecordingSink()

        await catalog_mod.ensure_catalog_models(_spec_registry(), sink)

        assert ("link_produces_entity", ("acme", "_Child", "label", "Label")) in sink.calls
        assert ("set_field_metadata", ("acme", "_Child", "label", False, "Label")) in sink.calls

    async def test_a_lower_version_than_the_stored_one_is_not_written(self, caplog):
        sink = _RecordingSink(stored_versions={("acme", "acme/t"): 5})

        with caplog.at_level("INFO"):
            await catalog_mod.ensure_catalog_models(_spec_registry(version=2), sink)

        assert all(c[1][1] != "_Child" for c in _calls(sink, "merge_catalog_model"))
        assert not _calls(sink, "deactivate_missing")
        assert "version 5" in caplog.text and "version 2" in caplog.text

    async def test_an_equal_or_higher_version_is_written(self):
        sink = _RecordingSink(stored_versions={("acme", "acme/t"): 2})

        await catalog_mod.ensure_catalog_models(_spec_registry(version=2), sink)

        assert any(c[1][1] == "_Child" for c in _calls(sink, "merge_catalog_model"))

    async def test_a_theme_without_version_always_writes_and_reads_no_version(self):
        sink = _RecordingSink(stored_versions={("acme", "acme/t"): 9})

        await catalog_mod.ensure_catalog_models(_spec_registry(version=None), sink)

        assert not _calls(sink, "read_theme_version")
        assert any(c[1][1] == "_Child" for c in _calls(sink, "merge_catalog_model"))

    async def test_deactivates_what_the_offered_spec_theme_dropped(self):
        sink = _RecordingSink()
        registry = _spec_registry()
        registry._themes["acme/t"].models = [_Child]  # offered: it is in the registry themes

        await catalog_mod.ensure_catalog_models(registry, sink)

        [call] = _calls(sink, "deactivate_missing")
        assert call[1] == ("acme", "acme/t", {"_Child"}, {("_Child", "label")})

    async def test_a_theme_only_loaded_for_resolution_is_not_deactivated(self):
        sink = _RecordingSink()
        registry = _spec_registry()
        # acme/t resolves the class (theme_for_class) but is not among the offered themes
        registry._themes.pop("acme/t")

        await catalog_mod.ensure_catalog_models(registry, sink)

        assert not _calls(sink, "deactivate_missing")

    async def test_global_catalog_never_deactivates(self):
        sink = _RecordingSink()

        await catalog_mod.ensure_catalog_models(_registry(), sink)

        assert not _calls(sink, "deactivate_missing")


class TestThemeStructureTenants:
    async def test_spec_theme_records_version_and_hash(self):
        sink = _RecordingSink()
        registry = SimpleNamespace(
            get_neo4j_theme_structure=lambda: [_item("acme/t", None, ["M"], "acme", 3, "h")]
        )

        await catalog_mod.ensure_theme_structure(registry, sink)

        assert sink.calls[0] == ("read_theme_version", ("acme", "acme/t"))
        assert (
            "merge_theme",
            ("acme", "acme/t", "t"),
            {"theme_version": 3, "spec_hash": "h"},
        ) in sink.calls
        assert ("link_model_to_theme", ("acme", "M", "acme/t")) in sink.calls

    async def test_stale_version_is_skipped(self):
        sink = _RecordingSink(stored_versions={("acme", "acme/t"): 4})
        registry = SimpleNamespace(
            get_neo4j_theme_structure=lambda: [_item("acme/t", None, ["M"], "acme", 3, "h")]
        )

        await catalog_mod.ensure_theme_structure(registry, sink)

        assert sink.calls == [("read_theme_version", ("acme", "acme/t"))]

    async def test_no_subtopic_between_a_tenant_theme_and_a_global_parent(self):
        sink = _RecordingSink()
        registry = SimpleNamespace(
            get_neo4j_theme_structure=lambda: [
                _item("a", None, []),
                _item("a/b", "a", [], "acme"),
            ]
        )

        await catalog_mod.ensure_theme_structure(registry, sink)

        assert not _calls(sink, "link_subtopic")
