"""
tests/contract/test_catalog_tenant.py -- the catalog with tenant, versions and traceability.

Every backend of ``GraphStore`` must write the catalog by ``(tenant_id, ...)``: a tenant's
model next to a global one with the same name, a version that only goes forward, the
models a theme dropped marked inactive, and the guard that keeps a catalog node of one
tenant away from the data of another. The sink is driven directly (it is the contract); the
dump is the observation.
"""

from __future__ import annotations

import pytest

from scinr.newton.exceptions import GraphConstraintError
from tests.golden._scenarios import TENANT_A, TENANT_B

from ._helpers import labels, rels, twice

GLOBAL = "__global__"


def models(graph: dict, name: str) -> dict[str, dict]:
    """The CatalogModel nodes called *name*, by tenant."""
    return {
        n["props"]["tenant_id"]: n["props"]
        for n in labels(graph, "CatalogModel")
        if n["props"]["name"] == name
    }


async def write_model(store, tenant: str, name: str = "Product", *, theme=None, version=None):
    kwargs = {}
    if theme is not None:
        kwargs = {"theme_path": theme, "theme_version": version, "spec_hash": f"h{version}"}
    async with store.annotation.catalog_sink() as sink:
        await sink.merge_catalog_model(tenant, name, "d", True, **kwargs)
        await sink.merge_model_field(tenant, name, "code", "str", "", True, **kwargs)


class TestTenantNodes:
    async def test_a_tenant_model_lives_next_to_the_global_one_with_the_same_name(
        self, graph_store, dump
    ):
        await twice(dump, lambda: write_model(graph_store, GLOBAL))
        await write_model(graph_store, TENANT_A)

        graph = dump()

        found = models(graph, "Product")
        assert set(found) == {GLOBAL, TENANT_A}
        fields = [n["props"] for n in labels(graph, "ModelField")]
        assert {f["tenant_id"] for f in fields} == {GLOBAL, TENANT_A}

    async def test_two_tenants_do_not_share_the_node(self, graph_store, dump):
        await write_model(graph_store, TENANT_A)
        await write_model(graph_store, TENANT_B)

        assert set(models(dump(), "Product")) == {TENANT_A, TENANT_B}

    async def test_the_global_catalog_carries_no_theme_columns(self, graph_store, dump):
        await write_model(graph_store, GLOBAL)

        props = models(dump(), "Product")[GLOBAL]
        assert props.get("theme_path") is None and props.get("active") is None

    async def test_a_spec_theme_model_records_theme_version_hash_and_active(
        self, graph_store, dump
    ):
        await write_model(graph_store, TENANT_A, theme="acme/t", version=2)

        props = models(dump(), "Product")[TENANT_A]
        assert props["theme_path"] == "acme/t"
        assert props["theme_version"] == 2 and props["spec_hash"] == "h2"
        assert props["active"] is True

    async def test_a_field_of_a_new_version_follows_its_type(self, graph_store, dump):
        async with graph_store.annotation.catalog_sink() as sink:
            kwargs = {"theme_path": "acme/t", "theme_version": 1, "spec_hash": "h1"}
            await sink.merge_catalog_model(TENANT_A, "Product", "d", True, **kwargs)
            await sink.merge_model_field(TENANT_A, "Product", "n", "int", "", True, **kwargs)
            kwargs = {"theme_path": "acme/t", "theme_version": 2, "spec_hash": "h2"}
            await sink.merge_model_field(TENANT_A, "Product", "n", "float", "", True, **kwargs)

        [field] = [n["props"] for n in labels(dump(), "ModelField")]
        assert field["type"] == "float" and field["theme_version"] == 2


class TestEdges:
    async def test_a_tenant_aggregates_a_global_model(self, graph_store, dump):
        await write_model(graph_store, GLOBAL, "Base")
        await write_model(graph_store, TENANT_A, "Mine")
        async with graph_store.annotation.catalog_sink() as sink:
            await sink.merge_aggregates(TENANT_A, "Mine", GLOBAL, "Base", "base", False, True)

        assert len(rels(dump(), "AGGREGATES")) == 1

    async def test_two_tenants_cannot_be_linked(self, graph_store, dump):
        await write_model(graph_store, TENANT_A, "A")
        await write_model(graph_store, TENANT_B, "B")
        async with graph_store.annotation.catalog_sink() as sink:
            with pytest.raises(GraphConstraintError):
                await sink.merge_aggregates(TENANT_A, "A", TENANT_B, "B", "b", False, True)

        assert rels(dump(), "AGGREGATES") == []

    async def test_a_global_model_cannot_point_at_a_tenant_model(self, graph_store, dump):
        await write_model(graph_store, GLOBAL, "G")
        await write_model(graph_store, TENANT_A, "A")
        async with graph_store.annotation.catalog_sink() as sink:
            with pytest.raises(GraphConstraintError):
                await sink.merge_aggregates(GLOBAL, "G", TENANT_A, "A", "a", False, True)

        assert rels(dump(), "AGGREGATES") == []

    async def test_entity_labels_are_per_tenant(self, graph_store, dump):
        await write_model(graph_store, GLOBAL)
        await write_model(graph_store, TENANT_A)
        async with graph_store.annotation.catalog_sink() as sink:
            await sink.link_produces_entity(GLOBAL, "Product", "code", "Code")
            await sink.link_produces_entity(TENANT_A, "Product", "code", "Code")

        tenants = {n["props"]["tenant_id"] for n in labels(dump(), "EntityLabel")}
        assert tenants == {GLOBAL, TENANT_A}


class TestVersions:
    async def test_read_theme_version(self, graph_store):
        async with graph_store.annotation.catalog_sink() as sink:
            assert await sink.read_theme_version(TENANT_A, "acme/t") is None
            await sink.merge_theme(TENANT_A, "acme/t", "t", theme_version=3, spec_hash="h")
            assert await sink.read_theme_version(TENANT_A, "acme/t") == 3
            assert await sink.read_theme_version(TENANT_B, "acme/t") is None

    async def test_deactivate_missing_marks_what_the_theme_dropped(self, graph_store, dump):
        await write_model(graph_store, TENANT_A, "Kept", theme="acme/t", version=1)
        await write_model(graph_store, TENANT_A, "Dropped", theme="acme/t", version=1)
        await write_model(graph_store, TENANT_A, "Other", theme="acme/other", version=1)
        await write_model(graph_store, GLOBAL, "Dropped")
        async with graph_store.annotation.catalog_sink() as sink:
            await sink.deactivate_missing(TENANT_A, "acme/t", {"Kept"}, {("Kept", "code")})

        graph = dump()
        assert models(graph, "Kept")[TENANT_A]["active"] is True
        assert models(graph, "Dropped")[TENANT_A]["active"] is False
        assert models(graph, "Other")[TENANT_A]["active"] is True
        assert models(graph, "Dropped")[GLOBAL].get("active") is None
        inactive = [
            n["props"]["model"]
            for n in labels(graph, "ModelField")
            if n["props"].get("active") is False
        ]
        assert inactive == ["Dropped"]

    async def test_a_rewritten_model_is_active_again(self, graph_store, dump):
        await write_model(graph_store, TENANT_A, "Back", theme="acme/t", version=1)
        async with graph_store.annotation.catalog_sink() as sink:
            await sink.deactivate_missing(TENANT_A, "acme/t", set(), set())
        assert models(dump(), "Back")[TENANT_A]["active"] is False

        await write_model(graph_store, TENANT_A, "Back", theme="acme/t", version=2)

        assert models(dump(), "Back")[TENANT_A]["active"] is True


class TestGuard:
    @pytest.mark.parametrize("tenant", ["__public__", ""])
    async def test_an_invalid_tenant_writes_nothing(self, graph_store, dump, tenant):
        async with graph_store.annotation.catalog_sink() as sink:
            with pytest.raises(GraphConstraintError):
                await sink.merge_catalog_model(tenant, "Product", "d", True)

        assert labels(dump(), "CatalogModel") == []

    async def test_a_catalog_value_that_looks_like_a_key_is_refused(self, graph_store, dump):
        async with graph_store.annotation.catalog_sink() as sink:
            with pytest.raises(GraphConstraintError):
                await sink.merge_catalog_model(TENANT_A, "[Product]", "d", True)

        assert labels(dump(), "CatalogModel") == []
