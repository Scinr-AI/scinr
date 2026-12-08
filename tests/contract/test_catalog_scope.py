"""
tests/contract/test_catalog_scope.py -- What a navigator reads of a catalog with tenants.

Written through the real sink and read through ``graph_navigator()``, so every backend answers
the same way: two tenants with a spec model of the same name do not see each other, both see the
global catalog, no tenant filter shows everything, the models a newer theme version dropped are
hidden unless asked for, and (with a tenant filter) the tenant's model hides the global one with
the same name.
"""

from __future__ import annotations

import pytest

from scinr.newton.navigation import graph_navigator
from tests.golden._scenarios import TENANT_A, TENANT_B

GLOBAL = "__global__"


async def write(store, tenant: str, name: str, *, theme: str | None = None, version: int = 1):
    kwargs = {}
    if theme is not None:
        kwargs = {"theme_path": theme, "theme_version": version, "spec_hash": f"h{version}"}
    async with store.annotation.catalog_sink() as sink:
        await sink.merge_catalog_model(tenant, name, f"{tenant} {name}", True, **kwargs)
        await sink.merge_model_field(tenant, name, "code", "str", "", True, **kwargs)


def pairs(models) -> list[tuple[str, str]]:
    return [(m.tenant_id, m.name) for m in models]


@pytest.fixture
async def catalog(graph_store):
    """Global ``Shared`` and ``Product``; ``Product`` of A and B; ``OnlyA`` of A."""
    await write(graph_store, GLOBAL, "Shared")
    await write(graph_store, GLOBAL, "Product")
    await write(graph_store, TENANT_A, "Product", theme="a/t")
    await write(graph_store, TENANT_B, "Product", theme="b/t")
    await write(graph_store, TENANT_A, "OnlyA", theme="a/t")
    return graph_store


async def test_a_tenant_sees_the_global_catalog_and_its_own(catalog) -> None:
    async with graph_navigator() as nav:
        a = pairs(await nav.list_catalog_models(tenant_id=TENANT_A))
        b = pairs(await nav.list_catalog_models(tenant_id=TENANT_B))

    assert a == [(TENANT_A, "OnlyA"), (TENANT_A, "Product"), (GLOBAL, "Shared")]
    assert b == [(TENANT_B, "Product"), (GLOBAL, "Shared")]


async def test_the_tenants_model_hides_the_global_one_with_its_name(catalog) -> None:
    async with graph_navigator() as nav:
        products = [
            m for m in await nav.list_catalog_models(tenant_id=TENANT_A) if m.name == "Product"
        ]

    assert [(m.tenant_id, m.description) for m in products] == [(TENANT_A, f"{TENANT_A} Product")]


async def test_public_scope_reads_only_the_global_catalog(catalog) -> None:
    async with graph_navigator() as nav:
        models = pairs(await nav.list_catalog_models(tenant_id="__public__"))

    assert models == [(GLOBAL, "Product"), (GLOBAL, "Shared")]


async def test_no_tenant_filter_shows_everything_without_hiding(catalog) -> None:
    async with graph_navigator() as nav:
        models = pairs(await nav.list_catalog_models())

    assert sorted(models) == sorted(
        [
            (GLOBAL, "Product"),
            (GLOBAL, "Shared"),
            (TENANT_A, "OnlyA"),
            (TENANT_A, "Product"),
            (TENANT_B, "Product"),
        ]
    )


async def test_fields_and_graph_follow_the_scope(catalog) -> None:
    async with graph_navigator() as nav:
        [product] = [
            m
            for m in await nav.list_catalog_models(include_fields=True, tenant_id=TENANT_A)
            if m.name == "Product"
        ]
        graph = await nav.get_catalog_graph(tenant_id=TENANT_B)

    assert [f.name for f in product.fields] == ["code"]
    assert product.fields[0].tenant_id == TENANT_A
    assert sorted(m.name for m in graph.models) == ["Product", "Shared"]


async def test_the_themes_of_other_tenants_are_not_listed(catalog) -> None:
    async with graph_navigator() as nav:
        async with catalog.annotation.catalog_sink() as sink:
            await sink.merge_theme(TENANT_A, "a/t", "t", theme_version=1, spec_hash="h1")
            await sink.merge_theme(TENANT_B, "b/t", "t", theme_version=1, spec_hash="h1")
        a = [(t.tenant_id, t.path) for t in await nav.list_themes(tenant_id=TENANT_A)]
        everyone = [(t.tenant_id, t.path) for t in await nav.list_themes()]

    assert a == [(TENANT_A, "a/t")]
    assert sorted(everyone) == [(TENANT_A, "a/t"), (TENANT_B, "b/t")]


async def test_a_dropped_model_is_hidden_unless_asked_for(catalog) -> None:
    async with catalog.annotation.catalog_sink() as sink:
        await sink.deactivate_missing(TENANT_A, "a/t", {"Product"}, {("Product", "code")})

    async with graph_navigator() as nav:
        shown = pairs(await nav.list_catalog_models(tenant_id=TENANT_A))
        everything = await nav.list_catalog_models(tenant_id=TENANT_A, include_inactive=True)

    assert (TENANT_A, "OnlyA") not in shown
    only_a = [m for m in everything if m.name == "OnlyA"]
    assert [(m.tenant_id, m.active) for m in only_a] == [(TENANT_A, False)]


async def test_an_inactive_tenant_model_does_not_hide_the_global_one(catalog) -> None:
    async with catalog.annotation.catalog_sink() as sink:
        await sink.deactivate_missing(TENANT_A, "a/t", set(), set())

    async with graph_navigator() as nav:
        shown = pairs(await nav.list_catalog_models(tenant_id=TENANT_A))
        with_inactive = pairs(
            await nav.list_catalog_models(tenant_id=TENANT_A, include_inactive=True)
        )

    assert shown == [(GLOBAL, "Product"), (GLOBAL, "Shared")]
    assert (GLOBAL, "Product") not in with_inactive and (TENANT_A, "Product") in with_inactive


async def test_the_graph_leaves_out_the_relationships_of_hidden_models(graph_store) -> None:
    await write(graph_store, GLOBAL, "Base")
    await write(graph_store, TENANT_A, "Mine", theme="a/t")
    await write(graph_store, TENANT_A, "Gone", theme="a/t")
    async with graph_store.annotation.catalog_sink() as sink:
        await sink.merge_aggregates(TENANT_A, "Mine", GLOBAL, "Base", "base", False, True)
        await sink.merge_aggregates(TENANT_A, "Gone", GLOBAL, "Base", "base", False, True)
        await sink.deactivate_missing(TENANT_A, "a/t", {"Mine"}, {("Mine", "code")})

    async with graph_navigator() as nav:
        graph = await nav.get_catalog_graph(tenant_id=TENANT_A)
        full = await nav.get_catalog_graph(tenant_id=TENANT_A, include_inactive=True)

    assert [(r.source, r.target) for r in graph.relationships] == [("Mine", "Base")]
    assert len(full.relationships) == 2


async def test_get_model_properties_declares_the_fields_of_the_tenants_model(graph_store) -> None:
    await write(graph_store, GLOBAL, "Product")
    async with graph_store.annotation.catalog_sink() as sink:
        await sink.merge_catalog_model(TENANT_A, "Product", "d", True)
        await sink.merge_model_field(TENANT_A, "Product", "extra", "str", "", True)

    async with graph_navigator() as nav:
        mine = await nav.get_model_properties("Product", tenant_id=TENANT_A)
        theirs = await nav.get_model_properties("Product", tenant_id=TENANT_B)

    assert mine["declared"] == ["extra"]
    assert theirs["declared"] == ["code"]
