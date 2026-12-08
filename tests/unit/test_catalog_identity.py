"""Catalog identity with tenant: uniform keys, old-format reads, reserved values, guards."""

from __future__ import annotations

import json

import pytest

from scinr.newton.graph import identity
from scinr.newton.navigation import _browse, _labels
from scinr.newton.utils.scope import ScopeError, make_scope
from scinr.newton.utils.tenancy import GLOBAL_CATALOG_TENANT, tenant_key

#: ``(label, value fields)``: the key fields that follow ``tenant_id``.
CATALOG = {
    "CatalogModel": {"name": "Product"},
    "ModelField": {"name": "dose", "model": "Product"},
    "EntityLabel": {"label": "Lot"},
    "Theme": {"path": "pharma/quality"},
}


def test_the_sentinel_is_one_constant_exported_from_identity() -> None:
    assert GLOBAL_CATALOG_TENANT == "__global__"
    assert identity.GLOBAL_CATALOG_TENANT is GLOBAL_CATALOG_TENANT


@pytest.mark.parametrize("label", sorted(CATALOG))
def test_catalog_identity_starts_with_the_tenant(label: str) -> None:
    fields = identity.CATALOG_KEY_FIELDS[label]
    assert fields[0] == "tenant_id"
    assert identity.node_identity([label]) == (label, fields)


@pytest.mark.parametrize("tenant", ["__global__", "acme", "org with \"quotes\" é"])
@pytest.mark.parametrize("label", sorted(CATALOG))
def test_round_trip(label: str, tenant: str) -> None:
    props = {"tenant_id": tenant, **CATALOG[label]}
    key = identity.encode_key(label, props)
    assert json.loads(key) == [tenant, *CATALOG[label].values()]
    assert identity.decode_key(label, key) == props


def test_keys_are_compact_json_with_the_tenant_first() -> None:
    assert identity.encode_key("CatalogModel", {"tenant_id": "__global__", "name": "Product"}) == (
        '["__global__","Product"]'
    )
    assert identity.encode_key("ModelField", {"tenant_id": "acme", "name": "f", "model": "M"}) == (
        '["acme","f","M"]'
    )


@pytest.mark.parametrize("label", sorted(CATALOG))
@pytest.mark.parametrize("missing", [{}, {"tenant_id": None}])
def test_a_node_without_tenant_is_read_as_global(label: str, missing: dict) -> None:
    assert identity.encode_key(label, {**missing, **CATALOG[label]}) == identity.encode_key(
        label, {"tenant_id": "__global__", **CATALOG[label]}
    )


def test_other_key_fields_stay_required() -> None:
    with pytest.raises(KeyError):
        identity.encode_key("ModelField", {"tenant_id": "acme", "name": "f"})


@pytest.mark.parametrize(
    ("label", "old", "expected"),
    [
        ("CatalogModel", "Product", {"name": "Product"}),
        ("EntityLabel", "Lot", {"label": "Lot"}),
        ("Theme", "pharma/quality", {"path": "pharma/quality"}),
        ("ModelField", '["dose","Product"]', {"name": "dose", "model": "Product"}),
    ],
)
def test_old_keys_decode_as_global(label: str, old: str, expected: dict) -> None:
    assert identity.decode_key(label, old) == {"tenant_id": "__global__", **expected}


@pytest.mark.parametrize(
    ("label", "key"),
    [
        ("CatalogModel", '["a"]'),
        ("CatalogModel", '["a","b","c"]'),
        ("CatalogModel", "[not json"),
        ("CatalogModel", '["","Product"]'),
        ("ModelField", '["a"]'),
        ("ModelField", '["a","b","c","d"]'),
        ("ModelField", "nope"),
    ],
)
def test_malformed_catalog_keys_raise(label: str, key: str) -> None:
    with pytest.raises(ValueError):
        identity.decode_key(label, key)


def test_the_new_format_wins_over_an_old_two_element_list() -> None:
    # An old global Theme named '["a","b"]' reads as tenant "a", path "b": the new format wins.
    assert identity.decode_key("Theme", '["a","b"]') == {"tenant_id": "a", "path": "b"}


def test_non_catalog_keys_are_unchanged() -> None:
    assert identity.decode_key("InfoUnit", "u1") == {"uid": "u1"}
    assert identity.decode_key("Document", '["acme","a.pdf",2]') == {
        "tenant_id": "acme",
        "path": "a.pdf",
        "version": 2,
    }


@pytest.mark.parametrize("label", sorted(CATALOG))
def test_ident_key_takes_a_missing_tenant_as_global(label: str) -> None:
    assert _browse.ident_key(label, CATALOG[label]) == identity.encode_key(
        label, {"tenant_id": "__global__", **CATALOG[label]}
    )
    assert _browse.ident_key(label, {"tenant_id": "acme", **CATALOG[label]}) == (
        identity.encode_key(label, {"tenant_id": "acme", **CATALOG[label]})
    )


def test_ident_key_still_needs_the_other_fields() -> None:
    assert _browse.ident_key("ModelField", {"name": "f"}) is None


def test_node_ref_accepts_old_and_new_keys() -> None:
    assert _browse.node_ref("CatalogModel", "Product") == (
        "CatalogModel",
        {"tenant_id": "__global__", "name": "Product"},
    )
    assert _browse.node_ref("CatalogModel", '["acme","Product"]') == (
        "CatalogModel",
        {"tenant_id": "acme", "name": "Product"},
    )
    assert _browse.node_ref("CatalogModel", '["a"]') is None


def test_labels_use_the_first_field_after_the_tenant_as_key() -> None:
    assert {label: _labels.resolve_label(label).key for label in CATALOG} == {
        "CatalogModel": "name",
        "ModelField": "name",
        "EntityLabel": "label",
        "Theme": "path",
    }


@pytest.mark.parametrize("tenant", ["__global__", "acme", "x"])
def test_require_catalog_tenant_accepts_global_and_tenants(tenant: str) -> None:
    assert identity.require_catalog_tenant(tenant) == tenant


@pytest.mark.parametrize("tenant", [None, "", "__public__", 3])
def test_require_catalog_tenant_rejects_the_rest(tenant: object) -> None:
    with pytest.raises(ValueError):
        identity.require_catalog_tenant(tenant)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("label", "value"),
    [("CatalogModel", "[x"), ("EntityLabel", "[\"a\",\"b\"]"), ("Theme", "[")],
)
def test_require_catalog_value_rejects_a_leading_bracket(label: str, value: str) -> None:
    with pytest.raises(ValueError):
        identity.require_catalog_value(label, value)


def test_require_catalog_value_accepts_names_and_other_fields() -> None:
    identity.require_catalog_value("CatalogModel", "Product")
    identity.require_catalog_value("Theme", "a/b")
    identity.require_catalog_value("ModelField", "[ok")  # fields are not subject to the rule


def test_the_sentinel_is_not_a_data_tenant_nor_a_scope() -> None:
    with pytest.raises(ValueError):
        tenant_key("__global__")
    with pytest.raises(ScopeError):
        make_scope("__global__")
