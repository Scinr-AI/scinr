"""Field functions of the generic catalog: key, slug, enum, unique, first, number min/max."""

from typing import Any

import pytest

from scinr.newton.spec import build_theme_from_spec
from scinr.newton.spec.build import _clear_spec_cache
from scinr.newton.spec.models import PostStep
from scinr.newton.spec.post import check_post_steps
from scinr.newton.spec.types import parse_type


@pytest.fixture(autouse=True)
def _cache():
    _clear_spec_cache()
    yield
    _clear_spec_cache()


def build(**posts: list[dict]) -> type:
    """A ``Product`` whose fields carry the given ``post`` chains (by field name)."""

    def field(type_: str, name: str) -> dict:
        document: dict[str, Any] = {"type": type_, "default": None, "description": name}
        if name in posts:
            document["post"] = posts[name]
        return document

    spec = {
        "spec_version": 1,
        "theme": {"path": "products", "description": "Products"},
        "enums": {"Status": ["active", "withdrawn", "other"]},
        "models": {
            "Product": {
                "base": "strict",
                "doc": "A product.",
                "fields": {
                    "name": field("str | None", "name"),
                    "product_key": field("str | None", "product_key"),
                    "aliases": field("list[str] | None", "aliases"),
                    "status": field("Status | None", "status"),
                    "weight": field("float | None", "weight"),
                },
            }
        },
        "selectable": ["Product"],
    }
    return build_theme_from_spec(spec, namespace="t").models[0]


def test_key():
    model = build(product_key=[{"fn": "key"}])
    assert model(product_key="  Café  Bayer-AG ").product_key == "cafe bayer ag"
    assert model(product_key="N/A").product_key is None
    again = model(product_key=model(product_key="  Café  Bayer-AG ").product_key)
    assert again.product_key == "cafe bayer ag"  # idempotent


def test_key_with_underscore_spaces():
    model = build(product_key=[{"fn": "key", "args": {"spaces": "underscore"}}])
    assert model(product_key="  Café  Bayer-AG ").product_key == "cafe_bayer_ag"
    assert model(product_key="cafe_bayer_ag").product_key == "cafe_bayer_ag"


def test_key_keeping_case_and_punctuation():
    steps = [{"fn": "key", "args": {"case": "keep", "punctuation": "keep", "accents": "keep"}}]
    model = build(product_key=steps)
    assert model(product_key="  hp:0000790  Éa ").product_key == "hp:0000790 Éa"


def test_slug():
    model = build(product_key=[{"fn": "slug"}])
    assert model(product_key="Bayer AG (DE)").product_key == "bayer-ag-de"
    assert model(product_key="bayer-ag-de").product_key == "bayer-ag-de"
    assert model(product_key="Ünï Çode").product_key == "uni-code"
    assert model(product_key="!!!").product_key is None


def test_slug_separator():
    model = build(product_key=[{"fn": "slug", "args": {"separator": "_"}}])
    assert model(product_key="Bayer AG (DE)").product_key == "bayer_ag_de"


def test_enum():
    model = build(status=[{"fn": "enum"}])
    assert model(status="WITHDRAWN ").status == "withdrawn"
    assert model(status="with-drawn").status == "withdrawn"
    assert model(status="withdrawn").status == "withdrawn"


def test_enum_unknown_text_is_left_for_the_type_to_reject():
    model = build(status=[{"fn": "enum"}])
    with pytest.raises(ValueError, match="status"):
        model(status="gone")


def test_enum_other_fallback_and_unknown_to_none():
    other = build(status=[{"fn": "enum", "args": {"other_fallback": True}}])
    assert other(status="gone").status == "other"
    none = build(status=[{"fn": "enum", "args": {"unknown_to_none": True}}])
    assert none(status="gone").status is None


def test_enum_needs_an_enum_field():
    problems = check_post_steps([PostStep(fn="enum")], parse_type("str | None"))
    assert [code for _, code, _ in problems] == ["invalid_post_args"]


def test_unique():
    model = build(aliases=[{"fn": "unique"}])
    assert model(aliases=["a", "b", "a"]).aliases == ["a", "b"]
    assert model(aliases=["a", "", None, "b"]).aliases == ["a", "b"]
    assert model(aliases=["a", "b"]).aliases == ["a", "b"]


def test_unique_after_item_functions():
    model = build(
        aliases=[{"fn": "trim"}, {"fn": "case", "args": {"to": "lower"}}, {"fn": "unique"}]
    )
    assert model(aliases=[" A", "a ", "B"]).aliases == ["a", "b"]


def test_first_takes_a_list_into_one_value():
    model = build(name=[{"fn": "first"}])
    assert model(name=[None, "", "x"]).name == "x"
    assert model(name=["x", "y"]).name == "x"
    assert model(name="x").name == "x"
    assert model(name=[None]).name is None


def test_first_needs_a_single_value_field():
    problems = check_post_steps([PostStep(fn="first")], parse_type("list[str] | None"))
    assert [code for _, code, _ in problems] == ["post_type_mismatch"]


def test_number_min_max():
    model = build(weight=[{"fn": "number", "args": {"min": 0, "max": 100}}])
    assert model(weight="12,5".replace(",", ".")).weight == 12.5
    assert model(weight="-3").weight is None
    assert model(weight="500").weight is None
    assert model(weight="100").weight == 100.0
