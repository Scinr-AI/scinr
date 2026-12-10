"""Record steps (``model.post``): derive, clear_values, split_fields, slug_fields."""

import copy
import logging
from typing import Any

import pytest
from pydantic import BaseModel

from scinr.newton.spec import (
    build_theme_from_spec,
    compare_model_behaviour,
    export_theme_spec,
    load_theme_spec,
    post_record_validator,
    record_steps_of,
    render_theme_python,
    spec_hash,
    trace_post_changes,
    translate_python_theme,
    validate_theme_spec,
)
from scinr.newton.spec.build import _clear_spec_cache


@pytest.fixture(autouse=True)
def _cache():
    _clear_spec_cache()
    yield
    _clear_spec_cache()


DERIVE_KEY = {
    "fn": "derive",
    "args": {"target": "product_key", "from": ["name"], "steps": [{"fn": "key"}]},
}


def spec_with(
    post: list[dict] | None, field_post: dict[str, list[dict]] | None = None, base: str = "plain"
) -> dict:
    def field(type_: str, name: str) -> dict:
        document: dict[str, Any] = {"type": type_, "default": None, "description": name}
        if field_post and name in field_post:
            document["post"] = field_post[name]
        return document

    model: dict[str, Any] = {
        "base": base,
        "doc": "A product.",
        "fields": {
            "name": field("str | None", "name"),
            "product_key": field("str | None", "product_key"),
            "aliases": field("list[str] | None", "aliases"),
            "weight": field("float | None", "weight"),
            "status": field("Status | None", "status"),
        },
    }
    if post is not None:
        model["post"] = post
    return {
        "spec_version": 1,
        "theme": {"path": "products", "description": "Products"},
        "enums": {"Status": ["active", "withdrawn"]},
        "models": {"Product": model},
        "selectable": ["Product"],
    }


def build(post: list[dict] | None, **kwargs: Any) -> type[BaseModel]:
    return build_theme_from_spec(spec_with(post, **kwargs), namespace="t").models[0]


def codes(spec: dict) -> list[str]:
    return [i.code for i in validate_theme_spec(spec) if i.severity == "error"]


# 1
def test_record_post_roundtrip():
    product = build([DERIVE_KEY])
    assert product.model_validate({"name": "Café Bayer"}).product_key == "cafe bayer"
    kept = product.model_validate({"name": "Café Bayer", "product_key": "given"})
    assert kept.product_key == "given"  # when="empty": a held key is never overwritten
    again = product.model_validate({"name": "Café Bayer"})
    assert product.model_validate(again.model_dump()).product_key == "cafe bayer"  # idempotent


# 2
def test_record_post_hash_unchanged_without_post():
    without = load_theme_spec(spec_with(None))
    null = load_theme_spec(spec_with(None))
    assert spec_hash(without) == spec_hash(null)
    assert "post" not in without.models["Product"].model_fields_set
    assert spec_hash(load_theme_spec(spec_with([DERIVE_KEY]))) != spec_hash(without)


# 3
def test_record_function_in_field_post_is_error():
    spec = spec_with(None, {"name": [DERIVE_KEY]})
    assert "post_wrong_level" in codes(spec)


def test_value_function_in_model_post_is_error():
    assert "post_wrong_level" in codes(spec_with([{"fn": "trim"}]))
    assert "post_wrong_level" in codes(
        spec_with([{"fn": "clear_if_empty", "args": {"fields": ["name"]}}])
    )


# 4
def test_derive_unknown_field():
    target = {"fn": "derive", "args": {"target": "nope", "from": ["name"]}}
    source = {"fn": "derive", "args": {"target": "product_key", "from": ["nope"]}}
    assert codes(spec_with([target])) == ["invalid_post_args"]
    assert codes(spec_with([source])) == ["invalid_post_args"]


def test_derive_sees_inherited_fields():
    spec = spec_with(None)
    spec["models"]["Child"] = {
        "extends": "Product",
        "fields": {},
        "post": [DERIVE_KEY],
    }
    assert codes(spec) == []


# 5
def test_derive_twice_same_target():
    always = {"fn": "derive", "args": {"target": "product_key", "from": ["name"], "when": "always"}}
    assert codes(spec_with([always, always])) == ["invalid_post_args"]
    # two derives with when="empty" are a fallback chain and are valid
    fallback = {"fn": "derive", "args": {"target": "product_key", "from": ["aliases"]}}
    assert codes(spec_with([DERIVE_KEY, fallback])) == []


def test_derive_fallback_chain_takes_the_first_filled_source():
    fallback = {"fn": "derive", "args": {"target": "product_key", "from": ["aliases"]}}
    product = build([DERIVE_KEY, fallback])
    assert product.model_validate({"aliases": ["x"]}).product_key == "x"
    assert product.model_validate({"name": "A B", "aliases": ["x"]}).product_key == "a b"


def test_derive_join_prefix_and_default():
    steps = [
        {
            "fn": "derive",
            "args": {
                "target": "product_key",
                "from": ["name", "status"],
                "join": "|",
                "prefix": "P:",
                "steps": [{"fn": "key"}],
                "default": "unknown",
            },
        }
    ]
    product = build(steps)
    assert (
        product.model_validate({"name": "Café", "status": "active"}).product_key == "P:cafe|active"
    )
    assert product.model_validate({"name": "Café"}).product_key == "unknown"  # a part is missing


def test_derive_skips_placeholders_and_label_key_reads_the_language():
    spec = spec_with(
        [
            {
                "fn": "derive",
                "args": {
                    "target": "product_key",
                    "from": ["name"],
                    "steps": [{"fn": "label_key", "args": {"language_field": "status"}}],
                },
            }
        ]
    )
    spec["enums"] = {}
    spec["models"]["Product"]["fields"]["status"]["type"] = "str | None"
    product = build_theme_from_spec(spec, namespace="t").models[0]
    assert product.model_validate({"name": "Asma", "status": "es"}).product_key == "LBL:es:asma"
    assert product.model_validate({"name": " Asma  X"}).product_key == "LBL:und:asma x"
    assert product.model_validate({"name": "N/A"}).product_key is None


def test_derive_always_overwrites():
    always = {"fn": "derive", "args": {"target": "product_key", "from": ["name"], "when": "always"}}
    product = build([always])
    assert product.model_validate({"name": "A", "product_key": "old"}).product_key == "A"


# 6
def test_clear_values():
    steps = [{"fn": "clear_values", "args": {"fields": "*", "values": ["N/A", "-"]}}]
    product = build(steps)
    obj = product.model_validate({"name": " n/a ", "product_key": "-", "aliases": ["x", "-"]})
    assert (obj.name, obj.product_key, obj.aliases) == (None, None, ["x"])
    assert product.model_validate({"name": "Real"}).name == "Real"


def test_clear_values_only_the_listed_fields_and_case_sensitive():
    steps = [
        {
            "fn": "clear_values",
            "args": {"fields": ["name"], "values": ["N/A"], "ignore_case": False},
        }
    ]
    product = build(steps)
    obj = product.model_validate({"name": "n/a", "product_key": "N/A"})
    assert (obj.name, obj.product_key) == ("n/a", "N/A")
    assert product.model_validate({"name": "N/A"}).name is None


def test_split_fields():
    product = build([{"fn": "split_fields", "args": {"fields": ["aliases"]}}])
    assert product.model_validate({"aliases": "a; b"}).aliases == ["a", "b"]
    assert product.model_validate({"aliases": "a | N/A\nb"}).aliases == ["a", "b"]
    assert product.model_validate({"aliases": ["a; b", "c"]}).aliases == ["a", "b", "c"]
    assert product.model_validate({"aliases": ["a", "b"]}).aliases == ["a", "b"]


def test_slug_fields():
    product = build([{"fn": "slug_fields", "args": {"fields": ["product_key"]}}])
    assert (
        product.model_validate({"product_key": "Asthma Care 2024"}).product_key
        == "asthma-care-2024"
    )
    assert (
        product.model_validate({"product_key": "asthma-care-2024"}).product_key
        == "asthma-care-2024"
    )
    assert product.model_validate({"product_key": None}).product_key is None
    assert product.model_validate({"name": "x"}).product_key is None


def test_slug_fields_and_split_fields_check_the_field_types():
    assert codes(spec_with([{"fn": "split_fields", "args": {"fields": ["name"]}}])) == [
        "post_type_mismatch"
    ]
    assert codes(spec_with([{"fn": "slug_fields", "args": {"fields": ["aliases"]}}])) == [
        "post_type_mismatch"
    ]


# 7
def test_failed_step_is_skipped(caplog):
    failing = {
        "fn": "derive",
        "args": {"target": "weight", "from": ["name"], "steps": [{"fn": "number"}]},
    }
    product = build([failing, DERIVE_KEY])
    with caplog.at_level(logging.WARNING):
        obj = product.model_validate({"name": "Café"})
    assert obj.weight is None  # the failed derive left the record as it was
    assert obj.product_key == "cafe"  # the next step ran
    assert any("record step derive failed" in r.message for r in caplog.records)
    assert "Café" not in caplog.text  # client data never goes in the log


# 8
def test_validate_assignment_profile():
    product = build_theme_from_spec(spec_with([DERIVE_KEY], base="strict"), namespace="t").models[0]
    assert product.model_config.get("validate_assignment") is True
    obj = product.model_validate({"name": "Café"})
    obj.name = "Té Verde"  # strict: validate_assignment=True; must not raise
    assert obj.name == "Té Verde"
    # Under validate_assignment pydantic hands the before-validator a dict of the current
    # fields, so the steps run again; when="empty" keeps the key that was already derived.
    assert obj.product_key == "cafe"


# 9
def test_translate_and_render_record_post():
    spec = load_theme_spec(
        spec_with([DERIVE_KEY, {"fn": "split_fields", "args": {"fields": ["aliases"]}}])
    )
    files = render_theme_python(spec)
    assert "scinr_post_before = post_record_validator(" in files["models.py"]
    assert "post_record_validator" in files["models.py"].split("class Product")[0]
    for name, text in files.items():
        compile(text, name, "exec")
    result = translate_python_theme(files)
    assert result.issues == []
    assert spec_hash(result.spec.model_copy(update={"theme": spec.theme})) == spec_hash(spec)


def test_render_passes_enum_values_to_the_enum_function():
    spec = load_theme_spec(spec_with(None, {"status": [{"fn": "enum"}]}))
    files = render_theme_python(spec)
    assert '"Status": ["active", "withdrawn"]' in files["models.py"]
    result = translate_python_theme(files)
    assert result.issues == []
    assert spec_hash(result.spec.model_copy(update={"theme": spec.theme})) == spec_hash(spec)


# 10
PYTHON_MODELS = """
from __future__ import annotations

from pydantic import BaseModel, Field

from scinr.newton.spec import post_record_validator


class Product(BaseModel):
    \"\"\"A product.\"\"\"

    name: str | None = Field(default=None, description="name")
    product_key: str | None = Field(default=None, description="product_key")

    scinr_post_before = post_record_validator(
        [{"fn": "derive", "args": {"target": "product_key", "from": ["name"], "steps": [{"fn": "key"}]}}]
    )
"""


def test_export_record_post(tmp_path, monkeypatch):
    from scinr.newton import configure
    from scinr.newton.utils.theme_registry import get_theme_registry

    package = tmp_path / "record_pkg" / "products"
    package.mkdir(parents=True)
    (tmp_path / "record_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "models.py").write_text(PYTHON_MODELS, encoding="utf-8")
    (package / "catalog.py").write_text(
        'from .models import Product\n\nTHEME_DESCRIPTION: str = "Products"\n'
        "SELECTABLE_MODELS: list[type] = [Product]\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    configure(neo4j_user="neo4j", neo4j_password="pw", extra_models_paths=[tmp_path])
    node = get_theme_registry()._themes["record_pkg/products"]
    exported = export_theme_spec(node)
    assert [s.model_dump(exclude_unset=True) for s in exported.models["Product"].post or []] == [
        DERIVE_KEY
    ]
    assert record_steps_of(node.models[0]) == [DERIVE_KEY]
    assert node.models[0].model_validate({"name": "Café"}).product_key == "cafe"
    # and it translates back from source to the same specification
    result = translate_python_theme(
        {"catalog.py": (package / "catalog.py").read_text(), "models.py": PYTHON_MODELS}
    )
    assert result.issues == []
    assert result.spec.models["Product"].post[0].model_dump(exclude_unset=True) == DERIVE_KEY


# 11
def test_compare_model_behaviour():
    a = build([DERIVE_KEY])
    _clear_spec_cache()
    b = build_theme_from_spec(spec_with([DERIVE_KEY]), namespace="other").models[0]
    samples = [{"name": "Café Bayer"}, {"name": "x", "product_key": "k"}, {}]
    assert compare_model_behaviour(a, b, samples) == []
    plain = build_theme_from_spec(spec_with(None), namespace="third").models[0]
    assert compare_model_behaviour(a, plain, samples) == [
        "sample 0: product_key: 'cafe bayer' != None"
    ]


def test_compare_model_behaviour_reports_exceptions():
    a = build(None)

    class Strict(BaseModel):
        name: int

    assert compare_model_behaviour(a, Strict, [{"name": "x"}]) == [
        "sample 0: raises nothing != raises ValidationError"
    ]


# 12
def test_dry_run_traces_record_steps():
    product = build([DERIVE_KEY])
    with trace_post_changes() as changes:
        product.model_validate({"name": "Café"})
    assert {
        "model": "Product",
        "field": "product_key",
        "before": None,
        "after": "cafe",
        "error": None,
        "fn": "derive",
    } in [{**c, "model": "Product"} for c in changes]


# inheritance (12.6)
def test_child_runs_the_steps_of_its_parent_and_then_its_own():
    spec = spec_with([{"fn": "split_fields", "args": {"fields": ["aliases"]}}])
    spec["models"]["Child"] = {
        "extends": "Product",
        "fields": {},
        "post": [{"fn": "derive", "args": {"target": "product_key", "from": ["aliases"]}}],
    }
    spec["selectable"] = ["Product", "Child"]
    models = {m.__name__: m for m in build_theme_from_spec(spec, namespace="t").models}
    # the child's derive sees the aliases already split by the parent's step
    assert models["Child"].model_validate({"aliases": "a; b"}).product_key == "a"
    assert models["Product"].model_validate({"aliases": "a; b"}).product_key is None
    assert record_steps_of(models["Child"]) == spec["models"]["Child"]["post"]


def test_child_without_post_inherits_the_parent_steps():
    spec = spec_with([DERIVE_KEY])
    spec["models"]["Child"] = {"extends": "Product", "fields": {}}
    spec["selectable"] = ["Product", "Child"]
    models = {m.__name__: m for m in build_theme_from_spec(spec, namespace="t").models}
    assert models["Child"].model_validate({"name": "Café"}).product_key == "cafe"


def test_input_that_is_not_a_dict_is_left_alone():
    product = build([DERIVE_KEY])
    obj = product.model_validate({"name": "Café"})
    assert product.model_validate(obj) is obj or product.model_validate(obj).name == "Café"


def test_post_record_validator_rejects_unknown_functions():
    from scinr.newton.exceptions import SpecError

    with pytest.raises(SpecError):
        post_record_validator([{"fn": "nope"}])
    with pytest.raises(SpecError):
        post_record_validator([{"fn": "trim"}])


def test_spec_is_not_modified_by_building():
    spec = spec_with([DERIVE_KEY])
    before = copy.deepcopy(spec)
    build_theme_from_spec(spec, namespace="t")
    assert spec == before
