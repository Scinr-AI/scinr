"""The description (docstring) of an enum: both forms of ``enums``, canonical writing and every consumer."""

import hashlib
import json

import pytest

from scinr.newton.spec import (
    build_theme_from_spec,
    compare_model_classes,
    dump_theme_spec,
    export_theme_spec,
    has_errors,
    load_theme_spec,
    render_theme_python,
    spec_hash,
    translate_python_theme,
    validate_theme_spec,
)
from scinr.newton.spec.build import _clear_spec_cache
from scinr.newton.spec.models import EnumSpec


@pytest.fixture(autouse=True)
def _cache():
    _clear_spec_cache()
    yield
    _clear_spec_cache()


def document(enums: dict) -> dict:
    return {
        "spec_version": 1,
        "theme": {"path": "t", "description": "d"},
        "enums": enums,
        "models": {
            "M": {"base": "plain", "fields": {"e": {"type": "E | None", "default": None}}},
        },
        "selectable": ["M"],
    }


LIST_FORM = {"E": ["a", "b"]}
OBJECT_FORM = {"E": {"doc": "What E means.\n\nSecond paragraph.", "values": ["a", "b"]}}


def test_both_forms_load_into_one_model():
    plain = load_theme_spec(document(LIST_FORM)).enums["E"]
    described = load_theme_spec(document(OBJECT_FORM)).enums["E"]
    assert isinstance(plain, EnumSpec) and isinstance(described, EnumSpec)
    assert plain.values == described.values == ["a", "b"]
    assert plain.doc is None and described.doc == "What E means.\n\nSecond paragraph."


def test_unknown_key_or_missing_values_in_object_form_is_a_format_error():
    from scinr.newton.exceptions import SpecFormatError

    for bad in ({"E": {"values": ["a"], "other": 1}}, {"E": {"doc": "x"}}, {"E": "a"}):
        with pytest.raises(SpecFormatError):
            load_theme_spec(document(bad))


def test_enum_without_description_is_written_as_a_list_and_keeps_the_hash():
    spec = load_theme_spec(document(LIST_FORM))
    assert json.loads(dump_theme_spec(spec, format="json"))["enums"] == LIST_FORM
    # The canonical JSON is what it was before the object form existed.
    canonical = json.dumps(document(LIST_FORM), sort_keys=True, separators=(",", ":"))
    assert spec_hash(spec) == hashlib.sha256(canonical.encode()).hexdigest()
    explicit_null = {"E": {"doc": None, "values": ["a", "b"]}}
    assert spec_hash(load_theme_spec(document(explicit_null))) == spec_hash(spec)


def test_enum_with_description_round_trips_in_yaml_and_json_and_changes_the_hash():
    spec = load_theme_spec(document(OBJECT_FORM))
    assert json.loads(dump_theme_spec(spec, format="json"))["enums"] == OBJECT_FORM
    for fmt in ("yaml", "json"):
        again = load_theme_spec(dump_theme_spec(spec, format=fmt))
        assert again.enums == spec.enums and spec_hash(again) == spec_hash(spec)
    assert spec_hash(spec) != spec_hash(load_theme_spec(document(LIST_FORM)))


def test_json_schema_accepts_both_forms():
    from scinr.newton.spec import theme_spec_json_schema

    schema = theme_spec_json_schema()
    assert schema["properties"]["enums"]["additionalProperties"] == {"$ref": "#/$defs/EnumSpec"}
    list_form, object_form = schema["$defs"]["EnumSpec"]["anyOf"]
    assert list_form == {"type": "array", "items": {"type": "string"}}
    assert set(object_form["properties"]) == {"doc", "values"}
    assert object_form["required"] == ["values"]


def test_validation_checks_values_in_both_forms():
    for enums, prefix in (
        ({"E": ["a", "b", "a"]}, "enums.E"),
        ({"E": {"doc": "x", "values": ["a", "b", "a"]}}, "enums.E.values"),
    ):
        issues = validate_theme_spec(load_theme_spec(document(enums)))
        repeated = [i for i in issues if i.code == "duplicate_name"]
        assert [i.path for i in repeated] == [f"{prefix}.2"]
    ok = validate_theme_spec(load_theme_spec(document(OBJECT_FORM)))
    assert not has_errors(ok)


def test_build_gives_the_enum_its_description_like_the_original():
    node = build_theme_from_spec(document(OBJECT_FORM), namespace="org_a")
    model = node.all_models[0]
    defs = model.model_json_schema()["$defs"]["E"]
    assert defs["description"] == "What E means.\n\nSecond paragraph."
    plain = build_theme_from_spec(document(LIST_FORM), namespace="org_b")
    assert "description" not in plain.all_models[0].model_json_schema()["$defs"]["E"]


def test_export_reads_the_enum_docstring(sample_node):
    spec = export_theme_spec(sample_node)
    assert spec.enums["StudyType"].doc == "Kind of stability study."
    assert json.loads(dump_theme_spec(spec, format="json"))["enums"]["StudyType"] == {
        "doc": "Kind of stability study.",
        "values": ["long_term", "accelerated"],
    }


def test_exported_theme_rebuilt_has_the_same_schema_as_the_original(sample_node):
    spec = export_theme_spec(sample_node)
    rebuilt = build_theme_from_spec(spec, namespace="org_a")
    original = {cls.__name__: cls for cls in sample_node.all_models}
    for cls in rebuilt.all_models:
        if cls.__name__ == "Study":
            assert compare_model_classes(original["Study"], cls) == []


def test_translate_reads_the_enum_docstring_and_render_writes_it():
    files = {
        "catalog.py": 'from .models import Item\nTHEME_DESCRIPTION = "T"\nSELECTABLE_MODELS = [Item]\n',
        "models.py": (
            "from __future__ import annotations\n"
            "from enum import StrEnum\n"
            "from pydantic import BaseModel\n\n\n"
            "class Kind(StrEnum):\n"
            '    """Kind of thing.\n\n    Second paragraph."""\n\n'
            '    A = "a"\n    B = "b"\n\n\n'
            "class Plain(StrEnum):\n"
            '    X = "x"\n\n\n'
            "class Item(BaseModel):\n"
            "    kind: Kind | None = None\n    plain: Plain | None = None\n"
        ),
    }
    result = translate_python_theme(files)
    assert result.issues == []
    assert result.spec.enums["Kind"].doc == "Kind of thing.\n\nSecond paragraph."
    assert result.spec.enums["Kind"].values == ["a", "b"]
    assert result.spec.enums["Plain"].doc is None
    written = render_theme_python(result.spec)
    assert '"""Kind of thing.' in written["models.py"]
    again = translate_python_theme(written)
    assert again.issues == []
    assert again.spec.enums == result.spec.enums
    assert spec_hash(again.spec.model_copy(update={"theme": result.spec.theme})) == spec_hash(
        result.spec
    )


def test_equivalence_detects_a_missing_enum_description():
    with_doc = build_theme_from_spec(document(OBJECT_FORM), namespace="org_a").all_models[0]
    without = build_theme_from_spec(document(LIST_FORM), namespace="org_b").all_models[0]
    assert compare_model_classes(with_doc, without)
