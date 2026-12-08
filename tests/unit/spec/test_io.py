"""ThemeSpec reading, writing, hash and JSON Schema."""

import json

import pytest

from scinr.newton.exceptions import ScinrError, SpecError, SpecFormatError
from scinr.newton.spec.io import (
    dump_theme_spec,
    load_theme_spec,
    spec_hash,
    theme_spec_json_schema,
)

DOC = {
    "spec_version": 1,
    "theme": {"path": "t", "description": "Original"},
    "enums": {"E": ["a", "b"]},
    "models": {
        "M": {"fields": {"x": {"type": "E | None", "default": None, "description": "x"}}},
    },
    "selectable": ["M"],
}


def test_round_trip_keeps_hash_in_yaml_and_json():
    spec = load_theme_spec(DOC)
    for fmt in ("yaml", "json"):
        again = load_theme_spec(dump_theme_spec(spec, format=fmt))
        assert spec_hash(again) == spec_hash(spec)


def test_reordering_keys_does_not_change_hash():
    reordered = {
        "selectable": ["M"],
        "models": DOC["models"],
        "enums": DOC["enums"],
        "theme": {"description": "Original", "path": "t"},
        "spec_version": 1,
    }
    assert spec_hash(load_theme_spec(reordered)) == spec_hash(load_theme_spec(DOC))


def test_changing_a_description_changes_hash():
    other = json.loads(json.dumps(DOC))
    other["theme"]["description"] = "Changed"
    assert spec_hash(load_theme_spec(other)) != spec_hash(load_theme_spec(DOC))


def test_auto_detects_json_and_yaml_and_bytes():
    assert load_theme_spec(json.dumps(DOC)).theme.path == "t"
    assert load_theme_spec(json.dumps(DOC).encode()).theme.path == "t"
    assert load_theme_spec(dump_theme_spec(load_theme_spec(DOC))).theme.path == "t"
    assert load_theme_spec(json.dumps(DOC), format="json").theme.path == "t"


def test_not_a_mapping_is_a_format_error():
    with pytest.raises(SpecFormatError):
        load_theme_spec("- a\n- b\n")


def test_invalid_document_lists_errors():
    with pytest.raises(SpecFormatError) as exc:
        load_theme_spec({"spec_version": 1})
    assert exc.value.errors
    assert {"loc", "msg"} <= set(exc.value.errors[0])
    assert isinstance(exc.value, SpecError)
    assert isinstance(exc.value, ScinrError)


def test_unparsable_text_is_a_format_error():
    with pytest.raises(SpecFormatError):
        load_theme_spec("a: [unclosed")


def test_json_schema_describes_theme_spec():
    schema = theme_spec_json_schema()
    props = schema.get("properties", {})
    assert {"spec_version", "theme", "models"} <= set(props)
