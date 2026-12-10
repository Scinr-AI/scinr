"""Theme bundles: format, reading, writing and joint validation."""

from __future__ import annotations

import copy
import json

import pytest

from scinr.newton.exceptions import SpecFormatError
from scinr.newton.spec import (
    SUPPORTED_BUNDLE_VERSIONS,
    AvailableTheme,
    BundleLimits,
    ThemeBundle,
    available_theme_from_spec,
    bundle_order,
    dump_theme_bundle,
    load_theme_bundle,
    load_theme_spec,
    spec_hash,
    theme_bundle_json_schema,
    validate_theme_bundle,
)

from ._bundle_data import CARE, CORE


def doc(*themes, **extra):
    return {"bundle_version": 1, **extra, "themes": [copy.deepcopy(t) for t in themes]}


def codes(issues):
    return [i.code for i in issues]


def errs(issues):
    return [i for i in issues if i.severity == "error"]


def theme(path, depends_on=(), **models):
    return {
        "spec_version": 1,
        "theme": {"path": path, "description": path, "depends_on": list(depends_on)},
        "models": {
            n: {
                "base": "plain",
                "doc": n,
                "fields": {"x": {"type": "str | None", "default": None, "description": "x"}},
            }
            for n in (models or {"M_" + path.replace("/", "_"): 1})
        },
        "selectable": [],
    }


# --- 2.1 reading and writing -------------------------------------------------------------------


def test_load_bundle_list_form():
    bundle = load_theme_bundle(doc(CORE, CARE))
    assert isinstance(bundle, ThemeBundle) and len(bundle.themes) == 2
    assert SUPPORTED_BUNDLE_VERSIONS == (1,)


def test_load_bundle_from_yaml_text():
    import yaml

    document = doc(CORE, CARE)
    assert len(load_theme_bundle(yaml.safe_dump(document)).themes) == 2
    assert len(load_theme_bundle(json.dumps(document), format="json").themes) == 2


def test_bundle_needs_themes():
    with pytest.raises(SpecFormatError) as exc:
        load_theme_bundle({"bundle_version": 1, "themes": []})
    assert any(e["loc"] == ["themes"] for e in exc.value.errors)


def test_single_theme_document():
    with pytest.raises(SpecFormatError, match="single theme specification"):
        load_theme_bundle(CORE)
    bundle = load_theme_bundle(CORE, allow_single_theme=True)
    assert bundle.bundle_version == 1 and len(bundle.themes) == 1


def test_dump_keeps_each_spec_hash():
    bundle = load_theme_bundle(doc(CORE, CARE))
    for fmt in ("yaml", "json"):
        again = load_theme_bundle(dump_theme_bundle(bundle, format=fmt))
        for i, source in enumerate((CORE, CARE)):
            assert spec_hash(again.themes[i]) == spec_hash(bundle.themes[i])
            assert spec_hash(again.themes[i]) == spec_hash(load_theme_spec(source))


def test_bundle_json_schema():
    props = theme_bundle_json_schema()["properties"]
    assert "bundle_version" in props and "themes" in props


# --- order -------------------------------------------------------------------------------------


def test_order_dependencies_first():
    specs = [load_theme_spec(CARE), load_theme_spec(CORE)]
    assert bundle_order(specs) == (["onto/core", "onto/care"], [])


def test_order_cycle():
    specs = [load_theme_spec(theme("a", ["b"])), load_theme_spec(theme("b", ["a"]))]
    order, issues = bundle_order(specs)
    assert codes(issues) == ["bundle_dependency_cycle"] * 2
    assert all(i.severity == "error" for i in issues)
    assert {i.path for i in issues} == {"themes.0.theme.depends_on", "themes.1.theme.depends_on"}
    assert all("a -> b -> a" in i.message or "b -> a -> b" in i.message for i in issues)
    assert sorted(order) == ["a", "b"]


def test_duplicate_path():
    result = validate_theme_bundle(doc(CORE, CORE))
    dup = [i for i in result.bundle_issues if i.code == "bundle_duplicate_path"]
    assert [i.path for i in dup] == ["themes.1.theme.path"]
    assert result.order == ["onto/core"]


# --- validation --------------------------------------------------------------------------------


def test_validate_bundle_ok():
    result = validate_theme_bundle(doc(CARE, CORE))
    assert result.has_errors() is False
    assert result.order == ["onto/core", "onto/care"]
    assert not errs(result.issues["onto/care"])
    assert result.failed_paths() == []


def test_validate_bundle_name_conflict():
    other = copy.deepcopy(CORE)
    other["theme"] = {"path": "onto/other", "description": "Other."}
    result = validate_theme_bundle(doc(CORE, CARE, other))
    hits = [p for p, issues in result.issues.items() if "model_name_conflict" in codes(issues)]
    assert hits in (["onto/other"], ["onto/core"]) or len(hits) == 1
    assert len(hits) == 1
    assert result.failed_paths() == hits


def test_validate_bundle_unknown_dependency():
    care = copy.deepcopy(CARE)
    care["theme"]["depends_on"] = ["onto/missing"]
    result = validate_theme_bundle(doc(CORE, care))
    assert "unknown_dependency" in codes(result.issues["onto/care"])


def test_validate_bundle_against_available():
    taken = AvailableTheme(path="onto/core", models={"Organization": ("name",)})
    result = validate_theme_bundle(doc(CORE, CARE), available_themes={"onto/core": taken})
    assert "bundle_path_taken" in codes(result.bundle_issues)
    assert result.has_errors()


def test_validate_bundle_limits():
    result = validate_theme_bundle(doc(CORE, CARE), bundle_limits=BundleLimits(max_themes=1))
    assert "limits_exceeded" in codes(result.bundle_issues)
    assert result.issues == {}
    result = validate_theme_bundle(doc(CORE, CARE), bundle_limits=BundleLimits(max_bytes=10))
    assert "limits_exceeded" in codes(result.bundle_issues)


def test_validate_bundle_unknown_version():
    result = validate_theme_bundle({**doc(CORE), "bundle_version": 9})
    assert "unknown_bundle_version" in codes(result.bundle_issues)


def test_validate_bundle_structure_error():
    bad = copy.deepcopy(CORE)
    bad["models"]["Organization"]["fields"]["name"]["type"] = 3
    result = validate_theme_bundle(doc(bad))
    assert result.order == [] and result.issues == {}
    structure = [i for i in result.bundle_issues if i.code == "structure"]
    assert structure and all(i.path.startswith("themes.0.") for i in structure)


def test_validate_bundle_accepts_text():
    import yaml

    assert not validate_theme_bundle(yaml.safe_dump(doc(CORE, CARE))).has_errors()


# --- available_theme_from_spec -----------------------------------------------------------------


def test_available_theme_from_spec():
    spec = load_theme_spec(
        {
            "spec_version": 1,
            "theme": {"path": "t/x", "description": "x", "depends_on": ["onto/core"]},
            "enums": {"Kind": {"doc": "k", "values": ["a"]}},
            "models": {
                "Base": {
                    "base": "plain",
                    "doc": "b",
                    "fields": {"a": {"type": "str | None", "default": None, "description": "a"}},
                },
                "Child": {
                    "extends": "Base",
                    "doc": "c",
                    "fields": {"b": {"type": "str | None", "default": None, "description": "b"}},
                },
                "Remote": {
                    "extends": "Organization",
                    "doc": "r",
                    "fields": {"z": {"type": "str | None", "default": None, "description": "z"}},
                },
            },
            "selectable": ["Child", "Organization"],
        }
    )
    core = AvailableTheme(path="onto/core", models={"Organization": ("name",)})
    available = available_theme_from_spec(spec, {"onto/core": core})
    assert available.path == "t/x"
    assert available.models["Child"] == ("a", "b")
    assert available.models["Remote"] == ("name", "z")
    assert "Organization" not in available.models
    assert available.enums == ("Kind",)
    assert available.depends_on == ("onto/core",)
