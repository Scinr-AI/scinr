"""Support themes (``theme.role``) and the re-export of dependency models in ``selectable``."""

from __future__ import annotations

import copy
import json

import pytest

from scinr.newton.spec import (
    AvailableTheme,
    build_theme_from_spec,
    dump_theme_spec,
    load_theme_spec,
    spec_hash,
    validate_theme_spec,
)
from scinr.newton.spec.build import _clear_spec_cache

from .test_docs_examples import EXAMPLES

CORE = {
    "spec_version": 1,
    "theme": {"path": "onto/core", "description": "Shared concepts.", "role": "support"},
    "models": {
        "Organization": {
            "base": "plain",
            "doc": "An organization.",
            "fields": {
                "name": {
                    "type": "str | None",
                    "default": None,
                    "description": "Name.",
                    "graph": {"entity_label": "Organization"},
                }
            },
        }
    },
}
CARE = {
    "spec_version": 1,
    "theme": {"path": "onto/care", "description": "Clinical care.", "depends_on": ["onto/core"]},
    "models": {
        "Visit": {
            "base": "plain",
            "doc": "A visit.",
            "fields": {
                "site": {"type": "Organization | None", "default": None, "description": "Where."}
            },
        }
    },
    "selectable": ["Visit", "Organization"],
}
# Hash of CARE computed with the code of scinr 0.7.0, before `theme.role` existed.
CARE_HASH_0_7_0 = "516ee7c882c89a3be43df626ecc1e63c31f3a749f0240a0215cf61073f83704d"
CORE_AVAILABLE = AvailableTheme(path="onto/core", models={"Organization": ("name",)})


@pytest.fixture(autouse=True)
def _clean_cache():
    _clear_spec_cache()
    yield
    _clear_spec_cache()


def codes(issues):
    return {i.code for i in issues}


def errors(issues):
    return [i for i in issues if i.severity == "error"]


# --- 1.1 format and hash ----------------------------------------------------------------------


def test_role_defaults_to_selectable():
    spec = load_theme_spec(CARE)
    assert spec.theme.role == "selectable"
    assert "role" not in json.loads(dump_theme_spec(spec, format="json"))["theme"]


def test_hash_unchanged_without_role():
    assert spec_hash(load_theme_spec(CARE)) == CARE_HASH_0_7_0
    assert EXAMPLES
    for block in EXAMPLES:
        spec = load_theme_spec(block)
        document = json.loads(dump_theme_spec(spec, format="json"))
        if spec.theme.role == "support":  # the guide's support-theme example declares its role
            assert document["theme"]["role"] == "support"
            continue
        assert "role" not in document["theme"]
        without = copy.deepcopy(document)
        assert spec_hash(spec) == spec_hash(load_theme_spec(without))


def test_support_role_roundtrip():
    spec = load_theme_spec(CORE)
    assert "role: support" in dump_theme_spec(spec)
    assert load_theme_spec(dump_theme_spec(spec)).theme.role == "support"


def test_invalid_role_is_structure_error():
    document = copy.deepcopy(CORE)
    document["theme"]["role"] = "library"
    assert "structure" in codes(validate_theme_spec(document))


# --- 1.3 support theme rules ------------------------------------------------------------------


def test_support_without_selectable_is_valid():
    issues = validate_theme_spec(CORE)
    assert not errors(issues)
    assert not codes(issues) & {"selectable_empty", "unreachable_model", "no_entity_label"}


def test_support_with_selectable_is_error():
    document = {**CORE, "selectable": ["Organization"]}
    issues = validate_theme_spec(document)
    assert "support_has_selectable" in codes(issues)
    assert "selectable_empty" not in codes(issues)


def test_selectable_theme_still_needs_selectable():
    issues = validate_theme_spec(
        {**CARE, "selectable": []}, available_themes={"onto/core": CORE_AVAILABLE}
    )
    assert "selectable_empty" in codes(issues)


# --- 1.4 re-export ----------------------------------------------------------------------------


def test_reexported_selectable_is_valid():
    issues = validate_theme_spec(CARE, available_themes={"onto/core": CORE_AVAILABLE})
    assert not errors(issues)


def test_reexport_needs_depends_on():
    document = copy.deepcopy(CARE)
    document["theme"]["depends_on"] = []
    issues = validate_theme_spec(document, available_themes={"onto/core": CORE_AVAILABLE})
    found = [
        i for i in issues if i.code == "reference_not_in_depends_on" and i.path == "selectable.1"
    ]
    assert found


def test_unknown_selectable_unchanged():
    issues = validate_theme_spec(
        {**CARE, "selectable": ["Nope"]}, available_themes={"onto/core": CORE_AVAILABLE}
    )
    assert any(i.code == "unknown_selectable" and i.path == "selectable.0" for i in issues)


# --- 1.5 build --------------------------------------------------------------------------------


def test_build_reexports_dependency_class():
    core = build_theme_from_spec(load_theme_spec(CORE), namespace="t")
    care = build_theme_from_spec(
        load_theme_spec(CARE), namespace="t", dependencies={"onto/core": core}
    )
    assert care.models[1] is core.all_models[0]
    assert [c.__name__ for c in care.all_models] == ["Visit"]


def test_build_support_node():
    core = build_theme_from_spec(load_theme_spec(CORE), namespace="t")
    assert core.role == "support"
    assert core.models == []
    assert [c.__name__ for c in core.all_models] == ["Organization"]


# --- 1.7 translator ---------------------------------------------------------------------------

ORGANIZATION_PY = """
from __future__ import annotations

from pydantic import BaseModel, Field


class Organization(BaseModel):
    \"\"\"An organization.\"\"\"

    name: str | None = Field(default=None, description="Name.")
"""


def test_translate_support_catalog():
    from scinr.newton.spec import translate_python_theme

    files = {
        "catalog.py": 'THEME_DESCRIPTION = "Core."\nTHEME_ROLE = "support"\nSELECTABLE_MODELS = []\n',
        "models.py": ORGANIZATION_PY,
    }
    result = translate_python_theme(files)
    assert not errors(result.issues)
    assert result.spec.theme.role == "support"
    assert "missing_selectable_models" not in codes(result.issues)


def test_translate_reexported_selectable():
    from scinr.newton.spec import translate_python_theme

    files = {
        "catalog.py": (
            "from scinr_theme_deps.onto.core import Organization\n"
            "from .models import Visit\n\n"
            'THEME_DESCRIPTION = "Care."\n'
            "SELECTABLE_MODELS = [Visit, Organization]\n"
        ),
        "models.py": (
            "from __future__ import annotations\n\n"
            "from pydantic import BaseModel, Field\n"
            "from scinr_theme_deps.onto.core import Organization\n\n\n"
            "class Visit(BaseModel):\n"
            '    """A visit."""\n\n'
            '    site: Organization | None = Field(default=None, description="Where.")\n'
        ),
    }
    result = translate_python_theme(files)
    assert not errors(result.issues), result.issues
    assert result.spec.selectable == ["Visit", "Organization"]
    assert result.spec.theme.depends_on == ["onto/core"]


def test_translate_reexport_without_model_use_adds_dependency():
    from scinr.newton.spec import translate_python_theme

    files = {
        "catalog.py": (
            "from scinr_theme_deps.onto.core import Organization\n"
            "from .models import Visit\n\n"
            'THEME_DESCRIPTION = "Care."\n'
            "SELECTABLE_MODELS = [Visit, Organization]\n"
        ),
        "models.py": (
            "from pydantic import BaseModel, Field\n\n\n"
            "class Visit(BaseModel):\n"
            '    """A visit."""\n\n'
            '    note: str | None = Field(default=None, description="Note.")\n'
        ),
    }
    assert translate_python_theme(files).spec.theme.depends_on == ["onto/core"]


def test_translate_bad_role():
    from scinr.newton.spec import translate_python_theme

    files = {
        "catalog.py": 'THEME_DESCRIPTION = "Core."\nTHEME_ROLE = 3\nSELECTABLE_MODELS = []\n',
        "models.py": ORGANIZATION_PY,
    }
    result = translate_python_theme(files)
    found = [
        i
        for i in result.issues
        if i.code == "non_literal_value" and i.path.startswith("catalog.py:2")
    ]
    assert found, result.issues


# --- 1.8 generator and export -----------------------------------------------------------------


def _explicit(document):
    """The document with every key the translator writes (the hash counts only keys that are set)."""
    full = copy.deepcopy(document)
    full["theme"].setdefault("depends_on", [])
    full.setdefault("enums", {})
    full.setdefault("selectable", [])
    return load_theme_spec(full)


def _with_path(spec, path):
    return spec.model_copy(update={"theme": spec.theme.model_copy(update={"path": path})})


def test_render_roundtrip_support():
    from scinr.newton.spec import render_theme_python, translate_python_theme

    spec = _explicit(CORE)
    files = render_theme_python(spec)
    assert 'THEME_ROLE: str = "support"' in files["catalog.py"]
    again = translate_python_theme(files).spec
    assert again.theme.role == "support"
    assert spec_hash(_with_path(again, spec.theme.path)) == spec_hash(spec)


def test_render_roundtrip_reexport():
    from scinr.newton.spec import render_theme_python, translate_python_theme

    spec = _explicit(CARE)
    files = render_theme_python(spec, dependencies={"onto/core": ["Organization"]})
    for name, text in files.items():
        compile(text, name, "exec")
    assert "from scinr_theme_deps.onto.core import Organization" in files["catalog.py"]
    again = translate_python_theme(files).spec
    assert again.selectable == ["Visit", "Organization"]
    assert again.theme.depends_on == ["onto/core"]
    assert spec_hash(_with_path(again, spec.theme.path)) == spec_hash(spec)


def test_export_support_role(sample_node):
    from scinr.newton.spec import export_theme_spec

    sample_node.role = "support"
    sample_node.models = []
    spec = export_theme_spec(sample_node)
    assert spec.theme.role == "support"
    assert spec.selectable == []


def test_dependency_enum_unused_by_its_own_models_can_be_referenced():
    """A support theme can define an enum that none of its models uses; dependents still reference it."""
    _clear_spec_cache()
    shared = copy.deepcopy(CORE)
    shared["enums"] = {"Kind": {"doc": "Kind.", "values": ["a", "b"]}}  # used by no model of the theme
    care = copy.deepcopy(CARE)
    care["models"]["Visit"]["fields"]["kind"] = {
        "type": "Kind | None",
        "default": None,
        "description": "Kind of visit.",
    }
    core_node = build_theme_from_spec(shared, namespace="enum_dep")
    assert "Kind" in core_node.enums
    node = build_theme_from_spec(care, namespace="enum_dep", dependencies={"onto/core": core_node})
    visit = next(c for c in node.all_models if c.__name__ == "Visit")
    assert visit(kind="a").kind == "a"
