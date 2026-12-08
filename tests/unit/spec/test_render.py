"""render_theme_python: a specification turned into Python files."""

import pytest

from scinr.newton.exceptions import SpecError
from scinr.newton.spec import (
    build_theme_from_spec,
    export_theme_spec,
    load_theme_spec,
    render_theme_python,
    spec_hash,
    translate_python_theme,
)
from scinr.newton.spec.build import _clear_spec_cache


@pytest.fixture(autouse=True)
def _cache():
    _clear_spec_cache()
    yield
    _clear_spec_cache()


def test_files_compile_and_round_trip_to_the_same_hash(sample_node):
    spec = export_theme_spec(sample_node)
    files = render_theme_python(spec)
    assert set(files) == {"catalog.py", "models.py"}
    for name, text in files.items():
        compile(text, name, "exec")
    again = translate_python_theme(files)
    assert again.issues == []
    uploaded = again.spec.model_copy(update={"theme": spec.theme})
    assert spec_hash(uploaded) == spec_hash(spec)


def test_rendered_models_use_the_expected_constructs(sample_node):
    text = render_theme_python(export_theme_spec(sample_node))["models.py"]
    assert text.startswith("from __future__ import annotations")
    assert "from sample_profiles import SampleProfile" in text
    assert "class StudyType(StrEnum):" in text and 'LONG_TERM = "long_term"' in text
    assert "class Study(Batch):" in text
    assert "default_factory=list" in text and "default_factory=LabSite" in text
    assert "scinr_post_after = post_model_validator()" in text
    assert 'post_validator([{"fn": "trim"}' in text or "post_validator([{'fn': 'trim'}" in text
    assert "SECTIONS: ClassVar" in text
    catalog = render_theme_python(export_theme_spec(sample_node))["catalog.py"]
    assert "SELECTABLE_MODELS: list[type] = [Study, Supplier]" in catalog
    assert "from .models import Study, Supplier" in catalog


def test_enum_member_names():
    spec = load_theme_spec(
        {
            "spec_version": 1,
            "theme": {"path": "t", "description": "d"},
            "enums": {"E": ["long_term", "a-b", "1", "A", "a"]},
            "models": {
                "M": {"base": "plain", "fields": {"e": {"type": "E | None", "default": None}}}
            },
            "selectable": ["M"],
        }
    )
    text = render_theme_python(spec)["models.py"]
    assert 'LONG_TERM = "long_term"' in text
    assert 'VALUE_1 = "a-b"' in text and 'VALUE_2 = "1"' in text
    assert 'A = "A"' in text and 'VALUE_4 = "a"' in text
    again = translate_python_theme(render_theme_python(spec)).spec
    assert again.enums == spec.enums


def test_dependency_names_need_to_be_attributable():
    spec = load_theme_spec(
        {
            "spec_version": 1,
            "theme": {"path": "t", "description": "d", "depends_on": ["a", "b"]},
            "models": {
                "M": {"base": "plain", "fields": {"x": {"type": "Other | None", "default": None}}}
            },
            "selectable": ["M"],
        }
    )
    with pytest.raises(SpecError, match="Other"):
        render_theme_python(spec)
    files = render_theme_python(spec, dependencies={"b": ["Other"]})
    assert "from scinr_theme_deps.b import Other" in files["models.py"]


def test_single_dependency_takes_every_unknown_name():
    spec = load_theme_spec(
        {
            "spec_version": 1,
            "theme": {"path": "t", "description": "d", "depends_on": ["base/sub"]},
            "models": {
                "M": {
                    "extends": "Shared",
                    "fields": {"c": {"type": "Color | None", "default": None}},
                }
            },
            "selectable": ["M"],
        }
    )
    models = render_theme_python(spec)["models.py"]
    assert "from scinr_theme_deps.base.sub import Color, Shared" in models
    again = translate_python_theme(render_theme_python(spec)).spec
    assert again.theme.depends_on == ["base/sub"]


def test_quotes_and_backslashes_in_docs_survive():
    doc = 'Says """hi""" and C:\\path\n  indented"'
    spec = load_theme_spec(
        {
            "spec_version": 1,
            "theme": {"path": "t", "description": 'D "q"'},
            "models": {"M": {"base": "plain", "doc": doc, "fields": {}}},
            "selectable": ["M"],
        }
    )
    files = render_theme_python(spec)
    built = build_theme_from_spec(translate_python_theme(files).spec, namespace="org_doc")
    assert built.models[0].__doc__ == translate_python_theme(files).spec.models["M"].doc
    assert '"""hi"""' in translate_python_theme(files).spec.models["M"].doc
    assert "C:\\path" in translate_python_theme(files).spec.models["M"].doc
    assert translate_python_theme(files).spec.theme.description == 'D "q"'


def test_unknown_profile_is_an_error():
    spec = load_theme_spec(
        {
            "spec_version": 1,
            "theme": {"path": "t", "description": "d"},
            "models": {"M": {"base": "nope", "fields": {}}},
            "selectable": ["M"],
        }
    )
    with pytest.raises(SpecError, match="nope"):
        render_theme_python(spec)


def test_rendered_models_can_be_imported(sample_node):
    """A default_factory names a class at definition time: it has to come first."""
    text = render_theme_python(export_theme_spec(sample_node))["models.py"]
    namespace: dict = {}
    exec(compile(text, "models.py", "exec"), namespace)  # noqa: S102 - code rendered by the test
    assert namespace["Study"].model_fields["primary_lab"].default_factory is namespace["LabSite"]
