"""The golden harness theme goes through the translators (plan phase 5, test 6)."""

import sys
from pathlib import Path

import pytest

from scinr.newton import configure
from scinr.newton.models.base import ExtractionModel
from scinr.newton.spec import (
    build_theme_from_spec,
    compare_model_classes,
    export_theme_spec,
    spec_hash,
    translate_python_zip,
)
from scinr.newton.spec.bases import _reset_model_bases_for_tests, register_model_base
from scinr.newton.spec.build import _clear_spec_cache
from scinr.newton.utils.theme_registry import get_theme_registry

GOLDEN = Path(__file__).parents[2] / "golden" / "models" / "golden_theme"


@pytest.fixture
def golden(tmp_path, monkeypatch):
    """The golden theme as a package (its bare ``from golden_models import`` made relative)."""
    package = tmp_path / "golden_theme"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    files = {}
    for name in ("catalog.py", "golden_models.py"):
        text = (
            (GOLDEN / name)
            .read_text(encoding="utf-8")
            .replace("from golden_models import", "from .golden_models import")
        )
        (package / name).write_text(text, encoding="utf-8")
        files[name] = text
    monkeypatch.syspath_prepend(str(tmp_path))
    _reset_model_bases_for_tests()
    _clear_spec_cache()
    register_model_base("golden_strict", ExtractionModel)
    configure(neo4j_user="neo4j", neo4j_password="pw", extra_models_paths=[tmp_path])
    node = get_theme_registry()._themes["golden_theme"]
    yield node, files
    _reset_model_bases_for_tests()
    _clear_spec_cache()
    for name in [n for n in sys.modules if n == "golden_theme" or n.startswith("golden_theme.")]:
        del sys.modules[name]


def test_golden_theme_export_and_translation_are_equivalent(golden):
    import io
    import zipfile

    node, files = golden
    exported = export_theme_spec(node)
    built = build_theme_from_spec(exported, namespace="org_golden")
    original = {cls.__name__: cls for cls in node.all_models}
    assert set(original) == {cls.__name__ for cls in built.all_models}
    for cls in built.all_models:
        assert compare_model_classes(original[cls.__name__], cls) == [], cls.__name__

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(f"golden_theme/{name}", text)
    translated = translate_python_zip(buffer.getvalue())
    assert translated.issues == []
    assert spec_hash(translated.spec) == spec_hash(exported)
