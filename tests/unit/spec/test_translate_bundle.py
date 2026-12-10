"""The bundle translator: a package with nested themes and shared modules -> a ThemeBundle."""

import io
import shutil
import zipfile
from pathlib import Path

import pytest

from scinr.newton import (
    ModelBaseInfo,
    configure,
    spec_hash,
    translate_python_bundle,
    translate_python_bundle_zip,
    translate_python_theme,
    translate_python_zip,
    validate_theme_bundle,
)
from scinr.newton.spec.bases import _reset_model_bases_for_tests, list_model_bases
from scinr.newton.spec.equivalence import compare_model_classes
from scinr.newton.utils.theme_registry import get_theme_registry

FIXTURES = Path(__file__).parent / "fixtures"
PROFILES = {
    "mini_onto.base:ExtractionModel": "onto_extraction",
    "mini_onto.recordBases:RecordBase": "onto_record",
}


def zip_folder(folder: Path) -> bytes:
    """A zip in memory of a fixture folder, with the folder itself inside."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                archive.write(path, f"{folder.name}/{path.relative_to(folder).as_posix()}")
    return buffer.getvalue()


@pytest.fixture(scope="module")
def mini_zip() -> bytes:
    return zip_folder(FIXTURES / "sample_bundle" / "mini_onto")


@pytest.fixture(scope="module")
def mini(mini_zip):
    return translate_python_bundle_zip(mini_zip, profiles=PROFILES)


def by_path(result):
    return {t.path: t for t in result.themes}


def all_issues(result):
    return [*result.issues, *[i for t in result.themes for i in t.issues]]


def codes(issues):
    return {i.code for i in issues}


def test_units_and_paths(mini):
    found = {t.path: t.role for t in mini.themes}
    assert found == {
        "mini_onto/shared": "support",
        "mini_onto/concepts/core": "support",
        "mini_onto/themes/health/shared": "support",
        "mini_onto/themes/pharma/shared": "support",
        "mini_onto/themes/health/care": "selectable",
        "mini_onto/themes/pharma/regulatory": "selectable",
    }


def test_depends_on(mini):
    themes = by_path(mini)
    assert themes["mini_onto/themes/health/care"].spec.theme.depends_on == [
        "mini_onto/concepts/core",
        "mini_onto/shared",
        "mini_onto/themes/health/shared",
    ]
    assert themes["mini_onto/themes/pharma/regulatory"].spec.theme.depends_on == [
        "mini_onto/themes/pharma/shared"
    ]


def test_profiles_used(mini):
    themes = by_path(mini)
    health = themes["mini_onto/themes/health/shared"].spec.models["HealthRecordBase"]
    assert health.base == "onto_record"
    assert themes["mini_onto/concepts/core"].spec.models["Organization"].base == "onto_extraction"
    models = {n for t in mini.themes for n in t.spec.models}
    assert "ExtractionModel" not in models and "RecordBase" not in models
    assert mini.profiles_used == PROFILES


def test_reexported_selectable(mini):
    themes = by_path(mini)
    assert themes["mini_onto/themes/health/care"].spec.selectable == ["Encounter", "Organization"]
    assert themes["mini_onto/themes/pharma/regulatory"].spec.selectable == [
        "Authorisation",
        "Product",
    ]


def test_lenient_warnings(mini):
    assert mini.has_errors() is False
    found = codes(all_issues(mini))
    for code in (
        "code_dropped",
        "model_config_dropped",
        "module_code_dropped",
        "field_value_approximated",
        "graph_key_dropped",
        "unsupported_annotation",
    ):
        assert code in found, code
    unsupported = [i for i in all_issues(mini) if i.code == "unsupported_annotation"]
    assert unsupported and all(i.severity == "warning" for i in unsupported)
    assert all(":" in i.path for i in all_issues(mini))


def test_ignored_file_is_reported():
    files = {"catalog.py": 'THEME_DESCRIPTION = "x"\nSELECTABLE_MODELS = []\n', "README.md": "hi"}
    result = translate_python_bundle(files, path_prefix="p")
    assert any(i.code == "ignored_file" and i.path.startswith("README.md") for i in result.issues)


def test_field_template_expanded(mini):
    encounter = by_path(mini)["mini_onto/themes/health/care"].spec.models["Encounter"]
    field = encounter.fields["population"].model_dump(mode="json", exclude_unset=True)
    assert field == {
        "type": "PopulationCriteria | None",
        "default": None,
        "description": "Population.",
        "graph": {
            "normalization_model": True,
            "normalization_source_fields": ["source_name"],
        },
    }
    assert "extra" not in encounter.fields


def test_without_profiles(mini_zip):
    _reset_model_bases_for_tests()
    assert list_model_bases() == [] or all(
        "mini_onto" not in b.qualname for b in list_model_bases()
    )
    result = translate_python_bundle_zip(mini_zip, profiles={})
    shared = by_path(result)["mini_onto/shared"].spec.models
    assert shared["ExtractionModel"].base == "plain"
    assert shared["RecordBase"].extends == "ExtractionModel"
    warning = [i for i in all_issues(result) if i.code == "base_class_with_code"]
    assert warning and warning[0].path.startswith("base.py")
    assert "base of" in warning[0].message
    dropped = [i.message for i in all_issues(result) if i.code == "code_dropped"]
    assert any("model_post_init" in m for m in dropped)


def test_strict_mode_reports_errors(mini_zip):
    result = translate_python_bundle_zip(mini_zip, profiles=PROFILES, mode="strict")
    assert result.has_errors()
    found = codes(all_issues(result))
    assert {"methods_not_supported", "unsupported_model_config", "non_literal_value"} <= found


def test_bundle_validates(mini):
    bases = {
        "onto_extraction": ModelBaseInfo(
            "onto_extraction", "", {}, "mini_onto.base:ExtractionModel"
        ),
        "onto_record": ModelBaseInfo("onto_record", "", {}, "mini_onto.recordBases:RecordBase"),
    }
    validation = validate_theme_bundle(mini.bundle, available_bases=bases)
    assert not validation.has_errors(), validation


def test_nested_theme():
    result = translate_python_bundle_zip(zip_folder(FIXTURES / "nested_bundle" / "nested"))
    themes = by_path(result)
    parent = themes["nested/parent"].spec
    assert parent.theme.depends_on == []
    assert parent.selectable == ["Site"]
    assert any(
        i.code == "descendant_selectable_dropped" and i.path.startswith("parent/catalog.py")
        for i in themes["nested/parent"].issues
    )
    assert themes["nested/parent/child"].spec.theme.depends_on == ["nested/parent"]


CATALOG = 'THEME_DESCRIPTION = "x"\nSELECTABLE_MODELS = [{}]\n'
MODEL = (
    "from pydantic import BaseModel, Field\n{imp}\n\n"
    "class {name}(BaseModel):\n    '''Doc.'''\n\n    other: {other} | None = Field(default=None, description='Other.')\n"
)


def cycle_files():
    return {
        "a/catalog.py": CATALOG.format("A"),
        "a/models.py": MODEL.format(imp="from ..b.models import B", name="A", other="B"),
        "b/catalog.py": CATALOG.format("B"),
        "b/models.py": MODEL.format(imp="from ..a.models import A", name="B", other="A"),
    }


def test_cycle():
    result = translate_python_bundle(cycle_files(), path_prefix="p", package="pkg")
    assert result.bundle is not None and result.has_errors()
    cycle = [i for i in result.issues if i.code == "bundle_dependency_cycle"]
    assert cycle and "->" in cycle[0].message


def test_shared_cycle_is_merged():
    files = {
        "a/models.py": MODEL.format(imp="from ..b.models import B", name="A", other="B"),
        "b/models.py": MODEL.format(imp="from ..a.models import A", name="B", other="A"),
        "t/catalog.py": "from ..a.models import A\n" + CATALOG.format("A"),
    }
    result = translate_python_bundle(files, path_prefix="p", package="pkg")
    assert not result.has_errors()
    support = [t for t in result.themes if t.role == "support"]
    assert len(support) == 1 and set(support[0].spec.models) == {"A", "B"}
    assert by_path(result)["p/t"].spec.theme.depends_on == [support[0].path]


def test_aggregator_is_dropped():
    files = {
        "shared/base.py": MODEL.format(imp="", name="Base", other="str").replace(
            "other: str", "other: str"
        ),
        "shared/models.py": "from .sub.models import Thing\n",
        "shared/sub/catalog.py": CATALOG.format("Thing"),
        "shared/sub/models.py": "from pydantic import BaseModel\n\n\nclass Thing(BaseModel):\n    '''x'''\n",
    }
    result = translate_python_bundle(files, path_prefix="p", package="pkg")
    assert any(i.code == "aggregator_module_dropped" for i in result.issues)
    assert not result.has_errors()
    assert {t.path for t in result.themes} == {"p/shared/shared", "p/shared/sub"}


def test_homonymous_classes_across_themes_are_renamed():
    """Two themes define ``X``: the first keeps the name, the other gets its theme at the end."""
    files = {
        "a/catalog.py": CATALOG.format("X"),
        "a/models.py": "from pydantic import BaseModel\n\n\nclass X(BaseModel):\n    '''x'''\n",
        "b/catalog.py": CATALOG.format("X, Holder"),
        "b/models.py": (
            "from pydantic import BaseModel, Field\n\n\nclass X(BaseModel):\n    '''x'''\n\n"
            "    other: str | None = Field(default=None, description='Other.')\n\n\n"
            "class Holder(BaseModel):\n    '''h'''\n\n"
            "    x: X | None = Field(default=None, description='X.')\n"
            "    y: \"X\" | None = Field(default=None, description='Y.')\n"
        ),
    }
    result = translate_python_bundle(files, path_prefix="p")
    assert "duplicate_class" not in codes(result.issues)
    renamed = [i for i in result.issues if i.code == "class_renamed_for_uniqueness"]
    assert len(renamed) == 1 and renamed[0].severity == "warning"
    assert "'X'" in renamed[0].message and "'XB'" in renamed[0].message
    assert renamed[0].path == "b/models.py:4"
    a, b = by_path(result)["p/a"].spec, by_path(result)["p/b"].spec
    assert set(a.models) == {"X"}
    assert set(b.models) == {"XB", "Holder"}
    assert b.models["Holder"].fields["x"].type == "XB | None"
    assert b.models["Holder"].fields["y"].type == "XB | None"
    assert b.selectable == ["XB", "Holder"]
    assert not result.has_errors()


def test_homonym_kept_by_the_shared_theme_nearest_the_root():
    files = {
        "base.py": "from pydantic import BaseModel\n\n\nclass KeyDate(BaseModel):\n    '''general'''\n",
        "sector/baseModels.py": "from pydantic import BaseModel\n\n\nclass KeyDate(BaseModel):\n    '''specific'''\n",
        "sector/sub/catalog.py": CATALOG.format("User"),
        "sector/sub/models.py": (
            "from pydantic import BaseModel, Field\nfrom ..baseModels import KeyDate\n\n\n"
            "class User(BaseModel):\n    '''u'''\n\n"
            "    when: KeyDate | None = Field(default=None, description='When.')\n"
        ),
    }
    result = translate_python_bundle(files, path_prefix="p", package="pkg")
    assert not result.has_errors(), [i for i in result.issues if i.severity == "error"]
    themes = by_path(result)
    shared_general = [t for t in result.themes if t.spec and "KeyDate" in t.spec.models]
    assert len(shared_general) == 1 and shared_general[0].spec.models["KeyDate"].doc == "general"
    sector = [t for t in result.themes if t.spec and "KeyDateSector" in t.spec.models]
    assert len(sector) == 1 and sector[0].role == "support"
    # a theme that imports the specific class from its folder uses the new name and depends on it
    user = themes["p/sector/sub"].spec
    assert user.models["User"].fields["when"].type == "KeyDateSector | None"
    assert sector[0].path in user.theme.depends_on


def test_rename_that_collides_is_an_error():
    files = {
        "a/catalog.py": CATALOG.format("X"),
        "a/models.py": "from pydantic import BaseModel\n\n\nclass X(BaseModel):\n    '''x'''\n\n\nclass XB(BaseModel):\n    '''t'''\n",
        "b/catalog.py": CATALOG.format("X"),
        "b/models.py": "from pydantic import BaseModel\n\n\nclass X(BaseModel):\n    '''x'''\n",
    }
    result = translate_python_bundle(files, path_prefix="p")
    assert "class_rename_conflict" in codes(result.issues)


def test_path_prefix_and_normalization():
    files = {
        "Health-Care/catalog.py": CATALOG.format(""),
        "Health-Care/models.py": "",
    }
    result = translate_python_bundle(files, path_prefix="my_onto", package="pkg")
    assert [t.path for t in result.themes] == ["my_onto/health_care"]
    assert any(i.code == "path_normalized" for i in result.issues)
    flat = zip_bytes({"catalog.py": CATALOG.format("")})
    assert "bundle_prefix_required" in codes(translate_python_bundle_zip(flat).issues)
    assert translate_python_bundle_zip(flat, path_prefix="mine").themes[0].path == "mine"


def zip_bytes(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def test_shared_path_conflict():
    files = {
        "top/models.py": "from pydantic import BaseModel\n\n\nclass T(BaseModel):\n    '''x'''\n",
        "top/shared/catalog.py": CATALOG.format(""),
    }
    result = translate_python_bundle(files, path_prefix="p")
    assert "bundle_path_conflict" in codes(result.issues)
    assert result.bundle is None


SINGLE_ZIP_HASH = "53a83b279ca5c79b40d5fb6293a651e83037604205ed9e801805adcf62ed40fc"
SINGLE_ZIP_ISSUES = [
    ("forbidden_import", "models.py:9"),
    ("unknown_base_class", "models.py:21"),
    ("unknown_base_class", "models.py:28"),
    ("unknown_base_class", "models.py:35"),
    ("unknown_base_class", "models.py:45"),
    ("unknown_base_class", "models.py:51"),
]


def test_single_theme_zip_unchanged():
    folder = FIXTURES / "sample_theme"
    data = zip_folder(folder)
    single = translate_python_zip(data)
    assert spec_hash(single.spec) == SINGLE_ZIP_HASH
    assert [(i.code, i.path) for i in single.issues] == SINGLE_ZIP_ISSUES
    bundle = translate_python_bundle_zip(data)
    assert len(bundle.bundle.themes) == 1
    spec = bundle.bundle.themes[0]
    assert spec.theme.role == "selectable" and spec.theme.depends_on == []
    same = spec.model_copy(
        update={"theme": spec.theme.model_copy(update={"path": single.spec.theme.path})}
    )
    assert spec_hash(same) == spec_hash(single.spec)


def test_pure_bundle_equivalence(tmp_path):
    shutil.copytree(
        FIXTURES / "pure_bundle" / "pure",
        tmp_path / "pure",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    result = translate_python_bundle_zip(zip_folder(tmp_path / "pure"))
    assert not result.has_errors(), all_issues(result)
    import sys

    sys.path.insert(0, str(tmp_path))
    try:
        neo = {"neo4j_user": "neo4j", "neo4j_password": "pw"}
        configure(**neo, extra_models_paths=[tmp_path])
        registry = get_theme_registry()
        python = {cls.__name__: cls for cls in registry.get_resolution_classes()}
        python_selectable = {
            p: [c.__name__ for c in n.models]
            for p, n in registry._themes.items()
            if p.startswith("pure/")
        }
        assert python_selectable == {"pure/themes/a": ["Alpha"], "pure/themes/b": ["Beta", "Code"]}
        configure(
            **neo,
            user_theme_specs=list(result.bundle.themes),
            spec_namespace="t",
            spec_tenant_id="t",
        )
        built = get_theme_registry()
        constructed = {cls.__name__: cls for cls in built.get_resolution_classes()}
        assert {"Alpha", "Beta", "Code"} <= set(constructed)
        for name in ("Alpha", "Beta", "Code"):
            assert compare_model_classes(python[name], constructed[name]) == [], name
        for path, names in python_selectable.items():
            assert [c.__name__ for c in built._themes[path].models] == names
    finally:
        sys.path.remove(str(tmp_path))
        for name in [n for n in sys.modules if n == "pure" or n.startswith("pure.")]:
            del sys.modules[name]


def test_template_with_extra_statements_is_approximated():
    files = {
        "catalog.py": CATALOG.format("T").replace("T", "Thing", 1),
        "models.py": (
            "from pydantic import BaseModel, Field\n\n"
            "def helper(text):\n"
            "    if text:\n        pass\n"
            "    return Field(default=None, description=text)\n\n"
            "class Thing(BaseModel):\n"
            "    '''x'''\n\n"
            "    name: str | None = helper('Name.')\n"
        ),
    }
    result = translate_python_bundle(files, path_prefix="p", package="pkg")
    theme = result.themes[0]
    assert [i.code for i in theme.issues if i.severity == "warning"].count(
        "field_template_approximated"
    ) == 1
    assert theme.spec.models["Thing"].fields["name"].description == "Name."


def test_translate_python_theme_lenient_keeps_a_model_with_code(sample_files):
    code = (
        "from pydantic import BaseModel, field_validator\n\n"
        "class Thing(BaseModel):\n"
        "    '''x'''\n\n"
        "    @field_validator('x')\n"
        "    def check(cls, v):\n        return v\n"
    )
    from scinr.newton import translate_python_theme

    files = {"catalog.py": CATALOG.format("Thing"), "models.py": code}
    strict = translate_python_theme(files)
    assert "Thing" not in (strict.spec.models if strict.spec else {})
    lenient = translate_python_theme(files, mode="lenient")
    assert "Thing" in lenient.spec.models
    assert any(i.code == "code_dropped" and i.severity == "warning" for i in lenient.issues)


def test_template_default_extra_none_keeps_the_field():
    """A helper called without its optional ``extra`` (json_schema_extra=None) must not lose the field."""
    models = (
        "from typing import Any\n"
        "from pydantic import Field\n"
        "from onto.base import ExtractionModel\n"
        "def _text(description: str, extra: dict[str, Any] | None = None) -> Any:\n"
        "    return Field(default=None, description=description, json_schema_extra=extra)\n"
        "class A(ExtractionModel):\n"
        '    """Doc."""\n'
        '    a: str | None = _text("first.")\n'
        '    b: str | None = _text("second.", {"entity_label": "A"})\n'
    )
    files = {
        "t/catalog.py": 'THEME_DESCRIPTION = "x"\nfrom .models import A\nSELECTABLE_MODELS = [A]\n',
        "t/models.py": models,
        "base.py": "class ExtractionModel:\n    pass\n",
    }
    result = translate_python_bundle(
        files,
        path_prefix="o",
        package="onto",
        profiles={"onto.base:ExtractionModel": "onto_extraction"},
    )
    theme = next(t for t in result.bundle.themes if t.theme.path == "o/t")
    assert list(theme.models["A"].fields) == ["a", "b"]
    assert not [i for t in result.themes for i in t.issues if i.code == "invalid_graph"]


def test_graph_targets_give_depends_on():
    """A ``target_model`` string needs no import in Python: the translator adds the dependency."""
    files = {
        "a/catalog.py": CATALOG.format("X"),
        "a/models.py": (
            "from pydantic import BaseModel, Field\n\n\nclass X(BaseModel):\n    '''x'''\n\n"
            "    code: str | None = Field(default=None, description='Code.')\n"
        ),
        "b/catalog.py": CATALOG.format("Y"),
        "b/models.py": (
            "from pydantic import BaseModel, Field\n\n\nclass Y(BaseModel):\n    '''y'''\n\n"
            "    x_code: str | None = Field(\n        default=None,\n        description='X code.',\n"
            '        json_schema_extra={"instance_relationships": [\n'
            '            {"target_model": "X", "join_via": {"x_code": "code"}, "rel_type": "OF_X"}\n'
            "        ]},\n    )\n"
        ),
    }
    result = translate_python_bundle(files, path_prefix="p", package="pkg")
    b = by_path(result)["p/b"].spec
    assert b.theme.depends_on == ["p/a"]
    inferred = [i for i in result.issues if i.code == "depends_on_inferred"] + [
        i for t in result.themes for i in t.issues if i.code == "depends_on_inferred"
    ]
    assert len(inferred) == 1 and inferred[0].severity == "warning" and "p/a" in inferred[0].message
    assert not result.has_errors()
    assert not validate_theme_bundle(result.bundle).has_errors()


def test_lenient_keeps_a_field_whose_description_or_extra_cannot_be_evaluated():
    """Only the part that cannot be read is dropped (with a warning); the field stays."""
    models = (
        "from typing import Any\n"
        "from pydantic import BaseModel, Field\n"
        "def _edge(a: str) -> dict[str, Any]:\n"
        "    return {'instance_relationships': [{'target_model': a, 'join_via': {}, 'rel_type': 'R'}]}\n"
        "def _one_of(*names: str) -> str:\n"
        "    return 'one of ' + ', '.join(names)\n"
        "class A(BaseModel):\n"
        '    """Doc."""\n'
        "    a: str | None = Field(default=None, description=f'Computed {1 + 1}.')\n"
        "    b: str | None = Field(default=None, description=_one_of('x', 'y'))\n"
        "    c: str | None = Field(default=None, description='Fine.', json_schema_extra=_edge('A'))\n"
        "    d: str | None = Field(default=None, description='Plain.')\n"
    )
    files = {
        "t/catalog.py": 'THEME_DESCRIPTION = "x"\nfrom .models import A\nSELECTABLE_MODELS = [A]\n',
        "t/models.py": models,
    }
    result = translate_python_bundle(files, path_prefix="o", package="onto")
    theme = by_path(result)["o/t"].spec
    assert list(theme.models["A"].fields) == ["a", "b", "c", "d"]
    assert theme.models["A"].fields["c"].description == "Fine."
    assert theme.models["A"].fields["c"].graph is None
    assert theme.models["A"].fields["d"].description == "Plain."
    found = [
        i
        for i in all_issues(result)
        if i.code in ("field_description_dropped", "field_extra_dropped")
    ]
    assert sorted(i.code for i in found) == [
        "field_description_dropped",
        "field_description_dropped",
        "field_extra_dropped",
    ]
    assert all(i.severity == "warning" for i in found)
    assert not [
        i for i in all_issues(result) if i.code == "non_literal_value" and i.severity == "error"
    ]


def test_strict_mode_still_drops_the_whole_field():
    result = translate_python_theme(
        {
            "catalog.py": 'THEME_DESCRIPTION = "x"\nfrom .m import A\nSELECTABLE_MODELS = [A]\n',
            "m.py": "from pydantic import BaseModel, Field\n\n\nclass A(BaseModel):\n    '''d'''\n\n"
            "    a: str | None = Field(default=None, description=f'x{1}')\n",
        },
        mode="strict",
    )
    assert "non_literal_value" in {i.code for i in result.issues}


def _cycle_files():
    """A support theme whose graph relationship targets a model of a theme that imports it."""
    return {
        "shared/models.py": (
            "from pydantic import BaseModel, Field\n\n\nclass Z(BaseModel):\n    '''z'''\n\n"
            "    x_code: str | None = Field(\n        default=None,\n        description='X code.',\n"
            '        json_schema_extra={"instance_relationships": [\n'
            '            {"target_model": "X", "join_via": {"x_code": "code"}, "rel_type": "OF_X"}\n'
            "        ]},\n    )\n"
            "    other: str | None = Field(default=None, description='Other.')\n"
        ),
        "a/catalog.py": CATALOG.format("X"),
        "a/models.py": (
            "from pydantic import BaseModel, Field\n\nfrom ..shared.models import Z\n\n\n"
            "class X(BaseModel):\n    '''x'''\n\n"
            "    code: str | None = Field(default=None, description='Code.')\n"
            "    z: Z | None = Field(default=None, description='Z.')\n"
        ),
    }


def test_inferred_dependency_that_closes_a_selectable_cycle_is_kept_by_name():
    """The support theme would depend on a selectable theme that imports it: the relationship stays, by name."""
    result = translate_python_bundle(_cycle_files(), path_prefix="p", package="pkg")
    shared = by_path(result)["p/shared"].spec
    assert shared.theme.depends_on == []
    rels = shared.models["Z"].fields["x_code"].graph.instance_relationships
    assert [(r.target_model, r.join_via, r.rel_type) for r in rels] == [
        ("X", {"x_code": "code"}, "OF_X")
    ]
    by_name = [i for i in all_issues(result) if i.code == "graph_reference_by_name"]
    assert len(by_name) == 1 and by_name[0].severity == "warning"
    assert "Z.x_code" in by_name[0].message and "'X'" in by_name[0].message
    assert "graph_reference_dropped" not in codes(all_issues(result))
    assert "bundle_dependency_cycle" not in codes(all_issues(result))
    assert not result.has_errors()
    assert not validate_theme_bundle(result.bundle).has_errors()


def test_kept_by_name_is_a_warning_in_strict_mode():
    result = translate_python_bundle(_cycle_files(), path_prefix="p", package="pkg", mode="strict")
    issue = next(i for i in all_issues(result) if i.code == "graph_reference_by_name")
    assert issue.severity == "warning"
    assert "graph_reference_by_name" not in codes(
        i for i in all_issues(result) if i.severity == "error"
    )


def test_cycle_reference_with_a_missing_join_field_is_dropped():
    files = _cycle_files()
    files["shared/models.py"] = files["shared/models.py"].replace(
        '{"x_code": "code"}', '{"x_code": "ghost"}'
    )
    result = translate_python_bundle(files, path_prefix="p", package="pkg")
    shared = by_path(result)["p/shared"].spec
    assert shared.models["Z"].fields["x_code"].graph is None
    dropped = [i for i in all_issues(result) if i.code == "graph_reference_dropped"]
    assert len(dropped) == 1 and dropped[0].severity == "warning"
    assert "'ghost'" in dropped[0].message and "join_via" in dropped[0].message
    assert "graph_reference_by_name" not in codes(all_issues(result))


def _homonym_files():
    """Themes a and b both define K (b's becomes KB); theme c targets "K" by name: ambiguous."""
    model_k = (
        "from pydantic import BaseModel, Field\n\n\nclass K(BaseModel):\n    '''k'''\n\n"
        "    code: str | None = Field(default=None, description='Code.')\n"
    )
    return {
        "a/catalog.py": CATALOG.format("K"),
        "a/models.py": model_k,
        "b/catalog.py": CATALOG.format("K"),
        "b/models.py": model_k,
        "c/catalog.py": CATALOG.format("C"),
        "c/models.py": (
            "from pydantic import BaseModel, Field\n\n\nclass C(BaseModel):\n    '''c'''\n\n"
            "    k_code: str | None = Field(\n        default=None,\n        description='K code.',\n"
            '        json_schema_extra={"instance_relationships": [\n'
            '            {"target_model": "K", "join_via": {"k_code": "code"}, "rel_type": "OF_K"}\n'
            "        ]},\n    )\n"
        ),
    }


def test_reference_to_a_homonym_is_dropped_as_ambiguous():
    result = translate_python_bundle(_homonym_files(), path_prefix="p", package="pkg")
    c = by_path(result)["p/c"].spec
    assert c.models["C"].fields["k_code"].graph is None
    assert c.theme.depends_on == []
    dropped = [i for i in all_issues(result) if i.code == "graph_reference_dropped"]
    assert len(dropped) == 1 and "ambiguous" in dropped[0].message and "'K'" in dropped[0].message
    assert "class_renamed_for_uniqueness" in codes(all_issues(result))
    assert "depends_on_inferred" not in codes(all_issues(result))


def test_reference_to_a_homonym_from_its_own_theme_is_kept():
    files = _homonym_files()
    files["a/models.py"] += (
        "    k_code: str | None = Field(\n        default=None,\n        description='K code.',\n"
        '        json_schema_extra={"instance_relationships": [\n'
        '            {"target_model": "K", "join_via": {"k_code": "code"}, "rel_type": "SAME_K"}\n'
        "        ]},\n    )\n"
    )
    result = translate_python_bundle(files, path_prefix="p", package="pkg")
    a = by_path(result)["p/a"].spec
    assert a.models["K"].fields["k_code"].graph.instance_relationships[0].target_model == "K"


def test_reference_to_a_theme_that_could_not_be_translated_is_dropped(monkeypatch):
    from scinr.newton.spec import translate_bundle

    original = translate_bundle._Translator.run

    def run(self):
        result = original(self)
        if self.theme_path == "p/a":
            return type(result)(None, result.issues)
        return result

    monkeypatch.setattr(translate_bundle._Translator, "run", run)
    files = {
        "a/catalog.py": CATALOG.format("X"),
        "a/models.py": (
            "from pydantic import BaseModel, Field\n\n\nclass X(BaseModel):\n    '''x'''\n\n"
            "    code: str | None = Field(default=None, description='Code.')\n"
        ),
        "b/catalog.py": CATALOG.format("Y"),
        "b/models.py": (
            "from pydantic import BaseModel, Field\n\n\nclass Y(BaseModel):\n    '''y'''\n\n"
            "    x_code: str | None = Field(\n        default=None,\n        description='X code.',\n"
            '        json_schema_extra={"instance_relationships": [\n'
            '            {"target_model": "X", "join_via": {"x_code": "code"}, "rel_type": "OF_X"}\n'
            "        ]},\n    )\n"
        ),
    }
    result = translate_python_bundle(files, path_prefix="p", package="pkg")
    b = by_path(result)["p/b"].spec
    assert b.models["Y"].fields["x_code"].graph is None
    dropped = [i for i in all_issues(result) if i.code == "graph_reference_dropped"]
    assert len(dropped) == 1 and "could not be translated" in dropped[0].message


def test_inferred_dependency_between_mergeable_support_units_still_merges():
    """A cycle made only of shared units keeps being merged (the dependency is inferred)."""
    files = {
        "s1/models.py": (
            "from pydantic import BaseModel, Field\n\n\nclass A(BaseModel):\n    '''a'''\n\n"
            "    code: str | None = Field(default=None, description='Code.')\n"
        ),
        "s2/models.py": (
            "from pydantic import BaseModel, Field\n\nfrom ..s1.models import A\n\n\n"
            "class B(BaseModel):\n    '''b'''\n\n"
            "    a: A | None = Field(default=None, description='A.')\n"
        ),
    }
    s1_extra = (
        "    b_code: str | None = Field(\n        default=None,\n        description='B.',\n"
        '        json_schema_extra={"instance_relationships": [\n'
        '            {"target_model": "B", "join_via": {"b_code": "code"}, "rel_type": "OF_B"}\n'
        "        ]},\n    )\n"
    )
    files["s1/models.py"] += s1_extra
    result = translate_python_bundle(files, path_prefix="p", package="pkg")
    assert not [i for i in all_issues(result) if i.code == "graph_reference_dropped"]
    assert not result.has_errors()


def test_lenient_drops_a_non_literal_enum_member():
    files = {
        "t/catalog.py": CATALOG.format("A"),
        "t/models.py": (
            "from enum import Enum\n\nfrom pydantic import BaseModel, Field\n\n\n"
            "class Kind(str, Enum):\n    '''Kinds.'''\n\n"
            "    ONE = 'one'\n    TWO = 'tw' + 'o'\n    THREE = 'three'\n\n\n"
            "class A(BaseModel):\n    '''a'''\n\n"
            "    kind: Kind | None = Field(default=None, description='Kind.')\n"
        ),
    }
    result = translate_python_bundle(files, path_prefix="p", package="pkg")
    spec = by_path(result)["p/t"].spec
    assert spec.enums["Kind"].values == ["one", "three"]
    dropped = [i for i in all_issues(result) if i.code == "enum_member_dropped"]
    assert len(dropped) == 1 and dropped[0].severity == "warning" and "TWO" in dropped[0].message
    assert not result.has_errors()


def test_strict_keeps_a_non_literal_enum_member_as_error():
    result = translate_python_theme(
        {
            "catalog.py": 'THEME_DESCRIPTION = "x"\nfrom .m import A\nSELECTABLE_MODELS = [A]\n',
            "m.py": "from enum import Enum\nfrom pydantic import BaseModel, Field\n\n\n"
            "class Kind(str, Enum):\n    '''k'''\n\n    ONE = 'o' + 'ne'\n\n\n"
            "class A(BaseModel):\n    '''d'''\n\n"
            "    k: Kind | None = Field(default=None, description='k')\n",
        },
        mode="strict",
    )
    assert "non_literal_value" in {i.code for i in result.issues}


UMBRELLA = {
    "pkg/base.py": "from pydantic import BaseModel\n\n\nclass Base(BaseModel):\n    pass\n",
    "pkg/umbrella/__init__.py": "",
    "pkg/umbrella/shared.py": (
        "from pydantic import BaseModel\n\n\n"
        "class Common(BaseModel):\n    code: str | None = None\n"
    ),
    "pkg/umbrella/catalog.py": (
        "from .child.catalog import SELECTABLE_MODELS as _CHILD_MODELS\n"
        "from .shared import Common\n\n"
        "THEME_DESCRIPTION = 'Umbrella.'\n"
        "SELECTABLE_MODELS = _CHILD_MODELS\n"
    ),
    "pkg/umbrella/child/__init__.py": "",
    "pkg/umbrella/child/models.py": (
        "from pydantic import BaseModel\n\nfrom ..shared import Common\n\n\n"
        "class Item(BaseModel):\n    common: Common | None = None\n    name: str | None = None\n"
    ),
    "pkg/umbrella/child/catalog.py": (
        "from .models import Item\n\nTHEME_DESCRIPTION = 'Child.'\nSELECTABLE_MODELS = [Item]\n"
    ),
}


def umbrella_files(selectable: str) -> dict[str, str]:
    files = dict(UMBRELLA)
    files["pkg/umbrella/catalog.py"] = files["pkg/umbrella/catalog.py"].replace(
        "SELECTABLE_MODELS = _CHILD_MODELS", selectable
    )
    return files


@pytest.mark.parametrize(
    "selectable",
    [
        "SELECTABLE_MODELS = _CHILD_MODELS",
        "SELECTABLE_MODELS = [*_CHILD_MODELS]",
        "SELECTABLE_MODELS = _CHILD_MODELS + []",
    ],
)
def test_umbrella_theme_that_only_offers_its_children_becomes_a_support_theme(selectable):
    """A parent whose catalog only re-lists its sub-themes keeps its own models as a support theme."""
    result = translate_python_bundle(umbrella_files(selectable), path_prefix="p", package="pkg")
    assert not result.has_errors(), all_issues(result)
    themes = by_path(result)
    umbrella = themes["p/pkg/umbrella"]
    assert umbrella.spec.theme.role == "support"
    assert umbrella.spec.selectable == []
    assert "Common" in umbrella.spec.models
    assert themes["p/pkg/umbrella/child"].spec.theme.role == "selectable"
    assert themes["p/pkg/umbrella/child"].spec.theme.depends_on == ["p/pkg/umbrella"]
    found = codes(all_issues(result))
    assert "theme_demoted_to_support" in found
    assert validate_theme_bundle(result.bundle).has_errors() is False


def test_theme_with_own_selectable_models_is_not_demoted():
    files = umbrella_files("SELECTABLE_MODELS = [Common]")
    result = translate_python_bundle(files, path_prefix="p", package="pkg")
    assert by_path(result)["p/pkg/umbrella"].spec.theme.role == "selectable"
    assert "theme_demoted_to_support" not in codes(all_issues(result))


def test_computed_selectable_list_that_is_not_a_catalog_import_is_still_an_error():
    result = translate_python_bundle(
        umbrella_files("SELECTABLE_MODELS = make_list()"), path_prefix="p", package="pkg"
    )
    assert "non_literal_value" in codes(all_issues(result))
