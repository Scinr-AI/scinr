"""Theme registry and configure(): themes that come from specifications."""

from __future__ import annotations

import pytest

from scinr.newton import configure
from scinr.newton.entity_extraction.model_resolver import resolve_model_class
from scinr.newton.exceptions import ConfigurationError
from scinr.newton.spec.build import _clear_spec_cache
from scinr.newton.utils.theme_registry import (
    ThemeNode,
    collect_model_classes,
    get_theme_registry,
)

NEO = {"neo4j_user": "neo4j", "neo4j_password": "pw"}


@pytest.fixture(autouse=True)
def _clean_cache():
    _clear_spec_cache()
    yield
    _clear_spec_cache()


def spec(path: str, model: str, *, depends_on=(), field_type: str = "str", extra=None) -> dict:
    fields = {"name": {"type": field_type, "default": None, "description": "n"}}
    fields.update(extra or {})
    return {
        "spec_version": 1,
        "theme": {"path": path, "description": f"Theme {path}", "depends_on": list(depends_on)},
        "models": {model: {"base": "plain", "doc": "d", "fields": fields}},
        "selectable": [model],
    }


def test_theme_node_new_fields_have_defaults():
    node = ThemeNode(path="p", name="p", description="d", models=[])
    assert node.all_models == []
    assert node.source == "builtin"
    assert node.spec_hash is None


def test_builtin_themes_fill_all_models_and_source():
    configure(**NEO)
    registry = get_theme_registry()
    node = registry._themes["default"]
    assert node.source == "builtin"
    assert {cls.__name__ for cls in node.models} <= {cls.__name__ for cls in node.all_models}


def test_collect_model_classes_walks_nested_models():
    from pydantic import BaseModel

    class Inner(BaseModel):
        x: int = 0

    class Middle(BaseModel):
        inner: Inner | None = None

    class Outer(BaseModel):
        items: list[Middle] = []

    assert {c.__name__ for c in collect_model_classes([Outer])} == {"Outer", "Middle", "Inner"}


def test_configure_with_a_spec_registers_and_resolves_it():
    configure(
        **NEO, user_theme_specs=[spec("stability", "StabilitySection")], spec_namespace="org_test", spec_tenant_id="tenant_test"
    )
    registry = get_theme_registry()
    assert "stability" in registry.get_all_theme_paths()
    node = registry._themes["stability"]
    assert node.source == "spec"
    assert node.spec_hash
    cls = resolve_model_class("StabilitySection")
    assert cls is node.models[0]
    assert cls.__module__ == "_scinr_spec.org_test.stability"


def test_dict_and_object_specs_are_accepted():
    from scinr.newton.spec import load_theme_spec

    configure(
        **NEO,
        user_theme_specs=[load_theme_spec(spec("a", "ModelA")), spec("b", "ModelB")],
        spec_namespace="org_test", spec_tenant_id="tenant_test",
    )
    assert {"a", "b"} <= set(get_theme_registry().get_all_theme_paths())


def test_path_clash_with_a_python_theme_is_an_error(tmp_path):
    folder = tmp_path / "extra" / "clash"
    folder.mkdir(parents=True)
    (folder / "catalog.py").write_text(
        "from pydantic import BaseModel\n"
        "THEME_DESCRIPTION = 'x'\n"
        "class ClashModel(BaseModel):\n    name: str | None = None\n"
        "SELECTABLE_MODELS = [ClashModel]\n",
        encoding="utf-8",
    )
    configure(
        **NEO,
        extra_models_paths=[tmp_path / "extra"],
        user_theme_specs=[spec("clash", "FromSpec")],
        spec_namespace="org_test", spec_tenant_id="tenant_test",
    )
    with pytest.raises(ConfigurationError, match="clash"):
        get_theme_registry()


def test_path_clash_with_a_builtin_theme_is_an_error():
    configure(**NEO, user_theme_specs=[spec("default", "FromSpec")], spec_namespace="org_test", spec_tenant_id="tenant_test")
    with pytest.raises(ConfigurationError, match="default"):
        get_theme_registry()


def test_model_name_clash_with_another_theme_is_an_error():
    configure(
        **NEO,
        user_theme_specs=[spec("one", "SameName"), spec("two", "SameName")],
        spec_namespace="org_test", spec_tenant_id="tenant_test",
    )
    with pytest.raises(ConfigurationError, match="SameName"):
        get_theme_registry()


def test_missing_namespace_is_an_error():
    configure(**NEO, user_theme_specs=[spec("one", "OneModel")], spec_tenant_id="tenant_test")
    with pytest.raises(ConfigurationError, match="spec_namespace"):
        get_theme_registry()


def test_dependency_order_does_not_depend_on_list_order():
    child = spec("child", "ChildModel", depends_on=["parent"], field_type="ParentModel | None")
    configure(
        **NEO, user_theme_specs=[child, spec("parent", "ParentModel")], spec_namespace="org_test", spec_tenant_id="tenant_test"
    )
    assert {"child", "parent"} <= set(get_theme_registry().get_all_theme_paths())


def test_dependency_cycle_is_an_error():
    configure(
        **NEO,
        user_theme_specs=[
            spec("a", "ModelA", depends_on=["b"]),
            spec("b", "ModelB", depends_on=["a"]),
        ],
        spec_namespace="org_test", spec_tenant_id="tenant_test",
    )
    with pytest.raises(ConfigurationError, match="cycle"):
        get_theme_registry()


def test_unknown_dependency_is_an_error():
    configure(
        **NEO,
        user_theme_specs=[spec("a", "ModelA", depends_on=["ghost"])],
        spec_namespace="org_test", spec_tenant_id="tenant_test",
    )
    with pytest.raises(ConfigurationError, match="ghost"):
        get_theme_registry()


def test_dependency_outside_enabled_user_themes_still_resolves():
    configure(
        **NEO,
        user_theme_specs=[
            spec("a", "ModelA", depends_on=["b"], field_type="ModelB | None"),
            spec("b", "ModelB"),
        ],
        spec_namespace="org_test", spec_tenant_id="tenant_test",
        enabled_user_themes=["a"],
    )
    paths = get_theme_registry().get_all_theme_paths()
    assert "a" in paths
    assert "b" not in paths
    assert resolve_model_class("ModelB").__name__ == "ModelB"


def test_empty_enabled_user_themes_offers_none_but_resolves_all():
    configure(
        **NEO,
        user_theme_specs=[spec("a", "ModelA"), spec("b", "ModelB")],
        spec_namespace="org_test", spec_tenant_id="tenant_test",
        enabled_user_themes=[],
    )
    paths = get_theme_registry().get_all_theme_paths()
    assert "a" not in paths and "b" not in paths
    assert resolve_model_class("ModelA").__name__ == "ModelA"
    assert resolve_model_class("ModelB").__name__ == "ModelB"


def test_resolution_classes_include_every_theme():
    configure(
        **NEO,
        user_theme_specs=[spec("a", "ModelA")],
        spec_namespace="org_test", spec_tenant_id="tenant_test",
        enabled_user_themes=[],
    )
    names = {cls.__name__ for cls in get_theme_registry().get_resolution_classes()}
    assert "ModelA" in names


def test_configure_again_reuses_the_built_classes():
    specs = [spec("a", "ModelA")]
    configure(**NEO, user_theme_specs=specs, spec_namespace="org_test", spec_tenant_id="tenant_test")
    first = get_theme_registry()._themes["a"]
    configure(**NEO, user_theme_specs=specs, spec_namespace="org_test", spec_tenant_id="tenant_test")
    assert get_theme_registry()._themes["a"] is first


def test_extra_models_paths_empty_list_ignores_the_environment(monkeypatch, tmp_path):
    from scinr.newton.config import build_config

    monkeypatch.setenv("SCINR_EXTRA_MODELS_PATHS", str(tmp_path))
    assert build_config(**NEO, extra_models_paths=[]).extra_models_paths == []
    assert build_config(**NEO, extra_models_paths=None).extra_models_paths == [tmp_path]


def test_build_config_converts_dict_specs():
    from scinr.newton.config import build_config
    from scinr.newton.spec import ThemeSpec

    cfg = build_config(**NEO, user_theme_specs=[spec("a", "ModelA")], spec_namespace="org_x", spec_tenant_id="tenant_x")
    assert all(isinstance(item, ThemeSpec) for item in cfg.user_theme_specs)
    assert cfg.spec_namespace == "org_x"
    assert build_config(**NEO).user_theme_specs == []


# ---------------------------------------------------------------------------
# Catalog tenant and version (phase 6.2)
# ---------------------------------------------------------------------------


def test_missing_spec_tenant_id_is_an_error():
    with pytest.raises(ConfigurationError, match="spec_tenant_id"):
        configure(**NEO, user_theme_specs=[spec("one", "OneModel")], spec_namespace="org_test")


@pytest.mark.parametrize("tenant", ["__global__", "__public__", ""])
def test_reserved_or_empty_spec_tenant_id_is_an_error(tenant):
    with pytest.raises(ConfigurationError, match="spec_tenant_id"):
        configure(
            **NEO,
            user_theme_specs=[spec("one", "OneModel")],
            spec_namespace="org_test",
            spec_tenant_id=tenant,
        )


def test_user_theme_versions_must_name_specification_themes():
    with pytest.raises(ConfigurationError, match="ghost"):
        configure(
            **NEO,
            user_theme_specs=[spec("one", "OneModel")],
            spec_namespace="org_test",
            spec_tenant_id="tenant_test",
            user_theme_versions={"ghost": 1},
        )


@pytest.mark.parametrize("version", [0, -1, True, "2", 1.5])
def test_user_theme_versions_must_be_integers_from_one(version):
    with pytest.raises(ConfigurationError, match="version"):
        configure(
            **NEO,
            user_theme_specs=[spec("one", "OneModel")],
            spec_namespace="org_test",
            spec_tenant_id="tenant_test",
            user_theme_versions={"one": version},
        )


def test_build_config_keeps_tenant_and_versions():
    from scinr.newton.config import build_config

    cfg = build_config(
        **NEO,
        user_theme_specs=[spec("a", "ModelA")],
        spec_namespace="org_x",
        spec_tenant_id="tenant_x",
        user_theme_versions={"a": 3},
    )
    assert cfg.spec_tenant_id == "tenant_x"
    assert cfg.user_theme_versions == {"a": 3}
    assert build_config(**NEO).spec_tenant_id is None
    assert build_config(**NEO).user_theme_versions == {}


def test_theme_tenant_and_version_per_theme():
    configure(
        **NEO,
        user_theme_specs=[spec("a", "ModelA"), spec("b", "ModelB")],
        spec_namespace="org_test",
        spec_tenant_id="tenant_test",
        user_theme_versions={"a": 4},
    )
    registry = get_theme_registry()
    assert registry.theme_tenant("a") == "tenant_test"
    assert registry.theme_tenant("b") == "tenant_test"
    assert registry.theme_version("a") == 4
    assert registry.theme_version("b") is None
    # built-in themes are global and have no version
    assert registry.theme_tenant("default") is None
    assert registry.theme_version("default") is None
    assert registry.theme_tenant("ghost") is None


def test_tenant_and_version_follow_each_configuration_even_with_a_cached_node():
    specs = [spec("a", "ModelA")]
    configure(
        **NEO,
        user_theme_specs=specs,
        spec_namespace="org_test",
        spec_tenant_id="tenant_one",
        user_theme_versions={"a": 1},
    )
    first_registry = get_theme_registry()
    first_node = first_registry._themes["a"]
    configure(
        **NEO,
        user_theme_specs=specs,
        spec_namespace="org_test",
        spec_tenant_id="tenant_two",
        user_theme_versions={"a": 2},
    )
    second_registry = get_theme_registry()
    assert second_registry._themes["a"] is first_node  # the cache shares the node
    assert (first_registry.theme_tenant("a"), first_registry.theme_version("a")) == ("tenant_one", 1)
    assert (second_registry.theme_tenant("a"), second_registry.theme_version("a")) == (
        "tenant_two",
        2,
    )
    assert not hasattr(first_node, "tenant_id") and not hasattr(first_node, "version")


def test_tenant_and_version_of_a_theme_that_ends_up_resolution_only():
    configure(
        **NEO,
        user_theme_specs=[spec("a", "ModelA"), spec("b", "ModelB")],
        spec_namespace="org_test",
        spec_tenant_id="tenant_test",
        user_theme_versions={"b": 7},
        enabled_user_themes=["a"],
    )
    registry = get_theme_registry()
    assert "b" not in registry.get_all_theme_paths()
    assert registry.theme_tenant("b") == "tenant_test"
    assert registry.theme_version("b") == 7


def test_theme_for_class_finds_selectable_non_selectable_and_builtin_classes():
    configure(
        **NEO,
        user_theme_specs=[
            {
                **spec("a", "ModelA"),
                "models": {
                    "ModelA": {
                        "base": "plain",
                        "doc": "d",
                        "fields": {"inner": {"type": "Inner | None", "default": None}},
                    },
                    "Inner": {
                        "base": "plain",
                        "doc": "d",
                        "fields": {"x": {"type": "str", "default": None}},
                    },
                },
            }
        ],
        spec_namespace="org_test",
        spec_tenant_id="tenant_test",
    )
    registry = get_theme_registry()
    assert registry.theme_for_class("ModelA").path == "a"
    assert registry.theme_for_class("Inner").path == "a"  # not selectable, still in all_models
    assert registry.theme_for_class("NoSuchModel") is None
    assert registry.catalog_tenant_for_class("ModelA") == "tenant_test"
    assert registry.catalog_tenant_for_class("NoSuchModel") == "__global__"


def test_theme_for_class_finds_a_dependency_that_is_resolution_only():
    configure(
        **NEO,
        user_theme_specs=[
            spec("a", "ModelA", depends_on=["b"], field_type="ModelB | None"),
            spec("b", "ModelB"),
        ],
        spec_namespace="org_test",
        spec_tenant_id="tenant_test",
        enabled_user_themes=["a"],
    )
    registry = get_theme_registry()
    assert "b" not in registry._themes
    assert registry.theme_for_class("ModelB").path == "b"
    assert registry.catalog_tenant_for_class("ModelB") == "tenant_test"


def test_theme_for_class_finds_a_class_of_a_subtheme(tmp_path):
    folder = tmp_path / "extra" / "parent" / "child"
    folder.mkdir(parents=True)
    (tmp_path / "extra" / "parent" / "catalog.py").write_text(
        "THEME_DESCRIPTION = 'p'\nSELECTABLE_MODELS = []\n", encoding="utf-8"
    )
    (folder / "catalog.py").write_text(
        "from pydantic import BaseModel\n"
        "THEME_DESCRIPTION = 'c'\n"
        "class ChildOnlyModel(BaseModel):\n    name: str | None = None\n"
        "SELECTABLE_MODELS = [ChildOnlyModel]\n",
        encoding="utf-8",
    )
    configure(**NEO, extra_models_paths=[tmp_path / "extra"])
    registry = get_theme_registry()
    node = registry.theme_for_class("ChildOnlyModel")
    assert node is not None and node.path == "parent/child"
    assert registry.catalog_tenant_for_class("ChildOnlyModel") == "__global__"


# --- support themes: loaded for resolution only ---------------------------------------------

SUPPORT_CORE = {
    "spec_version": 1,
    "theme": {"path": "onto/core", "description": "Shared concepts.", "role": "support"},
    "models": {
        "Organization": {
            "base": "plain",
            "doc": "An organization.",
            "fields": {"name": {"type": "str | None", "default": None, "description": "Name."}},
        }
    },
}
SUPPORT_CARE = {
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


def _configure_support(specs, **extra):
    configure(**NEO, user_theme_specs=specs, spec_namespace="org_x", spec_tenant_id="x", **extra)
    return get_theme_registry()


def test_support_theme_not_offered():
    registry = _configure_support([SUPPORT_CORE, SUPPORT_CARE])
    assert "onto/core" not in registry.get_all_theme_paths()
    assert "onto/core" not in registry.get_theme_list_for_prompt()
    assert "onto/care" in registry.get_all_theme_paths()
    assert registry.support_theme_paths() == ["onto/core"]


def test_support_classes_resolve():
    registry = _configure_support([SUPPORT_CORE, SUPPORT_CARE])
    assert resolve_model_class("Organization").__name__ == "Organization"
    assert registry.catalog_tenant_for_class("Organization") == "x"


def test_enabled_list_ignores_support():
    registry = _configure_support(
        [SUPPORT_CORE, SUPPORT_CARE], enabled_user_themes=["onto/care", "onto/core"]
    )
    assert "onto/care" in registry.get_all_theme_paths()
    assert "onto/core" not in registry.get_all_theme_paths()


def test_enabled_empty_keeps_support_for_resolution():
    registry = _configure_support([SUPPORT_CORE, SUPPORT_CARE], enabled_user_themes=[])
    assert "onto/care" not in registry.get_all_theme_paths()
    assert resolve_model_class("Organization").__name__ == "Organization"


def test_name_clash_with_support_theme():
    with pytest.raises(ConfigurationError, match="onto/core"):
        _configure_support([SUPPORT_CORE, spec("other", "Organization")])


def test_spec_order_independent():
    registry = _configure_support([SUPPORT_CARE, SUPPORT_CORE])
    assert registry.support_theme_paths() == ["onto/core"]
    assert "onto/care" in registry.get_all_theme_paths()
