"""Fase 5 bis: validators inherited from a registered base, string annotations, ``Field(...)``, subtheme selectables."""

import sys
import types

import pytest
from pydantic import BaseModel, field_validator, model_validator

from scinr.newton.spec import export_theme_spec
from scinr.newton.spec._classes import own_members
from scinr.newton.spec.bases import _reset_model_bases_for_tests, register_model_base
from scinr.newton.utils.theme_registry import ThemeNode


def _node_with(*classes, package=__name__, path="t"):
    return ThemeNode(
        path=path,
        name=path,
        description="d",
        models=list(classes),
        all_models=list(classes),
        package=package,
    )


@pytest.fixture
def validated_base():
    class ValidatedBase(BaseModel):
        @field_validator("code", check_fields=False)
        @classmethod
        def _clean(cls, value):
            return value

        @model_validator(mode="after")
        def _inject(self):
            return self

    _reset_model_bases_for_tests()
    register_model_base("validated_base", ValidatedBase)
    yield ValidatedBase
    _reset_model_bases_for_tests()


def test_inherited_pydantic_validators_are_not_own_members(validated_base):
    class Child(validated_base):
        code: str | None = None

    assert set(own_members(validated_base)) == {"_clean", "_inject"}
    assert own_members(Child) == {}


def test_overriding_an_inherited_validator_is_an_own_member(validated_base):
    class Child(validated_base):
        code: str | None = None

        @model_validator(mode="after")
        def _inject(self):
            return self

    assert set(own_members(Child)) == {"_inject"}


def test_subclass_of_a_base_with_validators_is_exported(validated_base):
    class Child(validated_base):
        code: str | None = None

    spec = export_theme_spec(_node_with(Child), owner_of=lambda cls: None)
    assert spec.models["Child"].base == "validated_base"


def test_own_validator_in_a_subclass_is_still_an_error(validated_base):
    from scinr.newton.exceptions import SpecError

    class Child(validated_base):
        code: str | None = None

        @field_validator("code")
        @classmethod
        def _own(cls, value):
            return value

    with pytest.raises(SpecError, match="methods are not supported: Child._own"):
        export_theme_spec(_node_with(Child), owner_of=lambda cls: None)


@pytest.fixture
def module(monkeypatch):
    """Executes source as a real module (in ``sys.modules``), as the theme registry loads a theme."""

    def make(name: str, source: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, mod)
        exec(compile(source, name, "exec"), mod.__dict__)  # noqa: S102
        return mod

    return make


HOLDER = """
from pydantic import BaseModel

class Holder(BaseModel):
    items: "list[Later]"
    one: "Later | None" = None

class Later(BaseModel):
    name: str | None = None

class Alone(BaseModel):
    name: str | None = None
"""


def _node(mod, selectable, *, path="t", all_models=None):
    classes = [getattr(mod, name) for name in selectable]
    return ThemeNode(
        path=path,
        name=path,
        description="d",
        models=classes,
        all_models=[getattr(mod, n) for n in all_models] if all_models else classes,
        package=mod.__name__,
    )


def test_unresolved_string_annotations_are_resolved_in_the_module(module):
    mod = module("fw_pkg.models", HOLDER)
    spec = export_theme_spec(_node(mod, ["Holder", "Later"]), owner_of=lambda cls: None)
    assert spec.models["Holder"].fields["items"].type == "list[Later]"
    assert spec.models["Holder"].fields["one"].type == "Later | None"


def test_models_reached_only_through_a_string_annotation_are_collected(module):
    """The registry does not follow ``ForwardRef`` annotations: the exporter must."""
    mod = module("fw_pkg2.models", HOLDER)
    spec = export_theme_spec(_node(mod, ["Holder"]), owner_of=lambda cls: None)
    assert {"Holder", "Later"} <= set(spec.models)


def test_classes_defined_next_to_the_theme_models_are_exported_too(module):
    """The files of the theme are the unit (as in the translation), not only what the catalog reaches."""
    mod = module("fw_pkg3.models", HOLDER)
    spec = export_theme_spec(_node(mod, ["Holder"]), owner_of=lambda cls: None)
    assert set(spec.models) == {"Holder", "Later", "Alone"}
    assert spec.selectable == ["Holder"]


SUBTHEME = """
from pydantic import BaseModel

class ChildModel(BaseModel):
    name: str | None = None

class ParentOwn(BaseModel):
    name: str | None = None
"""


def test_parent_theme_includes_the_classes_of_its_subthemes(module):
    """A theme that aggregates sub-themes (selectable models from their packages) is exported whole."""
    mod = module("grp_pkg.models", SUBTHEME)
    owner = {"ChildModel": "grp/child", "ParentOwn": "grp"}
    spec = export_theme_spec(
        _node(mod, ["ChildModel"], path="grp", all_models=["ChildModel", "ParentOwn"]),
        owner_of=lambda cls: owner.get(cls.__name__),
    )
    assert set(spec.models) == {"ChildModel", "ParentOwn"}
    assert spec.selectable == ["ChildModel"]
    assert spec.theme.depends_on == []


def test_a_sibling_theme_is_still_another_theme(module):
    mod = module("grp_pkg2.models", SUBTHEME)
    owner = {"ChildModel": "grp/other", "ParentOwn": "grp/child"}
    spec = export_theme_spec(
        _node(mod, ["ParentOwn", "ChildModel"], path="grp/child"),
        owner_of=lambda cls: owner.get(cls.__name__),
    )
    assert spec.theme.depends_on == ["grp/other"]
    assert set(spec.models) == {"ParentOwn"}


def _spec_of(path: str) -> dict:
    return {
        "spec_version": 1,
        "theme": {"path": path, "description": "d"},
        "enums": {"Kind": ["a"]},
        "models": {"Thing": {"doc": "t", "fields": {}}},
        "selectable": ["Thing"],
    }


def test_a_subtheme_may_redeclare_names_of_its_ancestor_but_not_of_a_sibling():
    from scinr.newton.spec import validate_theme_spec
    from scinr.newton.spec.validation import AvailableTheme

    def conflicts(other: str) -> set[str]:
        available = {other: AvailableTheme(path=other, models={"Thing": ()}, enums=("Kind",))}
        issues = validate_theme_spec(_spec_of("grp/child"), available_themes=available)
        return {i.path for i in issues if i.code == "model_name_conflict"}

    assert conflicts("grp") == set()
    assert conflicts("grp/other") == {"models.Thing", "enums.Kind"}
    assert conflicts("grpx") == {"models.Thing", "enums.Kind"}
