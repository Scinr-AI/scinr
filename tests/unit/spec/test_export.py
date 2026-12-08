"""export_theme_spec: a loaded Python theme turned into a specification."""

import pytest

from scinr.newton.exceptions import SpecError
from scinr.newton.spec import (
    build_theme_from_spec,
    compare_model_classes,
    export_theme_spec,
    has_errors,
    validate_theme_spec,
)
from scinr.newton.spec.build import _clear_spec_cache
from scinr.newton.utils.theme_registry import ThemeNode


@pytest.fixture(autouse=True)
def _cache():
    _clear_spec_cache()
    yield
    _clear_spec_cache()


def test_sample_theme_exports_what_it_declares(sample_node):
    spec = export_theme_spec(sample_node)
    assert spec.theme.path == "sample_theme"
    assert spec.theme.depends_on == []
    assert spec.selectable == ["Study", "Supplier"]
    study_type = spec.enums["StudyType"]
    assert study_type.values == ["long_term", "accelerated"]
    assert study_type.doc == "Kind of stability study."
    assert set(spec.models) == {
        "PlantSite",
        "LabSite",
        "Supplier",
        "BatchNorm",
        "Batch",
        "Study",
    }
    batch, study = spec.models["Batch"], spec.models["Study"]
    assert batch.base == "sample_profile" and batch.extends is None
    assert study.extends == "Batch" and study.base is None
    assert batch.metadata == {"SECTIONS": ["3.2.P.8.3"]}
    assert batch.doc == "A manufactured batch."
    assert "scinr_post_after" not in batch.fields
    assert [s.fn for s in batch.fields["net_content"].post] == ["trim", "number"]
    assert batch.fields["net_content"].post[0].args == {}
    assert batch.fields["net_content"].post[1].args == {"decimal": ","}
    assert batch.fields["net_content"].type == "float | None"
    assert study.fields["sites"].default == []
    assert study.fields["primary_lab"].default == {}
    assert study.fields["site"].type.one_of == ["PlantSite", "LabSite"]
    assert study.fields["site"].type.discriminator == "kind"
    assert not study.fields["site"].has_default()
    assert study.fields["study_type"].type == "StudyType | None"


def test_exported_spec_is_valid_and_builds_equivalent_classes(sample_node):
    spec = export_theme_spec(sample_node)
    assert not has_errors(validate_theme_spec(spec))
    built = build_theme_from_spec(spec, namespace="org_export")
    original = _sample_classes()
    for cls in built.all_models:
        assert compare_model_classes(original[cls.__name__], cls) == [], cls.__name__
    # Batch is not reachable from a field of a selectable model but is exported as a parent.
    assert "Batch" in {cls.__name__ for cls in built.all_models}


def test_node_without_package_cannot_be_exported():
    node = ThemeNode(path="p", name="p", description="d", models=[])
    with pytest.raises(SpecError, match="package"):
        export_theme_spec(node)


def test_classes_of_another_theme_become_dependencies(deps_nodes):
    base, child = deps_nodes
    spec = export_theme_spec(child)
    assert spec.theme.depends_on == ["deps_pkg/base_theme"]
    assert set(spec.models) == {"Kid", "Toy"}
    assert spec.enums == {}
    assert spec.models["Kid"].extends == "Shared"
    assert spec.models["Toy"].base == "child_profile"
    assert spec.models["Toy"].fields["color"].type == "Color | None"
    assert not has_errors(validate_theme_spec(spec, available_themes=_available(base)))
    dependency = build_theme_from_spec(export_theme_spec(base), namespace="org_base")
    built = build_theme_from_spec(
        spec, namespace="org_child", dependencies={"deps_pkg/base_theme": dependency}
    )
    originals = {cls.__name__: cls for cls in child.all_models}
    for cls in built.all_models:
        assert cls.__name__ in originals
    assert compare_model_classes(originals["Toy"], built.models[0]) == []


def _sample_classes():
    import sample_theme.models as models

    return {
        name: getattr(models, name)
        for name in dir(models)
        if isinstance(getattr(models, name), type)
    }


def _available(base):
    from scinr.newton.spec import available_themes_from_classes

    return {base.path: available_themes_from_classes(base.path, base.all_models)}


def test_explicit_owner_of_decides_what_is_another_theme(sample_node):
    owner = {"Supplier": "elsewhere"}
    spec = export_theme_spec(sample_node, owner_of=lambda cls: owner.get(cls.__name__))
    assert "Supplier" not in spec.models
    assert spec.theme.depends_on == ["elsewhere"]


def test_unregistered_base_class_is_an_error(sample_node):
    from pydantic import BaseModel

    class Mixin(BaseModel):
        pass

    class Odd(Mixin):
        x: str | None = None

    Odd.__module__ = sample_node.package + ".models"
    node = ThemeNode(
        path="odd",
        name="odd",
        description="d",
        models=[Odd],
        all_models=[Odd],
        package=sample_node.package,
    )
    with pytest.raises(SpecError, match="unregistered base class"):
        export_theme_spec(node, owner_of=lambda cls: None)


def _node_with(cls, package="pkg"):
    cls.__module__ = package + ".models"
    return ThemeNode(
        path="t", name="t", description="d", models=[cls], all_models=[cls], package=package
    )


def test_unsupported_annotation_is_an_error():
    from typing import Any

    from pydantic import BaseModel

    class Loose(BaseModel):
        data: Any = None

    with pytest.raises(SpecError, match="Loose.data"):
        export_theme_spec(_node_with(Loose), owner_of=lambda cls: None)


def test_methods_are_an_error():
    from pydantic import BaseModel, field_validator

    class WithMethod(BaseModel):
        x: str | None = None

        @field_validator("x")
        @classmethod
        def _clean(cls, value):
            return value

    with pytest.raises(SpecError, match="methods are not supported: WithMethod._clean"):
        export_theme_spec(_node_with(WithMethod), owner_of=lambda cls: None)


def test_foreign_validators_in_metadata_are_an_error():
    from typing import Annotated

    from pydantic import AfterValidator, BaseModel

    class Checked(BaseModel):
        x: Annotated[str | None, AfterValidator(lambda v: v)] = None

    with pytest.raises(SpecError, match="validators are not supported: Checked.x"):
        export_theme_spec(_node_with(Checked), owner_of=lambda cls: None)


def test_other_default_factories_are_an_error():
    from pydantic import BaseModel, Field

    class Fac(BaseModel):
        x: set[str] = Field(default_factory=set)

    with pytest.raises(SpecError):
        export_theme_spec(_node_with(Fac), owner_of=lambda cls: None)

    class Fac2(BaseModel):
        x: list[str] = Field(default_factory=lambda: ["a"])

    with pytest.raises(SpecError, match="default_factory"):
        export_theme_spec(_node_with(Fac2), owner_of=lambda cls: None)
