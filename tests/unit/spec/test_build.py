"""build_theme_from_spec: classes built from a specification."""

import sys
from typing import Any

import pytest
import yaml
from pydantic import BaseModel, ValidationError, model_validator

from scinr.newton.exceptions import ConfigurationError, SpecError, SpecValidationError
from scinr.newton.spec import build_theme_from_spec, load_theme_spec, spec_hash
from scinr.newton.spec.bases import _reset_model_bases_for_tests, register_model_base
from scinr.newton.spec.build import _clear_spec_cache


class CtdBase(BaseModel):
    """Test profile that injects ``nta_section`` from the class metadata, like skAi's."""

    @model_validator(mode="before")
    @classmethod
    def _inject_nta_section(cls, data: Any) -> Any:
        expected = getattr(cls, "NTA_SECTIONS", None)
        if isinstance(data, dict) and expected is not None:
            data["nta_section"] = list(expected)
        return data


@pytest.fixture(autouse=True)
def _clean():
    _reset_model_bases_for_tests()
    _clear_spec_cache()
    register_model_base(
        "ctd_extraction",
        CtdBase,
        description="CTD",
        required_metadata={"NTA_SECTIONS": "list[str]"},
    )
    yield
    _reset_model_bases_for_tests()
    _clear_spec_cache()


FUNCTIONAL_EXAMPLE = """
spec_version: 1
theme:
  path: stability
  description: "Stability studies of drug substances and products"
  depends_on: []
enums:
  StudyType: [long_term, accelerated, intermediate, stress, forced_degradation]
models:
  StabilityStudy:
    base: ctd_extraction
    doc: |
      One stability study conducted for a drug substance or drug product.
    metadata:
      NTA_SECTIONS: ["3.2.S.7.3", "3.2.P.8.3"]
    fields:
      study_type:
        type: "StudyType | None"
        default: null
        description: "Type of stability study"
      nta_section:
        type: "list[str]"
        default: ["3.2.S.7.3", "3.2.P.8.3"]
        description: "Sections"
        graph:
          entity_label: Section
          instance_relationships:
            - target_model: CTDSectionSpec
              join_via: { nta_section: ctd_code }
              rel_type: SPECIFIED_IN
  StabilitySection:
    base: ctd_extraction
    doc: "Section"
    metadata:
      NTA_SECTIONS: ["3.2.S.7"]
    fields:
      studies: { type: "list[StabilityStudy]", default: [], description: "Studies" }
selectable: [StabilitySection]
"""


def spec_of(models: dict, *, path: str = "demo", enums: dict | None = None, **extra) -> dict:
    return {
        "spec_version": 1,
        "theme": {"path": path, "description": "Demo", **extra},
        "enums": enums or {},
        "models": models,
        "selectable": [next(iter(models))],
    }


def model(fields: dict, base: str = "plain", **extra) -> dict:
    return {"base": base, "doc": "A model", "fields": fields, **extra}


def build(data: dict, namespace: str = "org_a", **kwargs):
    return build_theme_from_spec(data, namespace=namespace, **kwargs)


def by_name(node) -> dict[str, type]:
    return {cls.__name__: cls for cls in node.all_models}


def test_functional_example_builds_classes():
    node = build(yaml.safe_load(FUNCTIONAL_EXAMPLE))
    assert node.path == "stability"
    assert node.name == "stability"
    assert node.source == "spec"
    assert node.spec_hash == spec_hash(load_theme_spec(yaml.safe_load(FUNCTIONAL_EXAMPLE)))
    classes = by_name(node)
    assert set(classes) == {"StabilityStudy", "StabilitySection"}
    assert node.models == [classes["StabilitySection"]]
    section = classes["StabilitySection"](studies=[{"study_type": "long_term"}])
    assert section.studies[0].study_type == "long_term"
    assert section.studies[0].nta_section == ["3.2.S.7.3", "3.2.P.8.3"]
    schema = classes["StabilityStudy"].model_json_schema()
    assert schema["properties"]["study_type"]["description"] == "Type of stability study"
    extra = schema["properties"]["nta_section"]
    assert extra["entity_label"] == "Section"
    assert extra["instance_relationships"][0]["target_model"] == "CTDSectionSpec"
    assert classes["StabilityStudy"].NTA_SECTIONS == ["3.2.S.7.3", "3.2.P.8.3"]
    assert classes["StabilityStudy"].__doc__.startswith("One stability study")


def test_recursive_reference():
    data = spec_of(
        {"Node": model({"children": {"type": "list[Node]", "default": [], "description": "c"}})}
    )
    node = build(data)
    cls = by_name(node)["Node"]
    tree = cls(children=[{"children": [{}]}])
    assert tree.children[0].children[0].children == []


def test_extends_inside_the_theme_and_towards_a_dependency():
    dep = build(
        spec_of(
            {"Remote": model({"rid": {"type": "str", "description": "id"}})},
            path="dep",
        ),
        namespace="org_a",
    )
    data = spec_of(
        {
            "Child": {
                "extends": "Parent",
                "fields": {"extra": {"type": "str", "default": None, "description": "e"}},
            },
            "Parent": model({"name": {"type": "str", "default": "x", "description": "n"}}),
            "FromDep": {"extends": "Remote", "doc": "d", "fields": {}},
        },
        depends_on=["dep"],
    )
    data["selectable"] = ["Child", "FromDep"]
    node = build(data, dependencies={"dep": dep})
    classes = by_name(node)
    assert issubclass(classes["Child"], classes["Parent"])
    assert issubclass(classes["FromDep"], by_name(dep)["Remote"])
    assert set(classes["Child"].model_fields) == {"name", "extra"}
    assert [c.__name__ for c in node.models] == ["Child", "FromDep"]


def test_one_of_builds_a_discriminated_union():
    data = spec_of(
        {
            "Holder": model(
                {
                    "pet": {
                        "type": {"one_of": ["Cat", "Dog"], "discriminator": "kind"},
                        "description": "p",
                    }
                }
            ),
            "Cat": model(
                {"kind": {"type": 'Literal["cat"]', "default": "cat", "description": "k"}}
            ),
            "Dog": model(
                {"kind": {"type": 'Literal["dog"]', "default": "dog", "description": "k"}}
            ),
        }
    )
    classes = by_name(build(data))
    cat = classes["Holder"](pet={"kind": "cat"})
    dog = classes["Holder"](pet={"kind": "dog"})
    assert type(cat.pet) is classes["Cat"]
    assert type(dog.pet) is classes["Dog"]
    with pytest.raises(ValidationError):
        classes["Holder"](pet={"kind": "bird"})


def test_namespaces_isolate_classes_and_sys_modules_stays_clean():
    before = {name for name in sys.modules if name.startswith("_scinr_spec")}
    data = spec_of({"A": model({"x": {"type": "str", "default": None, "description": "x"}})})
    one = build(data, namespace="org_a")
    two = build(data, namespace="org_b")
    cls_one, cls_two = by_name(one)["A"], by_name(two)["A"]
    assert cls_one is not cls_two
    assert cls_one.__module__ == "_scinr_spec.org_a.demo"
    assert cls_two.__module__.startswith("_scinr_spec.org_b")
    assert {name for name in sys.modules if name.startswith("_scinr_spec")} == before


def test_nested_path_becomes_dotted_module():
    node = build(spec_of({"A": model({})}, path="group/sub"))
    assert by_name(node)["A"].__module__ == "_scinr_spec.org_a.group.sub"
    assert node.name == "sub"


def test_same_cache_key_returns_the_same_node():
    data = spec_of({"A": model({})})
    assert build(data) is build(data)
    assert build(data, namespace="org_b") is not build(data)
    changed = spec_of({"A": model({"x": {"type": "str", "default": None, "description": "x"}})})
    assert build(changed) is not build(data)


def test_cache_key_includes_dependency_hashes():
    dep_v1 = build(spec_of({"R": model({})}, path="dep"))
    dep_v2 = build(
        spec_of(
            {"R": model({"x": {"type": "str", "default": None, "description": "x"}})}, path="dep"
        )
    )
    data = spec_of({"A": model({})}, depends_on=["dep"])
    assert build(data, dependencies={"dep": dep_v1}) is not build(
        data, dependencies={"dep": dep_v2}
    )


def test_invalid_specification_raises_with_issues():
    data = spec_of({"A": model({"x": {"type": "Ghost", "description": "x"}})})
    with pytest.raises(SpecValidationError) as caught:
        build(data)
    assert any(issue.code == "unknown_type_reference" for issue in caught.value.issues)
    assert isinstance(caught.value, SpecError)


def test_warnings_do_not_block():
    node = build(spec_of({"A": {"base": "plain", "fields": {}}}))
    assert by_name(node)["A"]


@pytest.mark.parametrize("namespace", ["", "org a", "org/a", "org-a"])
def test_invalid_namespace(namespace):
    with pytest.raises(ConfigurationError):
        build(spec_of({"A": model({})}), namespace=namespace)


def test_post_normalization_validators():
    data = spec_of(
        {
            "Dose": model(
                {
                    "amount": {
                        "type": "float | None",
                        "default": None,
                        "description": "a",
                        "post": [
                            {"fn": "null_if", "args": {"values": ["N/A"]}},
                            {"fn": "number", "args": {"decimal": ","}},
                        ],
                    },
                    "unit": {
                        "type": "Unit | None",
                        "default": None,
                        "description": "u",
                        "post": [{"fn": "trim"}, {"fn": "case", "args": {"to": "lower"}}],
                    },
                }
            )
        },
        enums={"Unit": ["mg", "g"]},
    )
    dose = by_name(build(data))["Dose"]
    assert dose(amount="1.234,5").amount == 1234.5
    assert dose(amount="N/A").amount is None
    assert dose(unit=" MG ").unit == "mg"
    plain = spec_of(
        {
            "Dose": model(
                {
                    "amount": {"type": "float | None", "default": None, "description": "a"},
                    "unit": {"type": "Unit | None", "default": None, "description": "u"},
                }
            )
        },
        enums={"Unit": ["mg", "g"]},
    )
    plain_cls = by_name(build(plain, namespace="org_plain"))["Dose"]
    assert dose.model_json_schema() == plain_cls.model_json_schema()


def test_clear_if_empty_adds_the_model_validator():
    data = spec_of(
        {
            "Batch": model(
                {
                    "batch_number": {"type": "str | None", "default": None, "description": "b"},
                    "expiry_date": {
                        "type": "str | None",
                        "default": None,
                        "description": "e",
                        "post": [{"fn": "clear_if_empty", "args": {"fields": ["batch_number"]}}],
                    },
                }
            ),
            "SubBatch": {"extends": "Batch", "doc": "d", "fields": {}},
        }
    )
    data["selectable"] = ["Batch", "SubBatch"]
    classes = by_name(build(data))
    assert "scinr_post_after" in classes["Batch"].__dict__
    assert classes["Batch"](expiry_date="2030").expiry_date is None
    assert classes["Batch"](batch_number="L1", expiry_date="2030").expiry_date == "2030"
    assert "scinr_post_after" not in classes["SubBatch"].__dict__
    assert classes["SubBatch"](expiry_date="2030").expiry_date is None


def test_clear_if_empty_cycle_is_a_validation_error():
    def clear(other: str) -> dict:
        return {
            "type": "str | None",
            "default": None,
            "description": "x",
            "post": [{"fn": "clear_if_empty", "args": {"fields": [other]}}],
        }

    data = spec_of({"M": model({"a": clear("b"), "b": clear("a")})})
    with pytest.raises(SpecValidationError) as caught:
        build(data)
    assert any(issue.code == "post_dependency_cycle" for issue in caught.value.issues)


def test_defaults_that_reference_classes_defined_later():
    data = spec_of(
        {
            "Holder": model(
                {
                    "child": {"type": "Child | None", "default": {}, "description": "c"},
                    "tree": {"type": "Tree", "default": {}, "description": "t"},
                }
            ),
            "Child": model({"v": {"type": "str", "default": "d", "description": "v"}}),
            "Tree": model({"children": {"type": "list[Tree]", "default": [], "description": "c"}}),
        }
    )
    classes = by_name(build(data))
    holder = classes["Holder"].model_validate({})
    assert type(holder.child) is classes["Child"]
    assert holder.child.v == "d"
    assert holder.tree.children == []
    assert holder.child is not classes["Holder"].model_validate({}).child


def test_mutable_defaults_are_not_shared():
    data = spec_of(
        {"A": model({"items": {"type": "list[str]", "default": ["x"], "description": "i"}})}
    )
    cls = by_name(build(data))["A"]
    first, second = cls(), cls()
    first.items.append("y")
    assert second.items == ["x"]


def test_required_field_without_default():
    cls = by_name(build(spec_of({"A": model({"x": {"type": "int", "description": "x"}})})))["A"]
    with pytest.raises(ValidationError):
        cls()
    assert cls(x=1).x == 1


def test_enum_dates_and_literals():
    data = spec_of(
        {
            "A": model(
                {
                    "kind": {"type": "Kind", "default": "a", "description": "k"},
                    "day": {"type": "date | None", "default": None, "description": "d"},
                    "stamp": {"type": "datetime | None", "default": None, "description": "s"},
                    "mode": {"type": 'Literal["x", "y"]', "default": "x", "description": "m"},
                }
            )
        },
        enums={"Kind": ["a", "b"]},
    )
    cls = by_name(build(data))["A"]
    value = cls(kind="b", day="2024-01-02", stamp="2024-01-02T03:04:05")
    assert value.kind == "b"
    assert value.day.isoformat() == "2024-01-02"
    with pytest.raises(ValidationError):
        cls(mode="z")


def test_metadata_is_copied_per_class():
    data = spec_of(
        {
            "A": {
                "base": "ctd_extraction",
                "doc": "d",
                "metadata": {"NTA_SECTIONS": ["1"]},
                "fields": {},
            }
        }
    )
    spec = load_theme_spec(data)
    cls = by_name(build(spec))["A"]
    cls.NTA_SECTIONS.append("2")
    assert spec.models["A"].metadata["NTA_SECTIONS"] == ["1"]
