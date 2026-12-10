"""validate_theme_spec: every issue code, the valid example and the helper."""

import copy
import enum
from typing import Any

import pytest
import yaml
from pydantic import BaseModel

from scinr.newton.spec import load_theme_spec
from scinr.newton.spec.bases import ModelBaseInfo
from scinr.newton.spec.validation import (
    AvailableTheme,
    SpecIssue,
    SpecLimits,
    available_themes_from_classes,
    has_errors,
    validate_theme_spec,
)

BASES = {
    "plain": ModelBaseInfo("plain", "", {}, "pydantic:BaseModel"),
    "ctd": ModelBaseInfo(
        "ctd",
        "",
        {"NTA_SECTIONS": "list[str]", "LEVEL": "int | None"},
        "own:Ctd",
    ),
}


def make() -> dict[str, Any]:
    return {
        "spec_version": 1,
        "theme": {"path": "demo", "description": "Demo theme"},
        "models": {
            "A": {
                "base": "plain",
                "doc": "Model A",
                "fields": {
                    "name": {
                        "type": "str",
                        "description": "Name",
                        "graph": {"entity_label": "Thing"},
                    },
                },
            }
        },
        "selectable": ["A"],
    }


def edit(spec: dict, path: list[str | int], value: Any) -> dict:
    spec = copy.deepcopy(spec)
    node = spec
    for key in path[:-1]:
        node = node[key]
    if value is DELETE:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return spec


DELETE = object()


def run(spec, **kwargs) -> list[SpecIssue]:
    kwargs.setdefault("available_bases", BASES)
    return validate_theme_spec(spec, **kwargs)


def errors(issues: list[SpecIssue]) -> list[SpecIssue]:
    return [i for i in issues if i.severity == "error"]


def codes(issues: list[SpecIssue]) -> list[str]:
    return [i.code for i in issues]


def find(issues: list[SpecIssue], code: str) -> SpecIssue:
    found = [i for i in issues if i.code == code]
    assert found, f"{code} not in {codes(issues)}"
    return found[0]


def theme(path="dep", models=None, **kwargs) -> AvailableTheme:
    return AvailableTheme(path=path, models=models or {}, **kwargs)


def with_field(**field) -> dict:
    spec = make()
    spec["models"]["A"]["fields"]["extra"] = {"description": "x", **field}
    return spec


# --- Valid documents --------------------------------------------------------------------


def test_minimal_valid_has_no_issues():
    assert run(make()) == []
    assert has_errors([]) is False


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
    base: ctd
    doc: |
      One stability study conducted for a drug substance or drug product.
    metadata:
      NTA_SECTIONS: ["3.2.S.7.3", "3.2.P.8.3"]
      LEVEL: null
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
          instance_relationships:
            - target_model: CTDSectionSpec
              join_via: { nta_section: ctd_code }
              rel_type: SPECIFIED_IN
  StabilitySection:
    base: ctd
    doc: "Section"
    metadata:
      NTA_SECTIONS: ["3.2.S.7"]
      LEVEL: 1
    fields:
      studies: { type: "list[StabilityStudy]", default: [], description: "Studies" }
selectable: [StabilitySection]
"""


def test_functional_example_only_warnings():
    issues = run(yaml.safe_load(FUNCTIONAL_EXAMPLE))
    assert set(codes(errors(issues))) == set()
    assert set(codes(issues)) == {"unknown_target_model", "no_entity_label"}
    target = find(issues, "unknown_target_model")
    assert target.severity == "warning"
    assert (
        target.path
        == "models.StabilityStudy.fields.nta_section.graph.instance_relationships.0.target_model"
    )


def test_accepts_spec_object_mapping_and_text():
    data = make()
    assert run(load_theme_spec(data)) == []
    assert run(yaml.safe_dump(data)) == []


def test_default_bases_are_the_registered_ones():
    assert validate_theme_spec(make()) == []
    bad = edit(make(), ["models", "A", "base"], "nope")
    assert "unknown_base" in codes(validate_theme_spec(bad))


# --- Structure --------------------------------------------------------------------------


def test_structure_errors_stop_the_validation():
    data = edit(make(), ["models", "A", "bogus"], 1)
    issues = run(data)
    assert codes(issues) == ["structure"]
    assert issues[0].severity == "error"
    assert issues[0].path == "models.A.bogus"


def test_structure_from_text_that_is_not_a_document():
    issues = run("- a\n- b\n")
    assert codes(issues) == ["structure"]
    assert issues[0].path == ""


def test_unknown_spec_version():
    issues = run(edit(make(), ["spec_version"], 99))
    assert find(issues, "unknown_spec_version").path == "spec_version"


# --- Theme ------------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["Demo", "a b", "a//b", "/a", "a/", "", "a-b"])
def test_invalid_theme_path(path):
    issues = run(edit(make(), ["theme", "path"], path))
    assert find(issues, "invalid_theme_path").path == "theme.path"


def test_nested_theme_path_is_valid():
    assert run(edit(make(), ["theme", "path"], "parent/child_1")) == []


# --- Identifiers ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["1x", "a-b", "_hidden", "model_name", "scinr_post_after", "class", "a b", ""]
)
def test_invalid_field_name(name):
    data = edit(make(), ["models", "A", "fields", name], {"type": "str", "description": "x"})
    issue = find(run(data), "invalid_identifier")
    assert issue.path == f"models.A.fields.{name}"


@pytest.mark.parametrize("name", ["str", "int", "float", "bool", "date", "datetime", "list"])
@pytest.mark.parametrize("kind", ["models", "enums"])
def test_reserved_type_names_cannot_name_models_or_enums(name, kind):
    data = make()
    if kind == "models":
        data["models"][name] = {"base": "plain", "doc": "x"}
    else:
        data["enums"] = {name: ["a"]}
    assert find(run(data), "invalid_identifier").path == f"{kind}.{name}"


@pytest.mark.parametrize("name", ["Literal", "None", "True", "False", "for"])
def test_more_reserved_names(name):
    data = make()
    data["models"][name] = {"base": "plain", "doc": "x"}
    assert "invalid_identifier" in codes(run(data))


def test_lowercase_metadata_names_are_valid_but_must_be_identifiers():
    data = edit(make(), ["models", "A", "metadata"], {"idmp_class": 1})
    assert run(data) == []
    data = edit(make(), ["models", "A", "metadata"], {"bad-name": 1, "class": 2})
    issues = [i for i in run(data) if i.code == "invalid_identifier"]
    assert {i.path for i in issues} == {"models.A.metadata.bad-name", "models.A.metadata.class"}


def test_invalid_enum_name():
    data = edit(make(), ["enums"], {"bad name": ["a"]})
    assert find(run(data), "invalid_identifier").path == "enums.bad name"


def test_python_keyword_as_model_name():
    data = make()
    data["models"]["lambda"] = {"base": "plain", "doc": "x"}
    assert find(run(data), "invalid_identifier").path == "models.lambda"


# --- Duplicates and conflicts -----------------------------------------------------------


def test_duplicate_name_enum_and_model():
    data = edit(make(), ["enums"], {"A": ["x"]})
    assert find(run(data), "duplicate_name").path == "enums.A"


def test_duplicate_enum_value():
    data = edit(make(), ["enums"], {"E": ["x", "y", "x"]})
    assert find(run(data), "duplicate_name").path == "enums.E.2"


def test_metadata_named_like_a_field():
    data = edit(make(), ["models", "A", "metadata"], {"name": 1})
    assert find(run(data), "duplicate_name").path == "models.A.metadata.name"


def test_metadata_named_like_an_inherited_field():
    data = make()
    data["models"]["B"] = {"extends": "A", "doc": "b", "metadata": {"name": 1}}
    assert find(run(data), "duplicate_name").path == "models.B.metadata.name"


def test_model_name_conflict_with_other_theme():
    data = make()
    data["enums"] = {"Color": ["red"]}
    others = {"x": theme("x", models={"A": ("id",)}), "y": theme("y", enums=("Color",))}
    issues = run(data, available_themes=others)
    paths = {i.path for i in issues if i.code == "model_name_conflict"}
    assert paths == {"models.A", "enums.Color"}


# --- Types ------------------------------------------------------------------------------


def test_invalid_type_includes_position():
    issue = find(run(with_field(type="list[str")), "invalid_type")
    assert issue.path == "models.A.fields.extra.type"
    assert "position" in issue.message


def test_unknown_type_reference():
    issue = find(run(with_field(type="list[Missing] | None")), "unknown_type_reference")
    assert issue.path == "models.A.fields.extra.type"


def test_references_to_enums_models_and_dependencies():
    data = with_field(type="Color | None", default=None)
    data["enums"] = {"Color": ["red"]}
    assert run(data) == []
    data = with_field(type="list[Remote]")
    deps = {"dep": theme(models={"Remote": ("id",)})}
    data["theme"]["depends_on"] = ["dep"]
    assert run(data, available_themes=deps) == []


def test_reference_not_in_depends_on():
    deps = {"dep": theme(models={"Remote": ("id",)})}
    issue = find(
        run(with_field(type="Remote"), available_themes=deps), "reference_not_in_depends_on"
    )
    assert issue.path == "models.A.fields.extra.type"


def test_reference_to_dependency_enum():
    data = with_field(type="Color")
    data["theme"]["depends_on"] = ["dep"]
    assert run(data, available_themes={"dep": theme(enums=("Color",))}) == []


# --- one_of -----------------------------------------------------------------------------


def one_of_spec() -> dict:
    data = make()
    data["models"]["Cat"] = {
        "base": "plain",
        "doc": "c",
        "fields": {"kind": {"type": 'Literal["cat"]', "description": "k"}},
    }
    data["models"]["Dog"] = {
        "base": "plain",
        "doc": "d",
        "fields": {"kind": {"type": 'Literal["dog"]', "description": "k"}},
    }
    data["models"]["A"]["fields"]["pet"] = {
        "type": {"one_of": ["Cat", "Dog"], "discriminator": "kind"},
        "description": "p",
    }
    return data


def test_valid_one_of():
    assert run(one_of_spec()) == []


def test_one_of_missing_model():
    data = edit(one_of_spec(), ["models", "A", "fields", "pet", "type", "one_of"], ["Cat", "Ghost"])
    assert find(run(data), "invalid_discriminator").path == "models.A.fields.pet.type.one_of.1"


def test_one_of_discriminator_not_in_every_option():
    data = edit(one_of_spec(), ["models", "A", "fields", "pet", "type", "discriminator"], "other")
    issues = [i for i in run(data) if i.code == "invalid_discriminator"]
    assert len(issues) == 2
    assert issues[0].path == "models.A.fields.pet.type.discriminator"


def test_one_of_discriminator_not_literal():
    data = edit(one_of_spec(), ["models", "Dog", "fields", "kind", "type"], "str")
    assert find(run(data), "invalid_discriminator").path == "models.A.fields.pet.type.discriminator"


def test_one_of_option_in_other_theme_not_in_depends_on():
    data = edit(
        one_of_spec(), ["models", "A", "fields", "pet", "type", "one_of"], ["Cat", "Remote"]
    )
    deps = {"dep": theme(models={"Remote": ("kind",)})}
    issues = run(data, available_themes=deps)
    assert find(issues, "reference_not_in_depends_on").path == "models.A.fields.pet.type.one_of.1"


def test_one_of_option_in_dependency_checks_field_names_only():
    data = edit(
        one_of_spec(), ["models", "A", "fields", "pet", "type", "one_of"], ["Cat", "Remote"]
    )
    data["theme"]["depends_on"] = ["dep"]
    assert errors(run(data, available_themes={"dep": theme(models={"Remote": ("kind",)})})) == []
    issues = run(data, available_themes={"dep": theme(models={"Remote": ("id",)})})
    assert "invalid_discriminator" in codes(issues)


# --- Bases, extends, metadata -----------------------------------------------------------


def test_base_and_extends_together_and_neither():
    data = make()
    data["models"]["B"] = {"base": "plain", "extends": "A", "doc": "b"}
    data["models"]["C"] = {"doc": "c"}
    paths = {i.path for i in run(data) if i.code == "base_and_extends"}
    assert paths == {"models.B", "models.C"}


def test_unknown_base():
    data = edit(make(), ["models", "A", "base"], "ghost")
    assert find(run(data), "unknown_base").path == "models.A.base"


def test_missing_metadata():
    data = edit(make(), ["models", "A", "base"], "ctd")
    issues = [i for i in run(data) if i.code == "missing_metadata"]
    assert {i.path for i in issues} == {"models.A.metadata.NTA_SECTIONS", "models.A.metadata.LEVEL"}


def test_metadata_inherited_through_extends():
    data = make()
    data["models"]["A"]["base"] = "ctd"
    data["models"]["A"]["metadata"] = {"NTA_SECTIONS": ["1"], "LEVEL": None}
    data["models"]["B"] = {"extends": "A", "doc": "b"}
    assert errors(run(data)) == []
    data["models"]["B"]["metadata"] = {"NTA_SECTIONS": "oops"}
    assert find(run(data), "invalid_metadata").path == "models.B.metadata.NTA_SECTIONS"


@pytest.mark.parametrize(
    ("name", "value"),
    [("NTA_SECTIONS", "x"), ("NTA_SECTIONS", [1]), ("LEVEL", "x"), ("LEVEL", True), ("LEVEL", 1.5)],
)
def test_invalid_metadata(name, value):
    data = make()
    data["models"]["A"]["base"] = "ctd"
    metadata = {"NTA_SECTIONS": ["1"], "LEVEL": 3}
    metadata[name] = value
    data["models"]["A"]["metadata"] = metadata
    assert find(run(data), "invalid_metadata").path == f"models.A.metadata.{name}"


def test_metadata_with_optional_none_is_valid():
    data = make()
    data["models"]["A"]["base"] = "ctd"
    data["models"]["A"]["metadata"] = {"NTA_SECTIONS": [], "LEVEL": None}
    assert run(data) == []


def test_unknown_extends():
    data = make()
    data["models"]["B"] = {"extends": "Ghost", "doc": "b"}
    assert find(run(data), "unknown_extends").path == "models.B.extends"


def test_extends_cycle_reported_once():
    data = make()
    data["models"]["B"] = {"extends": "C", "doc": "b"}
    data["models"]["C"] = {"extends": "B", "doc": "c"}
    issues = [i for i in run(data) if i.code == "extends_cycle"]
    assert [i.path for i in issues] == ["models.B.extends"]


def test_extends_model_in_dependency_and_not_in_depends_on():
    data = make()
    data["models"]["B"] = {"extends": "Remote", "doc": "b"}
    deps = {"dep": theme(models={"Remote": ("id",)})}
    assert (
        find(run(data, available_themes=deps), "reference_not_in_depends_on").path
        == "models.B.extends"
    )
    data["theme"]["depends_on"] = ["dep"]
    assert errors(run(data, available_themes=deps)) == []


# --- Graph ------------------------------------------------------------------------------


def test_graph_unknown_field_in_field_relationship():
    data = with_field(
        type="str",
        graph={"field_relationships": [{"to_field": "ghost", "rel_type": "HAS_THING"}]},
    )
    issue = find(run(data), "graph_unknown_field")
    assert issue.path == "models.A.fields.extra.graph.field_relationships.0.to_field"


def test_graph_field_relationship_to_inherited_field_is_valid():
    data = make()
    data["models"]["B"] = {
        "extends": "A",
        "doc": "b",
        "fields": {
            "other": {
                "type": "str",
                "description": "o",
                "graph": {"field_relationships": [{"to_field": "name", "rel_type": "NAMED"}]},
            }
        },
    }
    assert errors(run(data)) == []


def instance_rel(join_via, target="A") -> dict:
    return with_field(
        type="str",
        graph={
            "instance_relationships": [
                {"target_model": target, "join_via": join_via, "rel_type": "LINKS_TO"}
            ]
        },
    )


def test_join_via_source_key_must_exist():
    issue = find(run(instance_rel({"ghost": "name"})), "graph_unknown_field")
    assert issue.path.endswith("join_via.ghost")


def test_join_via_target_value_must_exist_when_target_known():
    issue = find(run(instance_rel({"extra": "ghost"})), "graph_unknown_field")
    assert issue.path.endswith("join_via.extra")
    assert run(instance_rel({"extra": "name"})) == []


def test_join_via_target_in_other_available_theme():
    deps = {"dep": theme(models={"Remote": ("id",)})}
    data = instance_rel({"extra": "id"}, "Remote")
    data["theme"]["depends_on"] = ["dep"]
    assert run(data, available_themes=deps) == []
    data = instance_rel({"extra": "nope"}, "Remote")
    data["theme"]["depends_on"] = ["dep"]
    assert "graph_unknown_field" in codes(run(data, available_themes=deps))


def test_target_model_not_in_depends_on_is_a_reference_by_name():
    deps = {"dep": theme(models={"Remote": ("id",)})}
    issues = run(instance_rel({"extra": "id"}, "Remote"), available_themes=deps)
    issue = find(issues, "graph_reference_by_name")
    assert issue.severity == "warning"
    assert issue.path.endswith("instance_relationships.0.target_model")
    assert "Remote" in issue.message
    assert "reference_not_in_depends_on" not in codes(issues)
    assert "unknown_target_model" not in codes(issues)
    assert not has_errors(issues)


def test_join_via_target_missing_in_a_reference_by_name_is_a_warning():
    deps = {"dep": theme(models={"Remote": ("id",)})}
    issues = run(instance_rel({"extra": "nope"}, "Remote"), available_themes=deps)
    issue = find(issues, "graph_unknown_field")
    assert issue.severity == "warning"
    assert issue.path.endswith("join_via.extra")
    assert not has_errors(issues)


def test_join_via_target_missing_inside_depends_on_is_still_an_error():
    deps = {"dep": theme(models={"Remote": ("id",)})}
    data = instance_rel({"extra": "nope"}, "Remote")
    data["theme"]["depends_on"] = ["dep"]
    issue = find(run(data, available_themes=deps), "graph_unknown_field")
    assert issue.severity == "error"


def test_join_via_source_missing_in_a_reference_by_name_is_still_an_error():
    deps = {"dep": theme(models={"Remote": ("id",)})}
    issue = find(
        run(instance_rel({"ghost": "id"}, "Remote"), available_themes=deps), "graph_unknown_field"
    )
    assert issue.severity == "error"
    assert issue.path.endswith("join_via.ghost")


def test_unknown_target_model_is_a_warning():
    issues = run(instance_rel({"extra": "anything"}, "Elsewhere"))
    issue = find(issues, "unknown_target_model")
    assert issue.severity == "warning"
    assert not has_errors(issues)


def rel_field(rel_type):
    return with_field(
        type="str",
        graph={"field_relationships": [{"to_field": "name", "rel_type": rel_type}]},
    )


@pytest.mark.parametrize(
    ("rel_type", "written"),
    [
        ("has thing", "HAS_THING"),
        ("lower", "LOWER"),
        ("A__B", "A_B"),
        ("_X", "X"),
        ("Q&A_MENTIONS_X", "Q_A_MENTIONS_X"),
    ],
)
def test_rel_type_that_normalizes_differently_is_a_warning(rel_type, written):
    issues = run(rel_field(rel_type))
    issue = find(issues, "invalid_rel_type")
    assert issue.severity == "warning"
    assert issue.path.endswith("field_relationships.0.rel_type")
    assert repr(rel_type) in issue.message
    assert repr(written) in issue.message
    assert not has_errors(issues)


@pytest.mark.parametrize("rel_type", ["", "   ", "&&", "___"])
def test_rel_type_without_content_is_an_error(rel_type):
    issue = find(run(rel_field(rel_type)), "invalid_rel_type")
    assert issue.severity == "error"
    assert issue.path.endswith("field_relationships.0.rel_type")


def test_rel_type_related_to_is_valid():
    assert "invalid_rel_type" not in codes(run(rel_field("RELATED_TO")))


def test_invalid_rel_type_in_instance_relationship():
    data = with_field(
        type="str",
        graph={
            "instance_relationships": [
                {"target_model": "A", "join_via": {"extra": "name"}, "rel_type": "bad type"}
            ]
        },
    )
    issue = find(run(data), "invalid_rel_type")
    assert issue.severity == "warning"
    assert issue.path.endswith("instance_relationships.0.rel_type")


def normalization_spec(field_type, sources=None) -> dict:
    data = make()
    data["models"]["Sub"] = {
        "base": "plain",
        "doc": "s",
        "fields": {"code": {"type": "str", "description": "c"}},
    }
    graph: dict[str, Any] = {"normalization_model": True}
    if sources is not None:
        graph["normalization_source_fields"] = sources
    data["models"]["A"]["fields"]["norm"] = {
        "type": field_type,
        "default": None,
        "description": "n",
        "graph": graph,
    }
    return data


@pytest.mark.parametrize("field_type", ["Sub", "Sub | None", "list[Sub]", "list[Sub] | None"])
def test_normalization_target_models_are_valid(field_type):
    issues = run(normalization_spec(field_type, ["name"]))
    assert issues == []


def test_normalization_target_one_of_is_valid():
    data = one_of_spec()
    data["models"]["A"]["fields"]["pet"]["graph"] = {
        "normalization_model": True,
        "normalization_source_fields": ["name"],
    }
    assert run(data) == []


@pytest.mark.parametrize("field_type", ["str", "list[str]", "Color"])
def test_normalization_target_not_model(field_type):
    data = normalization_spec(field_type, ["name"])
    data["enums"] = {"Color": ["red"]}
    issue = find(run(data), "normalization_target_not_model")
    assert issue.path == "models.A.fields.norm.graph.normalization_model"


def test_normalization_target_in_dependency():
    data = normalization_spec("Remote", ["name"])
    data["theme"]["depends_on"] = ["dep"]
    assert errors(run(data, available_themes={"dep": theme(models={"Remote": ("id",)})})) == []


def test_unknown_normalization_source():
    data = normalization_spec("Sub", ["name", "ghost", "norm"])
    issues = [i for i in run(data) if i.code == "unknown_normalization_source"]
    assert [i.path for i in issues] == [
        "models.A.fields.norm.graph.normalization_source_fields.1",
        "models.A.fields.norm.graph.normalization_source_fields.2",
    ]


def test_normalization_source_may_be_inherited():
    data = normalization_spec("Sub", ["name"])
    data["models"]["B"] = {
        "extends": "A",
        "doc": "b",
        "fields": {
            "norm2": {
                "type": "Sub | None",
                "default": None,
                "description": "n",
                "graph": {"normalization_model": True, "normalization_source_fields": ["name"]},
            }
        },
    }
    assert errors(run(data)) == []


@pytest.mark.parametrize("sources", [None, []])
def test_normalization_without_sources_is_a_warning(sources):
    issues = run(normalization_spec("Sub", sources))
    issue = find(issues, "normalization_without_sources")
    assert issue.severity == "warning"
    assert issue.path == "models.A.fields.norm.graph.normalization_source_fields"
    assert not has_errors(issues)
    assert codes(issues) == ["normalization_without_sources"]


# --- Dependencies -----------------------------------------------------------------------


def test_unknown_dependency():
    data = edit(make(), ["theme", "depends_on"], ["ghost"])
    assert find(run(data), "unknown_dependency").path == "theme.depends_on.0"


def test_archived_dependency():
    data = edit(make(), ["theme", "depends_on"], ["dep"])
    issues = run(data, available_themes={"dep": theme(archived=True)})
    assert find(issues, "archived_dependency").path == "theme.depends_on.0"


def test_dependency_on_itself():
    data = edit(make(), ["theme", "depends_on"], ["demo"])
    assert "dependency_cycle" in codes(run(data))


def test_dependency_cycle_through_another_theme():
    data = edit(make(), ["theme", "depends_on"], ["a"])
    themes = {
        "a": theme("a", depends_on=("b",)),
        "b": theme("b", depends_on=("demo",)),
    }
    issue = find(run(data, available_themes=themes), "dependency_cycle")
    assert issue.path == "theme.depends_on.0"


def test_dependency_chain_without_cycle():
    data = edit(make(), ["theme", "depends_on"], ["a"])
    themes = {"a": theme("a", depends_on=("b",)), "b": theme("b")}
    assert run(data, available_themes=themes) == []


# --- post -------------------------------------------------------------------------------


def post_field(type_, steps, **extra) -> dict:
    return with_field(type=type_, post=steps, **extra)


def test_post_in_model_is_a_list_of_record_steps():
    data = edit(make(), ["models", "A", "post"], None)
    assert "post_not_supported" not in codes(run(data))
    data = edit(make(), ["models", "A", "post"], [{"fn": "trim"}])
    assert find(run(data), "post_wrong_level").path == "models.A.post.0"
    data = edit(make(), ["models", "A", "post"], [{"fn": "nope"}])
    assert find(run(data), "unknown_post_function").path == "models.A.post.0"


def test_valid_post_chain():
    data = post_field(
        "float | None", [{"fn": "null_if", "args": {"values": ["-"]}}, {"fn": "number"}]
    )
    data["models"]["A"]["fields"]["extra"]["default"] = None
    assert run(data) == []


@pytest.mark.parametrize("type_", ["Sub", "list[list[str]]", 'Literal["a", 1]'])
def test_post_unsupported_field(type_):
    data = post_field(type_, [{"fn": "trim"}])
    data["models"]["Sub"] = {"base": "plain", "doc": "s"}
    issue = find(run(data), "post_unsupported_field")
    assert issue.path == "models.A.fields.extra.post"


def test_post_on_one_of_field_is_unsupported():
    data = one_of_spec()
    data["models"]["A"]["fields"]["pet"]["post"] = [{"fn": "trim"}]
    assert find(run(data), "post_unsupported_field").path == "models.A.fields.pet.post"


def test_post_unknown_function_with_step_path():
    data = post_field("str", [{"fn": "trim"}, {"fn": "shout"}])
    issue = find(run(data), "unknown_post_function")
    assert issue.path == "models.A.fields.extra.post.1"


@pytest.mark.parametrize(
    "step",
    [
        {"fn": "replace", "args": {"pattern": "(", "replacement": "x"}},
        {"fn": "replace", "args": {"replacement": "a"}},
        {"fn": "trim", "args": {"bogus": 1}},
    ],
)
def test_invalid_post_args(step):
    issue = find(run(post_field("str", [step])), "invalid_post_args")
    assert issue.path == "models.A.fields.extra.post.0"


def test_too_many_steps_is_invalid_post_args():
    data = post_field("str", [{"fn": "trim"}] * 11)
    issue = find(run(data), "invalid_post_args")
    assert issue.path == "models.A.fields.extra.post"


def test_post_type_mismatch_chain_and_output():
    data = post_field("str", [{"fn": "number"}, {"fn": "trim"}])
    assert find(run(data), "post_type_mismatch").path == "models.A.fields.extra.post.1"
    data = post_field("str", [{"fn": "number"}])
    assert find(run(data), "post_type_mismatch").path == "models.A.fields.extra.post.0"


def test_post_split_needs_a_list_and_join_a_scalar():
    data = post_field("str", [{"fn": "split", "args": {"separators": [","]}}])
    assert "post_type_mismatch" in codes(run(data))
    data = post_field("list[str]", [{"fn": "join", "args": {"separator": ","}}])
    assert "post_type_mismatch" in codes(run(data))


def test_clear_if_empty_needs_nullable_or_list():
    data = post_field("str", [{"fn": "clear_if_empty", "args": {"fields": ["name"]}}])
    assert find(run(data), "post_type_mismatch").path == "models.A.fields.extra.post.0"
    data = post_field("str | None", [{"fn": "clear_if_empty", "args": {"fields": ["name"]}}])
    data["models"]["A"]["fields"]["extra"]["default"] = None
    assert run(data) == []


def test_clear_if_empty_unknown_field_and_inherited_field():
    data = post_field("str | None", [{"fn": "clear_if_empty", "args": {"fields": ["ghost"]}}])
    assert find(run(data), "invalid_post_args").path == "models.A.fields.extra.post.0"
    data = make()
    data["models"]["B"] = {
        "extends": "A",
        "doc": "b",
        "fields": {
            "other": {
                "type": "str | None",
                "default": None,
                "description": "o",
                "post": [{"fn": "clear_if_empty", "args": {"fields": ["name"]}}],
            }
        },
    }
    assert errors(run(data)) == []


def test_post_not_checked_when_type_is_invalid():
    issues = run(post_field("list[", [{"fn": "shout"}]))
    assert codes(issues) == ["invalid_type"]


def clear_rule(*deps: str) -> dict:
    return {
        "type": "str | None",
        "default": None,
        "description": "d",
        "post": [{"fn": "clear_if_empty", "args": {"fields": list(deps)}}],
    }


def test_post_dependency_cycle_reported_once():
    data = make()
    fields = data["models"]["A"]["fields"]
    fields["a"] = clear_rule("b")
    fields["b"] = clear_rule("c")
    fields["c"] = clear_rule("a")
    fields["d"] = clear_rule("a")
    issues = [i for i in run(data) if i.code == "post_dependency_cycle"]
    assert [i.path for i in issues] == ["models.A.fields.a.post"]


def test_post_dependency_chain_without_cycle():
    data = make()
    fields = data["models"]["A"]["fields"]
    fields["a"] = clear_rule("name")
    fields["b"] = clear_rule("a")
    assert run(data) == []


# --- Selectable -------------------------------------------------------------------------


def test_selectable_empty():
    assert find(run(edit(make(), ["selectable"], [])), "selectable_empty").path == "selectable"


def test_unknown_selectable():
    data = edit(make(), ["selectable"], ["A", "Ghost"])
    assert find(run(data), "unknown_selectable").path == "selectable.1"


# --- Limits -----------------------------------------------------------------------------


def test_limits_size():
    issues = run(make(), limits=SpecLimits(max_bytes=50))
    assert find(issues, "limits_exceeded").path == ""


def test_limits_models():
    data = make()
    data["models"]["B"] = {"base": "plain", "doc": "b"}
    issues = run(data, limits=SpecLimits(max_models=1))
    assert find(issues, "limits_exceeded").path == "models"


def test_limits_fields_per_model():
    data = with_field(type="str")
    issues = run(data, limits=SpecLimits(max_fields_per_model=1))
    assert find(issues, "limits_exceeded").path == "models.A.fields"


def chain_spec(length: int) -> dict:
    data = make()
    data["models"] = {}
    for i in range(length):
        fields = {"name": {"type": "str", "description": "n", "graph": {"entity_label": "T"}}}
        if i + 1 < length:
            fields["next"] = {"type": f"M{i + 1}", "description": "n"}
        data["models"][f"M{i}"] = {"base": "plain", "doc": "m", "fields": fields}
    data["selectable"] = ["M0"]
    return data


def test_limits_depth():
    data = chain_spec(4)
    assert run(data, limits=SpecLimits(max_depth=3)) == []
    issues = run(data, limits=SpecLimits(max_depth=2))
    assert find(issues, "limits_exceeded").path == "selectable.0"


def test_recursive_models_do_not_loop_in_depth_check():
    data = with_field(type="list[A]")
    data["models"]["A"]["fields"]["extra"]["default"] = []
    assert run(data) == []


# --- Warnings ---------------------------------------------------------------------------


def test_missing_description_warnings():
    data = make()
    del data["models"]["A"]["doc"]
    del data["models"]["A"]["fields"]["name"]["description"]
    issues = run(data)
    assert {(i.code, i.path) for i in issues} == {
        ("missing_description", "models.A.doc"),
        ("missing_description", "models.A.fields.name.description"),
    }
    assert all(i.severity == "warning" for i in issues)


def test_unreachable_model():
    data = make()
    data["models"]["Lonely"] = {"base": "plain", "doc": "l"}
    issue = find(run(data), "unreachable_model")
    assert issue.path == "models.Lonely"
    assert issue.severity == "warning"


def test_reachable_through_fields_one_of_and_extends():
    data = one_of_spec()
    data["models"]["Base"] = {"base": "plain", "doc": "b"}
    data["models"]["Cat"]["extends"] = "Base"
    del data["models"]["Cat"]["base"]
    assert "unreachable_model" not in codes(run(data))


def test_no_entity_label_warning():
    data = edit(make(), ["models", "A", "fields", "name", "graph"], DELETE)
    issue = find(run(data), "no_entity_label")
    assert issue.severity == "warning"
    assert issue.path == "models"


# --- Helpers ----------------------------------------------------------------------------


def test_has_errors_ignores_warnings():
    warning = SpecIssue("x", "warning", "m", "")
    error = SpecIssue("x", "error", "m", "")
    assert has_errors([warning]) is False
    assert has_errors([warning, error]) is True


def test_issues_are_frozen():
    with pytest.raises(AttributeError):
        SpecIssue("x", "error", "m", "").code = "y"  # type: ignore[misc]


def test_issue_order_follows_the_document():
    data = make()
    data["theme"]["path"] = "Bad"
    data["models"]["A"]["fields"]["name"]["type"] = "Ghost"
    data["selectable"] = ["Nope"]
    assert codes(errors(run(data))) == [
        "invalid_theme_path",
        "unknown_type_reference",
        "unknown_selectable",
    ]


# --- available_themes_from_classes ------------------------------------------------------


class Color(enum.Enum):
    RED = "red"


class Shade(enum.StrEnum):
    DARK = "dark"


class Part(BaseModel):
    ref: str


class Whole(BaseModel):
    color: Color | None = None
    shades: list[Shade] = []
    parts: list[Part] = []


class Child(Whole):
    extra: str = ""


def test_available_themes_from_classes():
    info = available_themes_from_classes("x/y", [Whole, Part, Child], depends_on=["base"])
    assert info.path == "x/y"
    assert info.models == {
        "Whole": ("color", "shades", "parts"),
        "Part": ("ref",),
        "Child": ("color", "shades", "parts", "extra"),
    }
    assert info.enums == ("Color", "Shade")
    assert info.depends_on == ("base",)
    assert info.archived is False


def test_available_themes_from_classes_empty():
    info = available_themes_from_classes("t", [])
    assert info.models == {} and info.enums == () and info.depends_on == ()


def test_normalization_source_of_a_profile_field_is_not_judged():
    """A profile (not ``plain``) brings fields the validator cannot see: its sources are not checked."""
    data = normalization_spec("Sub", ["name", "ghost"])
    data["models"]["A"]["base"] = "ctd"
    data["models"]["A"]["metadata"] = {"NTA_SECTIONS": ["x"]}
    assert not [i for i in run(data) if i.code == "unknown_normalization_source"]
    data["models"]["A"]["base"] = "plain"
    data["models"]["A"].pop("metadata", None)
    assert [i for i in run(data) if i.code == "unknown_normalization_source"]
