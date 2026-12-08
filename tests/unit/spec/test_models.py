"""ThemeSpec models: loading, round trip and strictness."""

import pytest
from pydantic import ValidationError

from scinr.newton.spec.io import dump_theme_spec, load_theme_spec
from scinr.newton.spec.models import FieldSpec, ModelSpec, PostStep, ThemeSpec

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
        description: "Type of stability study: ..."
      nta_section:
        type: "list[str]"
        default: ["3.2.S.7.3", "3.2.P.8.3"]
        graph:
          instance_relationships:
            - target_model: CTDSectionSpec
              join_via: { nta_section: ctd_code }
              rel_type: SPECIFIED_IN
  StabilitySection:
    base: ctd_extraction
    doc: "..."
    fields:
      studies: { type: "list[StabilityStudy]", default: [], description: "..." }
selectable: [StabilitySection]
"""


def _minimal(**field):
    return {
        "spec_version": 1,
        "theme": {"path": "t", "description": "d"},
        "models": {"M": {"fields": {"f": field}}},
    }


def test_functional_example_loads():
    spec = load_theme_spec(FUNCTIONAL_EXAMPLE)
    assert isinstance(spec, ThemeSpec)
    assert spec.theme.path == "stability"
    assert list(spec.models) == ["StabilityStudy", "StabilitySection"]
    field = spec.models["StabilityStudy"].fields["nta_section"]
    rel = field.graph.instance_relationships[0]
    assert rel.join_via == {"nta_section": "ctd_code"}
    assert spec.selectable == ["StabilitySection"]


def test_post_field_round_trips_unchanged():
    data = _minimal(
        type="float | None",
        default=None,
        post=[{"fn": "trim"}, {"fn": "number", "args": {"decimal": ","}}],
    )
    spec = load_theme_spec(data)
    steps = spec.models["M"].fields["f"].post
    assert steps == [PostStep(fn="trim"), PostStep(fn="number", args={"decimal": ","})]
    assert load_theme_spec(dump_theme_spec(spec)).model_dump(
        mode="json", exclude_unset=True
    ) == spec.model_dump(mode="json", exclude_unset=True)
    assert spec.model_dump(mode="json", exclude_unset=True)["models"]["M"]["fields"]["f"][
        "post"
    ] == [{"fn": "trim"}, {"fn": "number", "args": {"decimal": ","}}]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(extra=1),
        lambda d: d["theme"].update(extra=1),
        lambda d: d["models"]["M"].update(extra=1),
        lambda d: d["models"]["M"]["fields"]["f"].update(extra=1),
        lambda d: d["models"]["M"]["fields"]["f"].update(graph={"unknown_key": 1}),
        lambda d: d["models"]["M"]["fields"]["f"].update(post=[{"fn": "trim", "extra": 1}]),
    ],
)
def test_unknown_key_fails_at_any_level(mutate):
    data = _minimal(type="str")
    mutate(data)
    with pytest.raises(ValidationError):
        ThemeSpec.model_validate(data)


def test_has_default_distinguishes_missing_from_null():
    required = FieldSpec.model_validate({"type": "str"})
    nullable = FieldSpec.model_validate({"type": "str | None", "default": None})
    assert required.has_default() is False
    assert nullable.has_default() is True
    assert nullable.default is None


def test_collections_are_not_shared_between_instances():
    a, b = ModelSpec(), ModelSpec()
    a.fields["x"] = FieldSpec(type="str")
    assert b.fields == {}
