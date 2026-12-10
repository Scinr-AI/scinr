"""The YAML examples of the theme specs guide validate, build and behave as the guide says."""

import re
from datetime import date
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

from scinr.newton.spec import (
    available_themes_from_classes,
    build_theme_from_spec,
    has_errors,
    list_post_functions,
    load_theme_spec,
    validate_theme_bundle,
    validate_theme_spec,
)
from scinr.newton.spec.bases import _reset_model_bases_for_tests, register_model_base
from scinr.newton.spec.build import _clear_spec_cache

GUIDE = Path(__file__).parents[3] / "docs" / "user-guides" / "theme-specs.md"
NAMESPACE = "docs_examples"

# Examples that use `post`: a sample of each is validated against the built classes.
# theme path -> list of (model, input, expected values of the validated object)
POST_SAMPLES: dict[str, list[tuple[str, dict, dict]]] = {
    "batches": [
        (
            "BatchRecord",
            {
                "variation_code": "B.1.a.1.a",
                "variation_type": "ia",
                "batch_size": "500.000 comp.",
                "countries": "Spain; France, Italy",
                "manufactured_on": "15/04/2023",
            },
            {
                "variation_code": "B.I.a.1(a)",
                "variation_type": "IAIN",
                "batch_size": 500000.0,
                "countries": ["Spain", "France", "Italy"],
                "manufactured_on": date(2023, 4, 15),
            },
        ),
        ("BatchRecord", {"variation_code": "B.I.a.1.a", "batch_size": "N/A"}, {"batch_size": None}),
        # Applying the chains to a value that is already clean changes nothing.
        (
            "BatchRecord",
            {"variation_code": "B.I.a.1(a)", "variation_type": "IAIN", "countries": ["Spain"]},
            {"variation_code": "B.I.a.1(a)", "variation_type": "IAIN", "countries": ["Spain"]},
        ),
    ],
    "expiry": [
        # Clearing propagates: no batch number clears the date, and then the label.
        (
            "Lot",
            {"batch_number": "  ", "expiry_date": "2025-01-31", "label": "Use before"},
            {"expiry_date": None, "label": None},
        ),
        ("Lot", {"expiry_date": "2025-01-31"}, {"expiry_date": None}),
        (
            "Lot",
            {"batch_number": "B1", "expiry_date": "2025-01-31", "label": "Use before"},
            {"expiry_date": date(2025, 1, 31), "label": "Use before"},
        ),
        (
            "Lot",
            {"batch_number": "B1", "serial_number": None, "units": ["a", "b"]},
            {"units": ["a", "b"]},
        ),
        ("Lot", {"serial_number": "", "units": ["a"]}, {"units": []}),
    ],
    "products": [
        # Record steps: placeholders go, the cell is split, the key is derived from the name...
        (
            "Product",
            {"name": "Café Bayer", "aliases": "Cafe; N/A; Bayer"},
            {"name": "Café Bayer", "aliases": ["Cafe", "Bayer"], "product_key": "cafe bayer"},
        ),
        # ...or from the first alias when there is no name.
        (
            "Product",
            {"name": "N/A", "aliases": ["Aspirin X"]},
            {"name": None, "product_key": "aspirin x"},
        ),
        # A key that is already there is kept (idempotent).
        ("Product", {"name": "Café", "product_key": "kept"}, {"product_key": "kept"}),
    ],
}


class CtdProfile(BaseModel):
    """Stand-in of a profile registered by the user's own package."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def _yaml_examples() -> list[str]:
    text = GUIDE.read_text(encoding="utf-8")
    blocks = re.findall(r"^```yaml\n(.*?)^```", text, flags=re.MULTILINE | re.DOTALL)
    return [block for block in blocks if block.startswith("spec_version:")]


def _example_id(block: str) -> str:
    return load_theme_spec(block).theme.path


EXAMPLES = _yaml_examples() if GUIDE.exists() else []
SPECS = {_example_id(block): block for block in EXAMPLES}


@pytest.fixture(autouse=True)
def profiles():
    _reset_model_bases_for_tests()
    _clear_spec_cache()
    register_model_base(
        "ctd_extraction",
        CtdProfile,
        description="Profile of the example package.",
        required_metadata={"NTA_SECTIONS": "list[str]"},
    )
    yield
    _reset_model_bases_for_tests()
    _clear_spec_cache()


def _build(path: str, built: dict | None = None):
    """Build the example `path` after the themes it depends on; return its node."""
    built = {} if built is None else built
    if path in built:
        return built[path]
    spec = load_theme_spec(SPECS[path])
    dependencies = {dep: _build(dep, built) for dep in spec.theme.depends_on}
    built[path] = build_theme_from_spec(spec, namespace=NAMESPACE, dependencies=dependencies)
    return built[path]


def _available(path: str) -> dict:
    """The themes the example `path` lists in `depends_on`, as the validator sees them."""
    available = {}
    pending = list(load_theme_spec(SPECS[path]).theme.depends_on)
    while pending:
        dep = pending.pop()
        if dep in available:
            continue
        depends_on = load_theme_spec(SPECS[dep]).theme.depends_on
        available[dep] = available_themes_from_classes(
            dep, _build(dep).all_models, depends_on=depends_on
        )
        pending.extend(depends_on)
    return available


def test_the_guide_has_examples():
    assert GUIDE.exists(), "docs/user-guides/theme-specs.md is missing"
    assert len(EXAMPLES) >= 6
    assert len(SPECS) == len(EXAMPLES), "two examples share a theme path"


@pytest.mark.parametrize("path", sorted(SPECS))
def test_example_validates(path):
    issues = validate_theme_spec(SPECS[path], available_themes=_available(path))
    errors = [issue for issue in issues if issue.severity == "error"]
    assert not has_errors(issues), errors


@pytest.mark.parametrize("path", sorted(SPECS))
def test_example_builds(path):
    node = _build(path)
    spec = load_theme_spec(SPECS[path])
    assert [cls.__name__ for cls in node.models] == spec.selectable


def test_post_examples_have_samples():
    with_post = {
        path
        for path, block in SPECS.items()
        if any(
            model.post or any(field.post for field in model.fields.values())
            for model in load_theme_spec(block).models.values()
        )
    }
    assert with_post, "the guide has no example with post"
    assert with_post == set(POST_SAMPLES), "every example with post needs samples here (and back)"


@pytest.mark.parametrize(
    ("path", "model", "data", "expected"),
    [(path, *sample) for path, samples in POST_SAMPLES.items() for sample in samples],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_post_example_samples(path, model, data, expected):
    classes = {cls.__name__: cls for cls in _build(path).all_models}
    validated = classes[model].model_validate(data)
    for name, value in expected.items():
        assert getattr(validated, name) == value, name


def _function_table_names() -> list[str]:
    text = GUIDE.read_text(encoding="utf-8")
    section = text.split("\n## Normalization functions", 1)[1].split("\n## ", 1)[0]
    return re.findall(r"^\| `([a-z_]+)` \|", section, flags=re.MULTILINE)


def test_function_table_lists_every_function():
    names = _function_table_names()
    assert sorted(names) == sorted(info.name for info in list_post_functions())
    assert len(names) == len(set(names))


def test_bundle_examples_validate():
    """The multi-theme examples of the guide (they start with ``bundle_version:``) have no errors."""
    text = GUIDE.read_text(encoding="utf-8")
    blocks = re.findall(r"^```yaml\n(.*?)^```", text, flags=re.MULTILINE | re.DOTALL)
    bundles = [block for block in blocks if block.startswith("bundle_version:")]
    assert bundles, "the guide has no bundle example"
    for block in bundles:
        assert validate_theme_bundle(block).has_errors() is False
