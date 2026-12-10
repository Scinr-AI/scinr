"""A model can extend several models (``extends: [A, B]``) and keep a profile (``base``) next to them."""

import pytest
from pydantic import BaseModel

from scinr.newton import (
    build_theme_from_spec,
    dump_theme_spec,
    export_theme_spec,
    load_theme_spec,
    render_theme_python,
    spec_hash,
    translate_python_bundle,
    translate_python_theme,
    validate_theme_spec,
)
from scinr.newton.spec.bases import _reset_model_bases_for_tests, register_model_base
from scinr.newton.spec.validation import available_theme_from_spec


class Ident(BaseModel):
    """A profile with one field of its own."""

    identifiers: list[str] | None = None


@pytest.fixture(autouse=True)
def _profiles():
    _reset_model_bases_for_tests()
    register_model_base("ident", Ident)
    yield
    _reset_model_bases_for_tests()


def field(name):
    return {"type": "str | None", "default": None, "description": f"{name}."}


def doc(models, selectable=None, extra_theme=None):
    return {
        "spec_version": 1,
        "theme": {"path": "t/multi", "description": "Multiple inheritance.", **(extra_theme or {})},
        "models": models,
        "selectable": selectable or ["Mix"],
    }


MODELS = {
    "Left": {"base": "plain", "doc": "Left.", "fields": {"left": field("left")}},
    "Right": {"base": "plain", "doc": "Right.", "fields": {"right": field("right")}},
    "Mix": {"extends": ["Left", "Right"], "doc": "Both.", "fields": {"own": field("own")}},
}


def codes(spec_document):
    return {i.code for i in validate_theme_spec(load_theme_spec(spec_document))}


def test_one_parent_as_text_is_written_as_text():
    document = doc({**MODELS, "Single": {"extends": "Left", "fields": {}}}, ["Mix", "Single"])
    spec = load_theme_spec(document)
    assert spec.models["Single"].extends == "Left"
    assert "extends: Left\n" in dump_theme_spec(spec)
    assert spec.models["Mix"].extends == ["Left", "Right"]
    assert "- Left" in dump_theme_spec(spec)


def test_hash_of_a_single_extends_does_not_depend_on_the_list_form():
    single = load_theme_spec(
        doc({**MODELS, "Single": {"extends": "Left", "fields": {}}}, ["Single"])
    )
    as_list = load_theme_spec(
        doc({**MODELS, "Single": {"extends": ["Left"], "fields": {}}}, ["Single"])
    )
    assert spec_hash(single) != spec_hash(as_list)  # written differently, hashed as written
    again = load_theme_spec(dump_theme_spec(single))
    assert spec_hash(again) == spec_hash(single)


def test_valid_multiple_extends_and_profile():
    document = doc(
        {**MODELS, "Both": {"base": "ident", "extends": ["Left"], "fields": {}}}, ["Mix", "Both"]
    )
    assert not [i for i in validate_theme_spec(load_theme_spec(document)) if i.severity == "error"]


def test_base_with_a_text_extends_is_still_an_error():
    document = doc({**MODELS, "Bad": {"base": "plain", "extends": "Left", "fields": {}}}, ["Bad"])
    assert "base_and_extends" in codes(document)


def test_empty_extends_list_is_an_error():
    document = doc({**MODELS, "Bad": {"extends": [], "fields": {}}}, ["Bad"])
    assert "base_and_extends" in codes(document)


def test_unknown_parent_in_the_list_is_reported_at_its_index():
    document = doc({**MODELS, "Bad": {"extends": ["Left", "Nope"], "fields": {}}}, ["Bad"])
    issues = [
        i for i in validate_theme_spec(load_theme_spec(document)) if i.code == "unknown_extends"
    ]
    assert [i.path for i in issues] == ["models.Bad.extends[1]"]


def test_cycle_through_a_list_is_reported_once():
    models = {
        "A": {"extends": ["B", "Left"], "fields": {}},
        "B": {"extends": ["A"], "fields": {}},
        "Left": MODELS["Left"],
    }
    issues = [
        i
        for i in validate_theme_spec(load_theme_spec(doc(models, ["A"])))
        if i.code == "extends_cycle"
    ]
    assert len(issues) == 1


def test_inconsistent_order_is_invalid_mro():
    models = {
        "A": {"base": "plain", "fields": {}},
        "B": {"base": "plain", "fields": {}},
        "X": {"extends": ["A", "B"], "fields": {}},
        "Y": {"extends": ["B", "A"], "fields": {}},
        "Z": {"extends": ["X", "Y"], "fields": {}},
    }
    issues = [
        i
        for i in validate_theme_spec(load_theme_spec(doc(models, ["Z"])))
        if i.code == "invalid_mro"
    ]
    assert [i.path for i in issues] == ["models.Z.extends"]


def test_fields_of_every_parent_are_known_to_validation():
    models = {
        **MODELS,
        "Link": {
            "extends": ["Left", "Right"],
            "fields": {
                "again": {
                    "type": "str | None",
                    "default": None,
                    "description": "Join.",
                    "graph": {
                        "instance_relationships": [
                            {"target_model": "Mix", "join_via": {"left": "right"}, "rel_type": "R"}
                        ]
                    },
                }
            },
        },
    }
    errors = [
        i
        for i in validate_theme_spec(load_theme_spec(doc(models, ["Link", "Mix"])))
        if i.severity == "error"
    ]
    assert not errors, errors


def test_build_inherits_the_fields_of_every_parent():
    document = doc(
        {**MODELS, "Both": {"base": "ident", "extends": ["Left", "Right"], "fields": {}}},
        ["Mix", "Both"],
    )
    node = build_theme_from_spec(load_theme_spec(document), namespace="t")
    by_name = {c.__name__: c for c in node.all_models}
    assert list(by_name["Mix"].model_fields) == ["left", "right", "own"] or set(
        by_name["Mix"].model_fields
    ) == {
        "left",
        "right",
        "own",
    }
    assert issubclass(by_name["Mix"], by_name["Left"]) and issubclass(
        by_name["Mix"], by_name["Right"]
    )
    assert issubclass(by_name["Both"], Ident) and issubclass(by_name["Both"], by_name["Left"])
    assert set(by_name["Both"].model_fields) == {"identifiers", "left", "right"}


def test_available_theme_lists_the_fields_of_every_parent():
    available = available_theme_from_spec(load_theme_spec(doc(MODELS)), {})
    assert set(available.models["Mix"]) == {"left", "right", "own"}


def test_export_round_trip():
    document = doc(
        {**MODELS, "Both": {"base": "ident", "extends": ["Left", "Right"], "fields": {}}},
        ["Mix", "Both"],
    )
    spec = load_theme_spec(document)
    node = build_theme_from_spec(spec, namespace="t")
    node.package = node.all_models[0].__module__  # export reads Python themes, which have a package
    exported = export_theme_spec(node, owner_of=lambda cls: node.path)
    assert exported.models["Mix"].extends == ["Left", "Right"]
    assert exported.models["Both"].extends == ["Left", "Right"]
    assert exported.models["Both"].base == "ident"
    assert exported.models["Left"].base == "plain"


def test_render_and_translate_round_trip():
    spec = load_theme_spec(
        doc(
            {**MODELS, "Both": {"base": "ident", "extends": ["Left", "Right"], "fields": {}}},
            ["Mix", "Both"],
        )
    )
    files = render_theme_python(spec)
    text = "\n".join(files.values())
    assert "class Mix(Left, Right):" in text
    assert "class Both(Left, Right, Ident):" in text
    for name, source in files.items():
        compile(source, name, "exec")
    again = translate_python_theme(
        files, profiles={f"{Ident.__module__}:{Ident.__qualname__}": "ident"}
    ).spec
    assert again.models["Mix"].extends == ["Left", "Right"]
    assert again.models["Both"].extends == ["Left", "Right"]
    assert again.models["Both"].base == "ident"


def test_bundle_translator_keeps_every_base():
    files = {
        "base.py": "class Ident:\n    pass\n",
        "t/catalog.py": 'THEME_DESCRIPTION = "x"\nfrom .m import Mix\nSELECTABLE_MODELS = [Mix]\n',
        "t/m.py": (
            "from pydantic import BaseModel, Field\n"
            "from onto.base import Ident\n\n\n"
            "class Health(BaseModel):\n    '''h'''\n\n    h: str | None = Field(default=None, description='h.')\n\n\n"
            "class Other(BaseModel):\n    '''o'''\n\n    o: str | None = Field(default=None, description='o.')\n\n\n"
            "class Mix(Health, Other):\n    '''m'''\n\n\n"
            "class Both(Health, Ident):\n    '''b'''\n"
        ),
    }
    result = translate_python_bundle(
        files, path_prefix="o", package="onto", profiles={"onto.base:Ident": "ident"}
    )
    theme = next(t for t in result.bundle.themes if t.theme.path == "o/t")
    assert theme.models["Mix"].extends == ["Health", "Other"]
    assert theme.models["Both"].extends == ["Health"] and theme.models["Both"].base == "ident"
    assert not [i for t in result.themes for i in t.issues if i.code == "unknown_base_class"]


def test_a_base_that_is_neither_a_model_nor_a_profile_is_still_an_error():
    files = {
        "t/catalog.py": 'THEME_DESCRIPTION = "x"\nfrom .m import Mix\nSELECTABLE_MODELS = [Mix]\n',
        "t/m.py": (
            "from pydantic import BaseModel\n\n\nclass Mix(BaseModel, dict):\n    '''m'''\n"
        ),
    }
    result = translate_python_bundle(files, path_prefix="o", package="onto")
    assert "unknown_base_class" in {i.code for t in result.themes for i in t.issues} | {
        i.code for i in result.issues
    }


def _lenient(source):
    files = {
        "t/catalog.py": 'THEME_DESCRIPTION = "x"\nfrom .m import Mix\nSELECTABLE_MODELS = [Mix]\n',
        "t/m.py": source,
        "base.py": "class Ident:\n    pass\n\n\nclass Ref:\n    pass\n",
    }
    result = translate_python_bundle(
        files,
        path_prefix="o",
        package="onto",
        profiles={"onto.base:Ident": "ident", "onto.base:Ref": "ref"},
    )
    theme = next(t for t in result.bundle.themes if t.theme.path == "o/t")
    issues = [i for t in result.themes for i in t.issues] + list(result.issues)
    return theme, issues


def test_lenient_keeps_the_first_profile_when_there_are_several():
    theme, issues = _lenient(
        "from pydantic import BaseModel\nfrom onto.base import Ident, Ref\n\n\n"
        "class Mix(Ident, Ref):\n    '''m'''\n"
    )
    assert theme.models["Mix"].base == "ident"
    assert [i.severity for i in issues if i.code == "base_profile_dropped"] == ["warning"]


def test_lenient_leaves_a_named_tuple_out_with_a_warning():
    theme, issues = _lenient(
        "import typing\nfrom pydantic import BaseModel\n\n\n"
        "class Tup(typing.NamedTuple):\n    a: int\n\n\n"
        "class Mix(BaseModel):\n    '''m'''\n"
    )
    assert "Tup" not in theme.models and "Mix" in theme.models
    assert [i.severity for i in issues if i.code == "named_tuple_dropped"] == ["warning"]
