"""translate_python_theme: Python source turned into a specification without running it."""

import io
import zipfile

import pytest

from scinr.newton.spec import (
    TranslationResult,
    build_theme_from_spec,
    compare_model_classes,
    export_theme_spec,
    has_errors,
    spec_hash,
    translate_python_theme,
    translate_python_zip,
    validate_theme_spec,
)
from scinr.newton.spec.build import _clear_spec_cache


@pytest.fixture(autouse=True)
def _cache():
    _clear_spec_cache()
    yield
    _clear_spec_cache()


CATALOG = (
    'from .models import Item\nTHEME_DESCRIPTION = "Test " "theme"\nSELECTABLE_MODELS = [Item]\n'
)
HEADER = "from __future__ import annotations\nfrom pydantic import BaseModel, Field\n"


def translate(
    models: str, *, catalog: str = CATALOG, package: str | None = None
) -> TranslationResult:
    return translate_python_theme(
        {"catalog.py": catalog, "models.py": HEADER + models}, package=package
    )


def codes(result: TranslationResult) -> list[str]:
    return [i.code for i in result.issues]


def issue(result: TranslationResult, code: str):
    return next(i for i in result.issues if i.code == code)


def test_sample_theme_translates_to_the_exported_spec(sample_node, sample_files, sample_profile):
    exported = export_theme_spec(sample_node)
    zipped = _zip({f"sample_theme/{name}": text for name, text in sample_files.items()})
    result = translate_python_zip(zipped)
    assert result.issues == []
    assert result.spec is not None
    assert spec_hash(result.spec) == spec_hash(exported)
    built = build_theme_from_spec(result.spec, namespace="org_translate")
    import sample_theme.models as models

    original = {cls.__name__: getattr(models, cls.__name__) for cls in built.all_models}
    for cls in built.all_models:
        assert compare_model_classes(original[cls.__name__], cls) == [], cls.__name__


def test_theme_path_is_the_root_folder_or_uploaded_theme(sample_files, sample_profile):
    plain = translate_python_theme(sample_files)
    assert plain.spec.theme.path == "uploaded_theme"
    assert translate_python_zip(_zip(sample_files)).spec.theme.path == "uploaded_theme"
    assert (
        translate_python_zip(
            _zip({f"mine/{n}": t for n, t in sample_files.items()})
        ).spec.theme.path
        == "mine"
    )


def test_dependencies_and_profiles_in_the_theme_package(deps_nodes):
    _, child = deps_nodes
    files = {
        "catalog.py": (
            "from .models import Toy\nTHEME_DESCRIPTION = 'Child models'\nSELECTABLE_MODELS = [Toy]\n"
        ),
        "models.py": (
            "from __future__ import annotations\n"
            "from pydantic import Field\n"
            "from ..base_theme.models import Color, Shared\n"
            "from .base import ChildProfile\n\n"
            'class Kid(Shared):\n    """A kid."""\n    nickname: str | None = Field(default=None, description="Nickname.")\n\n'
            'class Toy(ChildProfile):\n    """A toy."""\n'
            '    owner: Kid | None = Field(default=None, description="Owner.")\n'
            '    color: Color | None = Field(default=None, description="Color.")\n'
        ),
    }
    result = translate_python_theme(files, package=child.package)
    assert result.issues == []
    spec = result.spec
    assert spec.theme.depends_on == ["deps_pkg/base_theme"]
    assert spec.models["Kid"].extends == "Shared"
    assert spec.models["Toy"].base == "child_profile"
    exported = export_theme_spec(child)
    assert spec_hash(spec.model_copy(update={"theme": exported.theme})) == spec_hash(exported)


def test_scinr_theme_deps_imports_are_dependencies():
    models = "from scinr_theme_deps.base.sub import Shared\n\nclass Item(Shared):\n    pass\n"
    result = translate(models)
    assert result.spec.theme.depends_on == ["base/sub"]
    assert result.spec.models["Item"].extends == "Shared"


def test_field_forms():
    result = translate(
        "from datetime import date\nfrom typing import Literal, Optional, List, Annotated\n"
        "class Item(BaseModel):\n"
        '    a: Optional[List[str]] = Field(default=None, description="a" "b")\n'
        '    b: "list[int]" = Field(default_factory=list)\n'
        "    c: Literal['x', 'y'] = 'x'\n"
        "    d: date | None = None\n"
        "    e: bool\n"
    )
    assert result.issues == []
    fields = result.spec.models["Item"].fields
    assert fields["a"].type == "list[str] | None" and fields["a"].description == "ab"
    assert fields["b"].type == "list[int]" and fields["b"].default == []
    assert fields["c"].type == 'Literal["x", "y"]' and fields["c"].default == "x"
    assert fields["d"].type == "date | None"
    assert not fields["e"].has_default()
    assert result.spec.models["Item"].base == "plain"


def test_enum_forms():
    result = translate(
        "from enum import Enum, StrEnum\n"
        'class Kind(StrEnum):\n    A = "a"\n    B = "b"\n\n'
        'class Mode(str, Enum):\n    ON = "on"\n\n'
        "class Item(BaseModel):\n    kind: Kind | None = None\n"
    )
    assert result.issues == []
    assert {n: e.values for n, e in result.spec.enums.items()} == {
        "Kind": ["a", "b"],
        "Mode": ["on"],
    }
    assert all(e.doc is None for e in result.spec.enums.values())


def test_translated_spec_is_valid():
    result = translate(
        "class Item(BaseModel):\n    name: str | None = Field(default=None, description='n')\n"
    )
    assert not has_errors(validate_theme_spec(result.spec))


def test_missing_catalog_gives_no_spec():
    result = translate_python_theme({"models.py": HEADER + "class Item(BaseModel):\n    pass\n"})
    assert result.spec is None
    assert codes(result) == ["missing_catalog"]


def test_catalog_in_a_subfolder_is_rejected():
    result = translate_python_theme(
        {
            "catalog.py": CATALOG,
            "models.py": HEADER + "class Item(BaseModel):\n    pass\n",
            "sub/catalog.py": CATALOG,
        }
    )
    assert issue(result, "nested_theme_not_supported").path == "sub/catalog.py:1"
    assert result.spec is not None


@pytest.mark.parametrize(
    ("models", "code", "line"),
    [
        (
            "class Item(BaseModel):\n    x: str | None = None\n\n    def clean(self):\n        return 1\n",
            "methods_not_supported",
            6,
        ),
        (
            "from pydantic import field_validator\n"
            "class Item(BaseModel):\n    x: str | None = None\n\n"
            "    @field_validator('x')\n    @classmethod\n    def clean(cls, v):\n        return v\n",
            "forbidden_import",
            3,
        ),
        (
            "from pydantic import AfterValidator\nfrom typing import Annotated\n"
            "class Item(BaseModel):\n    x: Annotated[str, AfterValidator(len)] = 'a'\n",
            "forbidden_import",
            3,
        ),
        ("import os\nclass Item(BaseModel):\n    pass\n", "forbidden_import", 3),
        (
            "import os\nclass Item(BaseModel):\n    x: str = os.getcwd()\n",
            "non_literal_value",
            5,
        ),
        (
            "from pydantic import ConfigDict\n"
            "class Item(BaseModel):\n    model_config = ConfigDict(extra='forbid')\n",
            "unsupported_model_config",
            5,
        ),
        ("print(1)\nclass Item(BaseModel):\n    pass\n", "unsupported_statement", 3),
        ("class Item(Unknown):\n    pass\n", "unknown_base_class", 3),
        (
            "from typing import Any\nclass Item(BaseModel):\n    x: Any = None\n",
            "forbidden_import",
            3,
        ),
        (
            "class Item(BaseModel):\n    x: dict = None\n",
            "unsupported_annotation",
            4,
        ),
        (
            "class Item(BaseModel):\n    x: list[str] = Field(default_factory=lambda: ['a'])\n",
            "unsupported_default_factory",
            4,
        ),
    ],
)
def test_rejections_name_the_file_and_line(models, code, line):
    result = translate(models)
    found = [i for i in result.issues if i.code == code]
    assert found, codes(result)
    assert any(i.path == f"models.py:{line}" for i in found), [i.path for i in found]


def test_a_broken_model_or_field_is_left_out_and_the_rest_translates():
    result = translate(
        "class Bad(BaseModel):\n    def f(self):\n        return 1\n\n"
        "class Item(BaseModel):\n    good: str | None = None\n    bad: dict = None\n"
    )
    assert "Bad" not in result.spec.models
    assert list(result.spec.models["Item"].fields) == ["good"]
    assert set(codes(result)) == {"methods_not_supported", "unsupported_annotation"}


def test_syntax_error_has_the_line():
    result = translate("class Item(BaseModel):\n    x = = 1\n")
    found = issue(result, "syntax_error")
    assert found.path.startswith("models.py:")
    assert found.severity == "error"


def test_the_code_is_never_run(tmp_path):
    marker = tmp_path / "ran"
    models = f"open({str(marker)!r}, 'w').write('x')\nclass Item(BaseModel):\n    pass\n"
    result = translate(models)
    assert "unsupported_statement" in codes(result)
    assert not marker.exists()


def test_post_validator_and_post_model_validator_are_read():
    result = translate(
        "from typing import Annotated\n"
        "from scinr.newton.spec import post_model_validator, post_validator\n"
        "class Item(BaseModel):\n"
        "    a: Annotated[str | None, post_validator([{'fn': 'trim'}], 'str | None')] = None\n"
        "    scinr_post_after = post_model_validator()\n"
    )
    assert result.issues == []
    steps = result.spec.models["Item"].fields["a"].post
    assert [s.fn for s in steps] == ["trim"]


def test_discriminated_union_and_class_vars():
    result = translate(
        "from typing import Annotated, ClassVar, Literal\n"
        "class A(BaseModel):\n    kind: Literal['a'] = 'a'\n\n"
        "class B(BaseModel):\n    kind: Literal['b'] = 'b'\n\n"
        "class Item(BaseModel):\n    NAMES: ClassVar[list[str]] = ['x']\n"
        "    pick: Annotated[A | B, Field(discriminator='kind')]\n"
    )
    assert result.issues == []
    item = result.spec.models["Item"]
    assert item.metadata == {"NAMES": ["x"]}
    assert item.fields["pick"].type.one_of == ["A", "B"]
    assert item.fields["pick"].type.discriminator == "kind"


def _zip(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def test_zip_with_a_parent_path_is_rejected():
    result = translate_python_zip(_zip({"catalog.py": CATALOG, "../x.py": "x = 1"}))
    assert "unsafe_path" in codes(result)
    assert result.spec is None


def test_zip_ignores_other_files_with_a_warning():
    result = translate_python_zip(
        _zip(
            {
                "catalog.py": CATALOG,
                "models.py": HEADER + "class Item(BaseModel):\n    pass\n",
                "notes.txt": "hello",
            }
        )
    )
    found = issue(result, "ignored_file")
    assert found.severity == "warning" and found.path == "notes.txt:1"
    assert result.spec is not None


def test_zip_limit_and_invalid_zip():
    big = _zip({"catalog.py": CATALOG, "models.py": "x = '" + "a" * 2000 + "'"})
    assert "limits_exceeded" in codes(translate_python_zip(big, max_bytes=1000))
    assert "invalid_zip" in codes(translate_python_zip(b"not a zip"))


def test_field_with_an_ellipsis_is_required():
    result = translate(
        "class Item(BaseModel):\n"
        '    """An item."""\n\n'
        '    name: str = Field(..., description="Name.")\n'
        '    code: str = Field(default=..., description="Code.")\n'
        '    note: str | None = Field(None, description="Note.")\n'
    )
    assert result.issues == []
    fields = result.spec.models["Item"].fields
    assert not fields["name"].has_default()
    assert not fields["code"].has_default()
    assert fields["note"].default is None and fields["note"].has_default()


def test_bare_ellipsis_default_is_required_too():
    result = translate('class Item(BaseModel):\n    """An item."""\n\n    name: str = ...\n')
    assert result.issues == []
    assert not result.spec.models["Item"].fields["name"].has_default()


def test_registered_profile_defined_in_the_theme_is_not_translated_nor_its_imports():
    """A profile registered by the host has Python code (validators, ``Any``): the upload is not asked for it."""
    from pydantic import BaseModel

    from scinr.newton.spec.bases import _reset_model_bases_for_tests, register_model_base

    class HostProfile(BaseModel):
        pass

    HostProfile.__module__ = "host_pkg.models"
    HostProfile.__qualname__ = "HostProfile"
    _reset_model_bases_for_tests()
    register_model_base("host_profile", HostProfile)
    try:
        result = translate_python_theme(
            {
                "catalog.py": CATALOG,
                "models.py": (
                    "from __future__ import annotations\n"
                    "from typing import Any, ClassVar\n"
                    "from pydantic import BaseModel, Field, model_validator\n\n"
                    "class HostProfile(BaseModel):\n"
                    '    """The host profile."""\n\n'
                    "    SECTIONS: ClassVar[list[str]] = []\n\n"
                    '    @model_validator(mode="before")\n'
                    "    @classmethod\n"
                    "    def _inject(cls, data: Any) -> Any:\n"
                    "        return data\n\n\n"
                    "class Item(HostProfile):\n"
                    '    """An item."""\n\n'
                    '    name: str | None = Field(default=None, description="Name.")\n'
                ),
            },
            package="host_pkg",
        )
    finally:
        _reset_model_bases_for_tests()
    assert result.issues == []
    assert result.spec.models["Item"].base == "host_profile"
    assert "HostProfile" not in result.spec.models


def test_enum_member_as_default_is_its_value():
    result = translate(
        "from enum import StrEnum\n\n\n"
        "class Level(StrEnum):\n"
        '    HIGH = "high"\n'
        '    LOW = "low"\n\n\n'
        "class Item(BaseModel):\n"
        '    """An item."""\n\n'
        '    level: Level = Field(default=Level.HIGH, description="Level.")\n'
        "    other: Level | None = Level.LOW\n"
    )
    assert result.issues == []
    fields = result.spec.models["Item"].fields
    assert fields["level"].default == "high"
    assert fields["other"].default == "low"


def test_enum_member_default_must_exist():
    result = translate(
        "from enum import StrEnum\n\n\n"
        "class Level(StrEnum):\n"
        '    HIGH = "high"\n\n\n'
        "class Item(BaseModel):\n"
        '    """An item."""\n\n'
        "    level: Level | None = Level.NOPE\n"
    )
    assert "non_literal_value" in codes(result)
