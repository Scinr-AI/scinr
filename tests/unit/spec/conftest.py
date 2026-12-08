"""Fixtures of the translator tests: sample themes copied to a temporary package root."""

import shutil
import sys
from pathlib import Path

import pytest

from scinr.newton import configure
from scinr.newton.spec.bases import _reset_model_bases_for_tests, register_model_base
from scinr.newton.utils.theme_registry import get_theme_registry

FIXTURES = Path(__file__).parent / "fixtures"
NEO = {"neo4j_user": "neo4j", "neo4j_password": "pw"}

BASE_MODELS = '''
from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class Color(StrEnum):
    RED = "red"
    BLUE = "blue"


class Shared(BaseModel):
    """Shared by other themes."""

    code: str | None = Field(default=None, description="Code.")
    color: Color | None = Field(default=None, description="Color.")
'''

CHILD_PROFILE = '''
from sample_profiles import SampleProfile


class ChildProfile(SampleProfile):
    """Profile that lives inside the theme package."""
'''

CHILD_MODELS = '''
from __future__ import annotations

from deps_pkg.base_theme.models import Color, Shared
from pydantic import Field

from .base import ChildProfile


class Kid(Shared):
    """A kid."""

    nickname: str | None = Field(default=None, description="Nickname.")


class Toy(ChildProfile):
    """A toy."""

    owner: Kid | None = Field(default=None, description="Owner.")
    color: Color | None = Field(default=None, description="Color.")
'''


def _catalog(models: list[str], description: str) -> str:
    names = ", ".join(models)
    return (
        "from __future__ import annotations\n\n"
        f"from .models import {names}\n\n"
        f'THEME_DESCRIPTION: str = "{description}"\n'
        f"SELECTABLE_MODELS: list[type] = [{names}]\n"
    )


def _forget_modules(*prefixes: str) -> None:
    for name in list(sys.modules):
        if any(name == p or name.startswith(p + ".") for p in prefixes):
            del sys.modules[name]


@pytest.fixture(scope="module")
def sample_root(tmp_path_factory):
    """A package root with ``sample_theme`` (a copy of the fixture) and ``sample_profiles``."""
    root = tmp_path_factory.mktemp("sample_root")
    shutil.copytree(
        FIXTURES / "sample_theme",
        root / "sample_theme",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    (root / "sample_theme" / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy(FIXTURES / "sample_profiles.py", root)
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(root))
        yield root
    _forget_modules("sample_theme", "sample_profiles")


@pytest.fixture(scope="module")
def deps_root(sample_root, tmp_path_factory):
    """Two themes in one package: ``child_theme`` extends and uses models of ``base_theme``."""
    root = tmp_path_factory.mktemp("deps_root")
    package = root / "deps_pkg"
    for theme, files in {
        "base_theme": {
            "models.py": BASE_MODELS,
            "catalog.py": _catalog(["Shared"], "Shared models"),
        },
        "child_theme": {
            "base.py": CHILD_PROFILE,
            "models.py": CHILD_MODELS,
            "catalog.py": _catalog(["Toy"], "Child models"),
        },
    }.items():
        (package / theme).mkdir(parents=True)
        (package / theme / "__init__.py").write_text("", encoding="utf-8")
        for name, text in files.items():
            (package / theme / name).write_text(text, encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(root))
        yield root
    _forget_modules("deps_pkg")


@pytest.fixture
def sample_profile(sample_root):
    """Registers ``SampleProfile`` as the profile ``sample_profile``."""
    import sample_profiles

    _reset_model_bases_for_tests()
    register_model_base("sample_profile", sample_profiles.SampleProfile)
    yield sample_profiles.SampleProfile
    _reset_model_bases_for_tests()


@pytest.fixture
def sample_node(sample_root, sample_profile):
    """The ``ThemeNode`` of the sample theme, loaded from its folder."""
    configure(**NEO, extra_models_paths=[sample_root])
    return get_theme_registry()._themes["sample_theme"]


@pytest.fixture
def sample_files():
    """The source files of the sample theme, by relative path."""
    folder = FIXTURES / "sample_theme"
    return {
        name: (folder / name).read_text(encoding="utf-8") for name in ("catalog.py", "models.py")
    }


@pytest.fixture
def deps_nodes(deps_root, sample_profile):
    """``(base_node, child_node)`` loaded from the dependency fixture; ``ChildProfile`` is registered."""
    configure(**NEO, extra_models_paths=[deps_root])
    registry = get_theme_registry()
    base, child = registry._themes["deps_pkg/base_theme"], registry._themes["deps_pkg/child_theme"]
    import deps_pkg.child_theme.base as child_base

    register_model_base("child_profile", child_base.ChildProfile)
    return base, child
