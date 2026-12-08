"""Theme registry: themes loaded from extra roots and entry points.

Nested themes are registered once, by full path, as user themes; there is no
false "overrides a built-in theme" warning; entry-point themes load their own
``catalog.py``; ``enabled_user_themes=[]`` means "no user themes".
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

from scinr.newton.exceptions import ConfigurationError
from scinr.newton.utils.theme_registry import ThemeRegistry

CATALOG = '''
from pydantic import BaseModel

THEME_DESCRIPTION = "{description}"


class {model}(BaseModel):
    """A test model."""

    name: str | None = None


SELECTABLE_MODELS = [{model}]
'''


def _write_catalog(folder: Path, model: str, description: str = "A test theme") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "catalog.py").write_text(
        CATALOG.format(model=model, description=description), encoding="utf-8"
    )


@pytest.fixture
def roots(tmp_path: Path) -> tuple[Path, Path]:
    models = tmp_path / "models"
    extra = tmp_path / "extra"
    _write_catalog(models / "default", "UnusedDefaultModel")
    _write_catalog(extra / "alpha", "AlphaModel")
    _write_catalog(extra / "alpha" / "beta", "BetaModel")
    _write_catalog(extra / "group" / "gamma", "GammaModel")
    return models, extra


def _registry(roots: tuple[Path, Path], **kwargs) -> ThemeRegistry:
    models, extra = roots
    return ThemeRegistry(models_root=models, extra_models_roots=[extra], **kwargs)


def test_nested_themes_are_registered_once_by_full_path(roots):
    registry = _registry(roots)
    assert registry.get_all_theme_paths() == ["alpha", "alpha/beta", "default", "group/gamma"]


def test_nested_themes_are_user_themes(roots):
    registry = _registry(roots)
    assert registry._user_theme_paths == {"alpha", "alpha/beta", "group/gamma"}


def test_no_false_override_warning(roots, caplog):
    with caplog.at_level(logging.WARNING):
        _registry(roots)
    assert not [r for r in caplog.records if "overrides a built-in" in r.getMessage()]


def test_real_override_warns_once_and_wins(roots, caplog):
    _, extra = roots
    _write_catalog(extra / "default", "ExtraDefaultModel")
    with caplog.at_level(logging.WARNING):
        registry = _registry(roots)
    overrides = [r for r in caplog.records if "overrides a built-in" in r.getMessage()]
    assert len(overrides) == 1
    node = registry._themes["default"]
    assert registry.get_valid_model_classes(node) == ["ExtraDefaultModel"]


def test_enabled_user_themes_accepts_nested_path(roots):
    registry = _registry(roots, enabled_user_themes=["alpha/beta"])
    assert registry.get_all_theme_paths() == ["alpha/beta", "default"]


def test_enabled_user_themes_rejects_bare_name(roots):
    with pytest.raises(ConfigurationError):
        _registry(roots, enabled_user_themes=["gamma"])


def test_enabled_user_themes_empty_means_no_user_themes(roots):
    registry = _registry(roots, enabled_user_themes=[])
    assert registry.get_all_theme_paths() == ["default"]
    assert registry._user_theme_paths == set()


def test_enabled_base_themes_empty_still_raises(roots):
    with pytest.raises(ConfigurationError):
        _registry(roots, enabled_base_themes=[])


def test_entry_point_theme_loads_its_own_catalog(roots, tmp_path, monkeypatch, caplog):
    import importlib.metadata

    pkg_root = tmp_path / "eppkg"
    pkg = pkg_root / "mypkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "delta").mkdir()
    (pkg / "delta" / "__init__.py").write_text("", encoding="utf-8")
    _write_catalog(pkg / "delta", "DeltaModel")
    monkeypatch.syspath_prepend(str(pkg_root))
    monkeypatch.delitem(sys.modules, "mypkg", raising=False)
    monkeypatch.delitem(sys.modules, "mypkg.delta", raising=False)
    monkeypatch.delitem(sys.modules, "mypkg.delta.catalog", raising=False)

    class _EntryPoint:
        name = "mypkg"
        value = "mypkg"

    def _entry_points(**kwargs):
        return [_EntryPoint()] if kwargs.get("group") == "scinr.newton.models" else []

    monkeypatch.setattr(importlib.metadata, "entry_points", _entry_points)

    models, _ = roots
    with caplog.at_level(logging.WARNING):
        registry = ThemeRegistry(models_root=models)

    assert "delta" in registry._themes
    assert registry.get_valid_model_classes(registry._themes["delta"]) == ["DeltaModel"]
    assert "delta" in registry._user_theme_paths
    assert not [r for r in caplog.records if "already exists" in r.getMessage()]


def test_package_is_filled_for_builtin_standalone_and_entry_point_themes(
    roots, tmp_path, monkeypatch
):
    import importlib.metadata

    registry = _registry(roots)
    assert registry._themes["alpha"].package == "_scinr_user_models.alpha"
    assert registry._themes["alpha/beta"].package == "_scinr_user_models.alpha.beta"

    from scinr.newton.utils.theme_registry import _BUILTIN_MODELS_ROOT

    builtin = ThemeRegistry(models_root=_BUILTIN_MODELS_ROOT)
    assert builtin._themes["default"].package == "scinr.newton.models.default"

    pkg_root = tmp_path / "eppkg2"
    pkg = pkg_root / "mypkg2"
    (pkg / "delta").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "delta" / "__init__.py").write_text("", encoding="utf-8")
    _write_catalog(pkg / "delta", "DeltaModel")
    monkeypatch.syspath_prepend(str(pkg_root))
    for name in ("mypkg2", "mypkg2.delta", "mypkg2.delta.catalog"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    class _EntryPoint:
        name = "mypkg2"
        value = "mypkg2"

    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda **kwargs: [_EntryPoint()] if kwargs.get("group") == "scinr.newton.models" else [],
    )
    models, _ = roots
    assert ThemeRegistry(models_root=models)._themes["delta"].package == "mypkg2.delta"
