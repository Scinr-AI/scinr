"""
ThemeRegistry — dynamic discovery and management of annotation themes.

Scans the models/ directory for theme folders (those containing a catalog.py),
builds a tree of ThemeNode objects, and provides catalog lookup and graph export.

Convention for catalog.py files:
    THEME_DESCRIPTION: str         — one-line description for LLM classification
    SELECTABLE_MODELS: list[type]  — Pydantic classes usable as annotation targets

Usage:
    from utils.theme_registry import get_theme_registry
    registry = get_theme_registry()
    theme = registry.find_best_theme("structural_specs")
    catalog_block = registry.build_catalog_block(theme)

Custom user models:
    Pass extra_models_paths to configure() to scan additional directories:
        configure(llm=..., extra_models_paths=["/path/to/my/models"])
    User themes override built-in themes with the same path (warning is emitted).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from scinr.newton.utils.tenancy import GLOBAL_CATALOG_TENANT

if TYPE_CHECKING:
    from scinr.newton.spec.models import ThemeSpec

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class ThemeNode:
    """Represents one thematic domain discovered from a models/ subfolder."""

    path: str  # e.g. "pharmaceutical" or "structural_specs/nta"
    name: str  # folder name, e.g. "pharmaceutical"
    description: str  # from THEME_DESCRIPTION in catalog.py
    models: list[type]  # from SELECTABLE_MODELS in catalog.py
    children: dict[str, ThemeNode] = field(default_factory=dict)
    all_models: list[type] = field(
        default_factory=list
    )  # every class of the theme, not only the selectable ones
    source: str = "builtin"  # "builtin" | "path" | "entry_point" | "spec"
    spec_hash: str | None = None  # hash of the specification, for themes built from one
    package: str | None = (
        None  # module name of the theme without ".catalog" (None for specifications)
    )
    role: str = "selectable"  # "selectable" | "support"
    enums: dict[str, type] = field(
        default_factory=dict
    )  # enums defined by the theme (a specification may define some no model uses)

    def __repr__(self) -> str:
        model_names = [m.__name__ for m in self.models]
        return f"ThemeNode(path={self.path!r}, models={model_names})"


def collect_model_classes(models: Iterable[type]) -> list[type]:
    """
    Every Pydantic model class reachable from *models* through their fields.

    Breadth-first over ``model_fields`` (``list``, ``Optional``, unions and ``Annotated``
    included). The seeds come first, in order, with no repeats.
    """
    from scinr.newton.entity_extraction.model_resolver import _extract_model_classes

    result: list[type] = []
    seen: set[type] = set()
    queue: list[type] = list(models)
    while queue:
        cls = queue.pop(0)
        if cls in seen:
            continue
        seen.add(cls)
        result.append(cls)
        for field_info in getattr(cls, "model_fields", {}).values():
            queue.extend(_extract_model_classes(field_info.annotation))
    return result


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class ThemeRegistry:
    """
    Scans models/ recursively to discover theme folders and build a theme tree.

    A folder is a theme iff it contains a catalog.py.
    Nested theme folders (sub-themes) are supported to any depth.

    Support themes (specifications with ``theme.role: support``) are not offered:
    ``get_theme_list_for_prompt``, ``get_all_theme_paths`` and
    ``build_theme_section_for_extraction_prompt`` do not include them and they cannot be
    enabled. Their classes still resolve references (``get_resolution_classes``,
    ``theme_for_class``, ``catalog_tenant_for_class``).
    """

    def __init__(
        self,
        models_root: Path,
        extra_models_roots: list[Path] | None = None,
        enabled_base_themes: list[str] | None = None,
        enabled_user_themes: list[str] | None = None,
        user_theme_specs: list[ThemeSpec | dict] | None = None,
        spec_namespace: str | None = None,
        spec_tenant_id: str | None = None,
        user_theme_versions: dict[str, int] | None = None,
    ) -> None:
        self.models_root = models_root
        self._extra_roots: list[Path] = list(extra_models_roots or [])
        # Flat map: theme path → ThemeNode  (e.g. "structural_specs" → ThemeNode)
        self._themes: dict[str, ThemeNode] = {}
        # Track which theme paths came from user roots (for split filtering)
        self._user_theme_paths: set[str] = set()
        # Themes built from a specification, and the ones the user filter removed:
        # their classes still resolve references (decision I-13) but are not offered.
        self._spec_paths: set[str] = set()
        self._resolution_only: dict[str, ThemeNode] = {}
        # Support themes (role "support"): always resolution-only, never offered or enabled.
        self._support_paths: set[str] = set()
        # Catalog tenant and version of each specification theme. They live here and not in
        # the ThemeNode because the build cache shares one node between configurations.
        self._theme_tenants: dict[str, str] = {}
        self._theme_versions: dict[str, int] = {}
        # Top-level theme name → ThemeNode
        self._root_themes: dict[str, ThemeNode] = self._scan(models_root, prefix="")

        if enabled_base_themes is not None:
            self._apply_enabled_filter(enabled_base_themes, scope="builtin")

        self._discover_external_packages()
        self._scan_extra_roots()
        # Order: base scan -> base filter -> entry points -> extra roots -> specifications
        # -> user filter. Specifications go last so they can depend on every other theme and
        # so the user filter can keep the removed ones for resolution only.
        self._register_specs(user_theme_specs, spec_namespace, spec_tenant_id, user_theme_versions)

        if enabled_user_themes is not None:
            ignored = [t for t in enabled_user_themes if t in self._support_paths]
            if ignored:
                log.warning(
                    "Support themes are loaded only for their dependents; "
                    "ignoring %s in enabled_user_themes",
                    ignored,
                )
                # An all-support list is not "empty": the user themes stay filtered as asked.
                enabled_user_themes = [t for t in enabled_user_themes if t not in ignored]
            self._apply_enabled_filter(enabled_user_themes, scope="user")

        log.info(
            "ThemeRegistry: discovered %d themes: %s",
            len(self._themes),
            sorted(self._themes.keys()),
        )

    # ------------------------------------------------------------------
    # Scanning
    # ------------------------------------------------------------------

    def _scan(self, directory: Path, prefix: str) -> dict[str, ThemeNode]:
        """
        Recursively scan *directory* for theme folders.

        Returns a dict of {folder_name: ThemeNode} for the immediate children
        of *directory* that are themes (or whose descendants are themes).
        """
        result: dict[str, ThemeNode] = {}

        try:
            entries = sorted(directory.iterdir())
        except PermissionError:
            log.debug("ThemeRegistry: permission denied scanning '%s' — skipping.", directory)
            return result
        except FileNotFoundError:
            if directory == self.models_root:
                from scinr.newton.exceptions import ConfigurationError

                raise ConfigurationError(
                    f"Models directory '{directory}' does not exist. "
                    f"Ensure the package is installed correctly or create the directory."
                )
            return result

        for item in entries:
            if not item.is_dir():
                continue
            # Skip Python internals and hidden directories
            if item.name.startswith("_") or item.name.startswith("."):
                continue
            # Skip virtual environment directories
            if item.name in (".venv", "venv", "__pycache__", "node_modules"):
                continue

            theme_path = f"{prefix}{item.name}" if prefix else item.name
            catalog_file = item / "catalog.py"

            # Recurse into children regardless of whether this folder has catalog.py
            sub_prefix = f"{theme_path}/"
            children = self._scan(item, sub_prefix)

            if catalog_file.exists():
                # This folder IS a theme
                models, description, package = self._load_catalog(theme_path)
                node = ThemeNode(
                    path=theme_path,
                    name=item.name,
                    description=description,
                    models=models,
                    children=children,
                    all_models=collect_model_classes(models),
                    source="builtin",
                    package=package,
                )
                result[item.name] = node
                self._themes[theme_path] = node
                log.debug(
                    "ThemeRegistry: registered theme '%s' with %d models",
                    theme_path,
                    len(models),
                )
            else:
                # Not a theme itself, but propagate discovered children upward
                result.update(children)

        return result

    def _discover_external_packages(self) -> None:
        """Discover model packages registered via Python entry points."""
        try:
            import importlib.metadata

            eps = importlib.metadata.entry_points(group="scinr.newton.models")
        except Exception:
            return
        for ep in eps:
            try:
                import importlib as _importlib

                module = _importlib.import_module(ep.value)
                pkg_root = Path(module.__file__).parent
                external_themes = self._scan_external(pkg_root, prefix="", source="entry_point")
                for theme_path, node in external_themes.items():
                    if theme_path in self._themes:
                        log.warning(
                            "ThemeRegistry: external package '%s' defines theme '%s' "
                            "which already exists in built-in models. "
                            "Built-in theme takes precedence. "
                            "Rename the external theme to avoid conflicts.",
                            ep.name,
                            theme_path,
                        )
                    else:
                        self._themes[theme_path] = node
                        self._user_theme_paths.add(theme_path)
            except Exception as exc:
                log.warning(
                    "ThemeRegistry: failed to load external model package '%s': %s",
                    ep.name,
                    exc,
                )

    def _scan_extra_roots(self) -> None:
        """Scan user-supplied extra model directories.

        User themes take precedence over built-in themes with the same name,
        but a warning is emitted so the user is aware of the override.
        """
        for extra_root in self._extra_roots:
            if not extra_root.exists():
                log.warning(
                    "ThemeRegistry: extra_models_path '%s' does not exist — skipping.",
                    extra_root,
                )
                continue
            extra_themes = self._scan_external(extra_root, prefix="", source="path")
            for theme_path, node in extra_themes.items():
                if theme_path in self._themes and theme_path not in self._user_theme_paths:
                    log.warning(
                        "ThemeRegistry: user theme '%s' from '%s' overrides a built-in theme "
                        "with the same name. To use the built-in instead, remove '%s' from "
                        "extra_models_paths or rename your theme folder.",
                        theme_path,
                        extra_root,
                        theme_path,
                    )
                self._themes[theme_path] = node
                self._user_theme_paths.add(theme_path)
                log.debug(
                    "ThemeRegistry: registered user theme '%s' from '%s'",
                    theme_path,
                    extra_root,
                )

    def _register_specs(
        self,
        user_theme_specs: list[ThemeSpec | dict] | None,
        spec_namespace: str | None,
        spec_tenant_id: str | None,
        user_theme_versions: dict[str, int] | None,
    ) -> None:
        """Build the themes of the specifications, dependencies first, and register them."""
        if not user_theme_specs:
            return
        from scinr.newton.exceptions import ConfigurationError
        from scinr.newton.spec.build import build_theme_from_spec
        from scinr.newton.spec.io import load_theme_spec
        from scinr.newton.spec.models import ThemeSpec

        if spec_namespace is None:
            raise ConfigurationError(
                "user_theme_specs needs spec_namespace (for example 'org_<id>'): it keeps the "
                "classes of one organization apart from the others."
            )
        if spec_tenant_id is None:
            raise ConfigurationError(
                "user_theme_specs needs spec_tenant_id (the organization the catalog of these "
                "themes belongs to)."
            )
        specs = [s if isinstance(s, ThemeSpec) else load_theme_spec(s) for s in user_theme_specs]
        by_path: dict[str, ThemeSpec] = {}
        for spec in specs:
            if spec.theme.path in by_path:
                raise ConfigurationError(
                    f"Theme specification '{spec.theme.path}' is given more than once."
                )
            by_path[spec.theme.path] = spec

        for spec in self._sort_specs(by_path):
            path = spec.theme.path
            existing = self._themes.get(path) or self._resolution_only.get(path)
            if existing is not None:
                raise ConfigurationError(
                    f"Theme specification '{path}' clashes with an existing theme "
                    f"(source: {existing.source}). Rename one of them."
                )
            dependencies: dict[str, ThemeNode] = {}
            for dep_path in spec.theme.depends_on:
                dep = self._themes.get(dep_path) or self._resolution_only.get(dep_path)
                if dep is None:
                    raise ConfigurationError(
                        f"Theme '{path}' depends on '{dep_path}', which is not loaded."
                    )
                dependencies[dep_path] = dep
            self._check_name_clashes(spec)
            node = build_theme_from_spec(spec, namespace=spec_namespace, dependencies=dependencies)
            if node.role == "support":
                self._resolution_only[path] = node
                self._support_paths.add(path)
            else:
                self._themes[path] = node
                self._user_theme_paths.add(path)
                self._spec_paths.add(path)
            self._theme_tenants[path] = spec_tenant_id
            version = (user_theme_versions or {}).get(path)
            if version is not None:
                self._theme_versions[path] = version

    @staticmethod
    def _sort_specs(by_path: dict[str, ThemeSpec]) -> list[ThemeSpec]:
        """Order specifications so each one comes after the specifications it depends on."""
        from scinr.newton.exceptions import ConfigurationError

        ordered: list[ThemeSpec] = []
        state: dict[str, int] = {}  # 1 = visiting, 2 = done

        def visit(path: str, trail: list[str]) -> None:
            if state.get(path) == 2:
                return
            if state.get(path) == 1:
                cycle = " -> ".join([*trail[trail.index(path) :], path])
                raise ConfigurationError(
                    f"Theme specifications depend on each other in a cycle: {cycle}"
                )
            state[path] = 1
            for dep in by_path[path].theme.depends_on:
                if dep in by_path:
                    visit(dep, [*trail, path])
            state[path] = 2
            ordered.append(by_path[path])

        for path in by_path:
            visit(path, [])
        return ordered

    def _check_name_clashes(self, spec: ThemeSpec) -> None:
        """A model or enum name already used by another registered theme is an error.

        The model registry is keyed by class name; without this check the last one would
        win silently.
        """
        from scinr.newton.exceptions import ConfigurationError
        from scinr.newton.spec.validation import available_themes_from_classes

        taken: dict[str, str] = {}
        for other_path, node in [*self._themes.items(), *self._resolution_only.items()]:
            described = available_themes_from_classes(other_path, node.all_models)
            for name in (*described.models, *described.enums):
                taken.setdefault(name, other_path)
        for name in (*spec.models, *spec.enums):
            if name in taken:
                raise ConfigurationError(
                    f"Theme '{spec.theme.path}' defines '{name}', which is already defined by "
                    f"theme '{taken[name]}'. Model and enum names must be unique across themes."
                )

    def _scan_external(
        self, directory: Path, prefix: str, source: str = "path"
    ) -> dict[str, ThemeNode]:
        """
        Recursively scan *directory* for theme folders, loading catalogs via
        ``_load_catalog_from_path`` (works for any filesystem path, not just
        installed packages).

        Returns every theme found in the subtree, nested ones included, keyed by
        its full theme path. Nothing is written to ``self._themes``: callers
        decide how to register the result.
        """
        result: dict[str, ThemeNode] = {}

        try:
            entries = sorted(directory.iterdir())
        except (PermissionError, FileNotFoundError):
            return result

        for item in entries:
            if not item.is_dir():
                continue
            if item.name.startswith("_") or item.name.startswith("."):
                continue
            if item.name in (".venv", "venv", "__pycache__", "node_modules"):
                continue

            theme_path = f"{prefix}{item.name}" if prefix else item.name
            catalog_file = item / "catalog.py"

            sub_prefix = f"{theme_path}/"
            children = self._scan_external(item, sub_prefix, source)

            if catalog_file.exists():
                models, description, package = self._load_catalog_from_path(
                    theme_path, catalog_file
                )
                node = ThemeNode(
                    path=theme_path,
                    name=item.name,
                    description=description,
                    models=models,
                    children=children,
                    all_models=collect_model_classes(models),
                    source=source,
                    package=package,
                )
                result.update(children)
                result[theme_path] = node
            else:
                result.update(children)

        return result

    def _load_catalog_from_path(
        self, theme_path: str, catalog_file: Path
    ) -> tuple[list[type], str, str | None]:
        """
        Load catalog.py from an arbitrary filesystem path.

        Two layouts are supported:

        **Package layout** (directory tree has ``__init__.py`` files):
            The catalog is imported via ``importlib.import_module`` using its
            fully-qualified dotted name (e.g.
            ``own_models.pharma_regulatory.variation_guidelines.catalog``).
            Relative imports inside the catalog and its siblings (``from .models
            import ...``, ``from ..baseModels import ...``) resolve correctly
            because Python's normal package machinery handles them.
            The package root directory must already be on ``sys.path`` — this is
            guaranteed because the user passed it (or a parent of it) as
            ``extra_models_paths`` to ``configure()``.

        **Standalone layout** (no ``__init__.py``):
            The catalog is loaded via ``importlib.util.spec_from_file_location``.
            The catalog's own directory is temporarily added to ``sys.path`` so
            that bare sibling imports (``from sibling import ...``) resolve.
        """
        import importlib
        import importlib.util
        import sys

        _log = logging.getLogger(__name__)

        # ------------------------------------------------------------------
        # Detect layout: walk up from catalog_file looking for __init__.py
        # ------------------------------------------------------------------
        def _find_package_info(path: Path) -> tuple[Path, str] | None:
            """
            Return (package_root, dotted_module_name) if *path* lives inside a
            package (i.e. its parent directory has __init__.py), else None.
            """
            parts: list[str] = ["catalog"]
            current = path.parent
            while (current / "__init__.py").exists():
                parts.append(current.name)
                current = current.parent
            if len(parts) == 1:
                return None  # no __init__.py found → standalone layout
            parts.reverse()
            dotted = ".".join(parts)
            return current, dotted  # current = first dir without __init__.py

        layout = _find_package_info(catalog_file)

        try:
            if layout is not None:
                # ── Package layout ────────────────────────────────────────
                _package_root, module_name = layout
                if module_name in sys.modules:
                    module = importlib.reload(sys.modules[module_name])
                else:
                    module = importlib.import_module(module_name)
            else:
                # ── Standalone layout ─────────────────────────────────────
                module_name = f"_scinr_user_models.{theme_path.replace('/', '.')}.catalog"
                catalog_dir = str(catalog_file.parent)
                spec = importlib.util.spec_from_file_location(module_name, catalog_file)
                if spec is None or spec.loader is None:
                    _log.warning(
                        "ThemeRegistry: cannot create module spec for '%s'. "
                        "Theme '%s' will not be available.",
                        catalog_file,
                        theme_path,
                    )
                    return [], theme_path, None
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                sys.path.insert(0, catalog_dir)
                try:
                    spec.loader.exec_module(module)  # type: ignore[union-attr]
                finally:
                    if catalog_dir in sys.path:
                        sys.path.remove(catalog_dir)
        except Exception as exc:
            sys.modules.pop(module_name, None)
            _log.warning(
                "ThemeRegistry: failed to load catalog '%s': %s. Theme '%s' will not be available.",
                catalog_file,
                exc,
                theme_path,
            )
            return [], theme_path, None

        # ------------------------------------------------------------------
        # Extract SELECTABLE_MODELS
        # ------------------------------------------------------------------
        raw_models = getattr(module, "SELECTABLE_MODELS", None)
        if raw_models is None:
            _log.warning(
                "ThemeRegistry: '%s' has no SELECTABLE_MODELS. "
                "Theme '%s' will be discoverable but no models can be selected for it.",
                catalog_file,
                theme_path,
            )
            raw_models = []
        elif not isinstance(raw_models, list):
            _log.warning(
                "ThemeRegistry: SELECTABLE_MODELS in '%s' is not a list (got %s). "
                "Treating as empty.",
                catalog_file,
                type(raw_models).__name__,
            )
            raw_models = []

        from pydantic import BaseModel as PydanticBaseModel

        from scinr.newton.exceptions import ConfigurationError

        models: list[type] = []
        for cls in raw_models:
            if not isinstance(cls, type):
                _log.warning(
                    "ThemeRegistry: item %r in SELECTABLE_MODELS of '%s' is not a class. Skipping.",
                    cls,
                    catalog_file,
                )
                continue
            if not issubclass(cls, PydanticBaseModel):
                raise ConfigurationError(
                    f"ThemeRegistry: '{cls.__name__}' in SELECTABLE_MODELS of '{catalog_file}' "
                    f"is not a subclass of pydantic.BaseModel."
                )
            models.append(cls)

        # ------------------------------------------------------------------
        # Extract THEME_DESCRIPTION
        # ------------------------------------------------------------------
        description = getattr(module, "THEME_DESCRIPTION", None)
        if not description or not isinstance(description, str) or not description.strip():
            _log.warning(
                "ThemeRegistry: '%s' has no valid THEME_DESCRIPTION. Using theme path as description.",
                catalog_file,
            )
            description = theme_path

        return models, description, module_name.removesuffix(".catalog")

    def _apply_enabled_filter(self, enabled: list[str], scope: Literal["builtin", "user"]) -> None:
        """Apply a whitelist filter to either built-in or user themes.

        Parameters
        ----------
        enabled:
            Whitelist of theme paths to keep within the given scope. An empty list
            removes every user theme (``scope="user"``) and is an error for
            ``scope="builtin"``.
        scope:
            ``"builtin"`` filters only themes NOT in ``_user_theme_paths``.
            ``"user"`` filters only themes IN ``_user_theme_paths``.
        """
        from scinr.newton.exceptions import ConfigurationError

        if not enabled and scope == "user":
            for path in list(self._user_theme_paths):
                node = self._themes.pop(path, None)
                if node is not None and path in self._spec_paths:
                    self._resolution_only[path] = node
            self._user_theme_paths.clear()
            self._spec_paths.clear()
            return

        if not enabled:
            param = "enabled_base_themes" if scope == "builtin" else "enabled_user_themes"
            raise ConfigurationError(
                f"{param} cannot be empty. Pass None to activate all themes in this group, "
                f"or include at least one valid theme path.\n"
                f"Example: configure({param}=['default'])"
            )

        # Determine which paths belong to this scope
        if scope == "builtin":
            scope_paths = {p for p in self._themes if p not in self._user_theme_paths}
        else:
            scope_paths = self._user_theme_paths.copy()

        unknown = [t for t in enabled if t not in scope_paths]
        if unknown:
            available = sorted(scope_paths)
            param = "enabled_base_themes" if scope == "builtin" else "enabled_user_themes"
            raise ConfigurationError(
                f"Unknown theme(s) in {param}: {unknown}.\nAvailable {scope} themes: {available}"
            )

        # Remove paths in this scope that are not whitelisted
        for path in list(self._themes.keys()):
            if path in scope_paths and path not in enabled:
                node = self._themes.pop(path)
                self._user_theme_paths.discard(path)
                if path in self._spec_paths:
                    self._spec_paths.discard(path)
                    self._resolution_only[path] = node

    def _load_catalog(self, theme_path: str) -> tuple[list[type], str, str | None]:
        """
        Import catalog.py for *theme_path* via importlib and extract SELECTABLE_MODELS
        and THEME_DESCRIPTION.

        The module path is derived by replacing '/' with '.' and prepending 'scinr.newton.models.':
            "pharmaceutical"           → "scinr.newton.models.pharmaceutical.catalog"
            "structural_specs/nta"     → "scinr.newton.models.structural_specs.nta.catalog"
        """
        import importlib as _importlib

        _log = logging.getLogger(__name__)

        module_path = "scinr.newton.models." + theme_path.replace("/", ".") + ".catalog"
        try:
            module = _importlib.import_module(module_path)
        except ImportError as exc:
            msg = str(exc)
            if f"scinr.newton.models.{theme_path.replace('/', '.')}" in msg:
                _log.warning(
                    "ThemeRegistry: cannot import '%s' — is __init__.py missing? (%s). "
                    "Theme '%s' will not be available.",
                    module_path,
                    exc,
                    theme_path,
                )
            else:
                _log.warning(
                    "ThemeRegistry: import error in '%s': %s. "
                    "Theme '%s' will not be available. "
                    "Check the imports in catalog.py.",
                    module_path,
                    exc,
                    theme_path,
                )
            return [], theme_path, None

        # SELECTABLE_MODELS
        raw_models = getattr(module, "SELECTABLE_MODELS", None)
        if raw_models is None:
            _log.warning(
                "ThemeRegistry: '%s' has no SELECTABLE_MODELS. "
                "Theme '%s' will be discoverable but no models can be selected for it. "
                "Add SELECTABLE_MODELS = [YourModel, ...] to catalog.py.",
                module_path,
                theme_path,
            )
            raw_models = []
        elif not isinstance(raw_models, list):
            _log.warning(
                "ThemeRegistry: SELECTABLE_MODELS in '%s' is not a list (got %s). "
                "Treating as empty.",
                module_path,
                type(raw_models).__name__,
            )
            raw_models = []

        # Validate each class
        from pydantic import BaseModel as PydanticBaseModel

        from scinr.newton.exceptions import ConfigurationError

        models: list[type] = []
        for cls in raw_models:
            if not isinstance(cls, type):
                _log.warning(
                    "ThemeRegistry: item %r in SELECTABLE_MODELS of '%s' is not a class. Skipping.",
                    cls,
                    module_path,
                )
                continue
            if not issubclass(cls, PydanticBaseModel):
                raise ConfigurationError(
                    f"ThemeRegistry: '{cls.__name__}' in SELECTABLE_MODELS of '{module_path}' "
                    f"is not a subclass of pydantic.BaseModel. "
                    f"All models in SELECTABLE_MODELS must inherit from BaseModel."
                )
            models.append(cls)

        # THEME_DESCRIPTION
        description = getattr(module, "THEME_DESCRIPTION", None)
        if description is None:
            _log.warning(
                "ThemeRegistry: '%s' has no THEME_DESCRIPTION. "
                "Using theme path '%s' as description. "
                "Add THEME_DESCRIPTION = '...' to catalog.py for better LLM classification.",
                module_path,
                theme_path,
            )
            description = theme_path
        elif not isinstance(description, str) or not description.strip():
            _log.warning(
                "ThemeRegistry: THEME_DESCRIPTION in '%s' is empty or not a string. "
                "Using theme path '%s' as description.",
                module_path,
                theme_path,
            )
            description = theme_path

        return models, description, module_path.removesuffix(".catalog")

    # ------------------------------------------------------------------
    # Theme lookup
    # ------------------------------------------------------------------

    def find_best_theme(self, detected_path: str | None) -> ThemeNode:
        """
        Return the most specific available ThemeNode for *detected_path*.

        Resolution order (most to least specific):
            1. Exact match for the full detected path
            2. Progressively shorter path prefixes
            3. "default" theme (if available)
            4. First registered theme (emergency fallback)

        Examples:
            detected_path="structural_specs/pharmaceutical/ema"
            → tries "structural_specs/pharmaceutical/ema" → not found
            → tries "structural_specs/pharmaceutical"      → not found
            → tries "structural_specs"                     → FOUND, returns it

            detected_path="unknown_theme"
            → tries "unknown_theme"  → not found
            → falls back to "default"
        """
        if detected_path:
            path = detected_path.strip().strip("/")
            parts = [p for p in path.split("/") if p]
            for end in range(len(parts), 0, -1):
                candidate = "/".join(parts[:end])
                if candidate in self._themes:
                    log.debug(
                        "find_best_theme: '%s' resolved to '%s'",
                        detected_path,
                        candidate,
                    )
                    return self._themes[candidate]

        return self._get_default()

    def _get_default(self) -> ThemeNode:
        """Return the 'default' theme, or an emergency fallback if it's missing."""
        if "default" in self._themes:
            return self._themes["default"]
        if self._themes:
            fallback = next(iter(self._themes.values()))
            log.warning(
                "ThemeRegistry: 'default' theme not found, falling back to '%s'",
                fallback.path,
            )
            return fallback
        raise RuntimeError(
            "ThemeRegistry: no themes found in models directory. "
            "Ensure at least one folder with a catalog.py exists."
        )

    # ------------------------------------------------------------------
    # Catalog building
    # ------------------------------------------------------------------

    def build_catalog_block(self, theme: ThemeNode) -> str:
        """
        Build the plain-text model catalog block to inject into LLM decision prompts.

        Format:
            Available annotation models:

            1. ClassName — First line of docstring
               Fields: field1: str, field2: int | None

            2. ContainerClass [list container] — Description
               Fields: items: list[ItemClass]
               Each item (ItemClass): field1: str, field2: str

        This format is readable by all LLM families (Claude, OpenAI, Kimi, GLM, etc.)
        and replaces the previous XML <model_catalog> format.
        """
        from scinr.newton.config import get_config

        full_docstring = get_config().full_docstring

        lines = ["Available annotation models:", ""]
        for idx, cls in enumerate(theme.models, start=1):
            if self._is_list_container(cls):
                item_cls = self._get_list_item_class(cls)
                summary = self._get_docstring_description(cls, full_docstring=full_docstring)
                fields = self._get_field_names(cls)
                lines.append(f"{idx}. {cls.__name__} [list container] — {summary}")
                lines.append(f"   Fields: {', '.join(fields)}")
                if item_cls is not None:
                    item_fields = self._get_field_names(item_cls)
                    lines.append(f"   Each item ({item_cls.__name__}): {', '.join(item_fields)}")
            else:
                summary = self._get_docstring_description(cls, full_docstring=full_docstring)
                fields = self._get_field_names(cls)
                lines.append(f"{idx}. {cls.__name__} — {summary}")
                lines.append(f"   Fields: {', '.join(fields)}")
            lines.append("")  # blank line between models
        # Remove trailing blank line if present
        if lines and lines[-1] == "":
            lines.pop()
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Prompt helpers
    # ------------------------------------------------------------------

    def get_theme_list_for_prompt(self) -> str:
        """
        Build a formatted list of available themes for injection into the
        classification prompt.

        Example output:
            - default: Generic fallback for content that does not fit a specific domain
            - pharmaceutical: Pharmaceutical drug development documents following ICH CTD Module 3
            - structural_specs: Documents that prescribe how other documents must be structured
        """
        lines: list[str] = []
        for path in sorted(self._themes.keys()):
            theme = self._themes[path]
            indent = "  " * path.count("/")
            lines.append(f"{indent}- {path}: {theme.description}")
        return "\n".join(lines)

    def get_resolution_classes(self) -> list[type]:
        """Every model class of every loaded theme, including the ones that are not offered.

        Themes of specifications removed by ``enabled_user_themes`` stay here so the models
        that reference them keep resolving.
        """
        classes: list[type] = []
        for node in [*self._themes.values(), *self._resolution_only.values()]:
            classes.extend(node.all_models or node.models)
        return classes

    def support_theme_paths(self) -> list[str]:
        """The paths of the support themes (loaded for resolution only), sorted."""
        return sorted(self._support_paths)

    def theme_tenant(self, path: str) -> str | None:
        """The catalog tenant of the theme at *path*; ``None`` means the global catalog.

        Only specification themes have a tenant (the ``spec_tenant_id`` they were configured
        with): built-in, path-loaded and entry-point themes are global.
        """
        return self._theme_tenants.get(path)

    def theme_version(self, path: str) -> int | None:
        """The version given in ``user_theme_versions`` for the specification theme at *path*."""
        return self._theme_versions.get(path)

    def theme_for_class(self, class_name: str) -> ThemeNode | None:
        """The theme that defines the model class named *class_name*, or ``None``.

        Looks at every class of every loaded theme (sub-themes and the dependencies that are
        loaded only for resolution included), not only the selectable ones. ``None`` (an
        unknown name) means the global catalog.
        """
        for node in [*self._themes.values(), *self._resolution_only.values()]:
            if any(cls.__name__ == class_name for cls in node.all_models or node.models):
                return node
        return None

    def catalog_tenant_for_class(self, class_name: str) -> str:
        """The catalog tenant a class is written under: its theme's, or ``'__global__'``."""
        node = self.theme_for_class(class_name)
        tenant = self.theme_tenant(node.path) if node is not None else None
        return tenant or GLOBAL_CATALOG_TENANT

    def get_all_theme_paths(self) -> list[str]:
        """Returns all registered theme paths sorted alphabetically.

        Used by the extraction pipeline to build a dynamic Literal type
        for structured output validation.
        """
        return sorted(self._themes.keys())

    def build_theme_section_for_extraction_prompt(self) -> str:
        """Builds the <theme_classification> XML block to inject into the extraction prompt.

        Called once at extraction startup; the result is static for the duration
        of the run (themes do not change at runtime).
        """
        lines = ["<theme_classification>"]
        lines.append(
            "Each StructureNode must include a `theme` field that identifies its thematic domain."
        )
        lines.append("Choose exactly one of the following values for each node:")
        lines.append("")
        for path in sorted(self._themes.keys()):
            desc = self._themes[path].description
            lines.append(f'- "{path}": {desc}')
        lines.append("")
        lines.append("Classification rules:")
        lines.append("1. Use the node title, role, and content to determine the theme.")
        lines.append('2. Use "default" only when no other theme clearly applies.')
        lines.append(
            "3. Sibling nodes in the same structural section typically share the same theme."
        )
        lines.append("4. The theme value MUST exactly match one of the listed values above.")
        lines.append("</theme_classification>")
        return "\n".join(lines)

    def get_valid_model_classes(self, theme: ThemeNode) -> list[str]:
        """Return list of valid model class names for the repair prompt (current theme only)."""
        return [cls.__name__ for cls in theme.models]

    def get_all_valid_model_classes(self) -> list[str]:
        """Return sorted list of ALL valid model class names across ALL themes."""
        all_classes: set[str] = set()
        for theme in self._themes.values():
            for cls in theme.models:
                all_classes.add(cls.__name__)
        return sorted(all_classes)

    # ------------------------------------------------------------------
    # graph export
    # ------------------------------------------------------------------

    def get_neo4j_theme_structure(self) -> list[dict[str, Any]]:
        """
        Return the full theme tree as a list of dicts for graph ingestion.

        Each dict has:
            path        — str, e.g. "structural_specs/nta"
            name        — str, e.g. "nta"
            parent_path — str | None (parent theme path, or None if top-level)
            model_names — list[str] of selectable class names
            tenant_id   — str, the catalog tenant (``'__global__'`` unless a specification theme)
            theme_version — int | None, the configured version of a specification theme
            spec_hash   — str | None, hash of the specification of a specification theme
        """
        result: list[dict[str, Any]] = []
        for path, theme in self._themes.items():
            # Compute parent path
            if "/" in path:
                parent_path = path.rsplit("/", 1)[0]
                # Only record parent if it is also a theme
                if parent_path not in self._themes:
                    parent_path = None
            else:
                parent_path = None

            result.append(
                {
                    "path": path,
                    "name": theme.name,
                    "parent_path": parent_path,
                    "model_names": [cls.__name__ for cls in theme.models],
                    "tenant_id": self.theme_tenant(path) or GLOBAL_CATALOG_TENANT,
                    "theme_version": self.theme_version(path),
                    "spec_hash": theme.spec_hash,
                }
            )
        return result

    # ------------------------------------------------------------------
    # Static helpers (also used by neo4j_ops)
    # ------------------------------------------------------------------

    @staticmethod
    def _is_list_container(cls: type) -> bool:
        """
        Return True if *cls* is a list_container model.

        A model is a list_container iff it has exactly one Pydantic field whose
        resolved annotation is list[SomePydanticModel] (where SomePydanticModel
        is a subclass of BaseModel).

        Uses typing.get_type_hints() to resolve forward references that arise
        from ``from __future__ import annotations``.
        """
        import typing

        from pydantic import BaseModel as PydanticBaseModel

        if not hasattr(cls, "model_fields"):
            return False
        if len(cls.model_fields) != 1:
            return False
        try:
            hints = typing.get_type_hints(cls)
        except Exception:
            return False
        if len(hints) != 1:
            return False
        annotation = next(iter(hints.values()))
        origin = typing.get_origin(annotation)
        if origin is not list:
            return False
        args = typing.get_args(annotation)
        if not args:
            return False
        item_type = args[0]
        try:
            return isinstance(item_type, type) and issubclass(item_type, PydanticBaseModel)
        except TypeError:
            return False

    @staticmethod
    def _get_list_item_class(cls: type) -> type | None:
        """
        Return the Pydantic model class that is the item type of the single
        list field in a list_container model.

        Uses typing.get_type_hints() to resolve forward references that arise
        from ``from __future__ import annotations``.

        Returns None if the class is not a valid list_container.
        """
        import typing

        if not hasattr(cls, "model_fields"):
            return None
        if len(cls.model_fields) != 1:
            return None
        try:
            hints = typing.get_type_hints(cls)
        except Exception:
            return None
        if len(hints) != 1:
            return None
        annotation = next(iter(hints.values()))
        origin = typing.get_origin(annotation)
        if origin is not list:
            return None
        args = typing.get_args(annotation)
        if not args:
            return None
        return args[0]

    @staticmethod
    def _get_docstring_description(cls: type, full_docstring: bool = True) -> str:
        """
        Build the model description used in the LLM catalog and in
        ``CatalogModel.description`` (graph).

        When ``full_docstring`` is True (default), returns the complete class
        docstring, dedented and stripped. When False, returns only the first
        non-empty line (legacy short-summary behaviour).

        Falls back to ``f"Model for {cls.__name__}"`` when the class has no
        docstring at all.
        """
        doc = cls.__doc__ or ""
        if not doc.strip():
            return f"Model for {cls.__name__}"
        if full_docstring:
            import inspect

            return inspect.cleandoc(doc).strip()
        for line in doc.strip().splitlines():
            line = line.strip()
            if line:
                return line
        return f"Model for {cls.__name__}"

    @staticmethod
    def _annotation_to_str(annotation) -> str:
        """Convert a type annotation to a compact readable string."""
        import typing

        if annotation is None:
            return "Any"
        origin = typing.get_origin(annotation)
        args = typing.get_args(annotation)
        if origin is typing.Annotated:
            return ThemeRegistry._annotation_to_str(args[0]) if args else "Any"
        if origin is list:
            inner = ThemeRegistry._annotation_to_str(args[0]) if args else "Any"
            return f"list[{inner}]"
        if origin is not None:
            # Union / Optional — render each arg by name
            rendered = [ThemeRegistry._annotation_to_str(a) for a in args]
            return " | ".join(rendered)
        if annotation is type(None):
            return "None"
        return getattr(annotation, "__name__", str(annotation))

    @staticmethod
    def _get_field_names(cls: type) -> list[str]:
        """Return list of 'field_name: TypeStr' strings for Pydantic model fields.

        Uses typing.get_type_hints() to resolve forward references that arise
        from ``from __future__ import annotations``, falling back to the raw
        field_info.annotation when hint resolution fails.
        """
        import typing

        if not hasattr(cls, "model_fields"):
            return []
        try:
            hints = typing.get_type_hints(cls)
        except Exception:
            hints = {}
        return [
            f"{name}: {ThemeRegistry._annotation_to_str(hints.get(name, field_info.annotation))}"
            for name, field_info in cls.model_fields.items()
        ]


# ---------------------------------------------------------------------------
# Module-level lazy singleton
# ---------------------------------------------------------------------------

_BUILTIN_MODELS_ROOT = Path(__file__).parent.parent / "models"
_registry_instance: ThemeRegistry | None = None


def get_theme_registry() -> ThemeRegistry:
    """Return the global ThemeRegistry, initializing it on first call."""
    global _registry_instance
    if _registry_instance is None:
        from scinr.newton.config import get_config

        cfg = get_config()
        _registry_instance = ThemeRegistry(
            models_root=_BUILTIN_MODELS_ROOT,
            extra_models_roots=cfg.extra_models_paths if cfg.extra_models_paths else None,
            enabled_base_themes=cfg.enabled_base_themes,
            enabled_user_themes=cfg.enabled_user_themes,
            user_theme_specs=cfg.user_theme_specs or None,
            spec_namespace=cfg.spec_namespace,
            spec_tenant_id=cfg.spec_tenant_id,
            user_theme_versions=cfg.user_theme_versions or None,
        )
    return _registry_instance


def catalog_tenants_for(class_names: Iterable[str]) -> dict[str, str]:
    """The catalog tenant of each class (``'__global__'`` or its theme's tenant).

    No class, no registry: nothing to resolve when a decision matched no model.
    """
    names = list(class_names)
    if not names:
        return {}
    registry = get_theme_registry()
    return {name: registry.catalog_tenant_for_class(name) for name in names}


def reset_theme_registry() -> None:
    """Force registry rebuild. Called after configure() or in tests."""
    global _registry_instance
    _registry_instance = None
    # Also reset model resolver
    try:
        from scinr.newton.entity_extraction.model_resolver import reset_model_resolver

        reset_model_resolver()
    except Exception:
        pass
    # Also reset extraction cache
    try:
        from scinr.newton.extraction.extraction import reset_extraction_cache

        reset_extraction_cache()
    except Exception:
        pass
