"""
Joint validation of a theme bundle (several theme specifications created together).

Codes of the bundle itself (``BundleValidation.bundle_issues``; the path is ``themes.<i>...``):

- ``structure``: the document does not fit the ``ThemeBundle`` schema.
- ``unknown_bundle_version``: ``bundle_version`` is not in ``SUPPORTED_BUNDLE_VERSIONS``.
- ``limits_exceeded``: more themes or more JSON than ``BundleLimits`` allows (nothing is validated).
- ``bundle_duplicate_path``: two themes with the same path (only the first one is validated).
- ``bundle_path_taken``: a theme path that is already one of ``available_themes``.
- ``bundle_dependency_cycle``: themes that depend on each other; they are not validated one by one.

Each theme is validated with :func:`validate_theme_spec`, in dependency order, so the themes of
the bundle see each other: re-exported models resolve and name clashes appear as
``model_name_conflict`` in the theme validated later.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from scinr.newton.exceptions import SpecFormatError
from scinr.newton.spec.bases import ModelBaseInfo
from scinr.newton.spec.io import dump_theme_bundle, load_theme_bundle
from scinr.newton.spec.models import SUPPORTED_BUNDLE_VERSIONS, ThemeBundle, ThemeSpec
from scinr.newton.spec.validation import (
    AvailableTheme,
    SpecIssue,
    SpecLimits,
    available_theme_from_spec,
    has_errors,
    validate_theme_spec,
)


@dataclass(frozen=True)
class BundleLimits:
    """Technical limits of a bundle."""

    max_themes: int = 200
    max_bytes: int = 20_000_000  # JSON of the whole bundle


@dataclass(frozen=True)
class BundleValidation:
    """The result of :func:`validate_theme_bundle`."""

    order: list[str]  # theme paths, dependencies first (themes in a cycle at the end)
    issues: dict[str, list[SpecIssue]]  # by theme path, as validate_theme_spec returns them
    bundle_issues: list[SpecIssue]  # problems of the bundle itself

    def has_errors(self) -> bool:
        """True when the bundle or any theme has an error."""
        return has_errors(self.bundle_issues) or any(has_errors(i) for i in self.issues.values())

    def failed_paths(self) -> list[str]:
        """The themes with at least one error, in ``order``."""
        return [p for p in self.order if has_errors(self.issues.get(p, []))]


def bundle_order(specs: Sequence[ThemeSpec]) -> tuple[list[str], list[SpecIssue]]:
    """
    Order the themes of a bundle, dependencies first.

    Only dependencies inside the bundle count. The order is stable: among themes that do not
    depend on each other, the document order is kept. A path repeated in the list is taken
    once (its first appearance). Themes in a cycle go at the end, each with a
    ``bundle_dependency_cycle`` issue that writes the cycle (``a -> b -> a``).
    """
    first: dict[str, int] = {}
    for index, spec in enumerate(specs):
        first.setdefault(spec.theme.path, index)
    deps = {
        path: [d for d in dict.fromkeys(specs[i].theme.depends_on) if d in first and d != path]
        for path, i in first.items()
    }
    done: list[str] = []
    placed: set[str] = set()
    pending = list(first)
    progress = True
    while pending and progress:
        progress = False
        for path in list(pending):
            if all(d in placed for d in deps[path]):
                done.append(path)
                placed.add(path)
                pending.remove(path)
                progress = True
                break  # restart from the document order: keeps the order stable
    issues: list[SpecIssue] = []
    stuck = set(pending)
    for path in pending:
        cycle = _cycle_from(path, deps, stuck)
        issues.append(
            SpecIssue(
                "bundle_dependency_cycle",
                "error",
                f"The theme is part of a dependency cycle: {' -> '.join(cycle)}.",
                f"themes.{first[path]}.theme.depends_on",
            )
        )
    return done + pending, issues


def _cycle_from(start: str, deps: Mapping[str, list[str]], stuck: set[str]) -> list[str]:
    # Walk dependencies inside the stuck set until a path repeats; write that loop.
    walk = [start]
    while True:
        nxt = next((d for d in deps[walk[-1]] if d in stuck), None)
        if nxt is None:  # cannot happen for a stuck theme; keep a readable message anyway
            return [start, start]
        if nxt in walk:
            loop = walk[walk.index(nxt) :] + [nxt]
            return loop
        walk.append(nxt)


def _bundle_size(bundle: ThemeBundle) -> int:
    return len(dump_theme_bundle(bundle, format="json").encode("utf-8"))


def validate_theme_bundle(
    bundle: ThemeBundle | Mapping[str, Any] | str,
    *,
    available_themes: Mapping[str, AvailableTheme] | None = None,
    available_bases: Mapping[str, ModelBaseInfo] | None = None,
    limits: SpecLimits | None = None,
    bundle_limits: BundleLimits | None = None,
) -> BundleValidation:
    """
    Validate a theme bundle without building anything.

    Args:
        bundle: A ``ThemeBundle``, a mapping, or JSON or YAML text.
        available_themes: Every visible theme outside the bundle, by path. ``None`` means none.
        available_bases: The base profiles by name. ``None`` means the registered ones.
        limits: Technical limits of each theme.
        bundle_limits: Technical limits of the bundle.

    Returns:
        The themes in dependency order, the issues of each theme and the issues of the bundle.
    """
    available = dict(available_themes or {})
    bundle_limits = bundle_limits or BundleLimits()
    if not isinstance(bundle, ThemeBundle):
        try:
            bundle = load_theme_bundle(bundle if isinstance(bundle, str) else dict(bundle))
        except SpecFormatError as exc:
            errors = exc.errors or [{"loc": [], "msg": str(exc)}]
            found = [
                SpecIssue("structure", "error", e["msg"], ".".join(str(p) for p in e["loc"]))
                for e in errors
            ]
            return BundleValidation([], {}, found)
    if bundle.bundle_version not in SUPPORTED_BUNDLE_VERSIONS:
        supported = ", ".join(str(v) for v in SUPPORTED_BUNDLE_VERSIONS)
        return BundleValidation(
            [],
            {},
            [
                SpecIssue(
                    "unknown_bundle_version",
                    "error",
                    f"bundle_version {bundle.bundle_version} is not supported (supported: {supported}).",
                    "bundle_version",
                )
            ],
        )
    if len(bundle.themes) > bundle_limits.max_themes:
        message = (
            f"The bundle has {len(bundle.themes)} themes; the limit is {bundle_limits.max_themes}."
        )
        return BundleValidation([], {}, [SpecIssue("limits_exceeded", "error", message, "themes")])
    size = _bundle_size(bundle)
    if size > bundle_limits.max_bytes:
        message = f"The bundle is {size} bytes as JSON; the limit is {bundle_limits.max_bytes}."
        return BundleValidation([], {}, [SpecIssue("limits_exceeded", "error", message, "themes")])

    bundle_issues: list[SpecIssue] = []
    unique: list[ThemeSpec] = []
    index_of: dict[str, int] = {}
    for i, spec in enumerate(bundle.themes):
        path = spec.theme.path
        if path in index_of:
            bundle_issues.append(
                SpecIssue(
                    "bundle_duplicate_path",
                    "error",
                    f"The theme path {path!r} is repeated in the bundle.",
                    f"themes.{i}.theme.path",
                )
            )
            continue
        index_of[path] = i
        unique.append(spec)
        if path in available:
            bundle_issues.append(
                SpecIssue(
                    "bundle_path_taken",
                    "error",
                    f"The theme path {path!r} already exists.",
                    f"themes.{i}.theme.path",
                )
            )
    order, cycle_issues = bundle_order(unique)
    bundle_issues += cycle_issues
    in_cycle = {
        spec.theme.path
        for spec in unique
        if any(
            issue.path == f"themes.{index_of[spec.theme.path]}.theme.depends_on"
            for issue in cycle_issues
        )
    }
    by_path = {spec.theme.path: spec for spec in unique}
    validated: dict[str, AvailableTheme] = {}
    issues: dict[str, list[SpecIssue]] = {}
    for path in order:
        if path in in_cycle:
            continue
        spec = by_path[path]
        visible = {**available, **validated}
        issues[path] = validate_theme_spec(
            spec, available_themes=visible, available_bases=available_bases, limits=limits
        )
        validated[path] = available_theme_from_spec(spec, visible)
    return BundleValidation(order, issues, bundle_issues)
