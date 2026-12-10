"""
Validation of theme specifications.

:func:`validate_theme_spec` is pure: no I/O, no LLM, no graph, and it never runs code from the
document. Everything it needs from outside (the other themes, the base profiles, the limits)
comes in through parameters, so a service that does not have the Python classes of a profile
can still validate. Issue codes are stable: editors and APIs depend on them.
"""

import enum
import keyword
import re
import typing
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel

from scinr.newton.exceptions import SpecFormatError
from scinr.newton.spec.bases import ModelBaseInfo, list_model_bases
from scinr.newton.spec.io import dump_theme_spec, load_theme_spec
from scinr.newton.spec.models import (
    SUPPORTED_SPEC_VERSIONS,
    FieldSpec,
    ModelSpec,
    OneOfSpec,
    ThemeSpec,
)
from scinr.newton.spec.post import (
    PostCycleError,
    _ClearIfEmptyArgs,
    check_post_steps,
    check_record_steps,
    clear_if_empty_order,
)
from scinr.newton.spec.types import (
    ListOf,
    LiteralOf,
    Named,
    Optional_,
    Prim,
    TypeExpr,
    TypeSyntaxError,
    parse_type,
    referenced_names,
)

_THEME_PATH = re.compile(r"[a-z0-9_]+(/[a-z0-9_]+)*")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_RESERVED_TYPE_NAMES = frozenset(
    {"str", "int", "float", "bool", "date", "datetime", "list", "Literal", "None", "True", "False"}
)
_RESERVED_FIELD_PREFIXES = ("_", "model_", "scinr_")


@dataclass(frozen=True)
class SpecIssue:
    """One problem found in a specification."""

    code: str
    severity: Literal["error", "warning"]
    message: str  # English, one sentence
    path: str  # location in the document, e.g. "models.Study.fields.kind.type"


@dataclass(frozen=True)
class AvailableTheme:
    """What the validation needs to know about another theme."""

    path: str
    models: Mapping[str, tuple[str, ...]]  # model -> its field names (inherited included)
    enums: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    archived: bool = False


@dataclass(frozen=True)
class SpecLimits:
    """Technical limits of a specification."""

    max_bytes: int = 1_000_000
    max_models: int = 500
    max_fields_per_model: int = 200
    max_depth: int = 10


def has_errors(issues: Iterable[SpecIssue]) -> bool:
    """True when at least one issue is an error (warnings do not count)."""
    return any(issue.severity == "error" for issue in issues)


def _normalize_rel_type(text: str) -> str:
    # Imported here: the entity extraction package is heavy and imports back into newton.
    from scinr.newton.entity_extraction.graph_mapper import _normalize_rel_type as normalize

    return normalize(text)


def _metadata_matches(value: Any, expr: TypeExpr) -> bool:
    """Structural check of a JSON value against a type of the grammar."""
    if isinstance(expr, Optional_):
        return value is None or _metadata_matches(value, expr.inner)
    if isinstance(expr, ListOf):
        return isinstance(value, list) and all(_metadata_matches(v, expr.item) for v in value)
    if isinstance(expr, LiteralOf):
        return any(type(value) is type(v) and value == v for v in expr.values)
    if isinstance(expr, Prim):
        if expr.name == "bool":
            return isinstance(value, bool)
        if expr.name == "int":
            return isinstance(value, int) and not isinstance(value, bool)
        if expr.name == "float":
            return isinstance(value, int | float) and not isinstance(value, bool)
        return isinstance(value, str)  # str, date, datetime (ISO text)
    return True  # a name: enums and models are not known to the metadata check


@dataclass
class _Resolved:
    """A model with its ``extends`` chain followed inside the theme."""

    fields: dict[str, FieldSpec | None]  # None: inherited from another theme (name only)
    metadata: dict[str, Any]
    base: str | None
    base_known: bool  # the profile at the root of the chain is known
    complete: bool  # every name in the chain resolved


class _Validator:
    def __init__(
        self,
        spec: ThemeSpec,
        themes: Mapping[str, AvailableTheme],
        bases: Mapping[str, ModelBaseInfo],
        limits: SpecLimits,
    ) -> None:
        self.spec = spec
        self.themes = themes
        self.bases = bases
        self.limits = limits
        self.issues: list[SpecIssue] = []
        self.enums = spec.enums
        self.models = spec.models
        self.dep_paths = [d for d in spec.theme.depends_on if d in themes]
        self.dep_models: dict[str, tuple[str, ...]] = {}
        self.dep_enums: set[str] = set()
        for path in self.dep_paths:
            for name, names in themes[path].models.items():
                self.dep_models.setdefault(name, tuple(names))
            self.dep_enums.update(themes[path].enums)
        self.all_models: dict[str, tuple[str, ...]] = {}
        self.all_enums: set[str] = set()
        for available in themes.values():
            for name, names in available.models.items():
                self.all_models.setdefault(name, tuple(names))
            self.all_enums.update(available.enums)
        # Names that other themes use, except those of an ancestor (`a` for `a/b`): a parent theme
        # aggregates its sub-themes, so it repeats their names and that is not a conflict.
        self.taken_models: set[str] = set()
        self.taken_enums: set[str] = set()
        for available in themes.values():
            if spec.theme.path.startswith(available.path + "/"):
                continue
            self.taken_models.update(available.models)
            self.taken_enums.update(available.enums)
        self._resolved: dict[str, _Resolved] = {}
        self._types: dict[tuple[str, str], TypeExpr | None] = {}

    # --- helpers ------------------------------------------------------------------------

    def add(self, code: str, message: str, path: str, severity: str = "error") -> None:
        self.issues.append(SpecIssue(code, severity, message, path))  # type: ignore[arg-type]

    def warn(self, code: str, message: str, path: str) -> None:
        self.add(code, message, path, "warning")

    def _is_model(self, name: str) -> bool:
        return name in self.models or name in self.dep_models

    def _type_of(self, model: str, name: str, field: FieldSpec) -> TypeExpr | None:
        """The parsed type of a plain field (``None`` when it is a ``one_of`` or invalid)."""
        key = (model, name)
        if key not in self._types:
            parsed: TypeExpr | None = None
            if isinstance(field.type, str):
                try:
                    parsed = parse_type(field.type)
                except TypeSyntaxError:
                    parsed = None
            self._types[key] = parsed
        return self._types[key]

    def _resolve(self, name: str, stack: tuple[str, ...] = ()) -> _Resolved:
        if name in self._resolved:
            return self._resolved[name]
        model = self.models[name]
        parents = model.parents()
        complete = True
        base_known = True
        fields: dict[str, FieldSpec | None] = {}
        metadata: dict[str, Any] = {}
        parent_base: str | None = None
        # the first parent is the most specific: it is applied last so its fields win
        for parent in reversed(parents):
            if parent == name or parent in stack:
                complete = base_known = False
            elif parent in self.models:
                resolved_parent = self._resolve(parent, (*stack, name))
                fields.update(resolved_parent.fields)
                metadata.update(resolved_parent.metadata)
                complete = complete and resolved_parent.complete
                base_known = base_known and resolved_parent.base_known
                parent_base = resolved_parent.base
            elif parent in self.dep_models:
                fields.update(dict.fromkeys(self.dep_models[parent]))
                base_known = False
            else:
                complete = base_known = False
        fields.update(model.fields)
        metadata.update(model.metadata)
        if model.base not in (None, "plain"):
            complete = False  # a profile brings fields (and code) this validator cannot see
        base = model.base if (model.base is not None or not parents) else parent_base
        resolved = _Resolved(fields, metadata, base, base_known, complete)
        self._resolved[name] = resolved
        return resolved

    def _model_edges(self, name: str) -> set[str]:
        """Models of this theme that the fields of a model (inherited included) refer to."""
        edges: set[str] = set()
        for field_name, field in self._resolve(name).fields.items():
            if field is None:
                continue
            if isinstance(field.type, OneOfSpec):
                names: set[str] = set(field.type.one_of)
            else:
                expr = self._type_of(name, field_name, field)
                names = referenced_names(expr) if expr is not None else set()
            edges.update(n for n in names if n in self.models)
        return edges

    # --- run ----------------------------------------------------------------------------

    def run(self) -> list[SpecIssue]:
        if self._check_limits():
            return self.issues
        self._check_theme()
        self._check_enums()
        for name, model in self.models.items():
            self._check_model(name, model)
        self._check_selectable()
        self._check_depth()
        self._check_reachability()
        if self.spec.theme.role != "support" and not any(
            field.graph and field.graph.entity_label
            for model in self.models.values()
            for field in model.fields.values()
        ):
            self.warn(
                "no_entity_label",
                "No field has graph.entity_label, so this theme will not create graph entities.",
                "models",
            )
        return self.issues

    # --- limits -------------------------------------------------------------------------

    def _check_limits(self) -> bool:
        """Document-wide limits. Returns True when the rest is not worth checking."""
        stop = False
        size = len(dump_theme_spec(self.spec, format="json").encode("utf-8"))
        if size > self.limits.max_bytes:
            self.add(
                "limits_exceeded",
                f"The document is {size} bytes; the limit is {self.limits.max_bytes}.",
                "",
            )
            stop = True
        if len(self.models) > self.limits.max_models:
            self.add(
                "limits_exceeded",
                f"The theme has {len(self.models)} models; the limit is {self.limits.max_models}.",
                "models",
            )
            stop = True
        return stop

    def _check_depth(self) -> None:
        memo: dict[str, int] = {}

        def depth(name: str, stack: set[str]) -> int:
            if name in memo:
                return memo[name]
            stack.add(name)
            best = 0
            for child in self._model_edges(name):
                if child not in stack:
                    best = max(best, 1 + depth(child, stack))
            stack.discard(name)
            memo[name] = best
            return best

        for index, name in enumerate(self.spec.selectable):
            if name in self.models and depth(name, set()) > self.limits.max_depth:
                self.add(
                    "limits_exceeded",
                    f"Models nest deeper than {self.limits.max_depth} levels from {name!r}.",
                    f"selectable.{index}",
                )

    # --- theme --------------------------------------------------------------------------

    def _check_theme(self) -> None:
        spec = self.spec
        if spec.spec_version not in SUPPORTED_SPEC_VERSIONS:
            self.add(
                "unknown_spec_version",
                f"spec_version {spec.spec_version} is not supported "
                f"(supported: {', '.join(map(str, SUPPORTED_SPEC_VERSIONS))}).",
                "spec_version",
            )
        if not _THEME_PATH.fullmatch(spec.theme.path):
            self.add(
                "invalid_theme_path",
                "The theme path must be lowercase letters, digits and underscores, "
                "with '/' between levels.",
                "theme.path",
            )
        for index, dep in enumerate(spec.theme.depends_on):
            path = f"theme.depends_on.{index}"
            if dep == spec.theme.path or self._reaches_self(dep):
                self.add("dependency_cycle", f"Theme {dep!r} depends back on this theme.", path)
            if dep == spec.theme.path:
                continue
            if dep not in self.themes:
                self.add("unknown_dependency", f"Theme {dep!r} does not exist.", path)
            elif self.themes[dep].archived:
                self.add("archived_dependency", f"Theme {dep!r} is archived.", path)

    def _reaches_self(self, start: str) -> bool:
        seen: set[str] = set()
        pending = [start]
        while pending:
            current = pending.pop()
            if current in seen or current not in self.themes:
                continue
            seen.add(current)
            for dep in self.themes[current].depends_on:
                if dep == self.spec.theme.path:
                    return True
                pending.append(dep)
        return False

    # --- names --------------------------------------------------------------------------

    def _check_name(self, name: str, path: str, *, kind: str, type_name: bool = False) -> None:
        if not _IDENTIFIER.fullmatch(name):
            self.add("invalid_identifier", f"{kind} name {name!r} is not an identifier.", path)
        elif keyword.iskeyword(name):
            self.add("invalid_identifier", f"{kind} name {name!r} is a Python keyword.", path)
        elif type_name and name in _RESERVED_TYPE_NAMES:
            self.add(
                "invalid_identifier", f"{kind} name {name!r} is reserved by the type grammar.", path
            )
        elif kind == "Field" and name.startswith(_RESERVED_FIELD_PREFIXES):
            self.add(
                "invalid_identifier",
                f"Field name {name!r} cannot start with '_', 'model_' or 'scinr_'.",
                path,
            )

    def _check_enums(self) -> None:
        for name, enum_spec in self.enums.items():
            path = f"enums.{name}"
            self._check_name(name, path, kind="Enum", type_name=True)
            if name in self.models:
                self.add("duplicate_name", f"{name!r} is both an enum and a model.", path)
            if name in self.taken_models or name in self.taken_enums:
                self.add(
                    "model_name_conflict",
                    f"{name!r} is already used by a model or enum of another theme.",
                    path,
                )
            seen: set[str] = set()
            # Where the values are in the document: the list form has no ``values`` key.
            values_path = path if enum_spec.doc is None else f"{path}.values"
            for index, value in enumerate(enum_spec.values):
                if value in seen:
                    self.add(
                        "duplicate_name",
                        f"Enum value {value!r} is repeated.",
                        f"{values_path}.{index}",
                    )
                seen.add(value)

    # --- models -------------------------------------------------------------------------

    def _check_model(self, name: str, model: ModelSpec) -> None:
        path = f"models.{name}"
        self._check_name(name, path, kind="Model", type_name=True)
        if name in self.taken_models or name in self.taken_enums:
            self.add(
                "model_name_conflict",
                f"{name!r} is already used by a model or enum of another theme.",
                path,
            )
        if model.doc is None:
            self.warn("missing_description", f"Model {name!r} has no doc.", f"{path}.doc")
        if len(model.fields) > self.limits.max_fields_per_model:
            self.add(
                "limits_exceeded",
                f"Model {name!r} has {len(model.fields)} fields; the limit is "
                f"{self.limits.max_fields_per_model}.",
                f"{path}.fields",
            )
        resolved = self._check_inheritance(name, model, path)
        self._check_metadata(name, model, resolved, path)
        for field_name, field in model.fields.items():
            self._check_field(name, field_name, field, resolved)
        self._check_post_cycles(name, resolved)
        if model.post:
            self._check_record_post(model, resolved, path)

    def _enum_values(self) -> dict[str, tuple[str, ...]]:
        return {name: tuple(spec.values) for name, spec in self.enums.items()}

    def _check_record_post(self, model: ModelSpec, resolved: _Resolved, path: str) -> None:
        fields: dict[str, Any] | None = None
        if resolved.complete:
            fields = {
                field_name: self._type_of_field(field) if field is not None else None
                for field_name, field in resolved.fields.items()
            }
        problems = check_record_steps(
            model.post or [],
            fields,
            enum_names=set(self.enums) | self.all_enums,
            enum_values=self._enum_values(),
        )
        for index, code, message in problems:
            post_path = f"{path}.post"
            self.add(code, message, post_path if index is None else f"{post_path}.{index}")

    def _type_of_field(self, field: FieldSpec) -> TypeExpr | None:
        if not isinstance(field.type, str):
            return None
        try:
            return parse_type(field.type)
        except TypeSyntaxError:
            return None

    def _check_inheritance(self, name: str, model: ModelSpec, path: str) -> _Resolved:
        parents = model.parents()
        is_list = isinstance(model.extends, list)
        if is_list and not parents:
            self.add(
                "base_and_extends", f"Model {name!r} extends an empty list.", f"{path}.extends"
            )
        elif model.extends is None and model.base is None:
            self.add(
                "base_and_extends",
                f"Model {name!r} must declare exactly one of base and extends.",
                path,
            )
        elif model.extends is not None and model.base is not None and not is_list:
            self.add(
                "base_and_extends",
                f"Model {name!r} declares base and extends; base can only accompany a list of "
                "parents in extends.",
                path,
            )
        for index, parent in enumerate(parents):
            where = f"{path}.extends[{index}]" if is_list else f"{path}.extends"
            if parent not in self.models and parent not in self.dep_models:
                if parent in self.all_models:
                    self.add(
                        "reference_not_in_depends_on",
                        f"Model {parent!r} belongs to a theme that is not in depends_on.",
                        where,
                    )
                else:
                    self.add("unknown_extends", f"Model {parent!r} does not exist.", where)
        if self._extends_cycle_starts_at(name):
            self.add(
                "extends_cycle",
                f"Model {name!r} extends itself through {', '.join(map(repr, parents))}.",
                f"{path}.extends",
            )
        elif len(parents) + (1 if model.base is not None and is_list else 0) > 1:
            if self._mro(name) is None:
                self.add(
                    "invalid_mro",
                    f"The parents of model {name!r} cannot be put in a consistent order.",
                    f"{path}.extends",
                )
        if model.base is not None and model.base not in self.bases:
            self.add("unknown_base", f"Base profile {model.base!r} does not exist.", f"{path}.base")
        return self._resolve(name)

    def _extends_cycle_starts_at(self, name: str) -> bool:
        """True when ``name`` is in a cycle of ``extends`` and is its first model in the document."""
        reach: set[str] = set()
        pending = [p for p in self.models[name].parents() if p in self.models]
        while pending:
            current = pending.pop()
            if current in reach:
                continue
            reach.add(current)
            pending.extend(p for p in self.models[current].parents() if p in self.models)
        if name not in reach:
            return False
        order = list(self.models)
        members = [m for m in reach if self._reaches(m, name)] + [name]
        return min(members, key=order.index) == name

    def _reaches(self, start: str, target: str) -> bool:
        seen: set[str] = set()
        pending = [start]
        while pending:
            current = pending.pop()
            if current == target:
                return True
            if current in seen or current not in self.models:
                continue
            seen.add(current)
            pending.extend(self.models[current].parents())
        return False

    def _mro(self, name: str) -> list[str] | None:
        """C3 linearisation of a model; a profile counts as one parent. None: no consistent order."""

        def parents_of(node: str) -> list[str]:
            if node not in self.models:
                return []
            model = self.models[node]
            found = model.parents()
            if isinstance(model.extends, list) and model.base is not None:
                found = [*found, f"profile:{model.base}"]
            return found

        def merge(sequences: list[list[str]]) -> list[str] | None:
            result: list[str] = []
            sequences = [s for s in sequences if s]
            while sequences:
                for sequence in sequences:
                    head = sequence[0]
                    if not any(head in other[1:] for other in sequences):
                        break
                else:
                    return None
                result.append(head)
                sequences = [s[1:] if s[0] == head else s for s in sequences]
                sequences = [s for s in sequences if s]
            return result

        def linear(node: str, stack: tuple[str, ...]) -> list[str] | None:
            if node in stack:
                return None
            parents = parents_of(node)
            parts: list[list[str]] = []
            for parent in parents:
                one = linear(parent, (*stack, node))
                if one is None:
                    return None
                parts.append(one)
            merged = merge([*parts, parents])
            return None if merged is None else [node, *merged]

        return linear(name, ())

    def _check_metadata(self, name: str, model: ModelSpec, resolved: _Resolved, path: str) -> None:
        for key in model.metadata:
            if not _IDENTIFIER.fullmatch(key) or keyword.iskeyword(key):
                self.add(
                    "invalid_identifier",
                    f"Metadata name {key!r} is not a valid identifier.",
                    f"{path}.metadata.{key}",
                )
            if key in resolved.fields:
                self.add(
                    "duplicate_name",
                    f"Metadata {key!r} has the name of a field of model {name!r}.",
                    f"{path}.metadata.{key}",
                )
        if resolved.base is None or not resolved.base_known or resolved.base not in self.bases:
            return
        required = self.bases[resolved.base].required_metadata
        for key, type_text in required.items():
            if key not in resolved.metadata:
                self.add(
                    "missing_metadata",
                    f"Profile {resolved.base!r} requires the metadata {key!r}.",
                    f"{path}.metadata.{key}",
                )
            elif key in model.metadata:
                try:
                    expr = parse_type(type_text)
                except TypeSyntaxError:
                    continue
                if not _metadata_matches(model.metadata[key], expr):
                    self.add(
                        "invalid_metadata",
                        f"Metadata {key!r} must be of type {type_text}.",
                        f"{path}.metadata.{key}",
                    )

    # --- fields -------------------------------------------------------------------------

    def _check_field(self, model: str, name: str, field: FieldSpec, resolved: _Resolved) -> None:
        path = f"models.{model}.fields.{name}"
        self._check_name(name, path, kind="Field")
        if field.description is None:
            self.warn(
                "missing_description", f"Field {name!r} has no description.", f"{path}.description"
            )
        valid_type = self._check_type(model, name, field, path)
        field_names = set(resolved.fields) if resolved.complete else None
        if field.graph is not None:
            self._check_graph(model, name, field, field_names, valid_type, path)
        if field.post:
            self._check_post(model, name, field, resolved, valid_type, path)

    def _check_type(self, model: str, name: str, field: FieldSpec, path: str) -> bool:
        """Check the type of a field. Returns False when it does not fit the grammar."""
        type_path = f"{path}.type"
        if isinstance(field.type, OneOfSpec):
            self._check_one_of(field.type, type_path)
            return True
        try:
            expr = parse_type(field.type)
        except TypeSyntaxError as exc:
            self.add("invalid_type", str(exc), type_path)
            return False
        for ref in sorted(referenced_names(expr)):
            if ref in self.models or ref in self.enums or ref in self.dep_models:
                continue
            if ref in self.dep_enums:
                continue
            if ref in self.all_models or ref in self.all_enums:
                self.add(
                    "reference_not_in_depends_on",
                    f"{ref!r} belongs to a theme that is not in depends_on.",
                    type_path,
                )
            else:
                self.add("unknown_type_reference", f"{ref!r} is not an enum or a model.", type_path)
        return True

    def _check_one_of(self, one_of: OneOfSpec, path: str) -> None:
        discriminator_path = f"{path}.discriminator"
        for index, option in enumerate(one_of.one_of):
            option_path = f"{path}.one_of.{index}"
            if option in self.models:
                resolved = self._resolve(option)
                if one_of.discriminator not in resolved.fields:
                    if resolved.complete:
                        self.add(
                            "invalid_discriminator",
                            f"Model {option!r} has no field {one_of.discriminator!r}.",
                            discriminator_path,
                        )
                    continue
                spec = resolved.fields[one_of.discriminator]
                if spec is not None and not (
                    isinstance(spec.type, str) and self._is_literal(spec.type)
                ):
                    self.add(
                        "invalid_discriminator",
                        f"Field {one_of.discriminator!r} of {option!r} must be a Literal.",
                        discriminator_path,
                    )
            elif option in self.dep_models:
                if one_of.discriminator not in self.dep_models[option]:
                    self.add(
                        "invalid_discriminator",
                        f"Model {option!r} has no field {one_of.discriminator!r}.",
                        discriminator_path,
                    )
            elif option in self.all_models:
                self.add(
                    "reference_not_in_depends_on",
                    f"Model {option!r} belongs to a theme that is not in depends_on.",
                    option_path,
                )
            else:
                self.add("invalid_discriminator", f"Model {option!r} does not exist.", option_path)

    @staticmethod
    def _is_literal(text: str) -> bool:
        try:
            return isinstance(parse_type(text), LiteralOf)
        except TypeSyntaxError:
            return False

    def _target_fields(self, model: str) -> tuple[bool, set[str] | None]:
        """(known, field names or None when they cannot be listed) of a relationship target."""
        if model in self.models:
            resolved = self._resolve(model)
            return True, set(resolved.fields) if resolved.complete else None
        if model in self.all_models:
            return True, set(self.all_models[model])
        return False, None

    def _check_graph(
        self,
        model: str,
        name: str,
        field: FieldSpec,
        field_names: set[str] | None,
        valid_type: bool,
        path: str,
    ) -> None:
        graph = field.graph
        assert graph is not None
        graph_path = f"{path}.graph"
        for index, rel in enumerate(graph.field_relationships or []):
            rel_path = f"{graph_path}.field_relationships.{index}"
            if field_names is not None and rel.to_field not in field_names:
                self.add(
                    "graph_unknown_field",
                    f"Field {rel.to_field!r} does not exist in model {model!r}.",
                    f"{rel_path}.to_field",
                )
            self._check_rel_type(rel.rel_type, f"{rel_path}.rel_type")
        for index, rel in enumerate(graph.instance_relationships or []):
            rel_path = f"{graph_path}.instance_relationships.{index}"
            known, target_fields = self._target_fields(rel.target_model)
            # A model of a visible theme that is not in depends_on: the relationship is resolved by
            # name when documents are ingested (graph_mapper only uses the name), so it is allowed.
            by_name = rel.target_model in self.all_models and not (
                rel.target_model in self.models or rel.target_model in self.dep_models
            )
            if by_name:
                self.warn(
                    "graph_reference_by_name",
                    f"Model {rel.target_model!r} belongs to a theme that is not in depends_on: the "
                    "relationship is resolved by name when documents are ingested.",
                    f"{rel_path}.target_model",
                )
            if not known:
                self.warn(
                    "unknown_target_model",
                    f"Model {rel.target_model!r} is not defined in any available theme.",
                    f"{rel_path}.target_model",
                )
            for source, target in rel.join_via.items():
                join_path = f"{rel_path}.join_via.{source}"
                if field_names is not None and source not in field_names:
                    self.add(
                        "graph_unknown_field",
                        f"Field {source!r} does not exist in model {model!r}.",
                        join_path,
                    )
                if target_fields is not None and target not in target_fields:
                    self.add(
                        "graph_unknown_field",
                        f"Field {target!r} does not exist in model {rel.target_model!r}.",
                        join_path,
                        "warning" if by_name else "error",
                    )
            self._check_rel_type(rel.rel_type, f"{rel_path}.rel_type")
        sources = graph.normalization_source_fields
        if graph.normalization_model:
            if valid_type and not self._normalization_target_is_model(model, name, field):
                self.add(
                    "normalization_target_not_model",
                    "normalization_model needs a field whose type is a model.",
                    f"{graph_path}.normalization_model",
                )
            if not sources:
                self.warn(
                    "normalization_without_sources",
                    "Every plain field of the model is sent to the LLM and each distinct record "
                    "is normalized separately. List the source fields to reduce cost and "
                    "improve results.",
                    f"{graph_path}.normalization_source_fields",
                )
        for index, source in enumerate(sources or []):
            if source == name or (field_names is not None and source not in field_names):
                self.add(
                    "unknown_normalization_source",
                    f"{source!r} is not another field of model {model!r}.",
                    f"{graph_path}.normalization_source_fields.{index}",
                )

    def _check_rel_type(self, rel_type: str, path: str) -> None:
        written = _normalize_rel_type(rel_type)
        if written == rel_type:
            return
        # Newton falls back to "RELATED_TO" when nothing is left to normalize. Prefixing a
        # letter tells that case (no content at all) from a value that merely changes.
        if _normalize_rel_type(f"a {rel_type}") == "A":
            self.add(
                "invalid_rel_type",
                f"{rel_type!r} has no letters or digits, so it is not a relationship type.",
                path,
            )
            return
        self.warn(
            "invalid_rel_type",
            f"{rel_type!r} is not UPPER_SNAKE_CASE; Newton will write it as {written!r}.",
            path,
        )

    def _normalization_target_is_model(self, model: str, name: str, field: FieldSpec) -> bool:
        if isinstance(field.type, OneOfSpec):
            return True
        expr = self._type_of(model, name, field)
        while isinstance(expr, Optional_ | ListOf):
            expr = expr.inner if isinstance(expr, Optional_) else expr.item
        if not isinstance(expr, Named):
            return False
        if expr.name in self.models or expr.name in self.all_models:
            return True
        # An unknown name is already reported as unknown_type_reference.
        return expr.name not in self.enums and expr.name not in self.all_enums

    # --- post ---------------------------------------------------------------------------

    def _check_post(
        self,
        model: str,
        name: str,
        field: FieldSpec,
        resolved: _Resolved,
        valid_type: bool,
        path: str,
    ) -> None:
        steps = field.post or []
        post_path = f"{path}.post"
        if isinstance(field.type, OneOfSpec):
            self.add(
                "post_unsupported_field", "A union of models does not admit post steps.", post_path
            )
            return
        if not valid_type:
            return
        expr = self._type_of(model, name, field)
        assert expr is not None
        problems = check_post_steps(
            steps,
            expr,
            enum_names=set(self.enums) | self.all_enums,
            enum_values=self._enum_values(),
            field_name=name,
            model_fields=set(resolved.fields) if resolved.complete else None,
        )
        for index, code, message in problems:
            self.add(code, message, post_path if index is None else f"{post_path}.{index}")

    def _check_post_cycles(self, model: str, resolved: _Resolved) -> None:
        rules: dict[str, list[str]] = {}
        for name, field in resolved.fields.items():
            if field is None or not field.post:
                continue
            for step in field.post:
                if step.fn != "clear_if_empty":
                    continue
                try:
                    args = _ClearIfEmptyArgs.model_validate(step.args)
                except ValueError:
                    continue
                rules[name] = [d for d in args.fields if d != name]
        try:
            clear_if_empty_order(rules)
        except PostCycleError:
            pass
        else:
            return
        for members in self._cycles(rules):
            first = min(members)
            self.add(
                "post_dependency_cycle",
                "The clear_if_empty rules of "
                + ", ".join(sorted(members))
                + " depend on each other.",
                f"models.{model}.fields.{first}.post",
            )

    @staticmethod
    def _cycles(rules: Mapping[str, list[str]]) -> list[set[str]]:
        """The groups of fields that depend on each other (strongly connected, size > 1)."""

        def reach(start: str) -> set[str]:
            seen: set[str] = set()
            pending = [start]
            while pending:
                for dep in rules.get(pending.pop(), []):
                    if dep in rules and dep not in seen:
                        seen.add(dep)
                        pending.append(dep)
            return seen

        reaches = {name: reach(name) for name in rules}
        groups: list[set[str]] = []
        placed: set[str] = set()
        for name in rules:
            if name in placed or name not in reaches[name]:
                continue
            group = {name} | {o for o in reaches[name] if name in reaches[o]}
            placed |= group
            groups.append(group)
        return groups

    # --- selectable and reachability ----------------------------------------------------

    def _check_selectable(self) -> None:
        if self.spec.theme.role == "support":
            if self.spec.selectable:
                self.add(
                    "support_has_selectable",
                    "A support theme cannot have selectable models; list them in the themes "
                    "that use it.",
                    "selectable",
                )
            return
        if not self.spec.selectable:
            self.add("selectable_empty", "At least one model must be selectable.", "selectable")
        for index, name in enumerate(self.spec.selectable):
            if name in self.models or name in self.dep_models:
                continue  # own model, or re-exported from a dependency
            if name in self.all_models:
                self.add(
                    "reference_not_in_depends_on",
                    f"Model {name!r} belongs to a theme that is not listed in depends_on.",
                    f"selectable.{index}",
                )
            else:
                self.add(
                    "unknown_selectable",
                    f"Model {name!r} is not defined in this theme.",
                    f"selectable.{index}",
                )

    def _check_reachability(self) -> None:
        if self.spec.theme.role == "support":
            return  # every model of a support theme is there to be used by other themes
        reached: set[str] = set()
        pending = [n for n in self.spec.selectable if n in self.models]
        while pending:
            name = pending.pop()
            if name in reached:
                continue
            reached.add(name)
            pending.extend(self._model_edges(name))
            pending.extend(p for p in self.models[name].parents() if p in self.models)
        for name in self.models:
            if name not in reached:
                self.warn(
                    "unreachable_model",
                    f"Model {name!r} cannot be reached from any selectable model.",
                    f"models.{name}",
                )


def _structure_issues(exc: SpecFormatError) -> list[SpecIssue]:
    errors = exc.errors or [{"loc": [], "msg": str(exc)}]
    return [
        SpecIssue("structure", "error", error["msg"], ".".join(str(p) for p in error["loc"]))
        for error in errors
    ]


def validate_theme_spec(
    spec: ThemeSpec | Mapping[str, Any] | str,
    *,
    available_themes: Mapping[str, AvailableTheme] | None = None,
    available_bases: Mapping[str, ModelBaseInfo] | None = None,
    limits: SpecLimits | None = None,
) -> list[SpecIssue]:
    """
    Validate a theme specification without building anything.

    Args:
        spec: A ``ThemeSpec``, a mapping, or JSON or YAML text.
        available_themes: Every visible theme except this one, by path. ``None`` means none.
        available_bases: The base profiles by name. ``None`` means the registered ones.
        limits: Technical limits. ``None`` means the defaults.

    Returns:
        The issues in document order. A document that does not fit the ``ThemeSpec`` schema
        gives only ``structure`` issues. Use :func:`has_errors` to tell errors from warnings.
    """
    if not isinstance(spec, ThemeSpec):
        try:
            spec = load_theme_spec(spec if isinstance(spec, str) else dict(spec))
        except SpecFormatError as exc:
            return _structure_issues(exc)
    bases = (
        available_bases if available_bases is not None else {i.name: i for i in list_model_bases()}
    )
    return _Validator(spec, available_themes or {}, bases, limits or SpecLimits()).run()


def _enums_in(annotation: Any, found: set[str]) -> None:
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        found.add(annotation.__name__)
        return
    for arg in typing.get_args(annotation):
        _enums_in(arg, found)


def available_themes_from_classes(
    path: str,
    classes: Iterable[type[BaseModel]],
    *,
    depends_on: Iterable[str] = (),
    extra_enums: Iterable[str] = (),
) -> AvailableTheme:
    """
    Describe a loaded theme for :func:`validate_theme_spec`.

    Args:
        path: The theme path.
        classes: Every model class of the theme, not only the selectable ones.
        depends_on: The paths of the themes it depends on.
        extra_enums: Names of enums the theme defines even if none of its models uses them.

    Returns:
        The models with their field names and the enums used in their annotations.
    """
    models: dict[str, tuple[str, ...]] = {}
    enums: set[str] = set(extra_enums)
    for cls in classes:
        models[cls.__name__] = tuple(cls.model_fields)
        for field in cls.model_fields.values():
            _enums_in(field.annotation, enums)
    return AvailableTheme(
        path=path, models=models, enums=tuple(sorted(enums)), depends_on=tuple(depends_on)
    )


def _models_of_spec(
    spec: ThemeSpec, external: Mapping[str, tuple[str, ...]]
) -> dict[str, tuple[str, ...]]:
    models = spec.models

    def names(name: str, seen: frozenset[str]) -> tuple[str, ...]:
        model = models.get(name)
        if model is None or name in seen:
            return tuple(external.get(name, ()))
        inherited: tuple[str, ...] = ()
        for parent in reversed(model.parents()):  # the first parent is applied last
            inherited += tuple(n for n in names(parent, seen | {name}) if n not in inherited)
        own = tuple(key for key in model.fields if key not in inherited)
        return inherited + own

    return {name: names(name, frozenset()) for name in models}


def available_theme_from_spec(
    spec: ThemeSpec, others: Mapping[str, AvailableTheme]
) -> AvailableTheme:
    """
    Describe a theme that is not loaded (a draft, a theme of a bundle) for the themes that use it.

    Each model comes with its field names, the inherited ones first: ``extends`` is followed
    inside the theme, and a parent in another theme gives its names through ``others``.
    Models that ``selectable`` re-exports from a dependency are not part of this theme.
    """
    external: dict[str, tuple[str, ...]] = {}
    for dependency in spec.theme.depends_on:
        if dependency in others:
            external.update(others[dependency].models)
    return AvailableTheme(
        path=spec.theme.path,
        models=_models_of_spec(spec, external),
        enums=tuple(spec.enums),
        depends_on=tuple(spec.theme.depends_on),
    )
