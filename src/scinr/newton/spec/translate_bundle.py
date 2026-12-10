"""
Translate a Python package with nested themes into a :class:`ThemeBundle`, without running it.

Every folder with a ``catalog.py`` is a theme (the deepest one owns each file). The files that
no catalog owns are shared modules: each folder of them becomes a *support* theme. Names are
resolved across the whole package (class names are unique, ``duplicate_class`` otherwise), so a
theme that imports a class of another unit gets a ``depends_on`` entry. Nothing is imported or
run: only the syntax tree is read.

Issue codes of the bundle (``path`` is ``"<file relative to the package root>:<line>"``; the ones
of the archive use ``"<zip>:1"``):

=================================  ========  ================================================
code                               severity  meaning
=================================  ========  ================================================
``bundle_prefix_required``         error     no ``path_prefix`` and no root folder
``invalid_package``                error     ``package`` is not a dotted module name
``bundle_path_conflict``           error     two units get the same theme path
``path_normalized``                warning   a folder name was changed to make a theme path
``limits_exceeded``                error     more themes than ``max_themes`` (and archive limits)
``duplicate_class``                error     a class name is defined in two units
``base_class_with_code``           warning   a base with code that is not a registered profile
``aggregator_module_dropped``      warning   a shared module that only re-exports sub-themes
``descendant_selectable_dropped``  warning   a parent theme listed a model of its sub-theme
``theme_demoted_to_support``       warning   a parent that offered only its sub-themes' models became a support theme
``bundle_dependency_cycle``        error     a cycle of ``depends_on`` that includes a theme
``code_dropped``                   warning   methods, validators or metadata that were dropped
``model_config_dropped``           warning   ``model_config`` of a model was dropped
``module_code_dropped``            warning   functions, statements or imports of a module
``field_template_approximated``    warning   a field helper with extra statements was expanded
``field_value_approximated``       warning   an unknown call as a field value (type kept)
``graph_key_dropped``              warning   ``json_schema_extra`` keys the format cannot keep
``metadata_dropped``               warning   a ``ClassVar`` with a value that is not a literal
=================================  ========  ================================================

Also reused: ``ignored_file``, ``syntax_error``, ``invalid_zip``, ``unsafe_path``,
``invalid_encoding`` and the translation codes of ``translate_python_theme``.
"""

import ast
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from scinr.newton.spec._archive import ArchiveLimits, read_python_archive
from scinr.newton.spec._document import is_json_value
from scinr.newton.spec.bundle import bundle_order
from scinr.newton.spec.models import ThemeBundle, ThemeRole, ThemeSpec
from scinr.newton.spec.translate import (
    _evaluate,
    _Options,
    _Template,
    _Translator,
)
from scinr.newton.spec.validation import SpecIssue

_SEGMENT = re.compile(r"[^a-z0-9_]")
_UNDERSCORES = re.compile(r"_+")


@dataclass(frozen=True)
class BundleThemeTranslation:
    """The translation of one unit of the package."""

    path: str
    role: ThemeRole
    folder: str  # folder inside the package ("" = its root)
    files: tuple[str, ...]  # files of the unit, relative to the package root
    spec: ThemeSpec | None
    issues: list[SpecIssue]  # path "<file relative to the package root>:<line>"


@dataclass(frozen=True)
class BundleTranslationResult:
    """The bundle (``None`` only when no unit produced a specification) and every problem."""

    bundle: ThemeBundle | None
    themes: list[BundleThemeTranslation]  # dependencies first
    issues: list[SpecIssue]  # archive and bundle level
    package: str | None
    profiles_used: dict[str, str]  # qualname -> profile name

    def has_errors(self) -> bool:
        """True when the bundle level or any theme has an error."""
        return any(i.severity == "error" for i in self.issues) or any(
            i.severity == "error" for t in self.themes for i in t.issues
        )


# -- index ----------------------------------------------------------------------------------


@dataclass
class _ClassEntry:
    unit: str  # theme path of the unit
    file: str  # relative to the package root
    line: int
    kind: Literal["model", "enum", "profile"]
    module: str
    node: ast.ClassDef
    profile: str | None = None


@dataclass
class _BundleIndex:
    """Every class, constant and template of the package, found without running anything."""

    package: str
    classes: dict[str, _ClassEntry] = field(default_factory=dict)
    constants: dict[str, dict[str, Any]] = field(default_factory=dict)  # module -> name -> value
    templates: dict[str, _Template] = field(default_factory=dict)  # "module:name" -> template
    subclasses: Counter = field(default_factory=Counter)
    issues: list[SpecIssue] = field(default_factory=list)

    def constant_value(self, key: str) -> Any:
        module, _, name = key.partition(":")
        return self.constants[module][name]

    def find_constant(self, name: str, absolute: str | None) -> str | None:
        if absolute and name in self.constants.get(absolute, {}):
            return f"{absolute}:{name}"
        found = [m for m, names in self.constants.items() if name in names]
        return f"{found[0]}:{name}" if len(found) == 1 else None

    def find_template(self, name: str, absolute: str | None) -> str | None:
        if absolute and f"{absolute}:{name}" in self.templates:
            return f"{absolute}:{name}"
        found = [k for k in self.templates if k.partition(":")[2] == name]
        return found[0] if len(found) == 1 else None

    def names_of_module(self, module: str) -> list[str]:
        names = [n for n, e in self.classes.items() if e.module == module]
        names += list(self.constants.get(module, {}))
        names += [k.partition(":")[2] for k in self.templates if k.partition(":")[0] == module]
        return names


@dataclass
class _Unit:
    path: str
    role: ThemeRole  # "support" for shared units; "selectable" for folders with a catalog.py
    base: tuple[str, ...]  # folder every key of ``files`` is relative to
    files: dict[str, str]
    parsed: dict[str, ast.Module] = field(default_factory=dict)

    def package(self, root: str) -> str:
        return ".".join([root, *self.base])


def _module_of(root: str, file: str) -> str:
    parts = list(file.removesuffix(".py").split("/"))
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join([root, *parts])


def _is_enum_class(node: ast.ClassDef) -> bool:
    return any(
        (isinstance(b, ast.Name) and b.id in ("Enum", "StrEnum"))
        or (isinstance(b, ast.Attribute) and b.attr in ("Enum", "StrEnum"))
        for b in node.bases
    )


def _template_of(module: str, node: ast.FunctionDef) -> _Template | None:
    if node.decorator_list or node.args.vararg or node.args.kwarg:
        return None
    body = list(node.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    if not body or not isinstance(body[-1], ast.Return):
        return None
    ret = body[-1].value
    if not (
        isinstance(ret, ast.Call) and isinstance(ret.func, ast.Name) and ret.func.id == "Field"
    ):
        return None
    assigns: list[tuple[str, ast.expr]] = []
    approximated = False
    for stmt in body[:-1]:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            assigns.append((stmt.targets[0].id, stmt.value))
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value:
            assigns.append((stmt.target.id, stmt.value))
        else:
            approximated = True
    positional = [a.arg for a in (*node.args.posonlyargs, *node.args.args)]
    keyword_only = [a.arg for a in node.args.kwonlyargs]
    defaults: dict[str, ast.expr] = {}
    for name, value in zip(reversed(positional), reversed(node.args.defaults), strict=False):
        defaults[name] = value
    for name, kw_default in zip(keyword_only, node.args.kw_defaults, strict=True):
        if kw_default is not None:
            defaults[name] = kw_default
    return _Template(
        module=module,
        name=node.name,
        line=node.lineno,
        params=tuple([*positional, *keyword_only]),
        defaults=defaults,
        assigns=tuple(assigns),
        field_call=ret,
        approximated=approximated,
    )


def _build_index(
    units: list[_Unit], root: str, profiles: Mapping[str, str]
) -> tuple[_BundleIndex, dict[str, str]]:
    index = _BundleIndex(root)
    used: dict[str, str] = {}
    entries: list[tuple[_Unit, str]] = sorted(
        ((u, "/".join([*u.base, f]) if u.base else f) for u in units for f in u.files),
        key=lambda pair: pair[1],
    )
    for unit, full in entries:
        local = full[len("/".join(unit.base)) + 1 :] if unit.base else full
        tree = unit.parsed.get(local)
        if tree is None:
            continue
        module = _module_of(root, full)
        consts = index.constants.setdefault(module, {})

        def lookup(name: str, consts: dict[str, Any] = consts) -> Any:
            return consts[name]

        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef):
                qualname = f"{module}:{stmt.name}"
                kind: Literal["model", "enum", "profile"] = "model"
                profile = None
                if qualname in profiles:
                    kind, profile = "profile", profiles[qualname]
                    used[qualname] = profile
                elif _is_enum_class(stmt):
                    kind = "enum"
                previous = index.classes.get(stmt.name)
                if previous is not None:
                    if previous.unit != unit.path:
                        index.issues.append(
                            SpecIssue(
                                "duplicate_class",
                                "error",
                                f"Class {stmt.name!r} is defined twice (first in "
                                f"{previous.file}:{previous.line}).",
                                f"{full}:{stmt.lineno}",
                            )
                        )
                    continue
                index.classes[stmt.name] = _ClassEntry(
                    unit.path, full, stmt.lineno, kind, module, stmt, profile
                )
                for base in stmt.bases:
                    if isinstance(base, ast.Name):
                        index.subclasses[base.id] += 1
                    elif isinstance(base, ast.Attribute):
                        index.subclasses[base.attr] += 1
            elif isinstance(stmt, ast.FunctionDef):
                template = _template_of(module, stmt)
                if template is not None:
                    index.templates[f"{module}:{stmt.name}"] = template
            elif isinstance(stmt, ast.Assign | ast.AnnAssign):
                if isinstance(stmt, ast.Assign):
                    if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                        continue
                    name, value = stmt.targets[0].id, stmt.value
                else:
                    if not isinstance(stmt.target, ast.Name) or stmt.value is None:
                        continue
                    name, value = stmt.target.id, stmt.value
                try:
                    evaluated = _evaluate(value, lookup)
                except (ValueError, RecursionError):
                    continue
                if is_json_value(evaluated):
                    consts[name] = evaluated
    return index, used


# -- units ----------------------------------------------------------------------------------


def _normalize(segment: str, seen: dict[str, str], issues: list[SpecIssue], where: str) -> str:
    fixed = _UNDERSCORES.sub("_", _SEGMENT.sub("_", segment.lower())) or "_"
    if fixed != segment and segment not in seen:
        issues.append(
            SpecIssue(
                "path_normalized",
                "warning",
                f"The folder name {segment!r} became {fixed!r} in the theme path.",
                where,
            )
        )
    seen[segment] = fixed
    return fixed


def _parts(file: str) -> tuple[str, ...]:
    return tuple(file.split("/"))


def _units(files: Mapping[str, str], prefix: str, issues: list[SpecIssue]) -> list[_Unit]:
    """Group the files into units: a theme per folder with ``catalog.py``, support themes for the rest."""
    roots = {_parts(f)[:-1] for f in files if _parts(f)[-1] == "catalog.py"}
    groups: dict[tuple[str, tuple[str, ...]], dict[str, str]] = {}
    for file, text in files.items():
        folder = _parts(file)[:-1]
        owner = max((r for r in roots if folder[: len(r)] == r), key=len, default=None)
        key = ("T", owner) if owner is not None else ("S", folder)
        base = key[1]
        groups.setdefault(key, {})["/".join(_parts(file)[len(base) :])] = text
    seen: dict[str, str] = {}
    units: list[_Unit] = []
    for (kind, folder), unit_files in sorted(groups.items()):
        segments = [_normalize(s, seen, issues, f"{'/'.join(folder)}:1") for s in folder]
        if kind == "S" and (
            not folder or any(len(r) > len(folder) and r[: len(folder)] == folder for r in roots)
        ):
            segments.append("shared")
        path = "/".join([prefix, *segments])
        units.append(_Unit(path, "selectable" if kind == "T" else "support", folder, unit_files))
    return units


def _is_aggregator(file: str, tree: ast.Module, roots: set[tuple[str, ...]]) -> bool:
    """A shared module with no classes or functions whose imports all come from its sub-themes."""
    imports = [s for s in tree.body if isinstance(s, ast.ImportFrom)]
    if not imports:
        return False
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            return False
    folder = _parts(file)[:-1]
    for stmt in imports:
        if stmt.level == 0:
            return False
        base = folder[: len(folder) - (stmt.level - 1)] if stmt.level - 1 <= len(folder) else None
        if base is None:
            return False
        target = (*base, *(stmt.module.split(".") if stmt.module else []))
        if not any(len(r) > len(folder) and target[: len(r)] == r for r in roots):
            return False
    return True


def _sccs(deps: Mapping[str, list[str]]) -> list[list[str]]:
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on: set[str] = set()
    result: list[list[str]] = []
    counter = [0]

    def visit(node: str) -> None:
        index[node] = low[node] = counter[0]
        counter[0] += 1
        stack.append(node)
        on.add(node)
        for other in deps.get(node, []):
            if other not in index:
                visit(other)
                low[node] = min(low[node], low[other])
            elif other in on:
                low[node] = min(low[node], index[other])
        if low[node] == index[node]:
            group = []
            while True:
                top = stack.pop()
                on.discard(top)
                group.append(top)
                if top == node:
                    break
            result.append(sorted(group))

    for node in sorted(deps):
        if node not in index:
            visit(node)
    return result


def _merge(group: list[_Unit]) -> _Unit:
    """One unit with the files of several: its base folder is their common ancestor."""
    base: tuple[str, ...] = group[0].base
    for unit in group[1:]:
        n = 0
        while n < min(len(base), len(unit.base)) and base[n] == unit.base[n]:
            n += 1
        base = base[:n]
    files: dict[str, str] = {}
    parsed: dict[str, ast.Module] = {}
    for unit in group:
        extra = unit.base[len(base) :]
        for name, text in unit.files.items():
            key = "/".join([*extra, name])
            files[key] = text
            if name in unit.parsed:
                parsed[key] = unit.parsed[name]
    first = min(group, key=lambda u: (len(u.base), u.path))
    return _Unit(first.path, "support", base, files, parsed)


def _rewrite(issue: SpecIssue, base: tuple[str, ...]) -> SpecIssue:
    if not base:
        return issue
    return SpecIssue(issue.code, issue.severity, issue.message, "/".join(base) + "/" + issue.path)


# -- homonymous classes ---------------------------------------------------------------------


def _pascal(unit_path: str) -> str:
    """``p/law_and_justice/shared`` -> ``LawAndJustice``: the last segment that names the theme."""
    segments = unit_path.split("/")
    name = segments[-1] if segments[-1] != "shared" or len(segments) == 1 else segments[-2]
    return "".join(word[:1].upper() + word[1:] for word in name.split("_") if word) or "Theme"


def _absolute_module(root: str, file: str, stmt: ast.ImportFrom) -> str:
    """The dotted module an ``import from`` names, resolved against the package root."""
    if not stmt.level:
        return stmt.module or ""
    module = _module_of(root, file)
    package = module if file.endswith("__init__.py") else module.rpartition(".")[0]
    parts = package.split(".")[: max(len(package.split(".")) - (stmt.level - 1), 0)]
    if stmt.module:
        parts += stmt.module.split(".")
    return ".".join(parts)


def _apply_edits(text: str, edits: list[tuple[int, int, int, str]]) -> str:
    """Replace ``(line, start byte, end byte, new)`` spans; positions are those of ``ast``."""
    lines = text.split("\n")
    encoded = [line.encode("utf-8") for line in lines]
    for line, start, end, new in sorted(set(edits), reverse=True):
        row = encoded[line - 1]
        encoded[line - 1] = row[:start] + new.encode("utf-8") + row[end:]
    return "\n".join(row.decode("utf-8") for row in encoded)


def _rename_edits(
    tree: ast.Module, text: str, renames: Mapping[str, str], *, owner: bool, imported: set[str]
) -> list[tuple[int, int, int, str]]:
    """
    The edits that rename classes in one file.

    ``owner``: the file belongs to the unit that defines the classes (definitions, uses, imports
    of its own modules, forward references in annotations and ``target_model`` strings change).
    Otherwise only the names in ``imported`` (imported from the owning unit without ``as``) change.
    """
    edits: list[tuple[int, int, int, str]] = []
    lines = text.split("\n")

    def in_string(node: ast.Constant, old: str, new: str) -> None:
        if node.end_lineno != node.lineno or node.end_col_offset is None:
            return
        row = lines[node.lineno - 1].encode("utf-8")
        segment = row[node.col_offset : node.end_col_offset]
        replaced = re.sub(rb"\b" + re.escape(old.encode()) + rb"\b", new.encode(), segment)
        if replaced != segment:
            edits.append((node.lineno, node.col_offset, node.end_col_offset, replaced.decode()))

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in renames:
            if owner or node.id in imported:
                edits.append(
                    (node.lineno, node.col_offset, node.end_col_offset or 0, renames[node.id])
                )
        elif owner and isinstance(node, ast.ClassDef) and node.name in renames:
            row = lines[node.lineno - 1].encode("utf-8")
            match = re.compile(rb"class\s+(" + re.escape(node.name.encode()) + rb")\b").search(
                row, node.col_offset
            )
            if match:
                edits.append((node.lineno, match.start(1), match.end(1), renames[node.name]))
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in renames and (owner or alias.name in imported):
                    edits.append(
                        (
                            alias.lineno,
                            alias.col_offset,
                            alias.col_offset + len(alias.name.encode()),
                            renames[alias.name],
                        )
                    )
        elif owner and isinstance(node, ast.AnnAssign):
            for part in ast.walk(node.annotation):
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    for old, new in renames.items():
                        in_string(part, old, new)
        elif owner and isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=False):
                if (
                    isinstance(key, ast.Constant)
                    and key.value == "target_model"
                    and isinstance(value, ast.Constant)
                    and value.value in renames
                ):
                    in_string(value, value.value, renames[value.value])
    return edits


def _rename_homonyms(units: list[_Unit], root: str, issues: list[SpecIssue]) -> set[str]:
    """
    Give every class that two themes both define a name of its own.

    Newton resolves classes by name, so the first definition keeps it (a shared theme before a
    theme, then the one nearest the package root, then the path) and each of the others gets its
    theme at the end (``KeyDate`` -> ``KeyDateLawAndJustice``), with a warning. The definition,
    its uses in the theme and the imports of other themes are rewritten in the sources.

    Returns the class names that more than one theme defines (renamed or not).
    """
    defined: dict[str, list[tuple[_Unit, str, ast.ClassDef]]] = {}
    for unit in units:
        for local, tree in unit.parsed.items():
            for stmt in tree.body:
                if isinstance(stmt, ast.ClassDef):
                    defined.setdefault(stmt.name, []).append((unit, local, stmt))
    homonyms = {
        name for name, entries in defined.items() if len({u.path for u, _, _ in entries}) > 1
    }
    taken = set(defined)
    renames: dict[str, dict[str, str]] = {}  # unit path -> old -> new
    for name in sorted(defined):
        owners = {u.path: (u, local, stmt) for u, local, stmt in defined[name]}
        if len(owners) < 2:
            continue
        ordered = sorted(
            owners.values(), key=lambda o: (o[0].role != "support", len(o[0].base), o[0].path)
        )
        for unit, local, stmt in ordered[1:]:
            new = f"{name}{_pascal(unit.path)}"
            where = f"{'/'.join([*unit.base, local])}:{stmt.lineno}"
            if new in taken:
                issues.append(
                    SpecIssue(
                        "class_rename_conflict",
                        "error",
                        f"Class {name!r} is defined by more than one theme and its new name "
                        f"{new!r} is already taken.",
                        where,
                    )
                )
                continue
            taken.add(new)
            renames.setdefault(unit.path, {})[name] = new
            issues.append(
                SpecIssue(
                    "class_renamed_for_uniqueness",
                    "warning",
                    f"Class {name!r} is also defined by another theme; it became {new!r} in "
                    f"theme {unit.path!r}.",
                    where,
                )
            )
    if not renames:
        return homonyms
    by_path = {u.path: u for u in units}
    modules = {
        path: {_module_of(root, "/".join([*by_path[path].base, f])) for f in by_path[path].files}
        for path in renames
    }
    for unit in units:
        own = renames.get(unit.path, {})
        for local, tree in list(unit.parsed.items()):
            full = "/".join([*unit.base, local])
            imported: dict[str, str] = {}
            for stmt in ast.walk(tree):
                if not isinstance(stmt, ast.ImportFrom):
                    continue
                module = _absolute_module(root, full, stmt)
                for path, mapping in renames.items():
                    if path != unit.path and module in modules[path]:
                        for alias in stmt.names:
                            if alias.name in mapping and alias.asname is None:
                                imported[alias.name] = mapping[alias.name]
            if not own and not imported:
                continue
            mapping = {**imported, **own}
            edits = _rename_edits(
                tree, unit.files[local], mapping, owner=bool(own), imported=set(imported)
            )
            if not edits:
                continue
            text = _apply_edits(unit.files[local], edits)
            unit.files[local] = text
            unit.parsed[local] = ast.parse(text, filename=local)
    return homonyms


def _graph_candidates(
    spec: ThemeSpec, unit_path: str, index: "_BundleIndex"
) -> dict[str, list[tuple[str, str, str, str]]]:
    """
    The themes that define the ``target_model`` of the graph relationships of ``spec``.

    Result: dependency path -> ``(where, model, field, target)`` of each reference to it.
    """
    found: dict[str, list[tuple[str, str, str, str]]] = {}
    for model_name, model in spec.models.items():
        for field_name, field_spec in model.fields.items():
            graph = field_spec.graph
            for rel in (graph.instance_relationships or []) if graph else []:
                entry = index.classes.get(rel.target_model)
                if (
                    entry is None
                    or entry.unit == unit_path
                    or rel.target_model in spec.models
                    or entry.unit in spec.theme.depends_on
                ):
                    continue
                found.setdefault(entry.unit, []).append(
                    (
                        f"models.{model_name}.fields.{field_name}.graph.instance_relationships",
                        model_name,
                        field_name,
                        rel.target_model,
                    )
                )
    return found


def _drop_graph_references(spec: ThemeSpec, refs: list[tuple[str, str, str, str]]) -> ThemeSpec:
    """The spec without the instance relationships named in ``refs`` (model, field, target)."""
    models = dict(spec.models)
    for _, model_name, field_name, target in refs:
        model = models[model_name]
        field_spec = model.fields[field_name]
        graph = field_spec.graph
        if graph is None:
            continue
        kept = [r for r in graph.instance_relationships or [] if r.target_model != target]
        graph = graph.model_copy(update={"instance_relationships": kept or None})
        graph = graph if graph.model_fields_set and graph.model_dump(exclude_none=True) else None
        fields = {**model.fields, field_name: field_spec.model_copy(update={"graph": graph})}
        models[model_name] = model.model_copy(update={"fields": fields})
    return spec.model_copy(update={"models": models})


def _known_fields(
    spec: ThemeSpec, name: str, seen: frozenset[str] = frozenset()
) -> set[str] | None:
    """
    The field names of model ``name`` of ``spec``, inherited ones included.

    ``None`` when they cannot all be seen: the model is not in the theme, has a base profile other
    than ``plain`` (the profile brings fields), or has a parent outside the theme.
    """
    model = spec.models.get(name)
    if model is None or name in seen or model.base not in (None, "plain"):
        return None
    fields = set(model.fields)
    for parent in model.parents():
        inherited = _known_fields(spec, parent, seen | {name})
        if inherited is None:
            return None
        fields |= inherited
    return fields


def _missing_join_fields(
    spec: ThemeSpec, model_name: str, field_name: str, target: str, target_spec: ThemeSpec
) -> list[str]:
    """
    The ``join_via`` target fields of the relationships of ``model_name.field_name`` to ``target``
    that ``target`` does not have. Empty when the fields of ``target`` cannot be known.
    """
    known = _known_fields(target_spec, target)
    graph = spec.models[model_name].fields[field_name].graph
    if known is None or graph is None:
        return []
    missing: list[str] = []
    for rel in graph.instance_relationships or []:
        if rel.target_model == target:
            missing += [f for f in rel.join_via.values() if f not in known and f not in missing]
    return missing


def _ambiguous_graph_references(
    spec: ThemeSpec, homonyms: set[str]
) -> list[tuple[str, str, str, str]]:
    """
    The relationships of ``spec`` whose ``target_model`` is a class name that several themes define.

    Renaming homonyms rewrites ``target_model`` only in the theme that owns the renamed class, so the
    original name in any other theme cannot tell which class it meant. A theme that defines the name
    itself is not ambiguous. Result: ``(where, model, field, target)``, like ``_graph_candidates``.
    """
    found: list[tuple[str, str, str, str]] = []
    for model_name, model in spec.models.items():
        for field_name, field_spec in model.fields.items():
            graph = field_spec.graph
            for rel in (graph.instance_relationships or []) if graph else []:
                ref = (
                    f"models.{model_name}.fields.{field_name}.graph.instance_relationships",
                    model_name,
                    field_name,
                    rel.target_model,
                )
                if (
                    rel.target_model in homonyms
                    and rel.target_model not in spec.models
                    and ref not in found
                ):
                    found.append(ref)
    return found


def _infer_graph_dependencies(
    translated: dict[str, tuple[_Unit, Any, list[SpecIssue]]],
    index: "_BundleIndex",
    homonyms: set[str],
) -> None:
    """
    Add to ``depends_on`` the themes that define the ``target_model`` of the graph relationships.

    In Python a relationship names its target as a string, resolved by name at run time, so the
    module needs no import and the translator cannot see the dependency in the imports. A
    dependency that would close a cycle that cannot be merged (one that includes a selectable
    theme) is not added: the relationship is kept by name (``graph_reference_by_name``), which
    ingestion resolves by name. A relationship is dropped (``graph_reference_dropped``) only when
    its target is ambiguous (a class name that several themes define), when the theme that
    defines its target could not be translated, or when it is kept by name and ``join_via`` names a
    field the target does not have. ``translated`` is updated in place.
    """

    def mergeable(path: str) -> bool:
        unit = translated[path][0]
        return unit.role == "support" and not any(f.endswith("catalog.py") for f in unit.files)

    deps: dict[str, set[str]] = {
        p: {d for d in spec.theme.depends_on if d in translated and d != p}
        for p, (_, spec, _) in translated.items()
        if spec is not None
    }

    def reach(start: str, graph: dict[str, set[str]]) -> set[str]:
        seen: set[str] = set()
        stack = [start]
        while stack:
            for nxt in graph.get(stack.pop(), ()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    def dropped(ref: tuple[str, str, str, str], reason: str) -> SpecIssue:
        where, model_name, field_name, target = ref
        return SpecIssue(
            "graph_reference_dropped",
            "warning",
            f"The relationship of {model_name}.{field_name} to {target!r} was dropped: {reason}.",
            where,
        )

    for path in sorted(translated):
        unit, spec, unit_issues = translated[path]
        if spec is None:
            continue
        ambiguous = _ambiguous_graph_references(spec, homonyms)
        for ref in ambiguous:
            unit_issues.append(
                dropped(
                    ref,
                    f"more than one theme defines a class {ref[3]!r}, so the target is ambiguous",
                )
            )
        if ambiguous:
            spec = _drop_graph_references(spec, ambiguous)
        added: list[str] = []
        to_drop: list[tuple[str, str, str, str]] = []
        for dep, refs in sorted(_graph_candidates(spec, path, index).items()):
            if dep not in deps:  # the theme that defines the target has no specification
                for ref in refs:
                    unit_issues.append(
                        dropped(ref, f"the theme {dep!r} that defines it could not be translated")
                    )
                to_drop.extend(refs)
                continue
            forward = reach(dep, deps)
            if path in forward:  # dep already leads back to this theme: a cycle would close
                cycle = {n for n in forward if path in reach(n, deps) or n == path} | {dep, path}
                if not all(mergeable(n) for n in cycle):
                    target_spec = translated[dep][1]
                    for ref in refs:
                        where, model_name, field_name, target = ref
                        missing = _missing_join_fields(
                            spec, model_name, field_name, target, target_spec
                        )
                        if missing:
                            unit_issues.append(
                                dropped(
                                    ref,
                                    f"{target!r} ({dep!r}) has no field {missing[0]!r} named in join_via",
                                )
                            )
                            to_drop.append(ref)
                        else:
                            unit_issues.append(
                                SpecIssue(
                                    "graph_reference_by_name",
                                    "warning",
                                    f"The relationship of {model_name}.{field_name} to {target!r} "
                                    f"({dep!r}) is kept by name: depending on {dep!r} would close a "
                                    "cycle with a selectable theme.",
                                    where,
                                )
                            )
                    continue
            deps[path].add(dep)
            added.append(dep)
            first = refs[0][0]
            unit_issues.append(
                SpecIssue(
                    "depends_on_inferred",
                    "warning",
                    f"Theme {path!r} depends on {dep!r}: a graph relationship targets a model it defines.",
                    first,
                )
            )
        if to_drop:
            spec = _drop_graph_references(spec, to_drop)
        if added:
            theme = spec.theme.model_copy(
                update={"depends_on": [*spec.theme.depends_on, *sorted(added)]}
            )
            spec = spec.model_copy(update={"theme": theme})
        translated[path] = (unit, spec, unit_issues)


def translate_python_bundle(
    files: Mapping[str, str],
    *,
    path_prefix: str | None = None,
    package: str | None = None,
    profiles: Mapping[str, str] | None = None,
    mode: Literal["strict", "lenient"] = "lenient",
    max_themes: int = ArchiveLimits.max_themes,
) -> BundleTranslationResult:
    """
    Translate the Python files of a package with nested themes into a ``ThemeBundle``.

    Args:
        files: Path relative to the package root -> source text.
        path_prefix: First segment of every theme path. Required.
        package: Module name of the package root; it lets relative imports that leave a theme
            and the ``profiles`` qualified names resolve. ``None`` = no profile can match.
        profiles: Base profiles by qualified name (``"<module>:<Class>"`` -> name). ``None`` =
            the registered ones.
        mode: ``"lenient"`` (default) keeps a model that has code and reports what it drops as
            warnings; ``"strict"`` reports them as errors.
        max_themes: Most units the package may have.

    Returns:
        The bundle (dependencies first) and the issues. It is not validated: run
        ``validate_theme_bundle`` on it.
    """
    from scinr.newton.spec.bases import list_model_bases

    issues: list[SpecIssue] = []
    if not path_prefix:
        issues.append(
            SpecIssue(
                "bundle_prefix_required",
                "error",
                "The package has no root folder: give the 'path_prefix' of the theme paths.",
                "<zip>:1",
            )
        )
        return BundleTranslationResult(None, [], issues, package, {})
    if package is not None and not all(p.isidentifier() for p in package.split(".")):
        issues.append(
            SpecIssue(
                "invalid_package",
                "error",
                f"{package!r} is not a module name.",
                "<zip>:1",
            )
        )
        return BundleTranslationResult(None, [], issues, package, {})
    root = package or "_bundle"
    profile_map = (
        dict(profiles)
        if profiles is not None
        else {info.qualname: info.name for info in list_model_bases()}
    )

    python: dict[str, str] = {}
    for name in sorted(files):
        if name.endswith(".py"):
            python[name] = files[name]
        else:
            issues.append(
                SpecIssue(
                    "ignored_file",
                    "warning",
                    f"{name} is not a Python file and is ignored.",
                    f"{name}:1",
                )
            )

    seen: dict[str, str] = {}
    prefix = "/".join(_normalize(s, seen, issues, "<zip>:1") for s in path_prefix.split("/"))
    units = _units(python, prefix, issues)
    # parse once; a file with a syntax error is reported by its unit's translator
    for unit in units:
        for name, text in unit.files.items():
            try:
                unit.parsed[name] = ast.parse(text, filename=name)
            except (SyntaxError, ValueError):
                pass

    # shared modules that only re-export their sub-themes cannot be a theme of their own
    roots = {_parts(f)[:-1] for f in python if _parts(f)[-1] == "catalog.py"}
    for unit in units:
        if unit.role != "support":
            continue
        for name in list(unit.files):
            tree = unit.parsed.get(name)
            full = "/".join([*unit.base, name])
            if tree is not None and _is_aggregator(full, tree, roots):
                issues.append(
                    SpecIssue(
                        "aggregator_module_dropped",
                        "warning",
                        f"{full} only re-exports models of its sub-themes and was dropped.",
                        f"{full}:1",
                    )
                )
                del unit.files[name]
                del unit.parsed[name]
    units = [
        u
        for u in units
        if u.files
        and (
            u.role == "selectable"
            or any(isinstance(s, ast.ClassDef) for t in u.parsed.values() for s in t.body)
        )
    ]
    paths = Counter(u.path for u in units)
    clashes = sorted(p for p, n in paths.items() if n > 1)
    if clashes:
        for path in clashes:
            issues.append(
                SpecIssue(
                    "bundle_path_conflict",
                    "error",
                    f"More than one folder gives the theme path {path!r}.",
                    f"{path}:1",
                )
            )
        return BundleTranslationResult(None, [], issues, package, {})

    if len(units) > max_themes:
        issues.append(
            SpecIssue(
                "limits_exceeded",
                "error",
                f"The package has {len(units)} themes; the limit is {max_themes}.",
                "<zip>:1",
            )
        )
        return BundleTranslationResult(None, [], issues, package, {})

    homonyms = _rename_homonyms(units, root, issues)

    lenient = mode == "lenient"
    for _ in range(len(units) + 1):  # each merge removes a unit
        index, used = _build_index(units, root, profile_map)
        translated: dict[str, tuple[_Unit, Any, list[SpecIssue]]] = {}
        for unit in units:
            options = _Options(
                profiles=profile_map,
                lenient=lenient,
                role="support" if unit.role == "support" else None,
                index=index,
            )
            result = _Translator(unit.files, unit.package(root), unit.path, options).run()
            unit_issues = [_rewrite(i, unit.base) for i in result.issues]
            for name, entry in index.classes.items():
                if (
                    entry.unit == unit.path
                    and entry.kind == "model"
                    and index.subclasses[name] > 0
                    and any(isinstance(s, ast.FunctionDef) for s in entry.node.body)
                ):
                    unit_issues.append(
                        SpecIssue(
                            "base_class_with_code",
                            "warning",
                            f"{name} has methods or validators and is the base of "
                            f"{index.subclasses[name]} models; register it as a base profile to "
                            "keep its behaviour.",
                            f"{entry.file}:{entry.line}",
                        )
                    )
            translated[unit.path] = (unit, result.spec, unit_issues)
        _infer_graph_dependencies(translated, index, homonyms)
        deps = {
            path: [d for d in spec.theme.depends_on if d in translated and d != path]
            for path, (_, spec, _) in translated.items()
            if spec is not None
        }
        by_path = {u.path: u for u in units}
        merge = [
            g
            for g in _sccs(deps)
            if len(g) > 1
            and all(
                by_path[p].role == "support"
                and not any(f.endswith("catalog.py") for f in by_path[p].files)
                for p in g
            )
        ]
        if not merge:
            break
        group = [by_path[p] for p in merge[0]]
        merged = _merge(group)
        units = [u for u in units if u not in group] + [merged]

    issues.extend(index.issues)
    specs = {path: spec for path, (_, spec, _) in translated.items() if spec is not None}
    ordered, cycle_issues = bundle_order([specs[p] for p in sorted(specs)])
    issues.extend(cycle_issues)
    themes: list[BundleThemeTranslation] = []
    for path in [*ordered, *sorted(p for p in translated if p not in specs)]:
        unit, spec, unit_issues = translated[path]
        themes.append(
            BundleThemeTranslation(
                path=path,
                role=spec.theme.role if spec is not None else unit.role,
                folder="/".join(unit.base),
                files=tuple(
                    sorted("/".join([*unit.base, f]) if unit.base else f for f in unit.files)
                ),
                spec=spec,
                issues=unit_issues,
            )
        )
    bundle = (
        ThemeBundle(bundle_version=1, themes=[specs[p] for p in ordered if p in specs])
        if specs
        else None
    )
    return BundleTranslationResult(bundle, themes, issues, package, used)


def translate_python_bundle_zip(
    data: bytes,
    *,
    path_prefix: str | None = None,
    package: str | None = None,
    profiles: Mapping[str, str] | None = None,
    mode: Literal["strict", "lenient"] = "lenient",
    limits: ArchiveLimits | None = None,
) -> BundleTranslationResult:
    """
    Translate a zip of a Python package with nested themes. See :func:`translate_python_bundle`.

    The archive limits are applied before any file is read. The common folder of the zip gives
    the default ``path_prefix`` and ``package``.
    """
    limits = limits or ArchiveLimits()
    content = read_python_archive(data, limits)
    if any(i.severity == "error" and i.code != "invalid_encoding" for i in content.issues):
        return BundleTranslationResult(None, [], content.issues, package, {})
    result = translate_python_bundle(
        content.files,
        path_prefix=path_prefix or content.root or None,
        package=package or content.root or None,
        profiles=profiles,
        mode=mode,
        max_themes=limits.max_themes,
    )
    return BundleTranslationResult(
        result.bundle,
        result.themes,
        [*content.issues, *result.issues],
        result.package,
        result.profiles_used,
    )
