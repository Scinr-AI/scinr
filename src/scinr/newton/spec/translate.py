"""
Translate the Python source of a theme into a theme specification, without running it.

Only the syntax tree is read (``ast.parse`` and ``ast.literal_eval`` on literal nodes): the
code is never imported or executed, so it is safe to use on files that users upload. What the
specification cannot express is reported as :class:`SpecIssue` entries whose ``path`` is
``"<file>:<line>"``. The result is a partial draft: a model or field with problems is left
out and the rest is translated.
"""

import ast
import io
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Literal

from pydantic import ValidationError

from scinr.newton.exceptions import SpecFormatError
from scinr.newton.spec._document import (
    NO_DEFAULT,
    enum_document,
    field_document,
    is_json_value,
    model_document,
    theme_document,
)
from scinr.newton.spec.bases import list_model_bases
from scinr.newton.spec.io import load_theme_spec
from scinr.newton.spec.models import FieldSpec, GraphSpec, ModelSpec, PostStep, ThemeSpec
from scinr.newton.spec.types import (
    ListOf,
    LiteralOf,
    Named,
    Optional_,
    Prim,
    TypeExpr,
    TypeSyntaxError,
    format_type,
    parse_type,
)
from scinr.newton.spec.validation import SpecIssue

DEFAULT_THEME_PATH = "uploaded_theme"
THEME_DEPENDENCY_MODULE = "scinr_theme_deps"
DEFAULT_MAX_ZIP_BYTES = 5_000_000

_ALLOWED_IMPORTS: dict[str, frozenset[str]] = {
    "__future__": frozenset({"annotations"}),
    "pydantic": frozenset({"BaseModel", "Field", "ConfigDict"}),
    "typing": frozenset({"ClassVar", "Literal", "Optional", "Annotated", "Union", "List"}),
    "enum": frozenset({"Enum", "StrEnum"}),
    "datetime": frozenset({"date", "datetime"}),
    "scinr.newton.spec": frozenset({"post_validator", "post_model_validator"}),
    "scinr.newton": frozenset({"post_validator", "post_model_validator"}),
}
_BUILTIN_TYPES = frozenset({"str", "int", "float", "bool"})
_FIELD_ARGUMENTS = frozenset({"description", "default", "default_factory", "json_schema_extra"})
_POST_MODEL_ATTRIBUTE = "scinr_post_after"


@dataclass(frozen=True)
class TranslationResult:
    """The specification (``None`` without a ``catalog.py``) and every problem found."""

    spec: ThemeSpec | None
    issues: list[SpecIssue]


@dataclass(frozen=True)
class _Ref:
    """What a name in a file stands for."""

    kind: Literal["pyd", "profile", "class", "dep"]
    value: str  # pyd: the imported name; profile: profile name; class: class name; dep: theme path


@dataclass
class _Source:
    name: str
    tree: ast.Module
    dirs: tuple[str, ...]  # package of the file inside the theme
    module: tuple[str, ...]  # module path inside the theme
    scope: dict[str, _Ref]


@dataclass
class _ClassInfo:
    source: _Source
    node: ast.ClassDef
    kind: Literal["model", "enum", "profile"]
    profile: str | None = None


class _Skip(Exception):
    """Raised inside a conversion to leave out the current field or model (issue already added)."""


class _FieldSkip(_Skip):
    """Leaves out one field or metadata value; the model it belongs to is kept."""


def _is_ellipsis(node: ast.expr) -> bool:
    """``...``: pydantic's way to say that a field is required."""
    return isinstance(node, ast.Constant) and node.value is Ellipsis


def _owner_by_package(module: str) -> str | None:
    """The path of the registered theme whose package is the longest prefix of *module*."""
    try:
        from scinr.newton.utils.theme_registry import get_theme_registry

        nodes = list(get_theme_registry()._themes.values())
    except Exception:
        return None
    best: tuple[int, str] | None = None
    for node in nodes:
        package = node.package
        if package and (module == package or module.startswith(package + ".")):
            if best is None or len(package) > best[0]:
                best = (len(package), node.path)
    return best[1] if best else None


class _Translator:
    def __init__(self, files: Mapping[str, str], package: str | None, theme_path: str) -> None:
        self.files = files
        self.package = package
        self.theme_path = theme_path
        self.issues: list[SpecIssue] = []
        self.sources: dict[str, _Source] = {}
        self.modules: dict[tuple[str, ...], _Source] = {}
        self.classes: dict[str, _ClassInfo] = {}
        self.profiles = {info.qualname: info.name for info in list_model_bases()}
        self.depends_on: set[str] = set()
        self.dep_names: dict[str, str] = {}  # imported dependency name -> theme path

    # -- issues -----------------------------------------------------------------------

    def issue(self, code: str, message: str, file: str, line: int, severity: str = "error") -> None:
        self.issues.append(SpecIssue(code, severity, message, f"{file}:{line}"))  # type: ignore[arg-type]

    def at(self, source: _Source, node: ast.AST, code: str, message: str) -> None:
        self.issue(code, message, source.name, getattr(node, "lineno", 1))

    def skip(self, source: _Source, node: ast.AST, code: str, message: str) -> "_Skip":
        self.at(source, node, code, message)
        return _Skip()

    # -- reading files ----------------------------------------------------------------

    def parse_files(self) -> None:
        for name in sorted(self.files):
            path = PurePosixPath(name)
            if path.suffix != ".py":
                self.issue(
                    "ignored_file",
                    f"{name} is not a Python file and is ignored.",
                    name,
                    1,
                    "warning",
                )
                continue
            if path.is_absolute() or ".." in path.parts:
                self.issue("unsafe_path", f"{name} is not a path inside the theme.", name, 1)
                continue
            try:
                tree = ast.parse(self.files[name], filename=name)
            except SyntaxError as exc:
                self.issue("syntax_error", f"Syntax error: {exc.msg}.", name, exc.lineno or 1)
                continue
            except ValueError as exc:
                self.issue("syntax_error", f"The file cannot be read: {exc}.", name, 1)
                continue
            parts = path.with_suffix("").parts
            module = parts[:-1] if parts[-1] == "__init__" else parts
            dirs = path.parts[:-1]
            source = _Source(name, tree, dirs, module, {})
            self.sources[name] = source
            self.modules.setdefault(module, source)

    # -- imports ----------------------------------------------------------------------

    def resolve_imports(self) -> None:
        for source in self.sources.values():
            only_for_profiles = self._names_used_only_by_profiles(source)
            for stmt in source.tree.body:
                if isinstance(stmt, ast.Import):
                    self.at(
                        source, stmt, "forbidden_import", "Only 'from ... import ...' is allowed."
                    )
                elif isinstance(stmt, ast.ImportFrom):
                    self._import_from(source, stmt, only_for_profiles)

    def _names_used_only_by_profiles(self, source: _Source) -> set[str]:
        """
        Names that only the body of a registered base profile uses.

        A profile defined in the theme package is Python code of the host (validators, ``Any``...):
        it is not translated, so what only it needs is not checked either.
        """
        if not self.package:
            return set()
        module = ".".join(source.module)
        inside: set[str] = set()
        outside: set[str] = set()
        for stmt in source.tree.body:
            if isinstance(stmt, ast.Import | ast.ImportFrom):
                continue
            is_profile = (
                isinstance(stmt, ast.ClassDef)
                and f"{self.package}.{module}:{stmt.name}" in self.profiles
            )
            names = {n.id for n in ast.walk(stmt) if isinstance(n, ast.Name)}
            (inside if is_profile else outside).update(names)
        return inside - outside

    def _import_from(
        self, source: _Source, stmt: ast.ImportFrom, only_for_profiles: set[str]
    ) -> None:
        for alias in stmt.names:
            if alias.name in only_for_profiles and alias.asname is None:
                continue
            if alias.name == "*" or alias.asname is not None:
                self.at(
                    source,
                    stmt,
                    "forbidden_import",
                    "Import each name without '*' or an alias.",
                )
                continue
            ref = self._import_ref(source, stmt, alias.name)
            if ref is not None:
                source.scope[alias.name] = ref

    def _import_ref(self, source: _Source, stmt: ast.ImportFrom, name: str) -> _Ref | None:
        module = stmt.module or ""
        if stmt.level == 0:
            allowed = _ALLOWED_IMPORTS.get(module)
            if allowed is not None:
                if name in allowed:
                    return _Ref("pyd", name)
                self.at(
                    source,
                    stmt,
                    "forbidden_import",
                    f"{name!r} cannot be imported from {module!r}.",
                )
                return None
            prefix = THEME_DEPENDENCY_MODULE + "."
            if module.startswith(prefix):
                return _Ref("dep", module[len(prefix) :].replace(".", "/"))
            absolute: str | None = module
            inside: tuple[str, ...] | None = None
        else:
            absolute, inside = self._relative(source, stmt)
            if absolute is None and inside is None:
                self.at(
                    source,
                    stmt,
                    "forbidden_import",
                    "A relative import that leaves the theme needs the 'package' of the theme.",
                )
                return None
        if absolute and f"{absolute}:{name}" in self.profiles:
            return _Ref("profile", self.profiles[f"{absolute}:{name}"])
        if inside is not None:
            if inside in self.modules:
                return _Ref("class", name)
            self.at(
                source, stmt, "forbidden_import", f"The module of {name!r} is not in the upload."
            )
            return None
        owner = _owner_by_package(absolute) if absolute else None
        if owner is not None and not (self.package and absolute.startswith(self.package + ".")):
            return _Ref("dep", owner)
        self.at(
            source,
            stmt,
            "forbidden_import",
            f"Importing {name!r} from {absolute or '.'!r} is not allowed.",
        )
        return None

    def _relative(
        self, source: _Source, stmt: ast.ImportFrom
    ) -> tuple[str | None, tuple[str, ...] | None]:
        """For a relative import: ``(absolute module name, None)`` or ``(.., path inside the theme)``."""
        extra = stmt.module.split(".") if stmt.module else []
        up = stmt.level - 1
        if up <= len(source.dirs):
            inside = (*source.dirs[: len(source.dirs) - up], *extra)
            absolute = ".".join([self.package, *inside]) if self.package else None
            return absolute, inside
        if self.package is None:
            return None, None
        outer = up - len(source.dirs)
        base = self.package.split(".")
        if outer > len(base):
            return None, None
        return ".".join([*base[: len(base) - outer], *extra]), None

    # -- classes ----------------------------------------------------------------------

    def collect_classes(self) -> None:
        for source in self.sources.values():
            for stmt in source.tree.body:
                if not isinstance(stmt, ast.ClassDef):
                    continue
                if stmt.name in self.classes:
                    self.at(
                        source, stmt, "duplicate_class", f"Class {stmt.name!r} is defined twice."
                    )
                    continue
                info = _ClassInfo(source, stmt, "model")
                qual = (
                    f"{self.package}.{'.'.join(source.module)}:{stmt.name}"
                    if self.package
                    else None
                )
                if qual in self.profiles:
                    info.kind, info.profile = "profile", self.profiles[qual]
                elif self._is_enum(source, stmt):
                    info.kind = "enum"
                self.classes[stmt.name] = info
                source.scope[stmt.name] = (
                    _Ref("profile", info.profile) if info.profile else _Ref("class", stmt.name)
                )
        for source in self.sources.values():
            for name, ref in list(source.scope.items()):
                if ref.kind == "class" and ref.value not in self.classes:
                    del source.scope[name]
                    self.issue(
                        "forbidden_import",
                        f"No class {name!r} is defined in the uploaded files.",
                        source.name,
                        1,
                    )
                elif ref.kind == "class" and self.classes[ref.value].profile:
                    source.scope[name] = _Ref("profile", self.classes[ref.value].profile)  # type: ignore[arg-type]

    @staticmethod
    def _is_enum(source: _Source, node: ast.ClassDef) -> bool:
        for base in node.bases:
            ref = source.scope.get(base.id) if isinstance(base, ast.Name) else None
            if ref is not None and ref.kind == "pyd" and ref.value in ("Enum", "StrEnum"):
                return True
        return False

    # -- literals ---------------------------------------------------------------------

    def literal(self, source: _Source, node: ast.expr) -> Any:
        try:
            value = ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            raise self.skip(
                source, node, "non_literal_value", "Only literal values are allowed."
            ) from None
        if not is_json_value(value):
            raise self.skip(source, node, "non_literal_value", "The value must be JSON-compatible.")
        return value

    def default_literal(self, source: _Source, node: ast.expr) -> Any:
        """A default: a JSON literal, or a member of an enum of the upload (its value)."""
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            ref = source.scope.get(node.value.id)
            info = self.classes.get(ref.value) if ref is not None and ref.kind == "class" else None
            if info is not None and info.kind == "enum":
                for stmt in info.node.body:
                    if (
                        isinstance(stmt, ast.Assign)
                        and len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], ast.Name)
                        and stmt.targets[0].id == node.attr
                        and isinstance(stmt.value, ast.Constant)
                        and isinstance(stmt.value.value, str)
                    ):
                        return stmt.value.value
        return self.literal(source, node)

    def text(self, source: _Source, node: ast.expr) -> str:
        """A string literal, or a concatenation of string literals."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self.text(source, node.left) + self.text(source, node.right)
        raise self.skip(source, node, "non_literal_value", "A text literal is expected.")

    @staticmethod
    def docstring(body: list[ast.stmt]) -> str | None:
        if not body:
            return None
        first = body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            # Compile it so it is cleaned exactly like the interpreter does for ``__doc__``.
            module = ast.fix_missing_locations(ast.Module([ast.Expr(first.value)], []))
            return compile(module, "<docstring>", "exec").co_consts[0]
        return None

    # -- types ------------------------------------------------------------------------

    def _name_ref(self, source: _Source, node: ast.Name) -> _Ref | None:
        return source.scope.get(node.id)

    def _is_pyd(self, source: _Source, node: ast.expr, name: str) -> bool:
        ref = source.scope.get(node.id) if isinstance(node, ast.Name) else None
        return ref is not None and ref.kind == "pyd" and ref.value == name

    def _model_name(self, source: _Source, node: ast.expr) -> str:
        """The name of a model or enum used in a type (marks the dependency it comes from)."""
        ref = self._name_ref(source, node) if isinstance(node, ast.Name) else None
        if ref is None or ref.kind not in ("class", "dep"):
            raise self.skip(source, node, "unsupported_annotation", "This type is not supported.")
        if ref.kind == "dep":
            self.depends_on.add(ref.value)
        elif self.classes[ref.value].kind == "profile":
            raise self.skip(
                source, node, "unsupported_annotation", "A base profile is not a field type."
            )
        return node.id  # type: ignore[attr-defined]

    def expr(self, source: _Source, node: ast.expr) -> TypeExpr:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            try:
                inner = ast.parse(node.value, mode="eval").body
            except SyntaxError:
                raise self.skip(
                    source, node, "unsupported_annotation", "The type text is not valid."
                ) from None
            return self.expr(source, inner)
        if isinstance(node, ast.Name):
            if node.id in _BUILTIN_TYPES:
                return Prim(node.id)
            if node.id in ("date", "datetime") and self._is_pyd(source, node, node.id):
                return Prim(node.id)
            return Named(self._model_name(source, node))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return self._union(source, node, self._flatten(node))
        if isinstance(node, ast.Subscript):
            return self._subscript(source, node)
        raise self.skip(source, node, "unsupported_annotation", "This type is not supported.")

    def _flatten(self, node: ast.expr) -> list[ast.expr]:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return [*self._flatten(node.left), *self._flatten(node.right)]
        return [node]

    def _union(self, source: _Source, node: ast.expr, members: list[ast.expr]) -> TypeExpr:
        rest = [m for m in members if not (isinstance(m, ast.Constant) and m.value is None)]
        if len(rest) == 1 and len(members) == 2:
            return Optional_(self.expr(source, rest[0]))
        raise self.skip(
            source,
            node,
            "unsupported_annotation",
            "A union must be 'X | None', or a union of models with a discriminator in Annotated.",
        )

    def _subscript(self, source: _Source, node: ast.Subscript) -> TypeExpr:
        value, index = node.value, node.slice
        if isinstance(value, ast.Name):
            if value.id == "list" or self._is_pyd(source, value, "List"):
                return ListOf(self.expr(source, index))
            if self._is_pyd(source, value, "Optional"):
                return Optional_(self.expr(source, index))
            if self._is_pyd(source, value, "Union"):
                members = list(index.elts) if isinstance(index, ast.Tuple) else [index]
                return self._union(source, node, members)
            if self._is_pyd(source, value, "Literal"):
                items = list(index.elts) if isinstance(index, ast.Tuple) else [index]
                values = [self.literal(source, item) for item in items]
                if not all(isinstance(v, str | int | bool) for v in values):
                    raise self.skip(
                        source,
                        node,
                        "unsupported_annotation",
                        "Literal needs text, numbers or booleans.",
                    )
                return LiteralOf(tuple(values))
        raise self.skip(source, node, "unsupported_annotation", "This type is not supported.")

    def _one_of(self, source: _Source, node: ast.expr, discriminator: str) -> dict[str, Any]:
        if isinstance(node, ast.Subscript) and self._is_pyd(source, node.value, "Union"):
            index = node.slice
            members = list(index.elts) if isinstance(index, ast.Tuple) else [index]
        else:
            members = self._flatten(node)
        return {
            "one_of": [self._model_name(source, m) for m in members],
            "discriminator": discriminator,
        }

    def field_type(
        self, source: _Source, node: ast.expr
    ) -> tuple[str | dict[str, Any], list[dict[str, Any]] | None]:
        """The type text (or ``one_of`` document) and the ``post`` steps of a field annotation."""
        post: list[dict[str, Any]] | None = None
        discriminator: str | None = None
        main = node
        if isinstance(node, ast.Subscript) and self._is_pyd(source, node.value, "Annotated"):
            elements = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            main = elements[0]
            for extra in elements[1:]:
                if (
                    isinstance(extra, ast.Call)
                    and self._is_pyd(source, extra.func, "post_validator")
                    and len(extra.args) == 2
                    and not extra.keywords
                ):
                    post = self._post_steps(source, extra)
                elif (
                    isinstance(extra, ast.Call)
                    and self._is_pyd(source, extra.func, "Field")
                    and not extra.args
                    and len(extra.keywords) == 1
                    and extra.keywords[0].arg == "discriminator"
                ):
                    discriminator = self.text(source, extra.keywords[0].value)
                else:
                    raise self.skip(
                        source,
                        extra,
                        "unsupported_annotation",
                        "This Annotated metadata is not supported.",
                    )
        if discriminator is not None:
            return self._one_of(source, main, discriminator), post
        text = format_type(self.expr(source, main))
        try:
            parse_type(text)
        except TypeSyntaxError:
            raise self.skip(
                source, node, "unsupported_annotation", "This type is not supported."
            ) from None
        return text, post

    def _post_steps(self, source: _Source, call: ast.Call) -> list[dict[str, Any]]:
        steps = self.literal(source, call.args[0])
        self.text(source, call.args[1])
        try:
            if not isinstance(steps, list):
                raise ValueError
            for step in steps:
                PostStep.model_validate(step)
        except (ValueError, ValidationError):
            raise self.skip(
                source,
                call,
                "invalid_post",
                "post_validator needs a list of {'fn': ..., 'args': ...} steps.",
            ) from None
        return steps

    # -- fields -----------------------------------------------------------------------

    def _is_class_var(self, source: _Source, node: ast.expr) -> bool:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value.strip().startswith("ClassVar")
        target = node.value if isinstance(node, ast.Subscript) else node
        return self._is_pyd(source, target, "ClassVar")

    def _default_factory(self, source: _Source, node: ast.expr) -> Any:
        if isinstance(node, ast.Name):
            if node.id == "list":
                return []
            if node.id == "dict":
                return {}
            ref = source.scope.get(node.id)
            if (
                ref is not None
                and ref.kind in ("class", "dep")
                and (ref.kind == "dep" or self.classes[ref.value].kind == "model")
            ):
                return {}
        raise self.skip(
            source,
            node,
            "unsupported_default_factory",
            "default_factory must be list, dict or a model class.",
        )

    def field_value(self, source: _Source, node: ast.expr | None) -> dict[str, Any]:
        """``default``, ``description`` and ``graph`` from the value assigned to a field."""
        result: dict[str, Any] = {}
        if node is None:
            return result
        if not (isinstance(node, ast.Call) and self._is_pyd(source, node.func, "Field")):
            if not _is_ellipsis(node):  # `= ...` means required: no default
                result["default"] = self.default_literal(source, node)
            return result
        if len(node.args) > 1:
            raise self.skip(
                source,
                node,
                "unsupported_field_argument",
                "Field takes one positional argument at most.",
            )
        if node.args and not _is_ellipsis(node.args[0]):
            result["default"] = self.default_literal(source, node.args[0])
        for keyword in node.keywords:
            arg = keyword.arg
            if arg == "description":
                result["description"] = self.text(source, keyword.value)
            elif arg == "default":
                if not _is_ellipsis(keyword.value):
                    result["default"] = self.default_literal(source, keyword.value)
            elif arg == "default_factory":
                result["default"] = self._default_factory(source, keyword.value)
            elif arg == "json_schema_extra":
                graph = self.literal(source, keyword.value)
                try:
                    if not isinstance(graph, dict):
                        raise ValueError
                    GraphSpec.model_validate(graph)
                except (ValueError, ValidationError):
                    raise self.skip(
                        source,
                        keyword.value,
                        "invalid_graph",
                        "json_schema_extra must use the graph keys Newton knows.",
                    ) from None
                result["graph"] = graph
            elif arg == "discriminator":
                raise self.skip(
                    source,
                    keyword.value,
                    "unsupported_annotation",
                    "discriminator goes inside Annotated.",
                )
            else:
                raise self.skip(
                    source,
                    keyword.value,
                    "unsupported_field_argument",
                    f"Field argument {arg!r} is not supported.",
                )
        if (
            sum(1 for k in node.keywords if k.arg in ("default", "default_factory"))
            + len(node.args)
            > 1
        ):
            raise self.skip(source, node, "unsupported_field_argument", "Give one default only.")
        return result

    def field(self, source: _Source, stmt: ast.AnnAssign) -> dict[str, Any]:
        type_, post = self.field_type(source, stmt.annotation)
        value = self.field_value(source, stmt.value)
        document = field_document(
            type_=type_,
            default=value.get("default", NO_DEFAULT),
            description=value.get("description"),
            graph=value.get("graph"),
            post=post,
        )
        try:
            FieldSpec.model_validate(document)
        except ValidationError as exc:
            raise self.skip(
                source,
                stmt,
                "unsupported_annotation",
                f"The field is not valid: {exc.errors()[0]['msg']}.",
            ) from None
        return document

    # -- models and enums -------------------------------------------------------------

    def enum_values(self, info: _ClassInfo) -> list[str]:
        values: list[str] = []
        failed = False
        for stmt in info.node.body[1 if self.docstring(info.node.body) is not None else 0 :]:
            if isinstance(stmt, ast.Pass) or (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and stmt.value.value is ...
            ):
                continue
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                values.append(stmt.value.value)
                continue
            failed = True
            self.at(
                info.source,
                stmt,
                "non_literal_value",
                "Enum members must be assigned a text literal.",
            )
        if failed:
            raise _Skip
        return values

    def base_of(self, info: _ClassInfo) -> tuple[str | None, str | None]:
        """``(base, extends)`` of a model class."""
        source, node = info.source, info.node
        if len(node.bases) != 1 or node.keywords or not isinstance(node.bases[0], ast.Name):
            raise self.skip(
                source, node, "unknown_base_class", "A model needs exactly one base class."
            )
        base = node.bases[0]
        ref = source.scope.get(base.id)
        if ref is None:
            raise self.skip(source, node, "unknown_base_class", f"Unknown base class {base.id!r}.")
        if ref.kind == "pyd" and ref.value == "BaseModel":
            return "plain", None
        if ref.kind == "profile":
            return ref.value, None
        if ref.kind == "class" and self.classes[ref.value].kind == "model":
            return None, base.id
        if ref.kind == "dep":
            self.depends_on.add(ref.value)
            return None, base.id
        raise self.skip(source, node, "unknown_base_class", f"{base.id!r} cannot be a base class.")

    def model(self, info: _ClassInfo) -> dict[str, Any]:
        source, node = info.source, info.node
        if node.decorator_list:
            raise self.skip(
                source, node, "methods_not_supported", "Class decorators are not supported."
            )
        base, extends = self.base_of(info)
        doc = self.docstring(node.body)
        metadata: dict[str, Any] = {}
        fields: dict[str, dict[str, Any]] = {}
        failed = False
        for stmt in node.body[1 if doc is not None else 0 :]:
            try:
                if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
                    raise self.skip(
                        source,
                        stmt,
                        "methods_not_supported",
                        f"{stmt.name!r} is a method; methods and validators are not supported.",
                    )
                if isinstance(stmt, ast.Pass) or (
                    isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                    and stmt.value.value is ...
                ):
                    continue
                self._model_statement(source, stmt, metadata, fields)
            except _FieldSkip:
                continue  # only that field or metadata value is left out
            except _Skip:
                failed = True
        if failed:
            raise _Skip
        return model_document(base=base, extends=extends, doc=doc, metadata=metadata, fields=fields)

    def _model_statement(
        self,
        source: _Source,
        stmt: ast.stmt,
        metadata: dict[str, Any],
        fields: dict[str, dict[str, Any]],
    ) -> None:
        if isinstance(stmt, ast.Assign):
            names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            if names == ["model_config"]:
                raise self.skip(
                    source,
                    stmt,
                    "unsupported_model_config",
                    "model_config is not supported; use a base profile.",
                )
            if (
                names == [_POST_MODEL_ATTRIBUTE]
                and isinstance(stmt.value, ast.Call)
                and self._is_pyd(source, stmt.value.func, "post_model_validator")
                and not stmt.value.args
                and not stmt.value.keywords
            ):
                return  # the construction adds it again
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if stmt.target.id == "model_config":
                raise self.skip(
                    source,
                    stmt,
                    "unsupported_model_config",
                    "model_config is not supported; use a base profile.",
                )
            if self._is_class_var(source, stmt.annotation):
                if stmt.value is not None:
                    metadata[stmt.target.id] = self._only_field(self.literal, source, stmt.value)
                return
            fields[stmt.target.id] = self._only_field(self.field, source, stmt)
            return
        raise self.skip(
            source, stmt, "unsupported_statement", "This statement is not supported in a model."
        )

    @staticmethod
    def _only_field(function: Any, source: _Source, node: Any) -> Any:
        try:
            return function(source, node)
        except _Skip:
            raise _FieldSkip from None

    # -- catalog ----------------------------------------------------------------------

    def catalog(self, source: _Source) -> tuple[str | None, list[str] | None]:
        description: str | None = None
        selectable: list[str] | None = None
        for stmt in source.tree.body:
            target, value = _assignment(stmt)
            if target == "THEME_DESCRIPTION" and value is not None:
                try:
                    description = self.text(source, value)
                except _Skip:
                    pass
            elif target == "SELECTABLE_MODELS" and value is not None:
                if isinstance(value, ast.List) and all(isinstance(e, ast.Name) for e in value.elts):
                    selectable = [e.id for e in value.elts]  # type: ignore[attr-defined]
                else:
                    self.at(
                        source,
                        value,
                        "non_literal_value",
                        "SELECTABLE_MODELS must be a list of model names.",
                    )
        return description, selectable

    def top_level_statements(self) -> None:
        for source in self.sources.values():
            is_catalog = source.name == "catalog.py"
            for index, stmt in enumerate(source.tree.body):
                if isinstance(stmt, ast.ImportFrom | ast.Import | ast.ClassDef):
                    continue
                if index == 0 and self.docstring([stmt]) is not None:
                    continue
                target, _ = _assignment(stmt)
                if is_catalog and target in ("THEME_DESCRIPTION", "SELECTABLE_MODELS"):
                    continue
                self.at(
                    source,
                    stmt,
                    "unsupported_statement",
                    "This statement is not supported at the top level.",
                )

    # -- whole theme ------------------------------------------------------------------

    def run(self) -> TranslationResult:
        self.parse_files()
        catalog = self.sources.get("catalog.py")
        nested = [n for n in self.sources if n.endswith("/catalog.py")]
        for name in nested:
            self.issue("nested_theme_not_supported", "Upload each sub-theme on its own.", name, 1)
        if catalog is None:
            self.issue(
                "missing_catalog", "The theme needs a catalog.py at its root.", "catalog.py", 1
            )
            return TranslationResult(None, self.issues)
        self.resolve_imports()
        self.collect_classes()
        self.top_level_statements()

        enums: dict[str, list[str] | dict[str, Any]] = {}
        models: dict[str, dict[str, Any]] = {}
        for name, info in self.classes.items():
            try:
                if info.kind == "enum":
                    enums[name] = enum_document(
                        self.enum_values(info), self.docstring(info.node.body)
                    )
                elif info.kind == "model":
                    models[name] = self.model(info)
            except _Skip:
                continue
        # A model that is not valid on its own is left out too.
        for name in list(models):
            try:
                ModelSpec.model_validate(models[name])
            except ValidationError as exc:
                self.at(
                    self.classes[name].source,
                    self.classes[name].node,
                    "unsupported_annotation",
                    exc.errors()[0]["msg"],
                )
                del models[name]

        description, selectable = self.catalog(catalog)
        if description is None:
            self.issue(
                "missing_theme_description",
                "catalog.py has no THEME_DESCRIPTION; the theme path is used.",
                "catalog.py",
                1,
                "warning",
            )
            description = self.theme_path
        if selectable is None:
            self.issue(
                "missing_selectable_models",
                "catalog.py has no SELECTABLE_MODELS.",
                "catalog.py",
                1,
                "warning",
            )
            selectable = []
        kept: list[str] = []
        for name in selectable:
            if name in models:
                kept.append(name)
            elif name not in self.classes:
                self.issue(
                    "unknown_name",
                    f"SELECTABLE_MODELS lists {name!r}, which is not a class of the theme.",
                    "catalog.py",
                    1,
                )

        document = theme_document(
            path=self.theme_path,
            description=description,
            depends_on=sorted(self.depends_on),
            enums=enums,
            models=models,
            selectable=kept,
        )
        try:
            spec: ThemeSpec | None = load_theme_spec(document)
        except SpecFormatError as exc:
            self.issue(
                "invalid_specification",
                exc.errors[0]["msg"] if exc.errors else str(exc),
                "catalog.py",
                1,
            )
            spec = None
        return TranslationResult(spec, self.issues)


def _assignment(stmt: ast.stmt) -> tuple[str | None, ast.expr | None]:
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
    ):
        return stmt.targets[0].id, stmt.value
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        return stmt.target.id, stmt.value
    return None, None


def translate_python_theme(
    files: Mapping[str, str], *, package: str | None = None
) -> TranslationResult:
    """
    Translate the Python files of a theme into a ``ThemeSpec`` without running them.

    Args:
        files: Relative path to source text. There must be one ``catalog.py`` at the root.
        package: Module name of the theme (``own_models.eu_module1.product_information``).
            It lets relative imports that leave the theme resolve to a registered base profile
            or to another registered theme.

    Returns:
        The specification (``None`` only when ``catalog.py`` is missing) and the issues, with
        ``path = "<file>:<line>"``. Models and fields with problems are left out of the draft.
        The specification is not validated: run ``validate_theme_spec`` on it.
    """
    return _Translator(files, package, DEFAULT_THEME_PATH).run()


def translate_python_zip(
    data: bytes, *, max_bytes: int = DEFAULT_MAX_ZIP_BYTES
) -> TranslationResult:
    """
    Translate a zip of Python files. See :func:`translate_python_theme`.

    The archive is read in memory. Absolute paths and ``..`` reject it, files that are not
    ``.py`` are ignored with a warning, and ``max_bytes`` limits the uncompressed size. If
    every file sits in one folder, that folder is the root and gives the theme path.
    """
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        return TranslationResult(
            None,
            [SpecIssue("invalid_zip", "error", "The file is not a valid zip archive.", "<zip>:1")],
        )
    infos = [
        i for i in archive.infolist() if not i.is_dir() and not i.filename.startswith("__MACOSX/")
    ]
    issues: list[SpecIssue] = []
    for info in infos:
        path = PurePosixPath(info.filename)
        if path.is_absolute() or ".." in path.parts or "\\" in info.filename:
            issues.append(
                SpecIssue(
                    "unsafe_path",
                    "error",
                    f"{info.filename} is not a path inside the theme.",
                    f"{info.filename}:1",
                )
            )
    if issues:
        return TranslationResult(None, issues)
    if sum(i.file_size for i in infos) > max_bytes:
        return TranslationResult(
            None,
            [
                SpecIssue(
                    "limits_exceeded",
                    "error",
                    f"The archive is larger than {max_bytes} bytes once unpacked.",
                    "<zip>:1",
                )
            ],
        )

    root = _common_folder([i.filename for i in infos])
    files: dict[str, str] = {}
    skipped: list[SpecIssue] = []
    total = 0
    for info in infos:
        name = info.filename[len(root) + 1 :] if root else info.filename
        if PurePosixPath(name).suffix != ".py":
            skipped.append(
                SpecIssue(
                    "ignored_file",
                    "warning",
                    f"{name} is not a Python file and is ignored.",
                    f"{name}:1",
                )
            )
            continue
        with archive.open(info) as handle:
            raw = handle.read(max_bytes + 1)
        total += len(raw)
        if total > max_bytes:
            return TranslationResult(
                None,
                [
                    SpecIssue(
                        "limits_exceeded",
                        "error",
                        f"The archive is larger than {max_bytes} bytes once unpacked.",
                        "<zip>:1",
                    )
                ],
            )
        try:
            files[name] = raw.decode("utf-8")
        except UnicodeDecodeError:
            skipped.append(
                SpecIssue("invalid_encoding", "error", f"{name} is not UTF-8 text.", f"{name}:1")
            )
    result = _Translator(files, None, root or DEFAULT_THEME_PATH).run()
    return TranslationResult(result.spec, [*skipped, *result.issues])


def _common_folder(names: list[str]) -> str:
    """The folder that holds every file, or an empty string."""
    firsts = {PurePosixPath(n).parts[0] for n in names if len(PurePosixPath(n).parts) > 1}
    if names and all(len(PurePosixPath(n).parts) > 1 for n in names) and len(firsts) == 1:
        return firsts.pop()
    return ""
