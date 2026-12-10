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
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Literal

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
from scinr.newton.spec.models import (
    FieldSpec,
    GraphSpec,
    ModelSpec,
    PostStep,
    ThemeRole,
    ThemeSpec,
)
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

if TYPE_CHECKING:
    from scinr.newton.spec.translate_bundle import _BundleIndex

DEFAULT_THEME_PATH = "uploaded_theme"
THEME_DEPENDENCY_MODULE = "scinr_theme_deps"
DEFAULT_MAX_ZIP_BYTES = 5_000_000

_ALLOWED_IMPORTS: dict[str, frozenset[str]] = {
    "__future__": frozenset({"annotations"}),
    "pydantic": frozenset({"BaseModel", "Field", "ConfigDict"}),
    "typing": frozenset({"ClassVar", "Literal", "Optional", "Annotated", "Union", "List"}),
    "enum": frozenset({"Enum", "StrEnum"}),
    "datetime": frozenset({"date", "datetime"}),
    "scinr.newton.spec": frozenset(
        {"post_validator", "post_model_validator", "post_record_validator"}
    ),
    "scinr.newton": frozenset({"post_validator", "post_model_validator", "post_record_validator"}),
}
_BUILTIN_TYPES = frozenset({"str", "int", "float", "bool"})
_FIELD_ARGUMENTS = frozenset({"description", "default", "default_factory", "json_schema_extra"})
_POST_MODEL_ATTRIBUTE = "scinr_post_after"
_POST_RECORD_ATTRIBUTE = "scinr_post_before"


@dataclass(frozen=True)
class TranslationResult:
    """The specification (``None`` without a ``catalog.py``) and every problem found."""

    spec: ThemeSpec | None
    issues: list[SpecIssue]


@dataclass(frozen=True)
class _Ref:
    """What a name in a file stands for."""

    kind: Literal["pyd", "profile", "class", "dep", "const", "template", "ignored"]
    # pyd: the imported name; profile: profile name; class: class name; dep: theme path;
    # const / template: "<module>:<name>" in the bundle index; ignored: the name (lenient mode)
    value: str


@dataclass(frozen=True)
class _Options:
    """What the translation of one theme gets from outside (profiles, tolerance, bundle)."""

    profiles: Mapping[str, str] | None = None  # qualname -> profile name; None = list_model_bases()
    lenient: bool = False
    role: ThemeRole | None = None  # forced (support units); None = read THEME_ROLE from catalog.py
    index: "_BundleIndex | None" = None  # the other units of a bundle


@dataclass(frozen=True)
class _Template:
    """A module function that returns ``Field(...)`` and can be expanded where it is called."""

    module: str
    name: str
    line: int
    params: tuple[str, ...]
    defaults: dict[str, ast.expr]
    assigns: tuple[tuple[str, ast.expr], ...]
    field_call: ast.Call
    approximated: bool  # it has statements besides assignments (they are ignored)


def _evaluate(node: ast.expr, lookup: Callable[[str], Any]) -> Any:
    """Evaluate a literal that may name constants; ``ValueError`` when it is anything else."""
    if isinstance(node, ast.Constant):
        if node.value is Ellipsis or isinstance(node.value, bytes | complex):
            raise ValueError("unsupported constant")
        return node.value
    if isinstance(node, ast.List | ast.Tuple):
        return [_evaluate(e, lookup) for e in node.elts]
    if isinstance(node, ast.Dict):
        result: dict[str, Any] = {}
        for key, value in zip(node.keys, node.values, strict=True):
            if key is None:
                raise ValueError("dict unpacking")
            name = _evaluate(key, lookup)
            if not isinstance(name, str):
                raise ValueError("dict keys must be text")
            result[name] = _evaluate(value, lookup)
        return result
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        value = _evaluate(node.operand, lookup)
        if isinstance(value, int | float) and not isinstance(value, bool):
            return -value if isinstance(node.op, ast.USub) else value
        raise ValueError("unary operator")
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _evaluate(node.left, lookup), _evaluate(node.right, lookup)
        if isinstance(left, str) and isinstance(right, str):
            return left + right
        if isinstance(left, list) and isinstance(right, list):
            return [*left, *right]
        raise ValueError("operands")
    if isinstance(node, ast.Name):
        try:
            return lookup(node.id)
        except KeyError:
            raise ValueError(f"unknown name {node.id}") from None
    raise ValueError("not a literal")


def _to_node(value: Any) -> ast.expr:
    """The syntax node of a JSON value (to rebuild a ``Field(...)`` call with its values)."""
    return ast.parse(repr(value), mode="eval").body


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
    def __init__(
        self,
        files: Mapping[str, str],
        package: str | None,
        theme_path: str,
        options: _Options | None = None,
    ) -> None:
        self.options = options or _Options()
        self.lenient = self.options.lenient
        self.index = self.options.index
        self.combined_catalogs = False
        self.files = files
        self.package = package
        self.theme_path = theme_path
        self.ignored_imports: dict[str, int] = {}
        self.templates_warned: set[str] = set()
        self.issues: list[SpecIssue] = []
        self.sources: dict[str, _Source] = {}
        self.modules: dict[tuple[str, ...], _Source] = {}
        self.classes: dict[str, _ClassInfo] = {}
        self.profiles = (
            dict(self.options.profiles)
            if self.options.profiles is not None
            else {info.qualname: info.name for info in list_model_bases()}
        )
        self.depends_on: set[str] = set()
        self.dep_names: dict[str, str] = {}  # imported dependency name -> theme path

    # -- issues -----------------------------------------------------------------------

    def issue(self, code: str, message: str, file: str, line: int, severity: str = "error") -> None:
        self.issues.append(SpecIssue(code, severity, message, f"{file}:{line}"))  # type: ignore[arg-type]

    def at(self, source: _Source, node: ast.AST, code: str, message: str) -> None:
        self.issue(code, message, source.name, getattr(node, "lineno", 1))

    def at_warning(self, source: _Source, node: ast.AST, code: str, message: str) -> None:
        self.issue(code, message, source.name, getattr(node, "lineno", 1), "warning")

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
                    if self.lenient:
                        self.ignored_imports[source.name] = (
                            self.ignored_imports.get(source.name, 0) + 1
                        )
                    else:
                        self.at(
                            source,
                            stmt,
                            "forbidden_import",
                            "Only 'from ... import ...' is allowed.",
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
            if alias.name == "*" and self.lenient:
                self._star_import(source, stmt)
                continue
            if alias.name == "*" or (alias.asname is not None and not self.lenient):
                self.at(
                    source,
                    stmt,
                    "forbidden_import",
                    "Import each name without '*' or an alias.",
                )
                continue
            ref = self._import_ref(source, stmt, alias.name)
            if ref is not None:
                source.scope[alias.asname or alias.name] = ref

    def _star_import(self, source: _Source, stmt: ast.ImportFrom) -> None:
        """``from m import *`` of a module of the bundle brings its classes, constants and templates."""
        if self.index is None:
            return
        absolute = stmt.module or "" if stmt.level == 0 else self._relative(source, stmt)[0]
        names = self.index.names_of_module(absolute) if absolute else []
        for name in names:
            ref = self._index_ref(name, absolute)
            if ref is not None and name not in source.scope:
                source.scope[name] = ref

    def _in_bundle(self, absolute: str | None, inside: tuple[str, ...] | None) -> bool:
        """True when an import points into the package of the bundle."""
        if self.index is None:
            return False
        if inside is not None:
            return True
        package = self.index.package
        return bool(absolute) and (absolute == package or absolute.startswith(package + "."))  # type: ignore[union-attr]

    def _index_ref(self, name: str, absolute: str | None) -> _Ref | None:
        """What *name* stands for in the bundle: a class (of this or another unit), a constant or a template."""
        assert self.index is not None
        entry = self.index.classes.get(name)
        if entry is not None:
            if entry.kind == "profile":
                return _Ref("profile", entry.profile or name)
            if entry.unit == self.theme_path:
                return _Ref("class", name)
            return _Ref("dep", entry.unit)
        key = self.index.find_constant(name, absolute)
        if key is not None:
            return _Ref("const", key)
        key = self.index.find_template(name, absolute)
        if key is not None:
            return _Ref("template", key)
        return None

    def _import_ref(self, source: _Source, stmt: ast.ImportFrom, name: str) -> _Ref | None:
        module = stmt.module or ""
        if stmt.level == 0:
            allowed = _ALLOWED_IMPORTS.get(module)
            if allowed is not None:
                if name in allowed:
                    return _Ref("pyd", name)
                if self.lenient:
                    return _Ref("ignored", name)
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
                if self.lenient:
                    return _Ref("ignored", name)
                self.at(
                    source,
                    stmt,
                    "forbidden_import",
                    "A relative import that leaves the theme needs the 'package' of the theme.",
                )
                return None
        if absolute and f"{absolute}:{name}" in self.profiles:
            return _Ref("profile", self.profiles[f"{absolute}:{name}"])
        if self._in_bundle(absolute, inside):
            ref = self._index_ref(name, absolute)
            if ref is not None:
                return ref
            if self.lenient:
                return _Ref("ignored", name)
            self.at(
                source,
                stmt,
                "forbidden_import",
                f"Importing {name!r} from {absolute or '.'!r} is not allowed.",
            )
            return None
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
        if self.lenient:
            return _Ref("ignored", name)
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

    def _module_name(self, source: _Source) -> str | None:
        return ".".join([self.package, *source.module]) if self.package else None

    def _lookup(
        self, source: _Source, env: Mapping[str, Any] | None = None
    ) -> Callable[[str], Any]:
        """Resolve a name used in a literal (lenient mode): an argument, or a constant of the bundle."""
        module = self._module_name(source)

        def look(name: str) -> Any:
            if env is not None and name in env:
                return env[name]
            if self.index is not None:
                ref = source.scope.get(name)
                if ref is not None and ref.kind == "const":
                    return self.index.constant_value(ref.value)
                if module is not None:
                    return self.index.constants.get(module, {})[name]
            raise KeyError(name)

        return look

    def literal(self, source: _Source, node: ast.expr) -> Any:
        if self.lenient:
            try:
                value = _evaluate(node, self._lookup(source))
            except (ValueError, RecursionError):
                raise self.skip(
                    source, node, "non_literal_value", "Only literal values are allowed."
                ) from None
            if not is_json_value(value):
                raise self.skip(
                    source, node, "non_literal_value", "The value must be JSON-compatible."
                )
            return value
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
            enum_node: ast.ClassDef | None = None
            if ref is not None and ref.kind == "class":
                info = self.classes.get(ref.value)
                enum_node = info.node if info is not None and info.kind == "enum" else None
            elif ref is not None and ref.kind == "dep" and self.index is not None:
                entry = self.index.classes.get(node.value.id)
                enum_node = entry.node if entry is not None and entry.kind == "enum" else None
            if enum_node is not None:
                for stmt in enum_node.body:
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
        if self.lenient:
            try:
                value = _evaluate(node, self._lookup(source))
            except (ValueError, RecursionError):
                value = None
            if isinstance(value, str):
                return value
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
                    and len(extra.args) in (2, 3)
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
                elif self.lenient:
                    self.issue(
                        "code_dropped",
                        "Annotated metadata (validators or constraints) was dropped; the type was kept.",
                        source.name,
                        getattr(extra, "lineno", 1),
                        "warning",
                    )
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

    def _record_steps(self, source: _Source, call: ast.Call) -> list[dict[str, Any]]:
        steps = self.literal(source, call.args[0])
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
                "post_record_validator needs a list of {'fn': ..., 'args': ...} steps.",
            ) from None
        return steps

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

    def field_value(
        self, source: _Source, node: ast.expr | None, optional: bool = False
    ) -> dict[str, Any]:
        """``default``, ``description`` and ``graph`` from the value assigned to a field."""
        result: dict[str, Any] = {}
        if node is None:
            return result
        if isinstance(node, ast.Call) and self._is_pyd(source, node.func, "Field"):
            return self._field_call(source, node)
        if self.lenient and isinstance(node, ast.Call):
            return self._call_value(source, node, optional)
        if not _is_ellipsis(node):  # `= ...` means required: no default
            result["default"] = self.default_literal(source, node)
        return result

    def _template_of(self, source: _Source, name: str) -> _Template | None:
        if self.index is None:
            return None
        ref = source.scope.get(name)
        if ref is not None and ref.kind == "template":
            return self.index.templates.get(ref.value)
        module = self._module_name(source)
        return self.index.templates.get(f"{module}:{name}") if module else None

    def _call_value(self, source: _Source, node: ast.Call, optional: bool) -> dict[str, Any]:
        """Lenient: a helper that builds a ``Field`` is expanded; any other call keeps type and description."""
        name = node.func.id if isinstance(node.func, ast.Name) else None
        template = self._template_of(source, name) if name else None
        if template is not None:
            try:
                expanded = self._expand(source, template, node)
            except (ValueError, RecursionError):
                expanded = None
            if expanded is not None:
                key = f"{template.module}:{template.name}"
                if template.approximated and key not in self.templates_warned:
                    self.templates_warned.add(key)
                    self.issue(
                        "field_template_approximated",
                        f"{template.name} has statements besides assignments and its Field "
                        "return; they were ignored when expanding it.",
                        template.module.replace(".", "/") + ".py",
                        template.line,
                        "warning",
                    )
                return self._field_call(source, expanded)
        description: str | None = None
        for arg in node.args[:1]:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                description = arg.value
        for keyword in node.keywords:
            if (
                keyword.arg == "description"
                and isinstance(keyword.value, ast.Constant)
                and isinstance(keyword.value.value, str)
            ):
                description = keyword.value.value
        shown = ast.unparse(node.func) + "(...)"
        self.issue(
            "field_value_approximated",
            f"{shown} is not a Field; only the type and the description were kept.",
            source.name,
            getattr(node, "lineno", 1),
            "warning",
        )
        result: dict[str, Any] = {}
        if optional:
            result["default"] = None
        if description is not None:
            result["description"] = description
        return result

    def _expand(self, source: _Source, template: _Template, call: ast.Call) -> ast.Call:
        """The ``Field(...)`` call a template returns for the arguments of *call*."""
        if len(call.args) > len(template.params):
            raise ValueError("too many arguments")
        caller = self._lookup(source)
        env: dict[str, Any] = {}
        for param, arg in zip(template.params, call.args, strict=False):
            env[param] = _evaluate(arg, caller)
        for keyword in call.keywords:
            if keyword.arg is None or keyword.arg not in template.params or keyword.arg in env:
                raise ValueError("bad keyword")
            env[keyword.arg] = _evaluate(keyword.value, caller)
        constants = self.index.constants.get(template.module, {}) if self.index else {}

        def inside(name: str) -> Any:
            if name in env:
                return env[name]
            return constants[name]

        for param in template.params:
            if param not in env:
                if param not in template.defaults:
                    raise ValueError("missing argument")
                env[param] = _evaluate(template.defaults[param], inside)
        for name, value in template.assigns:
            env[name] = _evaluate(value, inside)
        ret = template.field_call
        args = [_to_node(_evaluate(a, inside)) for a in ret.args]
        keywords = []
        for keyword in ret.keywords:
            if keyword.arg is None:
                raise ValueError("unpacking")
            keywords.append(
                ast.keyword(arg=keyword.arg, value=_to_node(_evaluate(keyword.value, inside)))
            )
        built = ast.Call(func=ast.Name(id="Field", ctx=ast.Load()), args=args, keywords=keywords)
        return ast.copy_location(built, call)

    def _lenient_part(
        self,
        source: _Source,
        node: ast.AST,
        read: Callable[[], Any],
        code: str,
        message: str,
    ) -> Any:
        """
        Read one part of a field. In lenient mode a part that cannot be read is dropped with a
        warning (and the field stays); in strict mode the error stops the field as always.
        """
        if not self.lenient:
            return read()
        before = len(self.issues)
        try:
            return read()
        except _Skip:
            del self.issues[before:]
            self.at_warning(source, node, code, message)
            return None

    def _field_call(self, source: _Source, node: ast.Call) -> dict[str, Any]:
        """The values of a ``Field(...)`` call."""
        result: dict[str, Any] = {}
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
                description = self._lenient_part(
                    source,
                    keyword.value,
                    lambda value=keyword.value: self.text(source, value),
                    "field_description_dropped",
                    "The description is not a literal and was dropped; the field was kept.",
                )
                if description is not None:
                    result["description"] = description
            elif arg == "default":
                if not _is_ellipsis(keyword.value):
                    result["default"] = self.default_literal(source, keyword.value)
            elif arg == "default_factory":
                result["default"] = self._default_factory(source, keyword.value)
            elif arg == "json_schema_extra":
                graph = self._lenient_part(
                    source,
                    keyword.value,
                    lambda value=keyword.value: self.literal(source, value),
                    "field_extra_dropped",
                    "json_schema_extra cannot be read and was dropped; the field was kept.",
                )
                if graph is None and self.lenient:
                    continue
                if self.lenient and graph is None:
                    continue  # json_schema_extra=None (an unused optional helper argument): nothing to keep
                if self.lenient and isinstance(graph, dict):
                    unknown = [k for k in graph if k not in GraphSpec.model_fields]
                    if unknown:
                        self.issue(
                            "graph_key_dropped",
                            f"The json_schema_extra keys {', '.join(map(repr, unknown))} are not "
                            "kept by the specification.",
                            source.name,
                            getattr(keyword.value, "lineno", 1),
                            "warning",
                        )
                        graph = {k: v for k, v in graph.items() if k in GraphSpec.model_fields}
                try:
                    if not isinstance(graph, dict):
                        raise ValueError
                    GraphSpec.model_validate(graph)
                except (ValueError, ValidationError):
                    if self.lenient:
                        self.at_warning(
                            source,
                            keyword.value,
                            "field_extra_dropped",
                            "json_schema_extra does not use the graph keys Newton knows and was "
                            "dropped; the field was kept.",
                        )
                        continue
                    raise self.skip(
                        source,
                        keyword.value,
                        "invalid_graph",
                        "json_schema_extra must use the graph keys Newton knows.",
                    ) from None
                if graph or not self.lenient:
                    result["graph"] = graph
            elif arg == "discriminator":
                raise self.skip(
                    source,
                    keyword.value,
                    "unsupported_annotation",
                    "discriminator goes inside Annotated.",
                )
            elif self.lenient:
                self.issue(
                    "unsupported_field_argument",
                    f"Field argument {arg!r} is not supported and was dropped.",
                    source.name,
                    getattr(keyword.value, "lineno", 1),
                    "warning",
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
        optional = isinstance(type_, str) and type_.endswith("| None")
        value = self.field_value(source, stmt.value, optional=optional)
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
            if self.lenient:
                member = (
                    stmt.targets[0].id
                    if isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    else "<member>"
                )
                self.at_warning(
                    info.source,
                    stmt,
                    "enum_member_dropped",
                    f"Enum member {member} of {info.node.name} is not a text literal and was dropped.",
                )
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

    def base_of(self, info: _ClassInfo) -> tuple[str | None, str | list[str] | None]:
        """
        ``(base, extends)`` of a model class.

        One base: a profile (``base``) or a model (``extends``). Several bases: the models give
        ``extends`` as a list and at most one profile gives ``base``.
        """
        source, node = info.source, info.node
        if not node.bases or node.keywords:
            raise self.skip(
                source, node, "unknown_base_class", "A model needs at least one base class."
            )
        parents: list[str] = []
        profiles: list[str] = []
        for base in node.bases:
            if self.lenient and ast.unparse(base).split(".")[-1] == "NamedTuple":
                self.at_warning(
                    source,
                    node,
                    "named_tuple_dropped",
                    f"{node.name} is a NamedTuple, not a model; it was left out.",
                )
                raise _Skip
            if not isinstance(base, ast.Name):
                raise self.skip(
                    source, node, "unknown_base_class", "A base class must be a plain name."
                )
            ref = source.scope.get(base.id)
            if ref is None:
                raise self.skip(
                    source, node, "unknown_base_class", f"Unknown base class {base.id!r}."
                )
            if ref.kind == "pyd" and ref.value == "BaseModel":
                continue  # next to a parent or a profile it adds nothing
            if ref.kind == "profile":
                profiles.append(ref.value)
            elif ref.kind == "class" and self.classes[ref.value].kind == "model":
                parents.append(base.id)
            elif ref.kind == "dep":
                self.depends_on.add(ref.value)
                parents.append(base.id)
            else:
                raise self.skip(
                    source, node, "unknown_base_class", f"{base.id!r} cannot be a base class."
                )
        if len(profiles) > 1 and self.lenient:
            self.at_warning(
                source,
                node,
                "base_profile_dropped",
                f"{node.name} has several base profiles; only {profiles[0]!r} is kept and "
                f"{', '.join(map(repr, profiles[1:]))} {'is' if len(profiles) == 2 else 'are'} dropped.",
            )
            profiles = profiles[:1]
        if len(profiles) > 1:
            raise self.skip(
                source,
                node,
                "unknown_base_class",
                f"A model can have one base profile at most; found {', '.join(map(repr, profiles))}.",
            )
        if not parents:
            return (profiles[0] if profiles else "plain"), None
        if profiles:
            return profiles[0], parents
        return None, parents[0] if len(parents) == 1 else parents

    def model(self, info: _ClassInfo) -> dict[str, Any]:
        source, node = info.source, info.node
        if node.decorator_list:
            if not self.lenient:
                raise self.skip(
                    source, node, "methods_not_supported", "Class decorators are not supported."
                )
            self.at_warning(
                source, node, "code_dropped", f"The decorators of {node.name} were dropped."
            )
        base, extends = self.base_of(info)
        doc = self.docstring(node.body)
        metadata: dict[str, Any] = {}
        fields: dict[str, dict[str, Any]] = {}
        record_post: list[list[dict[str, Any]]] = []
        failed = False
        for stmt in node.body[1 if doc is not None else 0 :]:
            try:
                if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef) and self.lenient:
                    self.at_warning(
                        source,
                        stmt,
                        "code_dropped",
                        f"{node.name}.{stmt.name} was dropped: methods and validators are not translated.",
                    )
                    continue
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
                self._model_statement(source, stmt, metadata, fields, record_post)
            except _FieldSkip:
                continue  # only that field or metadata value is left out
            except _Skip:
                failed = True
        if failed:
            raise _Skip
        return model_document(
            base=base,
            extends=extends,
            doc=doc,
            metadata=metadata,
            fields=fields,
            post=record_post[0] if record_post else None,
        )

    def _model_statement(
        self,
        source: _Source,
        stmt: ast.stmt,
        metadata: dict[str, Any],
        fields: dict[str, dict[str, Any]],
        record_post: list[list[dict[str, Any]]],
    ) -> None:
        if isinstance(stmt, ast.Assign):
            names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            if names == ["model_config"] and self.lenient:
                self.at_warning(
                    source,
                    stmt,
                    "model_config_dropped",
                    "model_config was dropped: the model keeps the configuration of its base "
                    "profile and its json_schema_extra is not kept.",
                )
                return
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
            if (
                names == [_POST_RECORD_ATTRIBUTE]
                and isinstance(stmt.value, ast.Call)
                and self._is_pyd(source, stmt.value.func, "post_record_validator")
                and len(stmt.value.args) == 1
                and not stmt.value.keywords
            ):
                record_post.append(self._record_steps(source, stmt.value))
                return
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if stmt.target.id == "model_config" and self.lenient:
                self.at_warning(
                    source,
                    stmt,
                    "model_config_dropped",
                    "model_config was dropped: the model keeps the configuration of its base "
                    "profile and its json_schema_extra is not kept.",
                )
                return
            if stmt.target.id == "model_config":
                raise self.skip(
                    source,
                    stmt,
                    "unsupported_model_config",
                    "model_config is not supported; use a base profile.",
                )
            if self._is_class_var(source, stmt.annotation):
                if stmt.value is not None:
                    mark = len(self.issues)
                    try:
                        metadata[stmt.target.id] = self._only_field(
                            self.literal, source, stmt.value
                        )
                    except _FieldSkip:
                        if self.lenient:
                            del self.issues[mark:]
                            self.at_warning(
                                source,
                                stmt,
                                "metadata_dropped",
                                f"The value of {stmt.target.id} is not a literal and was dropped.",
                            )
                            return
                        raise
                return
            fields[stmt.target.id] = self._only_field(self.field, source, stmt)
            return
        if self.lenient:
            self.at_warning(
                source, stmt, "code_dropped", "This statement is not translated and was dropped."
            )
            return
        raise self.skip(
            source, stmt, "unsupported_statement", "This statement is not supported in a model."
        )

    def _only_field(self, function: Any, source: _Source, node: Any) -> Any:
        mark = len(self.issues)
        try:
            return function(source, node)
        except _Skip:
            if self.lenient:  # a field that cannot be translated is a loss, not a failure
                for i in range(mark, len(self.issues)):
                    self.issues[i] = replace(self.issues[i], severity="warning")
            raise _FieldSkip from None

    # -- catalog ----------------------------------------------------------------------

    def catalog(self, source: _Source) -> tuple[str | None, list[str] | None, str]:
        description: str | None = None
        selectable: list[str] | None = None
        role = "selectable"
        for stmt in source.tree.body:
            target, value = _assignment(stmt)
            if target == "THEME_ROLE" and value is not None:
                if isinstance(value, ast.Constant) and value.value in ("selectable", "support"):
                    role = value.value
                else:
                    self.at(
                        source,
                        value,
                        "non_literal_value",
                        "THEME_ROLE must be 'selectable' or 'support'.",
                    )
            elif target == "THEME_DESCRIPTION" and value is not None:
                try:
                    description = self.text(source, value)
                except _Skip:
                    pass
            elif target == "SELECTABLE_MODELS" and value is not None:
                if isinstance(value, ast.List) and all(isinstance(e, ast.Name) for e in value.elts):
                    selectable = [e.id for e in value.elts]  # type: ignore[attr-defined]
                elif self.index is not None and (
                    own := _catalog_combination(value, _catalog_aliases(source.tree))
                ) is not None:
                    # A parent that joins the SELECTABLE_MODELS of its sub-themes: they offer them.
                    selectable = own
                    self.combined_catalogs = True
                    self.at_warning(
                        source,
                        value,
                        "descendant_selectable_dropped",
                        "SELECTABLE_MODELS combines the lists of other catalogs; their models are "
                        "offered by those themes.",
                    )
                else:
                    self.at(
                        source,
                        value,
                        "non_literal_value",
                        "SELECTABLE_MODELS must be a list of model names.",
                    )
        return description, selectable, role

    def top_level_statements(self) -> None:
        for source in self.sources.values():
            is_catalog = source.name == "catalog.py"
            module = self._module_name(source)
            functions = statements = 0
            first_line = 1
            for index, stmt in enumerate(source.tree.body):
                if isinstance(stmt, ast.ImportFrom | ast.Import | ast.ClassDef):
                    continue
                if index == 0 and self.docstring([stmt]) is not None:
                    continue
                target, _ = _assignment(stmt)
                if is_catalog and target in (
                    "THEME_DESCRIPTION",
                    "THEME_ROLE",
                    "SELECTABLE_MODELS",
                ):
                    continue
                if self.lenient:
                    if self.index is not None and module is not None:
                        if target is not None and target in self.index.constants.get(module, {}):
                            continue  # a constant the translation can use
                        if (
                            isinstance(stmt, ast.FunctionDef)
                            and f"{module}:{stmt.name}" in self.index.templates
                        ):
                            continue  # a template: it is expanded where it is called
                    if functions + statements == 0:
                        first_line = getattr(stmt, "lineno", 1)
                    if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
                        functions += 1
                    else:
                        statements += 1
                    continue
                self.at(
                    source,
                    stmt,
                    "unsupported_statement",
                    "This statement is not supported at the top level.",
                )
            imports = self.ignored_imports.get(source.name, 0)
            if self.lenient and (functions or statements or imports):
                parts = [
                    f"{n} {word}{'s' if n != 1 else ''}"
                    for n, word in ((functions, "function"), (statements, "statement"))
                    if n
                ]
                if imports:
                    parts.append(f"{imports} import{'s' if imports != 1 else ''}")
                listed = (
                    parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
                )
                self.issue(
                    "module_code_dropped",
                    f"{listed} of {source.name} were dropped: module code is not translated.",
                    source.name,
                    first_line,
                    "warning",
                )

    # -- whole theme ------------------------------------------------------------------

    def run(self) -> TranslationResult:
        self.parse_files()
        catalog = self.sources.get("catalog.py")
        forced_role = self.options.role
        nested = [n for n in self.sources if n.endswith("/catalog.py")]
        for name in nested:
            self.issue("nested_theme_not_supported", "Upload each sub-theme on its own.", name, 1)
        if catalog is None and forced_role != "support":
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

        if catalog is not None:
            description, selectable, role = self.catalog(catalog)
        else:  # a support unit of a bundle: modules without a catalog.py
            init = self.sources.get("__init__.py")
            doc = self.docstring(init.tree.body) if init is not None else None
            description = doc.strip().splitlines()[0] if doc and doc.strip() else None
            if description is None:
                description = f"Shared models of {self.theme_path}."
            selectable, role = [], "support"
        if forced_role is not None:
            role = forced_role
        if description is None:
            self.issue(
                "missing_theme_description",
                "catalog.py has no THEME_DESCRIPTION; the theme path is used.",
                "catalog.py",
                1,
                "warning",
            )
            description = self.theme_path
        if selectable is None and role == "support":
            selectable = []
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
        dropped_descendants = self.combined_catalogs
        for name in selectable:
            if name in models:
                kept.append(name)
            elif catalog is None:
                continue
            elif (ref := catalog.scope.get(name)) is not None and ref.kind == "dep":
                if self.index is not None and ref.value.startswith(self.theme_path + "/"):
                    self.issue(
                        "descendant_selectable_dropped",
                        f"{name} belongs to the sub-theme {ref.value}; it is offered there.",
                        "catalog.py",
                        1,
                        "warning",
                    )
                    dropped_descendants = True
                    continue
                kept.append(name)  # a model of a dependency, re-exported
                self.depends_on.add(ref.value)
            elif name not in self.classes:
                self.issue(
                    "unknown_name",
                    f"SELECTABLE_MODELS lists {name!r}, which is not a class of the theme.",
                    "catalog.py",
                    1,
                )

        if (
            dropped_descendants
            and not kept
            and role == "selectable"
            and forced_role is None
            and catalog is not None
        ):
            role = "support"  # it only offered the models of its sub-themes
            self.issue(
                "theme_demoted_to_support",
                "The theme offers no model of its own (its sub-themes offer theirs): it becomes a "
                "support theme with its own models.",
                "catalog.py",
                1,
                "warning",
            )

        document = theme_document(
            path=self.theme_path,
            description=description,
            depends_on=sorted(self.depends_on),
            enums=enums,
            models=models,
            selectable=kept,
            role=role,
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


def _catalog_aliases(tree: ast.Module) -> set[str]:
    """Local names under which a module imports ``SELECTABLE_MODELS`` of another catalog."""
    return {
        alias.asname or alias.name
        for stmt in tree.body
        if isinstance(stmt, ast.ImportFrom)
        for alias in stmt.names
        if alias.name == "SELECTABLE_MODELS"
    }


def _catalog_combination(value: ast.expr, aliases: set[str]) -> list[str] | None:
    """
    Own model names of a ``SELECTABLE_MODELS`` that joins imported catalog lists.

    Accepts ``_A``, ``[*_A, Own]`` and ``_A + [Own] + _B``, where every ``_A`` is an imported
    ``SELECTABLE_MODELS``. Any other expression returns None.
    """
    if isinstance(value, ast.Name):
        return [] if value.id in aliases else None
    if isinstance(value, ast.List):
        own: list[str] = []
        for element in value.elts:
            if isinstance(element, ast.Name):
                own.append(element.id)
            elif (
                isinstance(element, ast.Starred)
                and isinstance(element.value, ast.Name)
                and element.value.id in aliases
            ):
                continue
            else:
                return None
        return own
    if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
        left = _catalog_combination(value.left, aliases)
        right = _catalog_combination(value.right, aliases)
        return None if left is None or right is None else [*left, *right]
    return None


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
    files: Mapping[str, str],
    *,
    package: str | None = None,
    profiles: Mapping[str, str] | None = None,
    mode: Literal["strict", "lenient"] = "strict",
) -> TranslationResult:
    """
    Translate the Python files of a theme into a ``ThemeSpec`` without running them.

    Args:
        files: Relative path to source text. There must be one ``catalog.py`` at the root.
        package: Module name of the theme (``own_models.eu_module1.product_information``).
            It lets relative imports that leave the theme resolve to a registered base profile
            or to another registered theme.
        profiles: Base profiles by qualified name (``"<module>:<Class>"`` to profile name).
            ``None`` means the registered ones.
        mode: ``"strict"`` (default) reports what it cannot express as errors; ``"lenient"``
            keeps the model and reports what it drops as warnings.

    Returns:
        The specification (``None`` only when ``catalog.py`` is missing) and the issues, with
        ``path = "<file>:<line>"``. Models and fields with problems are left out of the draft.
        The specification is not validated: run ``validate_theme_spec`` on it.
    """
    options = _Options(profiles=profiles, lenient=mode == "lenient")
    return _Translator(files, package, DEFAULT_THEME_PATH, options).run()


def translate_python_zip(
    data: bytes,
    *,
    max_bytes: int = DEFAULT_MAX_ZIP_BYTES,
    profiles: Mapping[str, str] | None = None,
    mode: Literal["strict", "lenient"] = "strict",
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
    options = _Options(profiles=profiles, lenient=mode == "lenient")
    result = _Translator(files, None, root or DEFAULT_THEME_PATH, options).run()
    return TranslationResult(result.spec, [*skipped, *result.issues])


def _common_folder(names: list[str]) -> str:
    """The folder that holds every file, or an empty string."""
    firsts = {PurePosixPath(n).parts[0] for n in names if len(PurePosixPath(n).parts) > 1}
    if names and all(len(PurePosixPath(n).parts) > 1 for n in names) and len(firsts) == 1:
        return firsts.pop()
    return ""
