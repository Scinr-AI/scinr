"""
Render a theme specification as Python files.

The output is the subset that :func:`~scinr.newton.spec.translate.translate_python_theme`
reads, so ``translate_python_theme(render_theme_python(spec)).spec`` has the same
``spec_hash`` as ``spec``. Use it to download a theme, edit it in an IDE and upload it again.
"""

import json
import keyword
from collections.abc import Collection, Mapping
from typing import Any

from scinr.newton.exceptions import SpecError
from scinr.newton.spec.bases import list_model_bases
from scinr.newton.spec.models import EnumSpec, FieldSpec, ModelSpec, OneOfSpec, ThemeSpec
from scinr.newton.spec.post import get_post_function_info
from scinr.newton.spec.types import (
    ListOf,
    Named,
    Optional_,
    Prim,
    TypeExpr,
    format_type,
    parse_type,
)

_INDENT = "    "


def _string(text: str) -> str:
    """A double-quoted Python string literal for *text* on one line."""
    return json.dumps(text, ensure_ascii=False)


def _py(value: Any) -> str:
    """Python source for a JSON value, with double-quoted strings."""
    if isinstance(value, str):
        return _string(value)
    if isinstance(value, list):
        return "[" + ", ".join(_py(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_py(k)}: {_py(v)}" for k, v in value.items()) + "}"
    return repr(value)


def _docstring(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    if escaped.endswith('"'):
        escaped = escaped[:-1] + '\\"'
    return f'"""{escaped}"""'


def _member_name(value: str, taken: set[str], index: int) -> str:
    candidate = value.upper()
    if candidate.isidentifier() and not keyword.iskeyword(candidate) and candidate not in taken:
        return candidate
    return f"VALUE_{index}"


class _Renderer:
    def __init__(self, spec: ThemeSpec, dependencies: Mapping[str, Collection[str]] | None) -> None:
        self.spec = spec
        self.profiles = {info.name: info.qualname for info in list_model_bases()}
        self.pyd: set[str] = set()  # names imported from pydantic
        self.typing: set[str] = set()
        self.datetime: set[str] = set()
        self.scinr: set[str] = set()
        self.profile_imports: dict[str, set[str]] = {}
        self.dep_imports: dict[str, set[str]] = {}
        self.dependencies = {k: set(v) for k, v in (dependencies or {}).items()}
        self.local = set(spec.models) | set(spec.enums)

    # -- references -------------------------------------------------------------------

    def reference(self, name: str) -> str:
        """A name of a model or enum: local, or imported from the dependency that defines it."""
        if name in self.local:
            return name
        owners = [p for p in self.spec.theme.depends_on if name in self.dependencies.get(p, ())]
        if not owners and len(self.spec.theme.depends_on) == 1:
            owners = list(self.spec.theme.depends_on)
        if len(owners) != 1:
            raise SpecError(
                f"Cannot tell which dependency defines {name!r}: pass dependencies={{path: names}}."
            )
        self.dep_imports.setdefault(owners[0], set()).add(name)
        return name

    # -- types ------------------------------------------------------------------------

    def type_text(self, expr: TypeExpr) -> str:
        if isinstance(expr, Prim):
            if expr.name in ("date", "datetime"):
                self.datetime.add(expr.name)
            return expr.name
        if isinstance(expr, Named):
            return self.reference(expr.name)
        if isinstance(expr, ListOf):
            return f"list[{self.type_text(expr.item)}]"
        if isinstance(expr, Optional_):
            return f"{self.type_text(expr.inner)} | None"
        self.typing.add("Literal")
        return format_type(expr)

    def field_annotation(self, field: FieldSpec) -> str:
        if isinstance(field.type, OneOfSpec):
            if field.post:
                raise SpecError("A field with 'one_of' cannot have post steps.")
            self.typing.add("Annotated")
            self.pyd.add("Field")
            options = " | ".join(self.reference(n) for n in field.type.one_of)
            return f"Annotated[{options}, Field(discriminator={_string(field.type.discriminator)})]"
        text = self.type_text(parse_type(field.type))
        if not field.post:
            return text
        self.typing.add("Annotated")
        self.scinr.add("post_validator")
        steps = [step.model_dump(exclude_unset=True) for step in field.post]
        return f"Annotated[{text}, post_validator({_py(steps)}, {_string(field.type)})]"

    # -- fields -----------------------------------------------------------------------

    def default_argument(self, field: FieldSpec) -> str | None:
        if not field.has_default():
            return None
        value = field.default
        if value == [] and isinstance(value, list):
            return "default_factory=list"
        if value == {} and isinstance(value, dict):
            model = self._default_model(field)
            return f"default_factory={model}" if model else "default_factory=dict"
        return f"default={_py(value)}"

    def _default_model(self, field: FieldSpec) -> str | None:
        if not isinstance(field.type, str):
            return None
        expr = parse_type(field.type)
        if isinstance(expr, Optional_):
            expr = expr.inner
        if isinstance(expr, Named) and expr.name not in self.spec.enums:
            return self.reference(expr.name)
        return None

    def field_line(self, name: str, field: FieldSpec) -> str:
        annotation = self.field_annotation(field)
        arguments: list[str] = []
        if field.description is not None:
            arguments.append(f"description={_string(field.description)}")
        default = self.default_argument(field)
        if default is not None:
            arguments.append(default)
        if field.graph is not None:
            arguments.append(f"json_schema_extra={_py(field.graph.model_dump(exclude_unset=True))}")
        if not arguments:
            return f"{_INDENT}{name}: {annotation}"
        self.pyd.add("Field")
        return f"{_INDENT}{name}: {annotation} = Field({', '.join(arguments)})"

    # -- models -----------------------------------------------------------------------

    def parent(self, model: ModelSpec) -> str:
        if model.extends is not None:
            return self.reference(model.extends)
        profile = model.base or "plain"
        if profile == "plain":
            self.pyd.add("BaseModel")
            return "BaseModel"
        qualname = self.profiles.get(profile)
        if qualname is None:
            raise SpecError(f"Unknown base profile {profile!r}.")
        module, _, class_name = qualname.partition(":")
        self.profile_imports.setdefault(module, set()).add(class_name)
        return class_name

    def model_lines(self, name: str, model: ModelSpec) -> list[str]:
        lines = [f"class {name}({self.parent(model)}):"]
        body: list[str] = []
        if model.doc is not None:
            body.append(f"{_INDENT}{_docstring(model.doc)}")
        if model.metadata:
            self.typing.add("ClassVar")
            if body:
                body.append("")
            body.extend(
                f"{_INDENT}{key}: ClassVar = {_py(value)}" for key, value in model.metadata.items()
            )
        if model.fields:
            if body:
                body.append("")
            body.extend(self.field_line(f, spec) for f, spec in model.fields.items())
        if self._has_model_step(model):
            self.scinr.add("post_model_validator")
            body.append(f"{_INDENT}scinr_post_after = post_model_validator()")
        return [*lines, *(body or [f"{_INDENT}pass"])]

    @staticmethod
    def _has_model_step(model: ModelSpec) -> bool:
        for field in model.fields.values():
            for step in field.post or []:
                info = get_post_function_info(step.fn)
                if info is not None and info.stage == "model":
                    return True
        return False

    def _earlier_models(self, name: str) -> list[str]:
        """Local models that must be defined before *name*: its parent and its default factories."""
        model = self.spec.models[name]
        needed = [model.extends] if model.extends in self.spec.models else []
        for field in model.fields.values():
            if field.has_default() and field.default == {} and isinstance(field.type, str):
                expr = parse_type(field.type)
                if isinstance(expr, Optional_):
                    expr = expr.inner
                if isinstance(expr, Named) and expr.name in self.spec.models:
                    needed.append(expr.name)
        return needed

    def ordered_models(self) -> list[str]:
        ordered: list[str] = []
        done: set[str] = set()

        def visit(name: str) -> None:
            if name in done:
                return
            done.add(name)
            for earlier in self._earlier_models(name):
                visit(earlier)
            ordered.append(name)

        for name in self.spec.models:
            visit(name)
        return ordered

    def enum_lines(self, name: str, enum_spec: EnumSpec) -> list[str]:
        lines = [f"class {name}(StrEnum):"]
        if enum_spec.doc is not None:
            lines.append(f"{_INDENT}{_docstring(enum_spec.doc)}")
            if enum_spec.values:
                lines.append("")
        taken: set[str] = set()
        for index, value in enumerate(enum_spec.values):
            member = _member_name(value, taken, index)
            taken.add(member)
            lines.append(f"{_INDENT}{member} = {_string(value)}")
        return (
            lines if enum_spec.values or enum_spec.doc is not None else [*lines, f"{_INDENT}pass"]
        )

    # -- files ------------------------------------------------------------------------

    def models_file(self) -> str:
        blocks: list[str] = []
        for name, enum_spec in self.spec.enums.items():
            blocks.append("\n".join(self.enum_lines(name, enum_spec)))
        for name in self.ordered_models():
            blocks.append("\n".join(self.model_lines(name, self.spec.models[name])))
        imports: list[str] = []
        if self.datetime:
            imports.append(f"from datetime import {', '.join(sorted(self.datetime))}")
        if self.spec.enums:
            imports.append("from enum import StrEnum")
        if self.typing:
            imports.append(f"from typing import {', '.join(sorted(self.typing))}")
        if self.pyd:
            imports.append(f"from pydantic import {', '.join(sorted(self.pyd))}")
        for module in sorted(self.profile_imports):
            imports.append(
                f"from {module} import {', '.join(sorted(self.profile_imports[module]))}"
            )
        if self.scinr:
            imports.append(f"from scinr.newton.spec import {', '.join(sorted(self.scinr))}")
        for dep in sorted(self.dep_imports):
            module = ".".join([_DEPENDENCY_MODULE, *dep.split("/")])
            imports.append(f"from {module} import {', '.join(sorted(self.dep_imports[dep]))}")
        header = "from __future__ import annotations"
        if imports:
            header += "\n\n" + "\n".join(imports)
        return "\n\n\n".join([header, *blocks]) + "\n"

    def catalog_file(self) -> str:
        selectable = self.spec.selectable
        for name in selectable:
            if name not in self.spec.models:
                raise SpecError(f"Selectable model {name!r} is not defined in the theme.")
        lines = ["from __future__ import annotations", ""]
        if selectable:
            lines += [f"from .models import {', '.join(selectable)}", ""]
        lines.append(f"THEME_DESCRIPTION: str = {_string(self.spec.theme.description)}")
        lines.append(f"SELECTABLE_MODELS: list[type] = [{', '.join(selectable)}]")
        return "\n".join(lines) + "\n"


_DEPENDENCY_MODULE = "scinr_theme_deps"


def render_theme_python(
    spec: ThemeSpec, *, dependencies: Mapping[str, Collection[str]] | None = None
) -> dict[str, str]:
    """
    Render a specification as ``catalog.py`` and ``models.py``.

    Args:
        spec: The specification (it is not validated here).
        dependencies: For each theme in ``depends_on``, the model and enum names it defines.
            Needed only when the theme has several dependencies: it tells which one each
            referenced name comes from. With a single dependency every name the theme does
            not define is taken from it.

    Returns:
        The files by name. Each one compiles.

    Raises:
        SpecError: A base profile is not registered, a referenced name cannot be attributed
            to one dependency, or the specification uses something that cannot be rendered.
    """
    renderer = _Renderer(spec, dependencies)
    files = {"catalog.py": renderer.catalog_file(), "models.py": renderer.models_file()}
    for name, text in files.items():
        compile(text, name, "exec")
    return files
