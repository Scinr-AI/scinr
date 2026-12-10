"""
Export a loaded Python theme as a theme specification.

The theme is already imported, so this reads the real classes: schema-relevant declarations
(fields, defaults, ``json_schema_extra``, ``ClassVar`` values, docstrings, the base profile and
the ``post`` steps). Anything the specification cannot express (methods, validators, loose
types) is a :class:`~scinr.newton.exceptions.SpecError` that names the class and the member.
"""

import copy
import enum
import sys
import types
import typing
from collections.abc import Callable
from datetime import date, datetime
from typing import TYPE_CHECKING, Any, get_args, get_origin

from pydantic import AfterValidator, BaseModel, BeforeValidator, PlainValidator, WrapValidator
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from scinr.newton.exceptions import SpecError, SpecFormatError
from scinr.newton.spec._classes import (
    is_post_model_validator,
    is_post_record_validator,
    own_annotation_names,
    own_class_vars,
    own_members,
)
from scinr.newton.spec._document import (
    NO_DEFAULT,
    enum_document,
    field_document,
    is_json_value,
    model_document,
    theme_document,
)
from scinr.newton.spec.bases import find_model_base_by_class
from scinr.newton.spec.io import load_theme_spec
from scinr.newton.spec.models import ThemeSpec
from scinr.newton.spec.post import post_steps_of, record_steps_of
from scinr.newton.spec.types import ListOf, LiteralOf, Named, Optional_, Prim, TypeExpr, format_type

if TYPE_CHECKING:
    from scinr.newton.utils.theme_registry import ThemeNode

_NONE_TYPE = type(None)
_PRIMITIVES: dict[Any, str] = {str: "str", int: "int", float: "float", bool: "bool"}
_UNION_ORIGINS = (typing.Union, types.UnionType)


def _in_package(module: str, package: str) -> bool:
    return module == package or module.startswith(package + ".")


def _registry_owner_of() -> Callable[[type], str | None]:
    """Owner lookup over the global theme registry: the theme with the longest matching package."""
    from scinr.newton.utils.theme_registry import get_theme_registry

    nodes = [n for n in get_theme_registry()._themes.values() if n.package]

    def owner_of(cls: type) -> str | None:
        module = getattr(cls, "__module__", "") or ""
        best: ThemeNode | None = None
        for node in nodes:
            if _in_package(module, node.package) and (
                best is None or len(node.package) > len(best.package)
            ):
                best = node
        return best.path if best else None

    return owner_of


class _Exporter:
    def __init__(self, node: "ThemeNode", owner_of: Callable[[type], str | None]) -> None:
        self.node = node
        self.package: str = node.package or ""
        self.owner_of = owner_of
        self.depends_on: set[str] = set()
        self.models: dict[str, type] = {}
        self.enums: dict[str, type[enum.Enum]] = {}

    # -- ownership --------------------------------------------------------------------

    def _is_ours(self, cls: type) -> bool:
        """
        A class of the theme package that no other theme owns.

        The classes of a sub-theme (``a/b`` under ``a``) are also ours: a parent theme
        aggregates its sub-themes, and its selectable models are theirs. The specification of the
        parent therefore declares them again; it does not depend on its sub-themes.
        """
        if not _in_package(cls.__module__, self.package):
            return False
        owner = self.owner_of(cls)
        return owner is None or owner == self.node.path or owner.startswith(self.node.path + "/")

    def _reference(self, cls: type) -> str:
        """The name a field or base refers to; classes of other themes add a dependency."""
        if self._is_ours(cls):
            return cls.__name__
        owner = self.owner_of(cls)
        if owner is None or owner == self.node.path:
            raise SpecError(
                f"{cls.__module__}.{cls.__qualname__} belongs to no theme, so it cannot be "
                f"referenced from theme {self.node.path!r}. Translate the package as a bundle "
                f"so that shared modules become support themes."
            )
        self.depends_on.add(owner)
        return cls.__name__

    # -- collection -------------------------------------------------------------------

    def collect(self) -> None:
        loaded = list(self.node.all_models or self.node.models)
        queue = [*loaded, *self._defined_next_to(loaded)]
        while queue:
            cls = queue.pop(0)
            if cls in self.models.values() or find_model_base_by_class(cls) is not None:
                continue
            if not self._is_ours(cls):
                continue
            self.models[cls.__name__] = cls
            for info in cls.model_fields.values():
                queue.extend(self._models_in(cls, info.annotation))
            for parent in cls.__mro__[1:]:
                if (
                    isinstance(parent, type)
                    and issubclass(parent, BaseModel)
                    and parent is not BaseModel
                    and find_model_base_by_class(parent) is None
                    and self._is_ours(parent)
                ):
                    queue.append(parent)

    def _models_in(self, owner: type, annotation: Any) -> list[type]:
        """Model classes named by an annotation (the registry does not follow string annotations)."""
        if isinstance(annotation, typing.ForwardRef):
            try:
                annotation = self._resolve(owner, annotation)
            except SpecError:
                return []  # reported with the field name when the field is exported
        if isinstance(annotation, type):
            return [annotation] if issubclass(annotation, BaseModel) else []
        found: list[type] = []
        for arg in get_args(annotation):
            found.extend(self._models_in(owner, arg))
        return found

    @staticmethod
    def _defined_next_to(classes: list[type]) -> list[type]:
        """
        The model classes defined in the modules of *classes*.

        The files of a theme are its unit (the translation reads every class of them), so a class
        that the catalog does not reach is exported too (it only gets the
        ``unreachable_model`` warning).
        """
        names = list(dict.fromkeys(cls.__module__ for cls in classes))
        found: list[type] = []
        for name in names:
            module = sys.modules.get(name)
            for value in vars(module).values() if module is not None else ():
                if (
                    isinstance(value, type)
                    and issubclass(value, BaseModel)
                    and value is not BaseModel
                    and value.__module__ == name
                ):
                    found.append(value)
        return found

    # -- types ------------------------------------------------------------------------

    def _expr(self, annotation: Any, where: str, cls: type) -> TypeExpr:
        if isinstance(annotation, typing.ForwardRef):
            annotation = self._resolve(cls, annotation, where)
        if annotation in _PRIMITIVES:
            return Prim(_PRIMITIVES[annotation])
        if annotation is date:
            return Prim("date")
        if annotation is datetime:
            return Prim("datetime")
        if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
            self._add_enum(annotation)
            return Named(self._reference(annotation))
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            return Named(self._reference(annotation))
        origin = get_origin(annotation)
        args = get_args(annotation)
        if origin is list and len(args) == 1:
            return ListOf(self._expr(args[0], where, cls))
        if origin is typing.Literal:
            return LiteralOf(tuple(args))
        if origin in _UNION_ORIGINS:
            rest = [a for a in args if a is not _NONE_TYPE]
            if len(rest) == 1 and len(args) == 2:
                return Optional_(self._expr(rest[0], where, cls))
        raise SpecError(f"Unsupported type {annotation!r} for {where}.")

    def _resolve(self, cls: type, ref: typing.ForwardRef, where: str = "") -> Any:
        """Evaluate an annotation pydantic left as text (a name defined later in the module)."""
        namespace = {**vars(sys.modules[cls.__module__]), cls.__name__: cls}
        try:
            return eval(ref.__forward_arg__, namespace)  # noqa: S307 - the theme code is already imported
        except Exception as exc:
            target = f" for {where}" if where else ""
            raise SpecError(f"Unsupported type {ref!r}{target}: it cannot be resolved.") from exc

    def _add_enum(self, cls: type[enum.Enum]) -> None:
        if not self._is_ours(cls):
            self._reference(cls)
            return
        if any(not isinstance(member.value, str) for member in cls):
            raise SpecError(f"Enum {cls.__name__} has values that are not text.")
        self.enums[cls.__name__] = cls

    def _field_type(self, cls: type, name: str, info: FieldInfo) -> str | dict[str, Any]:
        where = f"{cls.__name__}.{name}"
        annotation = info.annotation
        if info.discriminator is not None:
            if get_origin(annotation) in _UNION_ORIGINS:
                options = list(get_args(annotation))
            else:
                options = [annotation]
            if not all(isinstance(o, type) and issubclass(o, BaseModel) for o in options):
                raise SpecError(f"Unsupported type {annotation!r} for {where}.")
            return {
                "one_of": [self._reference(o) for o in options],
                "discriminator": info.discriminator,
            }
        return format_type(self._expr(annotation, where, cls))

    # -- fields -----------------------------------------------------------------------

    def _default(self, cls: type, name: str, info: FieldInfo) -> Any:
        where = f"{cls.__name__}.{name}"
        if info.default_factory is not None:
            factory = info.default_factory
            if factory is list:
                return []
            if factory is dict:
                return {}
            if isinstance(factory, type) and issubclass(factory, BaseModel):
                return {}
            raise SpecError(f"Unsupported default_factory for {where}: use list, dict or a model.")
        if info.default is PydanticUndefined:
            return NO_DEFAULT
        value = info.default.value if isinstance(info.default, enum.Enum) else info.default
        if not is_json_value(value):
            raise SpecError(f"The default of {where} is not a JSON value: {value!r}.")
        return copy.deepcopy(value)

    def _check_validators(self, cls: type, name: str, info: FieldInfo) -> None:
        for item in info.metadata:
            func = getattr(item, "func", None)
            if func is not None and hasattr(func, "__scinr_post_steps__"):
                continue
            if isinstance(item, BeforeValidator | AfterValidator | PlainValidator | WrapValidator):
                raise SpecError(f"validators are not supported: {cls.__name__}.{name}")

    def field(self, cls: type, name: str) -> dict[str, Any]:
        info = cls.model_fields[name]
        self._check_validators(cls, name, info)
        extra = info.json_schema_extra
        if extra is not None and not isinstance(extra, dict):
            raise SpecError(f"json_schema_extra of {cls.__name__}.{name} must be a dict, not code.")
        return field_document(
            type_=self._field_type(cls, name, info),
            default=self._default(cls, name, info),
            description=info.description,
            graph=copy.deepcopy(extra) if extra is not None else None,
            post=copy.deepcopy(post_steps_of(info)),
        )

    # -- models -----------------------------------------------------------------------

    def model(self, cls: type) -> dict[str, Any]:
        for name, member in own_members(cls).items():
            if not (
                is_post_model_validator(name, member) or is_post_record_validator(name, member)
            ):
                raise SpecError(f"methods are not supported: {cls.__name__}.{name}")
        bases = [b for b in cls.__bases__ if b is not typing.Generic]
        base: str | None = None
        parents: list[str] = []
        for parent in bases:
            profile = find_model_base_by_class(parent)
            if profile is not None:
                if profile.name == "plain" and len(bases) > 1:
                    continue  # next to a parent it adds nothing
                if base is not None:
                    raise SpecError(
                        f"{cls.__name__} has several base profiles; only one is supported."
                    )
                base = profile.name
            elif (
                isinstance(parent, type)
                and issubclass(parent, BaseModel)
                and parent is not BaseModel
                and (self._is_ours(parent) or self.owner_of(parent) not in (None, self.node.path))
            ):
                parents.append(self._reference(parent))
            elif parent is BaseModel and len(bases) > 1:
                continue
            else:
                raise SpecError(
                    f"{cls.__name__} has an unregistered base class "
                    f"{parent.__module__}.{parent.__qualname__} (register it with "
                    "register_model_base)."
                )
        extends: str | list[str] | None
        if not parents:
            extends = None
        elif base is None and len(parents) == 1:
            extends = parents[0]
            base = None
        else:
            extends = parents
        fields = {
            name: self.field(cls, name)
            for name in own_annotation_names(cls)
            if name in cls.model_fields
        }
        return model_document(
            base=base,
            extends=extends,
            doc=cls.__dict__.get("__doc__"),
            metadata=copy.deepcopy(own_class_vars(cls)),
            fields=fields,
            post=copy.deepcopy(record_steps_of(cls)),
        )


def export_theme_spec(
    node: "ThemeNode", *, owner_of: Callable[[type], str | None] | None = None
) -> ThemeSpec:
    """
    Turn a loaded Python theme into a ``ThemeSpec``.

    Only what the theme's own package declares is exported. Classes (and enums) that belong to
    another theme are referenced by name and that theme is added to ``depends_on``. Registered
    base profiles are never exported as models: they are the ``base`` of the models that
    inherit from them.

    Args:
        node: A theme loaded by the theme registry (it needs ``package``).
        owner_of: Maps a class to the path of the theme that owns it, or ``None``. By default
            it looks for the registered theme with the longest matching ``package`` in the
            global theme registry.

    Raises:
        SpecError: The theme has no ``package``, or uses something a specification cannot
            express (methods, validators, an unregistered base class, a loose type...).
    """
    if not node.package:
        raise SpecError(
            f"Theme {node.path!r} has no package, so its classes cannot be told apart from "
            f"those of other themes."
        )
    exporter = _Exporter(node, owner_of or _registry_owner_of())
    exporter.collect()
    for cls in node.models:
        exporter._reference(cls)  # a selectable model of another theme is a dependency
    models = {name: exporter.model(cls) for name, cls in exporter.models.items()}
    enums = {
        name: enum_document([member.value for member in cls], cls.__dict__.get("__doc__"))
        for name, cls in sorted(exporter.enums.items())
    }
    document = theme_document(
        path=node.path,
        description=node.description,
        depends_on=sorted(exporter.depends_on),
        enums=enums,
        models=models,
        selectable=[cls.__name__ for cls in node.models],
        role=node.role,
    )
    try:
        return load_theme_spec(document)
    except SpecFormatError as exc:
        details = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors[:3])
        raise SpecError(f"The theme does not fit the specification format: {details}") from exc
