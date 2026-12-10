"""
Build Python classes from a theme specification.

:func:`build_theme_from_spec` turns a validated ``ThemeSpec`` into Pydantic classes and a
``ThemeNode`` the theme registry can serve. The classes are not registered in ``sys.modules``
and are never imported by name: their ``__module__`` is a logical name
(``_scinr_spec.<namespace>.<theme path>``) so two organizations with a theme of the same
path can live in one worker. Built themes are kept in a small in-process LRU cache, because
``configure()`` rebuilds the theme registry on every task.
"""

import copy
import datetime
import enum
import re
import typing
from collections import OrderedDict
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, ForwardRef, Literal, Optional, Union

from pydantic import Field, PydanticUndefinedAnnotation

from scinr.newton.exceptions import (
    ConfigurationError,
    SpecError,
    SpecFormatError,
    SpecValidationError,
)
from scinr.newton.spec.bases import get_model_base
from scinr.newton.spec.io import load_theme_spec, spec_hash
from scinr.newton.spec.models import FieldSpec, ModelSpec, OneOfSpec, ThemeSpec
from scinr.newton.spec.post import (
    POST_MODEL_VALIDATOR_NAME,
    POST_RECORD_VALIDATOR_NAME,
    get_post_function_info,
    post_model_validator,
    post_record_validator,
    post_validator,
)
from scinr.newton.spec.types import (
    ListOf,
    Named,
    Optional_,
    Prim,
    TypeExpr,
    parse_type,
)
from scinr.newton.spec.validation import (
    SpecIssue,
    available_themes_from_classes,
    has_errors,
    validate_theme_spec,
)

if TYPE_CHECKING:
    from scinr.newton.utils.theme_registry import ThemeNode

_NAMESPACE = re.compile(r"[A-Za-z0-9_.]+")
_MODULE_ROOT = "_scinr_spec"
_CACHE_MAX_ENTRIES = 256
_MAX_ERRORS_IN_MESSAGE = 3

_PRIMITIVES: dict[str, type] = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "date": datetime.date,
    "datetime": datetime.datetime,
}

_CacheKey = tuple[str, str, str, tuple[tuple[str, str], ...]]
_CACHE: "OrderedDict[_CacheKey, ThemeNode]" = OrderedDict()


def _clear_spec_cache() -> None:
    """Empty the cache of built themes. For tests only: ``configure()`` never calls it."""
    _CACHE.clear()


def _enum_classes(models: list[type]) -> dict[str, type[enum.Enum]]:
    """The enums used in the annotations of *models*, by name."""
    found: dict[str, type[enum.Enum]] = {}

    def walk(annotation: Any) -> None:
        if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
            found[annotation.__name__] = annotation
            return
        for arg in typing.get_args(annotation):
            walk(arg)

    for cls in models:
        for field_info in cls.model_fields.values():
            walk(field_info.annotation)
    return found


def _issues_message(issues: list[SpecIssue]) -> str:
    errors = [i for i in issues if i.severity == "error"]
    shown = "; ".join(f"{i.code} at {i.path}" for i in errors[:_MAX_ERRORS_IN_MESSAGE])
    more = len(errors) - _MAX_ERRORS_IN_MESSAGE
    suffix = f" (and {more} more)" if more > 0 else ""
    return f"The theme specification is invalid: {shown}{suffix}"


def _load(spec: ThemeSpec | Mapping[str, Any] | str) -> ThemeSpec:
    if isinstance(spec, ThemeSpec):
        return spec
    try:
        return load_theme_spec(spec if isinstance(spec, str) else dict(spec))
    except SpecFormatError:
        issues = validate_theme_spec(spec)
        raise SpecValidationError(_issues_message(issues), issues) from None


class _Builder:
    """Builds the classes of one theme."""

    def __init__(self, spec: ThemeSpec, namespace: str, dependencies: Mapping[str, "ThemeNode"]):
        self.spec = spec
        self.module = f"{_MODULE_ROOT}.{namespace}.{spec.theme.path.replace('/', '.')}"
        dep_classes: list[type] = []
        for node in dependencies.values():
            dep_classes.extend(node.all_models or node.models)
        self.dep_models: dict[str, type] = {cls.__name__: cls for cls in dep_classes}
        self.enums: dict[str, type[enum.Enum]] = _enum_classes(dep_classes)
        for node in dependencies.values():  # enums no model of the dependency uses are only on the node
            self.enums.update(getattr(node, "enums", {}))
        self.own_enums: dict[str, type[enum.Enum]] = {}
        self.classes: dict[str, type] = {}

    # -- enums ------------------------------------------------------------------------

    def build_enums(self) -> None:
        for name, enum_spec in self.spec.enums.items():
            try:
                cls = enum.StrEnum(
                    name, [(value, value) for value in enum_spec.values], module=self.module
                )
            except (ValueError, TypeError) as exc:
                raise SpecError(f"Enum {name!r} cannot be built: {exc}") from exc
            if enum_spec.doc is not None:
                cls.__doc__ = enum_spec.doc  # the JSON Schema takes the enum description from it
            self.enums[name] = cls
            self.own_enums[name] = cls

    # -- types ------------------------------------------------------------------------

    def _reference(self, name: str) -> Any:
        if name in self.enums:
            return self.enums[name]
        if name in self.spec.models:
            return ForwardRef(name)
        return self.dep_models[name]

    def annotation(self, expr: TypeExpr) -> Any:
        if isinstance(expr, Prim):
            return _PRIMITIVES[expr.name]
        if isinstance(expr, Named):
            return self._reference(expr.name)
        if isinstance(expr, ListOf):
            return list[self.annotation(expr.item)]  # type: ignore[misc]
        if isinstance(expr, Optional_):
            # Optional[...] and not "X | None": the inner type may be a ForwardRef.
            return Optional[self.annotation(expr.inner)]  # noqa: UP045
        return Literal[expr.values]  # type: ignore[valid-type]

    def field_annotation(self, field: FieldSpec) -> Any:
        if isinstance(field.type, OneOfSpec):
            options = tuple(self._reference(name) for name in field.type.one_of)
            union = options[0] if len(options) == 1 else Union[options]  # noqa: UP007
            return Annotated[union, Field(discriminator=field.type.discriminator)]
        annotation = self.annotation(parse_type(field.type))
        if field.post:
            enum_values = {n: [m.value for m in cls] for n, cls in self.enums.items()}
            return Annotated[annotation, post_validator(field.post, field.type, enum_values)]
        return annotation

    # -- fields -----------------------------------------------------------------------

    def _model_default_name(self, field: FieldSpec) -> str | None:
        """The model a ``default: {}`` stands for, when the field's type is that model."""
        if not isinstance(field.type, str) or field.default != {}:
            return None
        expr = parse_type(field.type)
        if isinstance(expr, Optional_):
            expr = expr.inner
        if isinstance(expr, Named) and expr.name not in self.enums:
            return expr.name
        return None

    def _factory(self, name: str) -> Callable[[], Any]:
        # Looked up when called: the class may not exist yet, or may be the one being built.
        def make() -> Any:
            return (self.classes.get(name) or self.dep_models[name])()

        return make

    def field_info(self, field: FieldSpec) -> Any:
        kwargs: dict[str, Any] = {}
        if field.description is not None:
            kwargs["description"] = field.description
        if field.graph is not None:
            kwargs["json_schema_extra"] = field.graph.model_dump(exclude_none=True)
        if field.has_default():
            model_name = self._model_default_name(field)
            if model_name is not None:
                kwargs["default_factory"] = self._factory(model_name)
            else:
                kwargs["default"] = copy.deepcopy(field.default)
        return Field(**kwargs)

    # -- models -----------------------------------------------------------------------

    def ordered_models(self) -> list[str]:
        """Model names with every model after the model it extends (inside this theme)."""
        ordered: list[str] = []
        done: set[str] = set()

        def visit(name: str) -> None:
            if name in done:
                return
            done.add(name)
            for parent in self.spec.models[name].parents():
                if parent in self.spec.models:
                    visit(parent)
            ordered.append(name)

        for name in self.spec.models:
            visit(name)
        return ordered

    def _has_model_step(self, model: ModelSpec) -> bool:
        for field in model.fields.values():
            for step in field.post or []:
                info = get_post_function_info(step.fn)
                if info is not None and info.stage == "model":
                    return True
        return False

    def build_model(self, name: str, model: ModelSpec) -> type:
        if model.extends is not None:
            parents = [self.classes.get(p) or self.dep_models[p] for p in model.parents()]
            if model.base is not None:  # a profile next to several parents goes last
                parents.append(get_model_base(model.base))
        else:
            parents = [get_model_base(model.base or "plain")]
        annotations: dict[str, Any] = {}
        namespace: dict[str, Any] = {
            "__module__": self.module,
            "__qualname__": name,
            "__annotations__": annotations,
        }
        if model.doc is not None:
            namespace["__doc__"] = model.doc
        for key, value in model.metadata.items():
            annotations[key] = ClassVar[Any]
            namespace[key] = copy.deepcopy(value)
        for field_name, field in model.fields.items():
            annotations[field_name] = self.field_annotation(field)
            namespace[field_name] = self.field_info(field)
        if model.post:
            namespace[POST_RECORD_VALIDATOR_NAME] = post_record_validator(model.post)
        if self._has_model_step(model):
            namespace[POST_MODEL_VALIDATOR_NAME] = post_model_validator()
        try:
            return type(name, tuple(parents), namespace)
        except TypeError as exc:  # no consistent method resolution order
            raise SpecError(
                f"Model {name!r} cannot extend {', '.join(model.parents())}: {exc}"
            ) from exc

    def build(self) -> list[type]:
        self.build_enums()
        for name in self.ordered_models():
            self.classes[name] = self.build_model(name, self.spec.models[name])
        types_namespace: dict[str, Any] = {**self.dep_models, **self.enums, **self.classes}
        for name, cls in self.classes.items():
            try:
                cls.model_rebuild(force=True, _types_namespace=types_namespace)
            except PydanticUndefinedAnnotation as exc:
                raise SpecError(f"Model {name!r} cannot be built: {exc}") from exc
        return [self.classes[name] for name in self.spec.models]


def build_theme_from_spec(
    spec: ThemeSpec | Mapping[str, Any] | str,
    *,
    namespace: str,
    dependencies: Mapping[str, "ThemeNode"] | None = None,
) -> "ThemeNode":
    """
    Build the classes of a theme specification.

    The specification is validated first. The classes get the logical module
    ``_scinr_spec.<namespace>.<theme path>`` and are not added to ``sys.modules``. Building
    the same specification again (same namespace, same dependencies) returns the same
    ``ThemeNode`` from an in-process cache.

    Args:
        spec: A ``ThemeSpec``, a mapping, or JSON or YAML text.
        namespace: Keeps the classes of one tenant apart from another's (letters, digits,
            ``_`` and ``.``), for example ``org_<id>``.
        dependencies: The already built themes this one lists in ``depends_on``, by path.

    Returns:
        A ``ThemeNode`` with ``source="spec"``, the selectable models in ``models`` and
        every class of the theme in ``all_models``.

    Raises:
        ConfigurationError: ``namespace`` is not valid.
        SpecValidationError: The specification has errors (``issues`` lists them).
        SpecError: A class cannot be built.
    """
    from scinr.newton.utils.theme_registry import ThemeNode

    if not _NAMESPACE.fullmatch(namespace):
        raise ConfigurationError(
            f"Invalid namespace {namespace!r}: use letters, digits, '_' and '.'."
        )
    deps = dict(dependencies or {})
    theme_spec = _load(spec)
    path = theme_spec.theme.path
    key: _CacheKey = (
        namespace,
        path,
        spec_hash(theme_spec),
        tuple(sorted((p, node.spec_hash or p) for p, node in deps.items())),
    )
    cached = _CACHE.get(key)
    if cached is not None:
        _CACHE.move_to_end(key)
        return cached

    available = {
        dep_path: available_themes_from_classes(
            dep_path, node.all_models or node.models, extra_enums=getattr(node, "enums", {})
        )
        for dep_path, node in deps.items()
    }
    issues = validate_theme_spec(theme_spec, available_themes=available)
    if has_errors(issues):
        raise SpecValidationError(_issues_message(issues), issues)

    builder = _Builder(theme_spec, namespace, deps)
    classes = builder.build()
    by_name = {cls.__name__: cls for cls in classes}
    for dep in deps.values():
        for cls in dep.all_models or dep.models:
            by_name.setdefault(cls.__name__, cls)  # a dependency model re-exported in selectable
    node = ThemeNode(
        path=path,
        name=path.rsplit("/", 1)[-1],
        description=theme_spec.theme.description,
        models=[by_name[name] for name in theme_spec.selectable],
        children={},
        all_models=classes,
        source="spec",
        spec_hash=key[2],
        role=theme_spec.theme.role,
        enums=dict(builder.own_enums),
    )
    _CACHE[key] = node
    while len(_CACHE) > _CACHE_MAX_ENTRIES:
        _CACHE.popitem(last=False)
    return node


__all__ = ["build_theme_from_spec"]
