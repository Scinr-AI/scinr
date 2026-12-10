"""Introspection of what a model class declares itself (not what it inherits). Used by the translators."""

import dataclasses
import inspect
from typing import Any

from scinr.newton.spec.post import POST_MODEL_VALIDATOR_NAME, POST_RECORD_VALIDATOR_NAME


def own_annotation_names(cls: type) -> list[str]:
    """Names annotated in the body of *cls* itself, in declaration order."""
    try:
        return list(inspect.get_annotations(cls))
    except NameError:
        # Python 3.14: an annotation names a class that is not defined yet.
        import annotationlib

        return list(inspect.get_annotations(cls, format=annotationlib.Format.FORWARDREF))


def own_class_vars(cls: type) -> dict[str, Any]:
    """The ``ClassVar`` values declared in *cls* itself."""
    names = getattr(cls, "__class_vars__", set())
    return {name: value for name, value in vars(cls).items() if name in names}


def own_members(cls: type) -> dict[str, Any]:
    """
    Methods and validators declared in *cls* itself, by name, with their underlying function.

    Dunder names are skipped. The model validator that the construction adds for
    ``clear_if_empty`` (``scinr_post_after``) is included: callers decide what to do with it.
    """
    members: dict[str, Any] = {}
    for name, value in vars(cls).items():
        if name.startswith("__") and name.endswith("__"):
            continue
        raw = value.__func__ if isinstance(value, classmethod | staticmethod) else value
        if inspect.isfunction(raw) or isinstance(raw, property):
            members[name] = raw
    decorators = getattr(cls, "__pydantic_decorators__", None)
    if decorators is not None:
        prefix = f"{cls.__module__}.{cls.__qualname__}:"
        for item in dataclasses.fields(decorators):
            for name, decorator in getattr(decorators, item.name).items():
                # pydantic rebinds an inherited validator to the subclass (same ``cls_ref``
                # prefix), so the name must also be defined in the class body itself.
                if name in vars(cls) and str(getattr(decorator, "cls_ref", "")).startswith(prefix):
                    members.setdefault(name, getattr(decorator, "func", None))
    return members


def is_post_record_validator(name: str, member: Any) -> bool:
    """True for the validator that :func:`post_record_validator` adds to a class."""
    return name == POST_RECORD_VALIDATOR_NAME and hasattr(member, "__scinr_post_record__")


def is_post_model_validator(name: str, member: Any) -> bool:
    """True for the validator that :func:`post_model_validator` adds to a class."""
    return name == POST_MODEL_VALIDATOR_NAME and getattr(member, "__scinr_post_model__", False)
