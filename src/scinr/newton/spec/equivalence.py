"""Equivalence of two model classes: same schema, same graph keys, same behaviour declarations."""

from typing import Any

from pydantic import BaseModel

from scinr.newton.spec._classes import own_class_vars, own_members
from scinr.newton.spec.bases import find_model_base_by_class
from scinr.newton.spec.post import post_steps_of

_MISSING = object()
_EMPTY_DEFAULTS = ([], {})


def _is_empty_default(value: Any) -> bool:
    return any(type(value) is type(empty) and value == empty for empty in _EMPTY_DEFAULTS)


def _schema_differences(a: Any, b: Any, path: str, out: list[str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b), key=str):
            left, right = a.get(key, _MISSING), b.get(key, _MISSING)
            if key == "default" and (left is _MISSING or right is _MISSING):
                # default_factory=list in one class, default=[] in the other: same behaviour.
                present = right if left is _MISSING else left
                if _is_empty_default(present):
                    continue
            where = f"{path}.{key}" if path else str(key)
            if left is _MISSING or right is _MISSING:
                side = "only in the second class" if left is _MISSING else "only in the first class"
                out.append(f"JSON schema: {where} exists {side}")
            else:
                _schema_differences(left, right, where, out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for index, (left, right) in enumerate(zip(a, b, strict=True)):
            _schema_differences(left, right, f"{path}[{index}]", out)
    elif a != b or type(a) is not type(b):
        out.append(f"JSON schema: {path} differs ({a!r} != {b!r})")


def _profile_name(cls: type) -> str | None:
    for parent in cls.__mro__[1:]:
        info = find_model_base_by_class(parent)
        if info is not None:
            return info.name
    return None


def _member_names(cls: type) -> set[str]:
    return set(own_members(cls))


def compare_model_classes(a: type[BaseModel], b: type[BaseModel]) -> list[str]:
    """
    Compare two model classes.

    Checks the JSON schema (a ``default_factory=list`` and a ``default=[]`` count as equal), the
    ``json_schema_extra`` of every field, the ``ClassVar`` values, the docstring, the registered
    base profile, the methods and validators each class declares, and the normalization steps
    (``post``) of every field.

    Returns:
        The differences, in English. An empty list means the classes are equivalent.
    """
    differences: list[str] = []
    _schema_differences(a.model_json_schema(), b.model_json_schema(), "", differences)

    for name in sorted(set(a.model_fields) & set(b.model_fields)):
        extra_a = a.model_fields[name].json_schema_extra
        extra_b = b.model_fields[name].json_schema_extra
        if extra_a != extra_b:
            differences.append(
                f"field {name}: json_schema_extra differs ({extra_a!r} != {extra_b!r})"
            )

    vars_a, vars_b = own_class_vars(a), own_class_vars(b)
    if vars_a != vars_b:
        differences.append(f"ClassVar values differ ({vars_a!r} != {vars_b!r})")

    if a.__doc__ != b.__doc__:
        differences.append(f"docstring differs ({a.__doc__!r} != {b.__doc__!r})")

    profile_a, profile_b = _profile_name(a), _profile_name(b)
    if profile_a != profile_b:
        differences.append(f"base profile differs ({profile_a!r} != {profile_b!r})")

    members_a, members_b = _member_names(a), _member_names(b)
    if members_a != members_b:
        differences.append(
            f"methods or validators differ ({sorted(members_a)!r} != {sorted(members_b)!r})"
        )

    for name in sorted(set(a.model_fields) | set(b.model_fields)):
        steps_a = post_steps_of(a.model_fields[name]) if name in a.model_fields else None
        steps_b = post_steps_of(b.model_fields[name]) if name in b.model_fields else None
        if (steps_a or []) != (steps_b or []):
            differences.append(f"field {name}: post steps differ ({steps_a!r} != {steps_b!r})")
    return differences
