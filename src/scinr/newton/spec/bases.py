"""
Registry of base profiles for the models of a theme specification.

A profile is a Python base class registered under a name (``plain``, ``strict``,
``ctd_extraction``...). The models of a specification inherit from the profile they name, so
logic that needs code (validators, injected fields) stays in Python and the specification
only refers to it. Packages can register profiles with :func:`register_model_base` or with
the ``scinr.newton.model_bases`` entry point (``name = "module:Class"``).
"""

import importlib.metadata
import logging
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from scinr.newton.exceptions import ConfigurationError
from scinr.newton.spec.types import TypeSyntaxError, parse_type

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "scinr.newton.model_bases"


@dataclass(frozen=True)
class ModelBaseInfo:
    """A registered base profile."""

    name: str
    description: str
    required_metadata: dict[str, str]  # metadata name -> type (grammar of spec/types.py)
    qualname: str  # "<module>:<Class>"


class StrictBase(BaseModel):
    """Forbids extra keys, strips whitespace and validates on assignment."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
        use_enum_values=True,
    )


_BASES: dict[str, tuple[type[BaseModel], ModelBaseInfo]] = {}
_entry_points_loaded = False


def _qualname(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def register_model_base(
    name: str,
    cls: type[BaseModel],
    *,
    description: str = "",
    required_metadata: dict[str, str] | None = None,
) -> None:
    """
    Register a base profile.

    Registering the same name again with the same class does nothing.

    Raises:
        ConfigurationError: The name is taken by another class, or a ``required_metadata``
            type does not fit the type grammar.
    """
    metadata = dict(required_metadata or {})
    for key, type_text in metadata.items():
        try:
            parse_type(type_text)
        except TypeSyntaxError as exc:
            raise ConfigurationError(
                f"Base profile {name!r}: invalid type for metadata {key!r}: {exc}"
            ) from exc
    existing = _BASES.get(name)
    if existing is not None:
        if existing[0] is cls:
            return
        raise ConfigurationError(
            f"Base profile {name!r} is already registered with {existing[1].qualname}"
        )
    info = ModelBaseInfo(name, description, metadata, _qualname(cls))
    _BASES[name] = (cls, info)


def _register_builtins() -> None:
    register_model_base("plain", BaseModel, description="No extra behaviour.")
    register_model_base(
        "strict",
        StrictBase,
        description="Forbids extra keys, strips whitespace and validates on assignment.",
    )


def _load_entry_points() -> None:
    global _entry_points_loaded
    if _entry_points_loaded:
        return
    _entry_points_loaded = True
    for ep in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
        try:
            cls = ep.load()
            doc = (cls.__doc__ or "").strip()
            description = doc.splitlines()[0].strip() if doc else ""
            register_model_base(
                ep.name,
                cls,
                description=description,
                required_metadata=getattr(cls, "__scinr_required_metadata__", None),
            )
        except Exception as exc:
            logger.warning("Ignoring base profile entry point %r: %s", ep.name, exc)


def get_model_base(name: str) -> type[BaseModel]:
    """
    The class of a base profile.

    Raises:
        ConfigurationError: The profile does not exist.
    """
    _load_entry_points()
    try:
        return _BASES[name][0]
    except KeyError:
        raise ConfigurationError(f"Unknown base profile {name!r}") from None


def list_model_bases() -> list[ModelBaseInfo]:
    """The registered base profiles, sorted by name."""
    _load_entry_points()
    return sorted((info for _, info in _BASES.values()), key=lambda i: i.name)


def find_model_base_by_class(cls: type) -> ModelBaseInfo | None:
    """The profile registered for exactly this class, if any."""
    _load_entry_points()
    for registered, info in _BASES.values():
        if registered is cls:
            return info
    return None


def _reset_model_bases_for_tests() -> None:
    """Leave only the built-in profiles and load the entry points again on next use."""
    global _entry_points_loaded
    _BASES.clear()
    _entry_points_loaded = False
    _register_builtins()


_register_builtins()
