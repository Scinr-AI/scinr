"""
cypher/cache.py — LRU cache of translated queries (00-maestro 3.1, WP10).

The SQL of a translation depends on the query text, the engine and the *types* of the
parameters, never on their values (D21); whether a query is accepted also depends on the
configurable limits (``limits.current_limits``). So the key is
``(dialect.name, limits, query, signature)`` and a hit is served with :meth:`CompiledQuery.bind`: the same statement with the values of
the new call (which also checks them: reserved ``$`` keys, negative ``SKIP``/``LIMIT``).

The signature is the sorted tuple ``(name, type)`` where *type* is the name of the Python
type (``bool`` before ``int``), ``("list", <sorted distinct element types>)`` for a list or
tuple and ``"dict"`` for a map; ``None`` is ``"NoneType"``.

This module imports neither SQLAlchemy nor the driver.
"""

from __future__ import annotations

import dataclasses
from collections import OrderedDict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..sql.dialect import Dialect
    from .compile import CompiledQuery
    from .limits import CypherLimits

__all__ = ["CACHE_SIZE", "cached_translate", "clear_cache", "parameter_signature"]

#: How many translations the cache keeps.
CACHE_SIZE = 512

Signature = tuple[tuple[str, Any], ...]

_cache: OrderedDict[tuple[str, CypherLimits, str, Signature], CompiledQuery] = OrderedDict()


def _type_of(value: Any) -> Any:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, list | tuple):
        return ("list", tuple(sorted({_type_of(item) for item in value}, key=repr)))
    if isinstance(value, dict):
        return "dict"
    return type(value).__name__


def _check_depth(params: Mapping[str, Any] | None) -> None:
    """Reject a parameter whose lists and maps nest deeper than ``MAX_PARAMETER_DEPTH``
    (iteratively: the signature and the drivers recurse into the values).

    Raises:
        CypherUnsupportedError: ``reason="limits"``.
    """
    from ..exceptions import CypherUnsupportedError
    from .limits import MAX_PARAMETER_DEPTH

    for name, value in (params or {}).items():
        stack = [(value, 1)]
        while stack:
            item, depth = stack.pop()
            if isinstance(item, list | tuple | dict):
                if depth > MAX_PARAMETER_DEPTH:
                    raise CypherUnsupportedError(
                        f"Parameter ${name} nests lists or maps deeper than "
                        f"{MAX_PARAMETER_DEPTH} levels.",
                        reason="limits",
                    )
                inner = item.values() if isinstance(item, dict) else item
                stack.extend((x, depth + 1) for x in inner)


def parameter_signature(params: Mapping[str, Any] | None) -> Signature:
    """The types of *params*, sorted by name: what the translation may depend on (D21).

    Raises:
        CypherUnsupportedError: ``reason="limits"`` for a value nested too deeply.
    """
    _check_depth(params)
    return tuple(sorted(((name, _type_of(value)) for name, value in (params or {}).items())))


def cached_translate(
    query: str, params: Mapping[str, Any] | None, *, dialect: Dialect
) -> CompiledQuery:
    """``translate`` through the cache: a hit rebinds the new values (``CompiledQuery.bind``).

    A translation that raises is not cached.
    """
    from . import translate
    from .limits import current_limits

    key = (dialect.name, current_limits(), query, parameter_signature(params))
    hit = _cache.get(key)
    if hit is not None:
        _cache.move_to_end(key)
        return hit.bind(params)
    compiled = translate(query, params, dialect=dialect)
    # Keep the translation, not the values of this call (they can be large).
    _cache[key] = dataclasses.replace(compiled, params={})
    if len(_cache) > CACHE_SIZE:
        _cache.popitem(last=False)
    return compiled


def clear_cache() -> None:
    """Empty the cache (tests)."""
    _cache.clear()
