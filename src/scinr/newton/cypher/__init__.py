"""Read-only Cypher to SQL translator for the SQL navigators.

The ANTLR parser lives in ``_generated`` (copied from graphApi, see ``NOTICE.md``).
Importing this package does not import ANTLR (``parser.parse`` does it lazily) nor
SQLAlchemy (:func:`translate` imports the compiler when called).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ..exceptions import CypherSyntaxError, CypherUnsupportedError

if TYPE_CHECKING:
    from ..sql.dialect import Dialect
    from .compile import CompiledQuery

__all__ = ["CypherSyntaxError", "CypherUnsupportedError", "check_parameters", "translate"]


def check_parameters(params: Mapping[str, Any] | None) -> None:
    """Reject parameter values with a map key that starts with ``$`` (WP9).

    The translation returns entities as JSON references whose only key is ``"$n"``, ``"$r"``
    or ``"$p"`` (00-maestro 4.6.1). Property keys can never be such a key (they are plain
    identifiers), but a parameter could: ``RETURN [n, $x]`` with ``x = {"$n": [...]}`` would
    come back as a reference to any node, which the hydration would read whatever the
    tenant. Such keys are reserved for the translator. Only the values are looked at, never
    to shape the SQL (D21).

    Raises:
        CypherUnsupportedError: ``reason="unsupported"``.
    """
    for name, value in (params or {}).items():
        stack = [value]
        while stack:
            item = stack.pop()
            if isinstance(item, Mapping):
                for key, inner in item.items():
                    if isinstance(key, str) and key.startswith("$"):
                        raise CypherUnsupportedError(
                            f"Parameter ${name} holds a map with the key {key!r}: map keys "
                            "that start with '$' are reserved for the results of the "
                            "translator.",
                            reason="unsupported",
                        )
                    stack.append(inner)
            elif isinstance(item, list | tuple):
                stack.extend(item)


def translate(query: str, params: Mapping[str, Any] | None, *, dialect: Dialect) -> CompiledQuery:
    """
    Translate a read-only Cypher query to one SQLAlchemy ``SELECT`` (00-maestro 3.2).

    ``check_limits`` -> ``parse`` -> ``validate`` -> ``bind`` -> ``compile``. Only the types
    of *params* shape the SQL (D21); the values are in ``CompiledQuery.params``.

    Args:
        query: The Cypher text (an optional ``"CYPHER 25 "`` prefix is accepted).
        params: The Cypher parameters (``$name`` -> value).
        dialect: The engine (``scinr.newton.sql.dialect.Dialect``) to compile for.

    Returns:
        The compiled query: statement (``Select``/``CompoundSelect``, never text), bound
        parameters, column names and how to hydrate each column.

    Raises:
        CypherSyntaxError: The query does not parse or Neo4j would reject it too.
        CypherUnsupportedError: A construct the translator rejects (``reason`` says why;
            ``"limits"`` for a query too long or too deeply nested), or a parameter value
            :func:`check_parameters` rejects.
    """
    from .binder import bind
    from .compile import STATEMENT_TYPES, compile_query
    from .limits import check_limits
    from .parser import parse
    from .validate import validate

    check_limits(query)
    check_parameters(params)
    try:
        tree = parse(query)
        validate(tree)
        plan = bind(tree)
        compiled = compile_query(plan, dialect, params)
    except RecursionError:
        raise CypherUnsupportedError(
            "The Cypher query nests expressions too deeply. "
            "Flatten it (for example with WITH or UNWIND).",
            reason="limits",
        ) from None
    if not isinstance(compiled.statement, STATEMENT_TYPES):
        raise CypherUnsupportedError(
            "The translation did not produce a read-only query.", reason="unsupported"
        )
    return compiled
