"""Validator: walks the parse tree and rejects what the translator does not support (5.2).

Read-only is enforced here as well as in the tenant guard of graphApi (D4, D5). The walk fails
closed: a context class that is not ``SUPPORTED`` or ``LEXICAL`` in
:data:`.inventory.CLASSIFICATION` (including a class missing from it) rejects the query.
Finer restrictions (5.2 and 4.5 of the plan: path modes, ``SHORTEST k``, function names) are
checked by the binder.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..exceptions import CypherUnsupportedError
from .inventory import CLASSIFICATION, WRITE_CLASSES, Kind

if TYPE_CHECKING:
    from antlr4 import ParserRuleContext

_CONTEXT_SUFFIX = "Context"
_PASSING = frozenset({Kind.SUPPORTED, Kind.LEXICAL})

_WRITE_HINT = (
    "Only read-only queries are supported (MATCH, OPTIONAL MATCH, WITH, UNWIND, RETURN, "
    "CALL { ... } subqueries)."
)

#: What each rejected class says to the caller, with a rewrite hint where one exists.
_MESSAGES: dict[str, str] = {
    "CallClause": (
        "CALL of procedures is not supported; express it as a MATCH query "
        "(CALL { ... } subqueries are supported)."
    ),
    "SearchClause": "SEARCH is not supported; filter with WHERE and string predicates instead.",
    "UseClause": "USE is not supported; send the query without it.",
    "LocalDefinition": "DEFINE of local procedures and functions is not supported; inline them.",
    "ShortestPathPattern": (
        "shortestPath()/allShortestPaths() are not supported; "
        "use the SHORTEST / ANY SHORTEST path pattern prefix."
    ),
    "ShortestPathExpression": (
        "shortestPath()/allShortestPaths() are not supported; "
        "use the SHORTEST / ANY SHORTEST path pattern prefix."
    ),
    "ShortestGroup": "SHORTEST k GROUPS is not supported; use SHORTEST k or ANY SHORTEST.",
    "GroupBy": "GROUP BY in RETURN/WITH is not supported; group with aggregate functions.",
    "VectorFunction": "vector functions are not supported.",
    "VectorDistanceFunction": "vector functions are not supported.",
    "VectorNormFunction": "vector functions are not supported.",
    "PropertyExistsPredicate": "property_exists() is not supported; use `x.key IS NOT NULL`.",
    "ForListClause": "FOR is not supported yet; use UNWIND list AS x.",
    "When": "conditional queries (WHEN ... THEN) are not supported yet; use UNION of the branches.",
    "DynamicLabel": "dynamic labels are not supported yet; use a fixed label.",
    "DynamicLabelType": "dynamic labels are not supported yet; use a fixed label.",
    "AnyPath": "ANY k path patterns are not supported yet; use ANY SHORTEST or SHORTEST 1.",
    "PathMode": "path modes (WALK, TRAIL, ACYCLIC) are not supported yet; omit the mode.",
    "MatchMode": "match modes are not supported yet; omit it (DIFFERENT RELATIONSHIPS is the default).",
    "NormalizeFunction": "NORMALIZE is not supported yet.",
    "NormalFormComparison": "IS NORMALIZED is not supported yet.",
    "InterpolatedStringLiteral": "interpolated strings are not supported yet; use +/toString().",
    "AllReduceExpression": "allReduce() is not supported yet; use reduce().",
}


def _class_name(node: Any) -> str:
    name = type(node).__name__
    return name[: -len(_CONTEXT_SUFFIX)] if name.endswith(_CONTEXT_SUFFIX) else name


def _is_rule_context(node: Any) -> bool:
    """True for parse tree rule nodes; terminal tokens carry no ``getRuleIndex``."""
    return hasattr(node, "getRuleIndex")


def _children(node: Any) -> list[Any]:
    return list(node.children) if getattr(node, "children", None) else []


def _error(name: str, reason: str) -> CypherUnsupportedError:
    if reason == "write":
        message = f"{name} is a write or administration construct. {_WRITE_HINT}"
    elif name in _MESSAGES:
        message = _MESSAGES[name]
    elif reason == "phase_b":
        message = f"{name} is not supported yet; rewrite the query without it."
    else:
        message = f"{name} is not supported; rewrite the query without it."
    return CypherUnsupportedError(message, reason=reason)


def _fine_check(node: ParserRuleContext, name: str) -> CypherUnsupportedError | None:
    """Checks that depend on the tokens of a class that is otherwise accepted or deferred."""
    if name == "Statements":
        statements = [c for c in _children(node) if _class_name(c) == "Statement"]
        if len(statements) > 1:
            return CypherUnsupportedError(
                "Only one statement per query is supported; remove the ';' separators "
                "and send each statement separately.",
                reason="unsupported",
            )
    elif name == "NextStatement":
        queries = [c for c in _children(node) if _class_name(c) == "RegularQuery"]
        if len(queries) > 1:
            return CypherUnsupportedError(
                "NEXT is not supported; send the statements separately or chain them with WITH.",
                reason="unsupported",
            )
    elif name == "MatchMode":
        first = _children(node)[0].getText().upper()
        if first == "REPEATABLE":
            return CypherUnsupportedError(
                "REPEATABLE ELEMENTS is not supported; "
                "the translator always applies DIFFERENT RELATIONSHIPS.",
                reason="unsupported",
            )
    return None


def validate(tree: ParserRuleContext) -> None:
    """
    Check that every rule of the parse tree is supported (read-only Cypher, Phase A).

    Writes and administration win over any other rejection: the first one found in a
    pre-order walk is raised at once; otherwise the first other rejection of the walk is
    raised at the end.

    Args:
        tree: The ``StatementsContext`` returned by :func:`.parser.parse`.

    Raises:
        CypherUnsupportedError: With ``reason`` ``"write"``, ``"unsupported"`` or ``"phase_b"``.
    """
    first_other: CypherUnsupportedError | None = None
    stack: list[Any] = [tree]
    while stack:
        node = stack.pop()
        if not _is_rule_context(node):
            continue
        name = _class_name(node)
        if name in WRITE_CLASSES:
            raise _error(name, "write")
        if first_other is None:
            first_other = _fine_check(node, name)
        if first_other is None:
            kind = CLASSIFICATION.get(name)
            if kind is None:
                first_other = CypherUnsupportedError(
                    f"Unclassified grammar rule {name}; the query is rejected.",
                    reason="unsupported",
                )
            elif kind not in _PASSING:
                first_other = _error(name, "phase_b" if kind is Kind.PHASE_B else "unsupported")
        stack.extend(reversed(_children(node)))
    if first_other is not None:
        raise first_other
