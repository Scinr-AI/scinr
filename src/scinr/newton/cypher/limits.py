"""Size limits of a Cypher query, checked before parsing (00-maestro 5.4).

The other limits of 5.4 (generated ``UNION ALL`` branches, enumeration depth, SQL parameters,
``SHORTEST`` end pairs) belong to the compiler and the runner.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..exceptions import ConfigurationError, CypherUnsupportedError

#: Maximum length of the query text, in characters.
MAX_QUERY_LENGTH = 20_000

#: Maximum nesting depth of ``()``, ``[]`` and ``{}``.
MAX_NESTING_DEPTH = 100

#: Default of the ``UNION ALL`` branches the compiler may generate for one statement: one per
#: candidate label of each ``any_node``, 2 per ``edges_both`` and 2 per ``edge_union`` (checked
#: by the compiler, ``compile/scope.py`` ``Context.add_branches``). Configurable
#: (``cypher_max_union_branches`` / ``CYPHER_MAX_UNION_BRANCHES``) up to
#: :data:`CEILING_UNION_BRANCHES`.
DEFAULT_MAX_UNION_BRANCHES = 96

#: Absolute ceiling of the configurable branch limit: a misconfiguration cannot lift the
#: protection (the planner of Postgres takes seconds on thousands of branches and a hung
#: planner cannot be cancelled).
CEILING_UNION_BRANCHES = 256

#: Default of the longest quantified path the enumeration CTE may follow (one row per path,
#: 00-maestro 4.5, D14): a larger or unbounded upper limit is rejected unless the reach CTE
#: applies. Configurable (``cypher_max_enumeration_hops`` / ``CYPHER_MAX_ENUMERATION_HOPS``)
#: up to :data:`CEILING_ENUMERATION_HOPS`.
DEFAULT_MAX_ENUMERATION_HOPS = 12

#: Longest path the enumeration CTE may follow over tree types only (``catalog.TREE_TYPES``,
#: directed): an explicit upper limit above it is rejected; an unbounded one stops there (it is
#: ``UNBOUNDED_HOPS`` of ``navigation/sql/_walk.py``, the stand-in for ``*1..`` of every
#: walk). Over an undirected pattern the tree types get the general, configurable limit
#: (``cypher_max_enumeration_hops``): see ``compile/paths.py`` ``quantified_ends`` (WP11).
MAX_TREE_ENUMERATION_HOPS = 64

#: Absolute ceiling of the configurable enumeration depth: the general enumeration never goes
#: deeper than the one over tree types, which has one trail per reached node.
CEILING_ENUMERATION_HOPS = MAX_TREE_ENUMERATION_HOPS

#: Default of the end pairs a ``SHORTEST`` pattern may search (``compile/paths.py``
#: ``ShortestPlan.find_paths``): one breadth-first search runs per pair, so the cost grows with
#: ``|A| x |B|``. The pairs are streamed and at most this many (+1) are read. Configurable
#: (``cypher_max_shortest_pairs`` / ``CYPHER_MAX_SHORTEST_PAIRS``) up to
#: :data:`CEILING_SHORTEST_PAIRS`.
DEFAULT_MAX_SHORTEST_PAIRS = 1_000

#: Default deadline in seconds of an ``execute_cypher`` call on the SQL backends that passes no
#: ``timeout_seconds`` (``cypher_default_timeout_seconds`` / ``CYPHER_DEFAULT_TIMEOUT_SECONDS``;
#: ``0``: none). The whole call (``cypher/run.py`` ``run_compiled``) runs under it.
DEFAULT_CYPHER_TIMEOUT_SECONDS = 60.0

#: Absolute ceiling of the configurable pair limit (memory of the pairs read and of the paths
#: found stays bounded whatever the configuration).
CEILING_SHORTEST_PAIRS = 100_000

#: Deepest nesting of lists and maps in a parameter value (``cache.parameter_signature``): the
#: signature of the translation cache and the JSON encoders of the drivers recurse into the
#: values, so a deeper one would end in a ``RecursionError``.
MAX_PARAMETER_DEPTH = 200

#: IR nodes the binder may add by repeating an expression. ``CASE x WHEN > 1 ... WHEN < 0 ...``
#: becomes ``CASE WHEN x > 1 ... WHEN x < 0 ...``: one more reference to ``x`` per extra
#: condition, and nested in the subject of another such ``CASE`` the copies multiply (3 per
#: level: 12 levels took 8.5 s to translate). Counted as the expanded tree size of every
#: extra reference, over the whole query (WP11).
MAX_REPEATED_NODES = 50_000


@dataclass(frozen=True)
class CypherLimits:
    """The configurable limits of one translation (``ScinrConfig.cypher_max_*``).

    They only decide whether a query is accepted: they never change the SQL of an accepted
    one. They are part of the key of the translation cache (``cache.py``).
    ``max_shortest_pairs`` is checked when the query runs (``cypher/run.py``).
    """

    max_enumeration_hops: int = DEFAULT_MAX_ENUMERATION_HOPS
    max_union_branches: int = DEFAULT_MAX_UNION_BRANCHES
    max_shortest_pairs: int = DEFAULT_MAX_SHORTEST_PAIRS

    def __post_init__(self) -> None:
        if not 1 <= self.max_enumeration_hops <= CEILING_ENUMERATION_HOPS:
            raise ConfigurationError(
                f"cypher_max_enumeration_hops must be between 1 and {CEILING_ENUMERATION_HOPS}. "
                f"Received: {self.max_enumeration_hops!r}."
            )
        if not 1 <= self.max_union_branches <= CEILING_UNION_BRANCHES:
            raise ConfigurationError(
                f"cypher_max_union_branches must be between 1 and {CEILING_UNION_BRANCHES}. "
                f"Received: {self.max_union_branches!r}."
            )
        if not 1 <= self.max_shortest_pairs <= CEILING_SHORTEST_PAIRS:
            raise ConfigurationError(
                f"cypher_max_shortest_pairs must be between 1 and {CEILING_SHORTEST_PAIRS}. "
                f"Received: {self.max_shortest_pairs!r}."
            )


def current_limits() -> CypherLimits:
    """
    The limits of the active configuration (``get_config()``, so ``use_config`` counts).

    Without a configuration the defaults apply (the translator works without one). A value
    outside ``1..ceiling`` (a ``ScinrConfig`` built by hand: ``configure`` validates it) is
    clamped to the ceiling, never trusted.
    """
    from ..config import get_config

    try:
        cfg = get_config()
    except ConfigurationError:
        return CypherLimits()
    return CypherLimits(
        max_enumeration_hops=min(max(cfg.cypher_max_enumeration_hops, 1), CEILING_ENUMERATION_HOPS),
        max_union_branches=min(max(cfg.cypher_max_union_branches, 1), CEILING_UNION_BRANCHES),
        max_shortest_pairs=min(max(cfg.cypher_max_shortest_pairs, 1), CEILING_SHORTEST_PAIRS),
    )


_OPENERS = "([{"
_CLOSERS = ")]}"
_QUOTES = "'\"`"


def _max_nesting(text: str) -> int:
    """
    Deepest nesting of ``()[]{}`` in ``text``.

    Brackets inside string literals, backtick names and comments do not count. The scan is a
    single pass and tolerates unbalanced or unterminated input (the parser reports those).
    """
    depth = deepest = 0
    quote: str | None = None
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if quote is not None:
            if ch == "\\" and quote != "`":
                i += 1
            elif ch == quote:
                quote = None
        elif ch in _QUOTES:
            quote = ch
        elif ch == "/" and text.startswith("//", i):
            end = text.find("\n", i)
            i = n if end == -1 else end
        elif ch == "/" and text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = n if end == -1 else end + 1
        elif ch in _OPENERS:
            depth += 1
            deepest = max(deepest, depth)
        elif ch in _CLOSERS and depth > 0:
            depth -= 1
        i += 1
    return deepest


def check_limits(text: str) -> None:
    """
    Reject a query that is too long or too deeply nested. Call it before parsing.

    Raises:
        CypherUnsupportedError: With ``reason="limits"``.
    """
    if len(text) > MAX_QUERY_LENGTH:
        raise CypherUnsupportedError(
            f"The Cypher query has {len(text)} characters; the limit is {MAX_QUERY_LENGTH}. "
            "Split it into smaller queries.",
            reason="limits",
        )
    if _max_nesting(text) > MAX_NESTING_DEPTH:
        raise CypherUnsupportedError(
            f"The Cypher query nests brackets deeper than {MAX_NESTING_DEPTH} levels. "
            "Flatten the expression (for example with WITH or UNWIND).",
            reason="limits",
        )


#: Maximum bound parameters of one statement, by engine (``Dialect.name``): SQLite 32,766
#: variables, Postgres 65,535 (the protocol's 16-bit count). Counted when the query runs: the
#: ``expanding`` lists weigh as many as they have elements (00-maestro 5.4).
MAX_SQL_PARAMETERS: dict[str, int] = {"sqlite": 32_766, "postgres": 65_535}
