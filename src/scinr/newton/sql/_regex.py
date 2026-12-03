"""
sql/_regex.py — Bounded full match of Cypher ``=~`` for SQLite (``newton_regex_full``).

SQLite has no regular expressions: the translator registers a Python function. Python's
``re`` backtracks, and a pattern such as ``(a|aa)+`` against ``"a" * 40 + "!"`` takes
exponential time **holding the GIL**: ``aiosqlite`` runs the function in its own thread, but
the event loop (every other coroutine of the process) stalls until it ends, and nothing can
interrupt it (neither SQLite's progress handler nor a timeout of the caller).

:func:`full_match` keeps the semantics of ``re.fullmatch`` and bounds the time:

1. The pattern is at most :data:`MAX_PATTERN_LENGTH` characters.
2. ``re`` runs only when the **worst case** of the pattern for the length of the value is
   within :data:`BACKTRACKING_BUDGET` (:func:`_cost`: an upper bound of the backtracking
   choices: a repetition of a fixed body stops at ``k + 1`` places, one of a body with
   choices multiplies them per iteration, an alternation adds its branches, a sequence
   multiplies its items). Then ``re`` holds the GIL for a short, bounded time.
3. Otherwise an automaton (Thompson's construction, simulated in Python: linear in the
   value, never backtracks) answers the same question. Its character tests and anchors are
   ``re`` itself, compiled for one atom each (``re._compiler`` on a parsed atom), so classes,
   case folding, ``\\b``, ``$``... behave exactly as in ``re``. Python code releases the GIL
   regularly, it checks the *deadline* of the caller, and its work is bounded by
   :data:`AUTOMATON_BUDGET`.
4. A pattern the automaton cannot express (backreferences, lookaround, atomic groups,
   possessive repetitions, conditionals) whose worst case exceeds the budget is refused
   (:class:`RegexTooCostly`), as is one whose automaton would be too large.

:func:`search` is the same machinery for ``re.search`` with Python's own syntax and flags:
the SQLite ``REGEXP`` operator (``regexp()``, used by ``execute_raw`` and the navigation).
A search tries every start position, so the worst case of ``re`` is multiplied by the length
of the value, and the automaton starts a new thread at every position. It has no limit on
the length of the pattern (only its cost counts), so that every pattern that ran before still
runs with the same result unless its worst case is unbounded.

The Java flavour of Cypher is translated first, as before (WP12): ``(?<name>...)`` is
``(?P<name>...)``, ``\\w``, ``\\d``, ``\\s`` and ``(?i)`` are ASCII (``re.ASCII``) unless a
leading ``(?u)`` / ``(?U)`` asks for Unicode.

Only the standard library is used (``re._parser`` / ``re._compiler`` are the modules behind
``re``; Python >= 3.11).
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from re import _compiler as _sre_compiler  # type: ignore[attr-defined]
from re import _constants as _c  # type: ignore[attr-defined]
from re import _parser as _sre_parser  # type: ignore[attr-defined]
from typing import Any

__all__ = [
    "AUTOMATON_BUDGET",
    "BACKTRACKING_BUDGET",
    "MAX_PATTERN_LENGTH",
    "RegexTimeout",
    "RegexTooCostly",
    "full_match",
    "search",
]

#: Longest pattern accepted, in characters.
MAX_PATTERN_LENGTH = 1_000

#: Largest worst case (:func:`_cost` times the size of the pattern) for which ``re`` runs.
#: Measured: a pattern at the budget runs in well under 100 ms in the worst case.
BACKTRACKING_BUDGET = 2_000_000

#: Largest work of the automaton: characters of the value times states of the automaton.
AUTOMATON_BUDGET = 50_000_000

#: Largest automaton (states), e.g. ``(...){1,500}`` copies its body 500 times.
AUTOMATON_MAX_STATES = 20_000

#: How often (characters) the automaton looks at the deadline.
_DEADLINE_EVERY = 512

#: Lazy-DFA cache entries kept per pattern before the cache is emptied.
_DFA_CACHE_LIMIT = 20_000


class RegexTooCostly(Exception):
    """The pattern cannot be matched against the value within the budgets."""


class RegexTimeout(Exception):
    """The deadline of the caller passed while matching."""


# --------------------------------------------------------------------------------------------
# Java flavour
# --------------------------------------------------------------------------------------------

_JAVA_NAMED_GROUP = re.compile(r"\(\?<([A-Za-z][A-Za-z0-9]*)>")
_LEADING_FLAGS = re.compile(r"\(\?([a-zA-Z]+)\)")


def _python_pattern(pattern: str) -> tuple[str, int]:
    """The ``re`` pattern and flags of a Cypher (Java) pattern."""
    pattern = _JAVA_NAMED_GROUP.sub(r"(?P<\1>", pattern)
    flags = re.ASCII
    leading = _LEADING_FLAGS.match(pattern)
    if leading and {"u", "U"} & set(leading.group(1)):
        letters = leading.group(1).replace("u", "").replace("U", "")
        pattern = (f"(?{letters})" if letters else "") + pattern[leading.end() :]
        flags = 0
    return pattern, flags


# --------------------------------------------------------------------------------------------
# Worst case of the backtracking
# --------------------------------------------------------------------------------------------

_INF = math.inf
_SINGLE = frozenset({_c.LITERAL, _c.NOT_LITERAL, _c.ANY, _c.IN, _c.AT, _c.CATEGORY})
_REPEATS = frozenset({_c.MAX_REPEAT, _c.MIN_REPEAT, _c.POSSESSIVE_REPEAT})


def _power(base: float, exponent: float) -> float:
    if base <= 1:
        return 1.0
    if exponent * math.log(base) > 700:
        return _INF
    return base**exponent


def _cost(items: Any, n: int) -> float:
    """Upper bound of the choices the backtracking of *items* can make on a value of *n*
    characters (a sequence multiplies, an alternation adds, a repetition stops at ``k + 1``
    places or multiplies the choices of its body per iteration)."""
    total = 1.0
    for op, av in items:
        if op in _SINGLE:
            factor = 1.0
        elif op is _c.SUBPATTERN:
            factor = _cost(av[3], n)
        elif op is _c.ATOMIC_GROUP:
            factor = _cost(av, n)
        elif op is _c.BRANCH:
            factor = sum(_cost(branch, n) for branch in av[1])
        elif op in _REPEATS:
            _, high, body = av
            times = min(high, n + 1) if high is not _c.MAXREPEAT else n + 1
            inner = _cost(body, n)
            factor = times + 1.0 if inner <= 1 else _power(inner, times + 1)
        elif op is _c.GROUPREF:
            factor = n + 1.0
        elif op is _c.GROUPREF_EXISTS:
            _, yes, no = av
            factor = _cost(yes, n) + (_cost(no, n) if no is not None else 1.0)
        elif op in (_c.ASSERT, _c.ASSERT_NOT):
            factor = _cost(av[1], n)
        else:  # an operator this module does not know: never trusted to ``re``
            return _INF
        total *= factor
        if total == _INF:
            return _INF
    return total


def _size(items: Any) -> int:
    """Number of operators of the parsed pattern (the cost of one backtracking step)."""
    count = 0
    stack = [items]
    while stack:
        for op, av in stack.pop():
            count += 1
            if op is _c.SUBPATTERN:
                stack.append(av[3])
            elif op is _c.ATOMIC_GROUP:
                stack.append(av)
            elif op is _c.BRANCH:
                stack.extend(av[1])
            elif op in _REPEATS:
                stack.append(av[2])
            elif op is _c.GROUPREF_EXISTS:
                stack.extend(x for x in av[1:] if x is not None)
            elif op in (_c.ASSERT, _c.ASSERT_NOT):
                stack.append(av[1])
    return count


def _backtracking_limit(parsed: Any) -> int:
    """The longest value whose worst case is within :data:`BACKTRACKING_BUDGET` (``-1``:
    none; the cost grows with the length of the value)."""
    size = max(_size(parsed), 1)

    def within(n: int) -> bool:
        return _cost(parsed, n) * size <= BACKTRACKING_BUDGET

    return _largest(within)


# --------------------------------------------------------------------------------------------
# Automaton
# --------------------------------------------------------------------------------------------


class _Unsupported(Exception):
    pass


@dataclass(eq=False)
class _State:
    #: ``"char"`` (consumes one character), ``"assert"`` (zero width), ``"split"``, ``"match"``.
    kind: str
    test: Any = None  # a compiled ``re`` pattern of one atom
    targets: list[_State] = field(default_factory=list)
    index: int = 0


class _Automaton:
    """Thompson's automaton of a parsed pattern, simulated without backtracking."""

    def __init__(self, parsed: Any, flags: int) -> None:
        self.states: list[_State] = []
        self.has_asserts = False
        self._char_cache: dict[tuple[int, str], bool] = {}
        self._dfa: dict[tuple[frozenset[int], str], frozenset[int]] = {}
        match = self._new("match")
        self.final = match.index
        self.start = self._sequence(list(parsed), flags, match).index

    # -- construction ------------------------------------------------------------------------

    def _new(self, kind: str, test: Any = None, targets: list[_State] | None = None) -> _State:
        if len(self.states) >= AUTOMATON_MAX_STATES:
            raise _Unsupported("too many states")
        state = _State(kind, test, targets if targets is not None else [], len(self.states))
        self.states.append(state)
        return state

    @staticmethod
    def _atom(item: Any, flags: int) -> Any:
        state = _sre_parser.State()
        state.flags = flags
        return _sre_compiler.compile(_sre_parser.SubPattern(state, [item]), flags)

    def _sequence(self, items: list[Any], flags: int, after: _State) -> _State:
        state = after
        for item in reversed(items):
            state = self._item(item, flags, state)
        return state

    def _item(self, item: Any, flags: int, after: _State) -> _State:
        op, av = item
        if op in (_c.LITERAL, _c.NOT_LITERAL, _c.ANY, _c.IN, _c.CATEGORY):
            return self._new("char", self._atom(item, flags), [after])
        if op is _c.AT:
            self.has_asserts = True
            return self._new("assert", self._atom(item, flags), [after])
        if op is _c.SUBPATTERN:
            _, add, remove, body = av
            return self._sequence(list(body), (flags | add) & ~remove, after)
        if op is _c.BRANCH:
            starts = [self._sequence(list(branch), flags, after) for branch in av[1]]
            return self._new("split", targets=starts)
        if op in (_c.MAX_REPEAT, _c.MIN_REPEAT):  # greedy or lazy: the same set of matches
            low, high, body = av
            body = list(body)
            if high is _c.MAXREPEAT:
                loop = self._new("split")
                loop.targets = [self._sequence(body, flags, loop), after]
                state = loop
            else:
                state = after
                for _ in range(high - low):
                    state = self._new("split", targets=[self._sequence(body, flags, state), after])
            for _ in range(low):
                state = self._sequence(body, flags, state)
            return state
        raise _Unsupported(str(op))  # backreference, lookaround, atomic, possessive...

    # -- simulation --------------------------------------------------------------------------

    def _closure(self, indexes: set[int], value: str, position: int) -> frozenset[int]:
        """The states reachable from *indexes* without consuming a character at
        *position*: ``char`` and ``match`` states only."""
        found: set[int] = set()
        seen: set[int] = set()
        stack = list(indexes)
        while stack:
            index = stack.pop()
            if index in seen:
                continue
            seen.add(index)
            state = self.states[index]
            if state.kind == "split":
                stack.extend(t.index for t in state.targets)
            elif state.kind == "assert":
                if state.test.match(value, position) is not None:
                    stack.append(state.targets[0].index)
            else:
                found.add(index)
        return frozenset(found)

    def _accepts(self, index: int, character: str) -> bool:
        key = (index, character)
        hit = self._char_cache.get(key)
        if hit is None:
            hit = self.states[index].test.match(character) is not None
            if len(self._char_cache) > _DFA_CACHE_LIMIT:
                self._char_cache.clear()
            self._char_cache[key] = hit
        return hit

    def _step(self, current: frozenset[int], value: str, position: int) -> frozenset[int]:
        character = value[position]
        if not self.has_asserts:  # context free: a lazy DFA
            cached = self._dfa.get((current, character))
            if cached is not None:
                return cached
        following = {
            self.states[i].targets[0].index
            for i in current
            if self.states[i].kind == "char" and self._accepts(i, character)
        }
        result = self._closure(following, value, position + 1) if following else frozenset()
        if not self.has_asserts:
            if len(self._dfa) > _DFA_CACHE_LIMIT:
                self._dfa.clear()
            self._dfa[(current, character)] = result
        return result

    def _check_budget(self, value: str) -> None:
        if len(value) * len(self.states) > AUTOMATON_BUDGET:
            raise RegexTooCostly(
                f"The regular expression has {len(self.states)} states; with a value of "
                f"{len(value)} characters it exceeds the matching budget."
            )

    @staticmethod
    def _check_deadline(position: int, deadline: float | None) -> None:
        if deadline is not None and position % _DEADLINE_EVERY == 0 and time.monotonic() > deadline:
            raise RegexTimeout("the deadline passed while matching a regular expression")

    def full_match(self, value: str, deadline: float | None = None) -> bool:
        """Whether the whole of *value* matches (``re.fullmatch``)."""
        self._check_budget(value)
        current = self._closure({self.start}, value, 0)
        for position in range(len(value)):
            self._check_deadline(position, deadline)
            current = self._step(current, value, position)
            if not current:
                return False
        return self.final in current

    def search(self, value: str, deadline: float | None = None) -> bool:
        """Whether some part of *value* matches (``re.search``): a new thread of the
        automaton starts at every position; a match ends wherever the final state is
        reached."""
        self._check_budget(value)
        start = self._closure({self.start}, value, 0)
        current = start
        for position in range(len(value)):
            if self.final in current:
                return True
            self._check_deadline(position, deadline)
            current = self._step(current, value, position)
            if self.has_asserts:  # the closure of the start depends on the position
                start = self._closure({self.start}, value, position + 1)
            current = current | start
        return self.final in current


def _automaton(pattern: str, flags: int) -> _Automaton | None:
    """The automaton of a ``re`` *pattern* (``None`` when it cannot have one)."""
    try:
        parsed = _sre_parser.parse(pattern, flags)
        return _Automaton(parsed, parsed.state.flags)  # with the leading (?i), (?s)...
    except _Unsupported:
        return None


# --------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------


@dataclass(eq=False)
class _Analysis:
    compiled: re.Pattern[str]
    flags: int
    #: Longest value ``re`` may match (its worst case within the budget).
    limit: int
    _automaton: _Automaton | None = None
    _built: bool = False

    def automaton(self) -> _Automaton | None:
        if not self._built:
            self._automaton = _automaton(self.compiled.pattern, self.flags)
            self._built = True
        return self._automaton


@lru_cache(maxsize=256)
def _analyse(pattern: str) -> _Analysis:
    python, flags = _python_pattern(pattern)
    compiled = re.compile(python, flags)  # re.error: an invalid pattern, as before
    parsed = _sre_parser.parse(python, flags)
    return _Analysis(compiled, flags, _backtracking_limit(parsed))


def _backtracking_match(compiled: re.Pattern[str], value: str) -> bool:
    return compiled.fullmatch(value) is not None


@lru_cache(maxsize=256)
def _analyse_search(pattern: str) -> _Analysis:
    compiled = re.compile(pattern)  # re.error: an invalid pattern, as before
    parsed = _sre_parser.parse(pattern)
    size = max(_size(parsed), 1)

    def within(n: int) -> bool:  # one backtracking match per start position
        return _cost(parsed, n) * size * (n + 1) <= BACKTRACKING_BUDGET

    return _Analysis(compiled, 0, _largest(within))


def _largest(within: Any) -> int:
    """The largest ``n`` with ``within(n)`` (monotone; ``-1``: none)."""
    if not within(0):
        return -1
    low, high = 0, 1
    while within(high):
        low, high = high, high * 2
        if high > 1 << 40:
            return 1 << 40
    while high - low > 1:
        middle = (low + high) // 2
        if within(middle):
            low = middle
        else:
            high = middle
    return low


def search(pattern: str, value: str, deadline: float | None = None) -> bool:
    """``re.search(pattern, value) is not None`` (Python syntax and flags), bounded.

    Args:
        pattern: A Python regular expression.
        value: The text.
        deadline: ``time.monotonic()`` after which matching stops; ``None``: none.

    Raises:
        re.error: The pattern is invalid.
        RegexTooCostly: Matching it against *value* cannot be bounded (backreferences,
            lookaround, atomic groups or possessive repetitions with a high worst case, or
            an automaton too large for the value).
        RegexTimeout: *deadline* passed.
    """
    analysis = _analyse_search(pattern)
    if len(value) <= analysis.limit:
        return analysis.compiled.search(value) is not None
    automaton = analysis.automaton()
    if automaton is None:
        raise RegexTooCostly(
            "The regular expression uses backreferences, lookaround, atomic groups or "
            "possessive repetitions and its worst case for a value of "
            f"{len(value)} characters is too costly to evaluate safely."
        )
    return automaton.search(value, deadline)


def full_match(pattern: str, value: str, deadline: float | None = None) -> bool:
    """Cypher ``=~``: whether the whole of *value* matches the (Java) *pattern*.

    Args:
        pattern: The Cypher regular expression.
        value: The text.
        deadline: ``time.monotonic()`` after which matching stops; ``None``: none.

    Raises:
        re.error: The pattern is invalid.
        RegexTooCostly: The pattern is too long, or matching it against *value* cannot be
            bounded (see the module docstring).
        RegexTimeout: *deadline* passed.
    """
    if len(pattern) > MAX_PATTERN_LENGTH:
        raise RegexTooCostly(
            f"The regular expression has {len(pattern)} characters; the limit is "
            f"{MAX_PATTERN_LENGTH}."
        )
    analysis = _analyse(pattern)
    if len(value) <= analysis.limit:
        return _backtracking_match(analysis.compiled, value)
    automaton = analysis.automaton()
    if automaton is None:
        raise RegexTooCostly(
            "The regular expression uses backreferences, lookaround, atomic groups or "
            "possessive repetitions and its worst case for a value of "
            f"{len(value)} characters is too costly to evaluate safely."
        )
    return automaton.full_match(value, deadline)
