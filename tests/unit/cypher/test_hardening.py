"""
tests/unit/cypher/test_hardening.py -- hardening pass of the Cypher -> SQL translator after the
review of WP10-WP12 (plans/cypher-sql-translator, progreso.md "Pasada de endurecimiento"),
without a database:

* finding 4: a cache hit validates the parameter values like a miss (same errors);
* finding 5: a parameter nested too deeply is a ``limits`` error, not a ``RecursionError``;
* finding 6: the branches of a ``walk()`` (both directions, ``all_edges``) count towards
  ``cypher_max_union_branches``;
* finding 7: the Postgres ``=~`` checks the pattern on its own (an unbalanced one fails);
* finding 8: the stale comment of ``limits.py``;
* finding 1 (the pure part): the bounded full match of SQLite (``sql/_regex.py``) agrees with
  ``re.fullmatch`` and never runs ``re`` on a pattern/value pair it cannot bound.
"""

from __future__ import annotations

import random
import re
import time
from dataclasses import replace
from pathlib import Path

import pytest

from scinr.newton.config import build_config, use_config
from scinr.newton.cypher import cache as cypher_cache
from scinr.newton.cypher import translate
from scinr.newton.exceptions import CypherSyntaxError, CypherUnsupportedError
from scinr.newton.sql.dialect import PostgresDialect, SqliteDialect

LITE = SqliteDialect()
PG = PostgresDialect()


@pytest.fixture(autouse=True)
def _empty_cache():
    cypher_cache.clear_cache()
    yield
    cypher_cache.clear_cache()


def _error(call) -> tuple[type, str | None, str]:
    with pytest.raises((CypherSyntaxError, CypherUnsupportedError)) as info:
        call()
    return type(info.value), getattr(info.value, "reason", None), str(info.value)


# ── Finding 4: a hit validates like a miss ───────────────────────────────────


@pytest.mark.parametrize("dialect", [LITE, PG], ids=["sqlite", "postgres"])
@pytest.mark.parametrize(
    "good, bad",
    [
        ({"x": 1}, {"x": 2**64}),
        ({"x": 1}, {"x": -(2**63) - 1}),
        ({"x": {"a": 1}}, {"x": {1: "a"}}),
    ],
)
def test_a_cache_hit_rejects_what_a_miss_rejects(dialect, good, bad) -> None:
    query = "RETURN $x AS x"
    miss = _error(lambda: cypher_cache.cached_translate(query, bad, dialect=dialect))
    cypher_cache.clear_cache()
    cypher_cache.cached_translate(query, good, dialect=dialect)
    hit = _error(lambda: cypher_cache.cached_translate(query, bad, dialect=dialect))
    assert hit == miss


# ── Finding 5: deep parameters ───────────────────────────────────────────────


def _nested(depth: int) -> list:
    value: list = []
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize("depth", [1_000, 50_000])
def test_a_deeply_nested_parameter_is_a_limits_error(depth) -> None:
    error = _error(
        lambda: cypher_cache.cached_translate("RETURN $x AS x", {"x": _nested(depth)}, dialect=LITE)
    )
    assert error[:2] == (CypherUnsupportedError, "limits")


def test_a_reasonably_nested_parameter_is_fine() -> None:
    compiled = cypher_cache.cached_translate("RETURN $x AS x", {"x": _nested(50)}, dialect=LITE)
    assert compiled.columns == ("x",)


# ── Finding 6: walk branches count ───────────────────────────────────────────


def _with_branches(limit: int):
    config = build_config(graph_backend="sqlite", sql_url="sqlite:///hardening.db")
    return use_config(replace(config, cypher_max_union_branches=limit))


@pytest.mark.parametrize("dialect", [LITE, PG], ids=["sqlite", "postgres"])
def test_the_branches_of_a_walk_count(dialect) -> None:
    """``(a:CatalogModel)-[:HAS_FIELD*1..3]-(b:CatalogField)`` reaches with one ``walk()``
    over the ``all_edges`` view in both directions: 4 branches (``edges``/``catalog_edges`` x
    out/in), which were not counted."""
    query = "MATCH (a:CatalogModel {name: $n})-[:HAS_FIELD*1..3]-(b:CatalogField) RETURN DISTINCT b"
    params = {"n": "x"}
    with _with_branches(4):
        translate(query, params, dialect=dialect)
    with _with_branches(3):
        error = _error(lambda: translate(query, params, dialect=dialect))
    assert error[:2] == (CypherUnsupportedError, "limits")
    # one direction over edges only (a tree type of the tenant): one branch, none counted
    with _with_branches(1):
        translate(
            "MATCH (a:StructureNode {id: $n})-[:HAS_CHILD*1..3]->(b:StructureNode) "
            "RETURN DISTINCT b",
            params,
            dialect=dialect,
        )
    # a type that may be in catalog_edges walks all_edges: 2 branches
    query = "MATCH (a:ModelInstance {uid: $n})-[:R*1..3]->(b:ModelInstance) RETURN DISTINCT b"
    with _with_branches(2):
        translate(query, params, dialect=dialect)
    with _with_branches(1):
        assert _error(lambda: translate(query, params, dialect=dialect))[1] == "limits"


# ── Finding 7: Postgres =~ validates the pattern alone ───────────────────────


def test_postgres_regex_checks_the_pattern_alone() -> None:
    import sqlalchemy as sa
    from sqlalchemy.dialects import postgresql

    expression = PG.regex_full_match(sa.literal("axyz"), sa.bindparam("p", type_=sa.Text))
    sql = str(expression.compile(dialect=postgresql.dialect()))
    assert "substring" in sql.lower()


# ── Finding 8: stale comment ─────────────────────────────────────────────────


def test_limits_has_no_reference_to_removed_constants() -> None:
    from scinr.newton.cypher import limits

    assert "(``MAX_ENUMERATION_HOPS``)" not in Path(limits.__file__).read_text()


# ── Finding 1: bounded full match ────────────────────────────────────────────


def _full_match():
    from scinr.newton.sql import _regex

    return _regex


@pytest.mark.parametrize(
    "pattern, value",
    [
        ("(a|aa)+", "a" * 40 + "!"),
        ("(a+)+", "a" * 5000 + "!"),
        ("(a*)*b", "a" * 5000),
        (".*a.*a.*a.*a.*a.*b", "a" * 3000),
        ("(x+x+)+y", "x" * 5000),
        ("(?i).*needle.*", "x" * 200_000),
        ("(.*,){12}z", "a," * 2000),
    ],
)
def test_the_bounded_match_is_fast_on_catastrophic_input(pattern, value) -> None:
    regex = _full_match()
    start = time.perf_counter()
    try:
        result = regex.full_match(pattern, value)
    except regex.RegexTooCostly:
        result = None
    assert time.perf_counter() - start < 3.0
    assert result in (None, False)


def test_re_only_runs_within_its_budget(monkeypatch) -> None:
    """``re.fullmatch`` (which holds the GIL and cannot be interrupted) only runs when the
    worst case of the pattern for that value length is within the budget."""
    regex = _full_match()
    seen: list[tuple[str, int]] = []
    original = regex._backtracking_match

    def spy(compiled, value):
        seen.append((compiled.pattern, len(value)))
        return original(compiled, value)

    monkeypatch.setattr(regex, "_backtracking_match", spy)
    assert regex.full_match("(a|aa)+", "a" * 10) is True
    assert seen  # short value: re
    seen.clear()
    assert regex.full_match("(a|aa)+", "a" * 60 + "!") is False
    assert not seen  # too long for re: the automaton


def _random_pattern(rng: random.Random, depth: int = 0) -> str:
    atoms = ["a", "b", ".", "[ab]", "[^a]", r"\d", r"\w", r"\s", "x", "(?:ab)", "\\.", "[a-c]"]
    parts = []
    for _ in range(rng.randint(1, 4)):
        if depth < 2 and rng.random() < 0.3:
            inner = _random_pattern(rng, depth + 1)
            group = rng.choice(["(%s)", "(?:%s)", "(%s|b)", "(?i:%s)"]) % inner
        else:
            group = rng.choice(atoms)
        parts.append(group + rng.choice(["", "", "*", "+", "?", "{1,3}", "{2}", "*?", "+?"]))
    pattern = "".join(parts)
    if rng.random() < 0.2:
        pattern = rng.choice(["^", r"\A", ""]) + pattern + rng.choice(["$", r"\Z", r"\b", ""])
    if rng.random() < 0.2:
        pattern = "(?i)" + pattern
    return pattern


def test_the_automaton_agrees_with_re() -> None:
    """Differential: the automaton (forced) and ``re.fullmatch`` give the same answer."""
    regex = _full_match()
    rng = random.Random(20261202)
    checked = 0
    for _ in range(3000):
        pattern = _random_pattern(rng)
        try:
            compiled = re.compile(pattern, re.ASCII)
        except re.error:
            continue
        automaton = regex._automaton(pattern, re.ASCII)
        assert automaton is not None, pattern
        for _ in range(8):
            value = "".join(rng.choice("abx1. \nAB_,") for _ in range(rng.randint(0, 9)))
            expected = compiled.fullmatch(value) is not None
            assert automaton.full_match(value) is expected, (pattern, value)
            checked += 1
    assert checked > 10_000


@pytest.mark.parametrize(
    "pattern",
    [r"(a)\1", r"(?=a)a", r"(?!b)a", r"(?<=a)b", r"a*+", r"(?>a+)b", r"(a)?(?(1)b|c)"],
)
def test_constructs_without_an_automaton_use_re_within_budget(pattern) -> None:
    regex = _full_match()
    assert regex._automaton(pattern, re.ASCII) is None
    assert regex.full_match(pattern, "ab") is (re.fullmatch(pattern, "ab", re.ASCII) is not None)
    with pytest.raises(regex.RegexTooCostly):
        regex.full_match("(?:a|aa)+" + pattern, "a" * 200 + "!")


def test_a_very_long_pattern_is_refused() -> None:
    regex = _full_match()
    with pytest.raises(regex.RegexTooCostly):
        regex.full_match("a" * (regex.MAX_PATTERN_LENGTH + 1), "a")


def test_the_java_translation_is_kept() -> None:
    """Named groups, leading flags and ASCII classes as before (WP12)."""
    regex = _full_match()
    assert regex.full_match("(?<y>\\d{4})-(?<m>\\d{2})", "2026-12") is True
    assert regex.full_match("(?i)ÉTÉ", "été") is False  # Java: ASCII case folding
    assert regex.full_match("(?iu)ÉTÉ", "été") is True
    assert regex.full_match(r"\w+", "été") is False
    assert regex.full_match("a", "a\n") is False


# ── REGEXP of execute_raw on SQLite: bounded re.search (owner, 2026-12-02) ───


def test_the_automaton_search_agrees_with_re() -> None:
    """Differential: ``search`` through the automaton (forced) and ``re.search`` give the same
    answer, Unicode values and anchors included."""
    regex = _full_match()
    rng = random.Random(20261203)
    checked = 0
    for _ in range(3000):
        pattern = _random_pattern(rng)
        if rng.random() < 0.2:
            pattern = rng.choice(["^", "$", r"\b", r"\B", "(?m)^", "(?m)$"]) + pattern
        try:
            compiled = re.compile(pattern)
        except re.error:
            continue
        automaton = regex._automaton(pattern, 0)
        assert automaton is not None, pattern
        for _ in range(8):
            value = "".join(rng.choice("abx1. \nAB_,é") for _ in range(rng.randint(0, 9)))
            expected = compiled.search(value) is not None
            assert automaton.search(value) is expected, (pattern, value)
            checked += 1
    assert checked > 10_000


@pytest.mark.parametrize(
    "pattern, value, expected",
    [
        ("b", "abc", True),
        ("^b", "abc", False),
        ("c$", "abc", True),
        (r"\w+é", "xxé", True),  # Python syntax: Unicode classes, unlike =~
        ("(?i)NEEDLE", "x" * 50_000 + "needle", True),
        ("(a|aa)+$", "a" * 40 + "!", False),
        ("(a+)+b", "a" * 5000, False),
        (".*a.*a.*a.*a.*b", "a" * 3000 + "b", True),
    ],
)
def test_search_is_re_search_and_fast(pattern, value, expected) -> None:
    regex = _full_match()
    start = time.perf_counter()
    assert regex.search(pattern, value) is expected
    assert time.perf_counter() - start < 3.0
    if len(value) < 20:  # the long ones would freeze re itself
        assert (re.search(pattern, value) is not None) is expected


def test_search_has_no_pattern_length_limit_and_refuses_what_it_cannot_bound() -> None:
    regex = _full_match()
    long = "a" * (regex.MAX_PATTERN_LENGTH + 10)
    assert regex.search(long, "b" + long) is True
    assert regex.search(r"(a)\1", "xaa") is True  # short value: re within its budget
    with pytest.raises(regex.RegexTooCostly):
        regex.search(r"(?:a|aa)+(a)\1", "a" * 200 + "!")
    with pytest.raises(re.error):
        regex.search("(a", "a")


def test_search_stops_at_the_deadline() -> None:
    regex = _full_match()
    with pytest.raises(regex.RegexTimeout):
        regex.search("(a|aa)+x", "a" * 200_000, time.monotonic() - 1)
