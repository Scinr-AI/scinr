"""
tests/unit/cypher/test_cache.py -- The compile cache and the binding of parameters (WP10; D21).

No database: ``translate`` / ``cached_translate`` / ``CompiledQuery.bind`` and the scoped
navigator's refusal. The cache is keyed by ``(dialect.name, query, parameter types)``; a hit
is the same statement with the values of the new call, and the values are checked on every
call (reserved ``$`` map keys, negative ``SKIP``/``LIMIT``).
"""

from __future__ import annotations

import pytest

import scinr.newton.cypher as cypher
from scinr.newton.cypher import translate
from scinr.newton.cypher.cache import (
    CACHE_SIZE,
    cached_translate,
    clear_cache,
    parameter_signature,
)
from scinr.newton.exceptions import CypherSyntaxError, CypherUnsupportedError, NavigationError
from scinr.newton.navigation.sql.navigator import SqlGraphNavigator
from scinr.newton.sql.dialect import PostgresDialect, SqliteDialect

PG = PostgresDialect()
LITE = SqliteDialect()
QUERY = "MATCH (a:ModelInstance) WHERE a.n >= $lo RETURN a.uid AS u ORDER BY u SKIP $s LIMIT $k"


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch):
    clear_cache()
    calls: list[str] = []
    real = cypher.translate

    def counting(query, params, *, dialect):
        calls.append(f"{dialect.name}:{query}")
        return real(query, params, dialect=dialect)

    monkeypatch.setattr(cypher, "translate", counting)
    yield calls
    clear_cache()


def test_signature_is_the_sorted_python_types() -> None:
    assert parameter_signature({"b": 1, "a": "x"}) == (("a", "str"), ("b", "int"))
    assert parameter_signature({"v": True}) == (("v", "bool"),)  # bool before int
    assert parameter_signature({"v": None}) == (("v", "NoneType"),)
    assert parameter_signature({"v": {"k": 1}}) == (("v", "dict"),)
    assert parameter_signature({"v": [3, 1, 3]}) == (("v", ("list", ("int",))),)
    assert parameter_signature({"v": ["a", 1, 2.5, True]}) == (
        ("v", ("list", ("bool", "float", "int", "str"))),
    )
    assert parameter_signature({"v": []}) == (("v", ("list", ())),)
    assert parameter_signature({"v": (1, 2)}) == parameter_signature({"v": [1]})
    assert parameter_signature({"v": [[1], ["a"]]}) == (
        ("v", ("list", (("list", ("int",)), ("list", ("str",))))),
    )
    assert parameter_signature(None) == () == parameter_signature({})


def test_a_hit_reuses_the_statement_and_rebinds_the_values(_fresh_cache) -> None:
    first = cached_translate(QUERY, {"lo": 1, "s": 0, "k": 5}, dialect=LITE)
    second = cached_translate(QUERY, {"k": 7, "lo": 2, "s": 1}, dialect=LITE)
    assert len(_fresh_cache) == 1
    assert second.statement is first.statement
    assert {1, 5, 0} <= set(first.params.values())
    assert {2, 7, 1} <= set(second.params.values())


def test_the_engine_and_the_types_are_part_of_the_key(_fresh_cache) -> None:
    cached_translate(QUERY, {"lo": 1, "s": 0, "k": 1}, dialect=LITE)
    cached_translate(QUERY, {"lo": 1, "s": 0, "k": 1}, dialect=PG)
    cached_translate(QUERY, {"lo": 1.5, "s": 0, "k": 1}, dialect=LITE)
    cached_translate(QUERY, {"lo": 2, "s": 3, "k": 4}, dialect=LITE)  # hit
    cached_translate(QUERY, {"lo": 2, "s": 3, "k": 4}, dialect=PG)  # hit
    assert len(_fresh_cache) == 3


def test_the_cache_is_a_bounded_lru(_fresh_cache) -> None:
    def query(i: int) -> str:
        return f"RETURN {i} AS c"

    for i in range(CACHE_SIZE):
        cached_translate(query(i), None, dialect=LITE)
    cached_translate(query(0), None, dialect=LITE)  # 0 is now the newest
    cached_translate(query(CACHE_SIZE), None, dialect=LITE)  # evicts 1, not 0
    before = len(_fresh_cache)
    cached_translate(query(0), None, dialect=LITE)
    assert len(_fresh_cache) == before
    cached_translate(query(1), None, dialect=LITE)
    assert len(_fresh_cache) == before + 1


@pytest.mark.parametrize("dialect", [PG, LITE], ids=["postgres", "sqlite"])
@pytest.mark.parametrize("clause, query", [("SKIP", "SKIP $k"), ("LIMIT", "LIMIT $k")])
def test_a_negative_bound_is_rejected_on_translate_and_on_a_hit(dialect, clause, query) -> None:
    text = f"MATCH (a:ModelInstance) RETURN a.uid AS u ORDER BY u {query}"
    for value in (-1, -(2**40)):
        with pytest.raises(CypherSyntaxError, match=f"{clause} must be a non-negative"):
            translate(text, {"k": value}, dialect=dialect)
    cached_translate(text, {"k": 3}, dialect=dialect)
    with pytest.raises(CypherSyntaxError, match=f"{clause} must be a non-negative"):
        cached_translate(text, {"k": -1}, dialect=dialect)
    assert cached_translate(text, {"k": 0}, dialect=dialect).columns == ("u",)


def test_a_bound_that_cannot_be_checked_is_not_compiled() -> None:
    with pytest.raises(CypherUnsupportedError) as info:
        translate("MATCH (a:ModelInstance) RETURN a LIMIT $k + 1", {"k": 1}, dialect=LITE)
    assert info.value.reason == "phase_b"
    for text in ("MATCH (a) RETURN a LIMIT 3", "MATCH (a) RETURN a SKIP 0 LIMIT 3"):
        translate(text, None, dialect=LITE)  # literals are checked at compile time


def test_bind_checks_reserved_keys_and_missing_parameters() -> None:
    compiled = translate("RETURN $x AS x", {"x": {"k": 1}}, dialect=LITE)
    assert compiled.bind({"x": {"k": 2}}).params != compiled.params
    with pytest.raises(CypherUnsupportedError, match="reserved"):
        compiled.bind({"x": {"$n": ["Document", "d"]}})
    with pytest.raises(CypherSyntaxError, match="Expected parameter"):
        compiled.bind({})


async def test_a_scoped_navigator_refuses_execute_cypher() -> None:
    scoped = SqlGraphNavigator().scoped(tenant_id="acme")
    with pytest.raises(NavigationError, match="scoped navigator"):
        await scoped.execute_cypher("MATCH (n) RETURN n")
    with pytest.raises(NavigationError, match="scoped navigator"):
        await scoped.scoped().execute_cypher("MATCH (n) RETURN n", {"a": 1}, max_rows=3)
