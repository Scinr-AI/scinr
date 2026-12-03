"""tests/unit/cypher/test_limits.py — size limits checked before parsing (WP3, 5.4)."""

from __future__ import annotations

import pytest

from scinr.newton.cypher.limits import MAX_NESTING_DEPTH, MAX_QUERY_LENGTH, check_limits
from scinr.newton.exceptions import CypherUnsupportedError


def _limits_error(text: str) -> CypherUnsupportedError:
    with pytest.raises(CypherUnsupportedError) as info:
        check_limits(text)
    assert info.value.reason == "limits"
    return info.value


def test_normal_query_passes() -> None:
    check_limits("MATCH (n:Document {latest: true}) RETURN n.name LIMIT 10")


def test_length_at_limit_passes() -> None:
    query = "RETURN 1" + " " * (MAX_QUERY_LENGTH - len("RETURN 1"))
    assert len(query) == MAX_QUERY_LENGTH
    check_limits(query)


def test_length_over_limit_is_rejected() -> None:
    _limits_error("RETURN 1" + " " * (MAX_QUERY_LENGTH - len("RETURN 1") + 1))


def test_nesting_at_limit_passes() -> None:
    check_limits("RETURN " + "(" * MAX_NESTING_DEPTH + "1" + ")" * MAX_NESTING_DEPTH)


@pytest.mark.parametrize("opener,closer", [("(", ")"), ("[", "]"), ("{", "}")])
def test_nesting_over_limit_is_rejected(opener: str, closer: str) -> None:
    depth = MAX_NESTING_DEPTH + 1
    _limits_error("RETURN " + opener * depth + "1" + closer * depth)


def test_mixed_brackets_add_up() -> None:
    depth = MAX_NESTING_DEPTH + 1
    _limits_error("RETURN " + "([" * (depth // 2 + 1) + "1" + "])" * (depth // 2 + 1))


def test_sequential_brackets_do_not_add_up() -> None:
    check_limits("RETURN " + "(1)" * (MAX_NESTING_DEPTH * 3))


def test_unterminated_nesting_is_rejected() -> None:
    _limits_error("RETURN " + "(" * (MAX_NESTING_DEPTH + 1))


def test_brackets_in_strings_and_comments_do_not_count() -> None:
    deep = "(" * (MAX_NESTING_DEPTH + 50)
    check_limits(f"RETURN '{deep}'")
    check_limits(f'RETURN "{deep}"')
    check_limits(f"MATCH (`{deep}`) RETURN 1")
    check_limits(f"RETURN 1 // {deep}\n")
    check_limits(f"RETURN 1 /* {deep} */")


def test_escaped_quote_does_not_end_the_string() -> None:
    deep = "(" * (MAX_NESTING_DEPTH + 50)
    check_limits(f"RETURN 'it\\'s {deep}'")


def test_message_suggests_a_rewrite() -> None:
    assert "Split" in str(_limits_error("x" * (MAX_QUERY_LENGTH + 1)))
    assert "Flatten" in str(_limits_error("(" * (MAX_NESTING_DEPTH + 1)))


# ── Configurable limits (WP12, owner's decision of 2026-12-02) ───────────────


def _configured(**limits: int):
    from scinr.newton.config import build_config

    return build_config(graph_backend="sqlite", sql_url="sqlite:///limits.db", **limits)


def _hops_query(hops: int) -> str:
    return f"MATCH p = (s:StructureNode)-[:HAS_CHILD*1..{hops}]-(c) RETURN p"


def _union_query(branches: int) -> str:
    return " UNION ALL ".join(["RETURN 1 AS x"] * branches)


def test_the_defaults_without_a_configuration() -> None:
    from scinr.newton.cypher.limits import (
        DEFAULT_MAX_ENUMERATION_HOPS,
        DEFAULT_MAX_UNION_BRANCHES,
        CypherLimits,
        current_limits,
    )

    assert current_limits() == CypherLimits(
        DEFAULT_MAX_ENUMERATION_HOPS, DEFAULT_MAX_UNION_BRANCHES
    )
    assert (DEFAULT_MAX_ENUMERATION_HOPS, DEFAULT_MAX_UNION_BRANCHES) == (12, 96)


def test_enumeration_depth_follows_the_configuration() -> None:
    from scinr.newton.config import use_config
    from scinr.newton.cypher import translate
    from scinr.newton.sql.dialect import SqliteDialect

    dialect = SqliteDialect()
    with use_config(_configured(cypher_max_enumeration_hops=4)):
        translate(_hops_query(4), {}, dialect=dialect)
        error = pytest.raises(
            CypherUnsupportedError, translate, _hops_query(5), {}, dialect=dialect
        )
        assert error.value.reason == "limits" and "CYPHER_MAX_ENUMERATION_HOPS" in str(error.value)
    with use_config(_configured(cypher_max_enumeration_hops=20)):
        translate(_hops_query(20), {}, dialect=dialect)
        with pytest.raises(CypherUnsupportedError):
            translate(_hops_query(21), {}, dialect=dialect)


def test_union_branches_follow_the_configuration() -> None:
    from scinr.newton.config import use_config
    from scinr.newton.cypher import translate
    from scinr.newton.sql.dialect import PostgresDialect

    dialect = PostgresDialect()
    with use_config(_configured(cypher_max_union_branches=5)):
        translate(_union_query(5), {}, dialect=dialect)
        error = pytest.raises(
            CypherUnsupportedError, translate, _union_query(6), {}, dialect=dialect
        )
        assert error.value.reason == "limits" and "CYPHER_MAX_UNION_BRANCHES" in str(error.value)
    with use_config(_configured(cypher_max_union_branches=120)):
        translate(_union_query(120), {}, dialect=dialect)


def test_configured_values_have_an_absolute_ceiling() -> None:
    from scinr.newton.config import ScinrConfig, use_config
    from scinr.newton.cypher.limits import (
        CEILING_ENUMERATION_HOPS,
        CEILING_UNION_BRANCHES,
        current_limits,
    )
    from scinr.newton.exceptions import ConfigurationError

    for name, ceiling in (
        ("cypher_max_enumeration_hops", CEILING_ENUMERATION_HOPS),
        ("cypher_max_union_branches", CEILING_UNION_BRANCHES),
    ):
        _configured(**{name: ceiling})
        for bad in (0, -1, ceiling + 1):
            with pytest.raises(ConfigurationError, match=name):
                _configured(**{name: bad})
    # A configuration built by hand (it skips the validation) is clamped, never trusted.
    hand_made = ScinrConfig(cypher_max_enumeration_hops=10**6, cypher_max_union_branches=10**6)
    with use_config(hand_made):
        limits = current_limits()
    assert limits.max_enumeration_hops == CEILING_ENUMERATION_HOPS
    assert limits.max_union_branches == CEILING_UNION_BRANCHES


def test_the_environment_sets_the_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    from scinr.newton.exceptions import ConfigurationError

    monkeypatch.setenv("CYPHER_MAX_ENUMERATION_HOPS", "7")
    monkeypatch.setenv("CYPHER_MAX_UNION_BRANCHES", "33")
    cfg = _configured()
    assert (cfg.cypher_max_enumeration_hops, cfg.cypher_max_union_branches) == (7, 33)
    assert _configured(cypher_max_union_branches=9).cypher_max_union_branches == 9
    monkeypatch.setenv("CYPHER_MAX_UNION_BRANCHES", "100000")
    with pytest.raises(ConfigurationError, match="cypher_max_union_branches"):
        _configured()


def test_a_changed_limit_never_serves_a_stale_translation() -> None:
    """The limits are part of the cache key: raising or lowering one gives the verdict of the
    new value, not the cached one."""
    from scinr.newton.config import use_config
    from scinr.newton.cypher.cache import cached_translate, clear_cache
    from scinr.newton.sql.dialect import SqliteDialect

    dialect = SqliteDialect()
    query = _hops_query(8)
    clear_cache()
    try:
        with use_config(_configured(cypher_max_enumeration_hops=8)):
            cached_translate(query, {}, dialect=dialect)
            cached_translate(query, {}, dialect=dialect)  # a hit
        with use_config(_configured(cypher_max_enumeration_hops=5)):
            with pytest.raises(CypherUnsupportedError) as info:
                cached_translate(query, {}, dialect=dialect)
            assert info.value.reason == "limits"
        with use_config(_configured(cypher_max_enumeration_hops=8)):
            cached_translate(query, {}, dialect=dialect)
    finally:
        clear_cache()


# ── Default deadline of execute_cypher (owner's decision of 2026-12-02) ──────


def test_the_default_deadline_is_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    from scinr.newton.cypher.limits import DEFAULT_CYPHER_TIMEOUT_SECONDS
    from scinr.newton.exceptions import ConfigurationError

    monkeypatch.delenv("CYPHER_DEFAULT_TIMEOUT_SECONDS", raising=False)
    assert DEFAULT_CYPHER_TIMEOUT_SECONDS == 60.0
    assert _configured().cypher_default_timeout_seconds == 60.0
    assert _configured(cypher_default_timeout_seconds=0).cypher_default_timeout_seconds == 0.0
    assert _configured(cypher_default_timeout_seconds=2.5).cypher_default_timeout_seconds == 2.5
    monkeypatch.setenv("CYPHER_DEFAULT_TIMEOUT_SECONDS", "15")
    assert _configured().cypher_default_timeout_seconds == 15.0
    assert _configured(cypher_default_timeout_seconds=3).cypher_default_timeout_seconds == 3.0
    monkeypatch.setenv("CYPHER_DEFAULT_TIMEOUT_SECONDS", "0")
    assert _configured().cypher_default_timeout_seconds == 0.0
    for bad in ("-1", "nan", "inf", "soon"):
        monkeypatch.setenv("CYPHER_DEFAULT_TIMEOUT_SECONDS", bad)
        with pytest.raises(ConfigurationError, match="(?i)cypher_default_timeout_seconds"):
            _configured()
    monkeypatch.delenv("CYPHER_DEFAULT_TIMEOUT_SECONDS")
    for bad in (-0.5, float("nan"), float("inf"), True):
        with pytest.raises(ConfigurationError, match="cypher_default_timeout_seconds"):
            _configured(cypher_default_timeout_seconds=bad)
