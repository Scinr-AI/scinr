"""
tests/unit/cypher/test_correlation.py -- Nested subqueries of compiled expressions stay
correlated with every enclosing query (found in WP9).

SQLAlchemy auto-correlates a subquery only with the FROM of the ``SELECT`` right above it: a
slice, comprehension, list predicate, ``IN`` or ``reverse()`` nested two levels deep (inside
another comprehension, or inside the one-row derived table of a large operand,
``ExpressionCompiler._compile_sharing``) that read a column of the outer query added the
outer table to its own FROM: a cross join, with wrong results and no error. Each of those
subqueries correlates explicitly (``correlate_except(<its own FROM>)``).

The check: while the statement compiles, no ``SELECT`` renders in its FROM a FROM object of
an enclosing ``SELECT`` (``SelectState._get_display_froms`` receives the enclosing FROM
objects as ``explicit_correlate_froms``). Results on real engines:
``tests/sql/test_cypher_hydrate.py::test_nested_subqueries_correlate_with_every_enclosing_query``.
"""

from __future__ import annotations

from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.sql import selectable

from scinr.newton.cypher import translate
from scinr.newton.sql.dialect import PostgresDialect, SqliteDialect

DIALECTS = [
    pytest.param(PostgresDialect(), postgresql.dialect(), id="postgres"),
    pytest.param(SqliteDialect(), sqlite.dialect(), id="sqlite"),
]

QUERIES = [
    "MATCH (a:ModelInstance) RETURN [x IN a.l | a.m[1..]] AS s",
    "MATCH (a:ModelInstance) RETURN [x IN a.l[1..] | x + a.n] AS s",
    "MATCH (a:ModelInstance) RETURN [x IN a.l | [y IN a.m WHERE y > a.n | y]] AS s",
    "MATCH (a:ModelInstance) RETURN [x IN a.l | any(y IN a.m WHERE y > a.n)] AS s",
    "MATCH (a:ModelInstance) RETURN [x IN a.l | size([y IN a.m WHERE y > a.n])] AS s",
    "MATCH (a:ModelInstance) RETURN [x IN a.l | a.n IN a.m] AS s",
    "MATCH (a:ModelInstance) RETURN [x IN a.l | reverse(a.m)] AS s",
    "MATCH (a:ModelInstance) RETURN [x IN a.l | CASE WHEN x > a.n THEN [y IN a.m WHERE y > a.n] END]",
    "MATCH (a:ModelInstance) RETURN a.n + 1 + 1 + 1 + 1 + 1 + 1 + 1 + [y IN a.l WHERE y > a.n] AS s",
    "MATCH (a:ModelInstance) RETURN [x IN a.l | COUNT { (a)-[:R]->(b) WHERE b.n > x }] AS s",
    "MATCH (a:ModelInstance) RETURN [x IN a.l | [(a)-[:R]->(b) WHERE b.n > x | b.n]] AS s",
    "MATCH p = (a:ModelInstance)-[:R*1..3]->(b) RETURN [x IN nodes(p)[1..] | x.n] AS s",
    "MATCH p = (a:ModelInstance)-[:R*1..3]->(b) "
    "RETURN [x IN nodes(p) | [y IN nodes(p) WHERE y.n > x.n | y.uid]] AS s",
    "MATCH p = (a:ModelInstance)-[:R*1..3]->(b) RETURN [x IN nodes(p) | x {.n, k: a.n}] AS s",
    "MATCH p = (a:ModelInstance)-[:R*1..3]->(b) "
    "RETURN [r IN relationships(p) | [x IN a.l WHERE x > startNode(r).n]] AS s",
]


@pytest.fixture
def lost(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The enclosing FROM objects that some ``SELECT`` rendered again in its own FROM."""
    found: list[list[str]] = []
    original = selectable.SelectState._get_display_froms

    def display_froms(
        self: Any, explicit_correlate_froms: Any = None, implicit_correlate_froms: Any = None
    ) -> Any:
        froms = original(self, explicit_correlate_froms, implicit_correlate_froms)
        enclosing = {id(f) for f in explicit_correlate_froms or ()}
        again = [f for f in froms if id(f) in enclosing and not isinstance(f, sa.CTE)]
        if again:
            found.append([str(getattr(f, "name", f)) for f in again])
        return froms

    monkeypatch.setattr(selectable.SelectState, "_get_display_froms", display_froms)
    return found


def test_the_check_sees_a_lost_correlation(lost) -> None:
    """A subquery two levels below the table it reads, without explicit correlation."""
    t = sa.table("t", sa.column("a")).alias("tt")
    u = sa.table("u", sa.column("b"))
    inner = sa.select(sa.func.count()).select_from(u).where(u.c.b == t.c.a).scalar_subquery()
    middle = sa.select(inner.label("x")).select_from(u.alias("u2")).scalar_subquery()
    sa.select(t.c.a, middle).compile()
    assert lost == [["tt"]]


@pytest.mark.parametrize(("dialect", "engine"), DIALECTS)
@pytest.mark.parametrize("query", QUERIES)
def test_nested_subqueries_stay_correlated(lost, dialect, engine, query) -> None:
    compiled = translate(query, {}, dialect=dialect)
    compiled.statement.compile(dialect=engine)
    assert lost == []
