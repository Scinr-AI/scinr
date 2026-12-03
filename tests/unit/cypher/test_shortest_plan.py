"""
tests/unit/cypher/test_shortest_plan.py -- ``CompiledQuery.shortest`` (``paths.ShortestPlan``,
plans/cypher-sql-translator WP8, 00-maestro 4.5 strategy 1, D18).

The plan compiles without a database; its callbacks (``neighbours`` / ``passable`` for
``navigation/sql/_bfs.py`` ``shortest_path``, unmodified) run here on a SQLite file through
``aiosqlite`` against a Python breadth-first search with the same tie-break (the smallest path
string). The comparison with the former CTE (``tests/sql/_shortest_oracle.py``) on both
engines, and the statement with the paths as its parameter, are in
``tests/sql/test_cypher_paths.py``; the end-to-end runner arrives in WP10.
"""

from __future__ import annotations

import asyncio
import random
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.ext.asyncio import create_async_engine

from scinr.newton.cypher import translate
from scinr.newton.cypher.compile.paths import UNBOUNDED_HOPS, ShortestPlan
from scinr.newton.exceptions import CypherUnsupportedError
from scinr.newton.navigation.sql import _bfs
from scinr.newton.navigation.sql._walk import PATH_SEP
from scinr.newton.sql import tables as T
from scinr.newton.sql.dialect import Dialect, PostgresDialect, SqliteDialect

DIALECTS = [PostgresDialect(), SqliteDialect()]
IDS = ["postgres", "sqlite"]
MI = "ModelInstance"


def _plan(query: str, params: dict[str, Any] | None = None, dialect: Dialect | None = None):
    compiled = translate(query, params or {}, dialect=dialect or SqliteDialect())
    assert isinstance(compiled.shortest, ShortestPlan)
    return compiled, compiled.shortest


# ── Compilation ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("dialect", DIALECTS, ids=IDS)
def test_plan_shape(dialect: Dialect) -> None:
    compiled, plan = _plan(
        "MATCH p = ANY SHORTEST (a:Document {path: $p})-[:IS_COMPOSED_OF]->+(b:Document) "
        "RETURN p, b.path",
        {"p": "x"},
        dialect,
    )
    assert isinstance(plan.prefix, sa.Select)
    assert plan.param in compiled.params and compiled.params[plan.param] == []
    assert (plan.direction, plan.types, plan.codes) == ("out", ("IS_COMPOSED_OF",), ("e",))
    assert (plan.min_hops, plan.max_hops) == (1, UNBOUNDED_HOPS)
    assert plan.passable_labels is None  # no condition on the inner nodes
    assert [c.name for c in plan.prefix.selected_columns] == [
        "a_label",
        "a_key",
        "b_label",
        "b_key",
    ]
    # SHORTEST 1 is ANY SHORTEST; the bounds and the direction come from the pattern.
    _, plan = _plan(
        "MATCH SHORTEST 1 (a:ModelInstance)((x WHERE x.tenant_id IN $t)-[:R]-"
        "(y WHERE y.tenant_id IN $t)){0,4}(b:ModelInstance) RETURN b",
        {"t": ["a"]},
        dialect,
    )
    assert (plan.direction, plan.types, plan.min_hops, plan.max_hops) == ("both", ("R",), 0, 4)
    assert plan.passable_labels is not None and MI in plan.passable_labels
    assert translate("MATCH (a:Document) RETURN a", {}, dialect=dialect).shortest is None


@pytest.mark.parametrize("dialect", DIALECTS, ids=IDS)
def test_plan_sql_does_not_depend_on_parameter_values(dialect: Dialect) -> None:
    engine = postgresql.dialect() if isinstance(dialect, PostgresDialect) else sqlite.dialect()
    query = (
        "MATCH p = ANY SHORTEST (a:ModelInstance {uid: $u})((x WHERE x.n > $k)-[:R]->(y)){1,5}"
        "(b:ModelInstance {uid: $v}) WHERE b.n < $k RETURN p"
    )
    texts = set()
    for values in ({"u": "a", "v": "b", "k": 1}, {"u": "other", "v": "x'); --", "k": 99}):
        compiled, plan = _plan(query, values, dialect)
        texts.add(
            (
                str(plan.prefix.compile(dialect=engine)),
                str(compiled.statement.compile(dialect=engine)),
                tuple(sorted(plan.passable_labels or ())),
                (plan.direction, plan.types, plan.codes, plan.min_hops, plan.max_hops),
            )
        )
    assert len(texts) == 1
    ((prefix, statement, _, _),) = texts
    assert "x'); --" not in prefix + statement


@pytest.mark.parametrize(
    "query",
    [
        # ALL SHORTEST: _bfs.shortest_path returns one shortest path per pair (stop, 4.5).
        "MATCH p = ALL SHORTEST (a:Document)-[:IS_COMPOSED_OF]->+(b:Document) RETURN p",
        # Not in the first MATCH of the query, or in an OPTIONAL MATCH / a subquery.
        "MATCH (d:Document) MATCH ANY SHORTEST (a:Document)-[:IS_COMPOSED_OF]->+(b:Document) RETURN b",
        "OPTIONAL MATCH ANY SHORTEST (a:Document)-[:IS_COMPOSED_OF]->+(b:Document) RETURN b",
        "MATCH (d:Document) WHERE EXISTS { MATCH ANY SHORTEST (d)-[:IS_COMPOSED_OF]->+(b:Document) } "
        "RETURN d",
        # A lower bound above 1, other patterns in the MATCH, a WHERE on the path.
        "MATCH ANY SHORTEST (a:Document)-[:IS_COMPOSED_OF]->{2,4}(b:Document) RETURN b",
        "MATCH ANY SHORTEST (a:Document)-[:IS_COMPOSED_OF]->+(b:Document), (c:Theme) RETURN b",
        "MATCH p = ANY SHORTEST (a:Document)-[:IS_COMPOSED_OF]->+(b:Document) WHERE length(p) > 1 "
        "RETURN b",
        # Relationship conditions and pattern WHEREs (neighbours only follows types).
        "MATCH ANY SHORTEST (a:Document)-[:IS_COMPOSED_OF {k: 1}]->+(b:Document) RETURN b",
        "MATCH ANY SHORTEST (a:Document)((x)-[:IS_COMPOSED_OF]->(y) WHERE x.n < y.n)+(b:Document) "
        "RETURN b",
        # A node to itself.
        "MATCH ANY SHORTEST (a:Document)-[:IS_COMPOSED_OF]->+(a) RETURN a",
    ],
)
@pytest.mark.parametrize("dialect", DIALECTS, ids=IDS)
def test_unsupported_shortest_patterns(query: str, dialect: Dialect) -> None:
    with pytest.raises(CypherUnsupportedError) as info:
        translate(query, {}, dialect=dialect)
    assert info.value.reason == "phase_b", str(info.value)


def test_all_shortest_message_names_the_alternative() -> None:
    with pytest.raises(CypherUnsupportedError) as info:
        translate(
            "MATCH p = ALL SHORTEST (a:Document)--+(b:Document) RETURN p",
            {},
            dialect=SqliteDialect(),
        )
    assert "ALL SHORTEST" in str(info.value) and "ANY SHORTEST" in str(info.value)


# ── The callbacks on a database ──────────────────────────────────────────────


def _graph(rng: random.Random) -> tuple[list[str], dict[str, str], list[tuple[int, str, str, str]]]:
    uids = [f"m{i}" for i in range(rng.randint(5, 9))]
    tenant = {u: rng.choice("ab") for u in uids}
    edges: list[tuple[int, str, str, str]] = []
    seen = set()
    for i in range(rng.randint(len(uids), 3 * len(uids))):
        rel_type, a, b = rng.choice("RS"), rng.choice(uids), rng.choice(uids)
        ident = str(i % 2)
        if (rel_type, a, b, ident) not in seen:
            seen.add((rel_type, a, b, ident))
            edges.append((len(edges) + 1, rel_type, a, b))
    return uids, tenant, edges


def _write(path: str, uids, tenant, edges) -> None:
    engine = sa.create_engine(f"sqlite:///{path}")
    with engine.begin() as connection:
        for table in (T.model_instances, T.edges, T.catalog_edges):
            table.create(connection)
        connection.execute(
            sa.insert(T.model_instances),
            [{"uid": u, "tenant_id": tenant[u], "props": {}} for u in uids],
        )
        connection.execute(
            sa.insert(T.edges),
            [
                {
                    "id": id_,
                    "tenant_id": tenant[a],
                    "type": t,
                    "src_label": MI,
                    "src_key": a,
                    "dst_label": MI,
                    "dst_key": b,
                    "_ident": str(id_),
                    "props": {},
                }
                for id_, t, a, b in edges
            ],
        )
    engine.dispose()


def _oracle(edges, a, b, direction, types, ok, max_hops):
    """``(length, smallest path string)`` by levels (``_bfs`` tie-break), inner nodes *ok*."""

    def hops(node):
        for _, t, s, d in edges:
            if t not in types:
                continue
            if direction in ("out", "both") and s == node:
                yield d
            if direction in ("in", "both") and d == node:
                yield s

    token = {u: _bfs.path_token((MI, u)) for _, _, s, d in edges for u in (s, d)}
    token.setdefault(a, _bfs.path_token((MI, a)))
    best = {a: token[a]}
    frontier = [a]
    for depth in range(1, max_hops + 1):
        nxt: dict[str, str] = {}
        for node in frontier:
            if node != a and not ok(node):
                continue
            for far in hops(node):
                if far in best:
                    continue
                text = best[node] + PATH_SEP + token[far]
                if far not in nxt or text < nxt[far]:
                    nxt[far] = text
        if b in nxt:
            return depth, nxt[b]
        best.update(nxt)
        frontier = sorted(nxt)
    return None


async def _search(path: str, plan: ShortestPlan, params, a: str, b: str):
    engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
    try:
        async with engine.connect() as connection:
            neighbours, passable, edges = plan.callbacks(connection, params, [(MI, a)], [(MI, b)])
            found = await _bfs.shortest_path(
                [(MI, a)],
                [(MI, b)],
                max_hops=plan.max_hops,
                neighbours=neighbours,
                passable=passable,
            )
            paths = await plan.find_paths(connection, params)
    finally:
        await engine.dispose()
    return found, edges, paths


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("direction", ["out", "in", "both"])
def test_callbacks_match_a_breadth_first_search(tmp_path, seed: int, direction: str) -> None:
    rng = random.Random(seed)
    uids, tenant, edges = _graph(rng)
    path = str(tmp_path / "graph.db")
    _write(path, uids, tenant, edges)
    arrow = {"out": ("-", "->"), "in": ("<-", "-"), "both": ("-", "-")}[direction]
    for scoped in (False, True):
        x, y = (
            ("(x WHERE x.tenant_id = 'a')", "(y WHERE y.tenant_id = 'a')")
            if scoped
            else ("()", "()")
        )
        inner = f"({x}{arrow[0]}[:R|S]{arrow[1]}{y})"
        query = (
            f"MATCH ANY SHORTEST (a:ModelInstance {{uid: $u}}){inner}{{1,5}}"
            "(b:ModelInstance {uid: $v}) RETURN b"
        )
        for _ in range(5):
            a, b = rng.sample(uids, 2)
            compiled, plan = _plan(query, {"u": a, "v": b})
            found, hops, paths = asyncio.run(_search(path, plan, compiled.params, a, b))
            ok = (lambda n: tenant[n] == "a") if scoped else (lambda n: True)
            ends_ok = not scoped or (tenant[a] == "a" and tenant[b] == "a")
            want = _oracle(edges, a, b, direction, {"R", "S"}, ok, 5)
            assert found == want, (query, a, b)
            assert len(paths) == (1 if want and ends_ok else 0)
            if paths:
                (element,) = paths
                nodes = [tuple(n) for n in element["path"][0::2]]
                assert PATH_SEP.join(_bfs.path_token(n) for n in nodes) == want[1]  # type: ignore[index]
                for (tbl, id_), x, y in zip(element["path"][1::2], nodes, nodes[1:], strict=False):
                    # The smallest id among the relationships of the hop, in its direction.
                    ids = [
                        e
                        for e, t, s, d in edges
                        if t in ("R", "S")
                        and (
                            (direction in ("out", "both") and (s, d) == (x[1], y[1]))
                            or (direction in ("in", "both") and (d, s) == (x[1], y[1]))
                        )
                    ]
                    assert (tbl, id_) == ("e", min(ids))
                    assert hops[(x, y)] == ("e", min(ids))
                n_key, r_key = compiled.params["ref_n"], compiled.params["ref_r"]  # the nonce
                assert element["rels"] == [{r_key: h} for h in element["path"][1::2]]
                assert element["xs"] == [{n_key: list(n)} for n in nodes[:-1]]
                assert element["ys"] == [{n_key: list(n)} for n in nodes[1:]]


def test_a_batch_of_no_single_side_is_an_error(tmp_path) -> None:
    uids, tenant, edges = ["m0", "m1"], {"m0": "a", "m1": "a"}, [(1, "R", "m0", "m1")]
    path = str(tmp_path / "graph.db")
    _write(path, uids, tenant, edges)
    compiled, plan = _plan("MATCH ANY SHORTEST (a:ModelInstance)-[:R]->+(b:ModelInstance) RETURN b")

    async def run() -> None:
        engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
        try:
            async with engine.connect() as connection:
                neighbours, _, _ = plan.callbacks(
                    connection, compiled.params, [(MI, "m0")], [(MI, "m1")]
                )
                assert await neighbours([(MI, "m0")]) == [((MI, "m0"), (MI, "m1"))]
                with pytest.raises(RuntimeError):
                    await neighbours([(MI, "m0"), (MI, "m1")])
        finally:
            await engine.dispose()

    asyncio.run(run())
