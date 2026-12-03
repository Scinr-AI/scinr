"""
tests/sql/test_cypher_paths.py -- Quantified paths, variable-length relationships, named paths
and SHORTEST of the Cypher -> SQL translator (plans/cypher-sql-translator, WP8), on both
engines.

Each strategy of 00-maestro 4.5 is compared with an oracle on random graphs with cycles,
self-loops, parallel relationships and a hub (``sql_backend``: one SQLite file and one
disposable Postgres schema per test):

* enumeration (one row per trail): a Python enumeration of the trails of the graph;
* reach (``walk``): the former walk of ``_walk_oracle.py`` and the Python reach;
* SHORTEST: the callbacks of ``ShortestPlan`` with ``_bfs.shortest_path`` against the former
  CTE of ``_shortest_oracle.py`` (undirected) and a Python breadth-first search (directed),
  then the statement with the paths as its parameter.

The tree types (``HAS_STRUCTURE|HAS_CHILD``, ``IS_COMPOSED_OF``) and example 2 of 00-maestro
12 run on the golden scenario ``s8_tenants`` (``cypher_s8``).
"""

from __future__ import annotations

import json
import random
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest
import sqlalchemy as sa

from scinr.newton.cypher import translate
from scinr.newton.cypher.compile import CompiledQuery, paths
from scinr.newton.cypher.compile.paths import ShortestPlan
from scinr.newton.exceptions import CypherUnsupportedError
from scinr.newton.navigation.models import NodeSelector
from scinr.newton.navigation.sql import _bfs
from scinr.newton.navigation.sql._walk import PATH_SEP
from scinr.newton.navigation.sql.navigator import SqlGraphNavigator
from scinr.newton.sql import tables as T
from scinr.newton.sql.engine import get_async_engine, get_dialect_for_config, get_sync_engine
from scinr.newton.sql.schema import ensure_schema
from tests.sql._cypher_harness import cypher_s8, plain_references
from tests.sql._shortest_oracle import old_shortest_path
from tests.sql._walk_oracle import old_walk

FIXTURES = (cypher_s8,)

Node = tuple[str, str]
MI = "ModelInstance"


# ── Random graphs ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Edge:
    id: int
    type: str
    src: Node
    dst: Node
    k: int


@dataclass
class Graph:
    uids: list[str]
    n: dict[str, int]
    tenant: dict[str, str]
    edges: list[Edge]


def _random_graph(rng: random.Random) -> Graph:
    """ModelInstance nodes ``m0``.. with ``n`` and ``tenant_id``; ``R``/``S`` relationships
    with cycles, self-loops, parallel relationships (another ``_ident``) and a hub."""
    uids = [f"m{i}" for i in range(rng.randint(5, 8))]
    n = {u: rng.randint(0, 9) for u in uids}
    tenant = {u: rng.choice("ab") for u in uids}
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()

    def add(rel_type: str, a: str, b: str, ident: str = "") -> None:
        if (rel_type, a, b, ident) in seen:
            return
        seen.add((rel_type, a, b, ident))
        rows.append(
            {
                "tenant_id": tenant[a],
                "type": rel_type,
                "src_label": MI,
                "src_key": a,
                "dst_label": MI,
                "dst_key": b,
                "_ident": ident,
                "props": {"k": rng.randint(0, 1)},
            }
        )

    hub = uids[0]
    for u in uids[1:]:  # the hub, both ways for some
        add(rng.choice("RS"), hub, u)
        if rng.random() < 0.3:
            add("R", u, hub)
    for _ in range(rng.randint(len(uids), 2 * len(uids))):
        add(rng.choice("RS"), rng.choice(uids), rng.choice(uids))
    a, b = rng.sample(uids, 2)
    add("R", a, b, "p1")  # a parallel relationship
    add("R", a, b, "p2")
    add("S", b, b)  # a self-loop
    ensure_schema()
    with get_sync_engine().begin() as connection:
        for table in (T.edges, T.catalog_edges, T.model_instances):
            connection.execute(sa.delete(table))
        connection.execute(
            sa.insert(T.model_instances),
            [
                {"uid": u, "tenant_id": tenant[u], "model_class": "C", "props": {"n": n[u]}}
                for u in uids
            ],
        )
        connection.execute(sa.insert(T.edges), rows)
        stored = connection.execute(
            sa.select(
                T.edges.c.id, T.edges.c.type, T.edges.c.src_key, T.edges.c.dst_key, T.edges.c.props
            )
        ).all()
    edges = [
        Edge(int(r.id), r.type, (MI, r.src_key), (MI, r.dst_key), int(_json(r.props)["k"]))
        for r in stored
    ]
    return Graph(uids, n, tenant, edges)


def _json(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def _run(query: str, params: dict[str, Any] | None = None) -> list[tuple[Any, ...]]:
    compiled = translate(query, params, dialect=get_dialect_for_config())
    return _execute(compiled)


def _execute(compiled: CompiledQuery, extra: dict[str, Any] | None = None) -> list[tuple]:
    with get_sync_engine().connect() as connection:
        params = {**compiled.params, **(extra or {})}
        rows = [
            plain_references(tuple(r), compiled.nonce)
            for r in connection.execute(compiled.statement, params)
        ]
        connection.rollback()
    return rows


def _strategy(query: str, params: dict[str, Any] | None = None) -> str:
    """``"reach"`` or ``"enumeration"``: which CTE the statement uses."""
    compiled = translate(query, params, dialect=get_dialect_for_config())
    text = str(compiled.statement.compile(dialect=get_sync_engine().dialect))
    reach, enumeration = "__w" in text, "__enum" in text
    assert reach != enumeration, text
    return "reach" if reach else "enumeration"


# ── Python oracles ───────────────────────────────────────────────────────────

Step = Callable[[Node, Edge, Node], bool]


def _hops(graph: Graph, node: Node, direction: str, types: set[str] | None):
    for e in graph.edges:
        if types is not None and e.type not in types:
            continue
        if direction in ("out", "both") and e.src == node:
            yield e, e.dst
        if direction in ("in", "both") and e.dst == node:
            if direction == "both" and e.src == e.dst:
                continue  # a self-loop once (``edges_both``)
            yield e, e.src


def _trails(
    graph: Graph,
    start: Node,
    direction: str,
    types: set[str] | None,
    lo: int,
    hi: int,
    step: Step | None = None,
) -> list[tuple[Node, tuple[Any, ...]]]:
    """``(end, path)`` of every trail of ``lo..hi`` hops from *start* (*step*: condition of
    each hop); the path alternates nodes and relationships."""
    out: list[tuple[Node, tuple[Any, ...]]] = []

    def walk(node: Node, path: tuple[Any, ...], used: frozenset[int]) -> None:
        depth = len(used)
        if depth >= lo:
            out.append((node, path))
        if depth == hi:
            return
        for e, far in _hops(graph, node, direction, types):
            if e.id in used or (step is not None and not step(node, e, far)):
                continue
            walk(far, (*path, e, far), used | {e.id})

    walk(start, (start,), frozenset())
    return out


def _reach(
    graph: Graph,
    start: Node,
    direction: str,
    types: set[str] | None,
    lo: int,
    ok: Callable[[Node], bool],
) -> set[Node]:
    """Nodes reached by a trail of at least *lo* (0 or 1) hops whose nodes all pass *ok*."""
    if not ok(start):
        return {start} if lo == 0 else set()
    found = {start} if lo == 0 else set()
    seen = {start}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for _, far in _hops(graph, node, direction, types):
            if not ok(far):
                continue
            found.add(far)
            if far not in seen:
                seen.add(far)
                queue.append(far)
    return found


def _path_json(path: tuple[Any, ...]) -> list[list[Any]]:
    items: list[list[Any]] = []
    for element in path:
        items.append(list(element) if isinstance(element, tuple) else ["e", element.id])
    return items


# ── Enumeration ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("seed", range(4))
def test_enumeration_matches_the_trails(sql_backend, seed) -> None:
    rng = random.Random(seed)
    graph = _random_graph(rng)
    for u in rng.sample(graph.uids, 3):
        a = (MI, u)
        cases = [
            (
                "MATCH (a:ModelInstance {uid: $u})-[:R|S*1..3]->(b) RETURN b.uid",
                "out",
                {"R", "S"},
                1,
                3,
                None,
            ),
            (
                "MATCH (a:ModelInstance {uid: $u})-[:R*0..2]-(b) RETURN b.uid",
                "both",
                {"R"},
                0,
                2,
                None,
            ),
            ("MATCH (a:ModelInstance {uid: $u})<-[*2..3]-(b) RETURN b.uid", "in", None, 2, 3, None),
            (
                "MATCH (a:ModelInstance {uid: $u})((x)-[r:R|S]->(y) WHERE y.n >= x.n){1,3}(b) "
                "RETURN b.uid",
                "out",
                {"R", "S"},
                1,
                3,
                lambda x, e, y: graph.n[y[1]] >= graph.n[x[1]],
            ),
            (
                "MATCH (a:ModelInstance {uid: $u})((x WHERE x.tenant_id = 'a')-[:R|S]-"
                "(y WHERE y.tenant_id = 'a')){1,3}(b) RETURN b.uid",
                "both",
                {"R", "S"},
                1,
                3,
                lambda x, e, y: graph.tenant[x[1]] == "a" and graph.tenant[y[1]] == "a",
            ),
            (
                "MATCH (a:ModelInstance {uid: $u})-[:R|S*1..3 {k: 1}]->(b) RETURN b.uid",
                "out",
                {"R", "S"},
                1,
                3,
                lambda x, e, y: e.k == 1,
            ),
        ]
        for query, direction, types, lo, hi, step in cases:
            assert _strategy(query, {"u": u}) == "enumeration", query
            got = Counter(r[0] for r in _run(query, {"u": u}))
            want = Counter(end[1] for end, _ in _trails(graph, a, direction, types, lo, hi, step))
            assert got == want, (query, u)


@pytest.mark.parametrize("seed", range(3))
def test_named_paths_and_group_variables(sql_backend, seed) -> None:
    rng = random.Random(10 + seed)
    graph = _random_graph(rng)
    u = rng.choice(graph.uids)
    a = (MI, u)
    rows = _run(
        "MATCH p = (a:ModelInstance {uid: $u})-[r:R|S*0..2]-(b:ModelInstance) "
        "RETURN p, length(p), nodes(p), relationships(p), size(r), r, b.uid",
        {"u": u},
    )
    want = Counter()
    for end, path in _trails(graph, a, "both", {"R", "S"}, 0, 2):
        items = _path_json(path)
        nodes = [{"$n": list(x)} for x in path[0::2]]
        rels = [{"$r": ["e", e.id]} for e in path[1::2]]
        want[json.dumps([{"$p": items}, len(rels), nodes, rels, len(rels), rels, end[1]])] += 1
    got = Counter(
        json.dumps([_json(r[0]), r[1], _json(r[2]), _json(r[3]), r[4], _json(r[5]), r[6]])
        for r in rows
    )
    assert got == want
    # UNWIND of a relationship group variable gives the relationships back.
    rows = _run(
        "MATCH (a:ModelInstance {uid: $u})-[r:R|S*1..2]->(b) UNWIND r AS x "
        "RETURN b.uid, type(x), x.k, startNode(x).uid",
        {"u": u},
    )
    want = Counter()
    for end, path in _trails(graph, a, "out", {"R", "S"}, 1, 2):
        for e in path[1::2]:
            want[(end[1], e.type, e.k, e.src[1])] += 1
    assert Counter(rows) == want
    # A fixed relationship of the MATCH is never one of the path (uniqueness by the trail).
    rows = _run(
        "MATCH (a:ModelInstance {uid: $u})-[s:R]->(m)-[:R*1..2]->(b) RETURN m.uid, b.uid",
        {"u": u},
    )
    want = Counter()
    for end, path in _trails(graph, a, "out", {"R"}, 2, 3):  # 1 + (1..2) hops, all distinct
        want[(path[2][1], end[1])] += 1
    assert Counter(rows) == want
    # A named path with fixed parts on both sides of the quantified one.
    rows = _run(
        "MATCH p = (a:ModelInstance {uid: $u})-[:S]->(m)-[:R*1..2]->(b)-[:S]->(c) RETURN p",
        {"u": u},
    )
    want = Counter()
    for _, path in _trails(graph, a, "out", {"R", "S"}, 3, 4):
        kinds = [e.type for e in path[1::2]]
        if kinds[0] == "S" and kinds[-1] == "S" and all(t == "R" for t in kinds[1:-1]):
            want[json.dumps({"$p": _path_json(path)})] += 1
    assert Counter(json.dumps(_json(r[0])) for r in rows) == want


# ── Reach (walk) ─────────────────────────────────────────────────────────────


def _old_reach(start: sa.Select, direction: str, types: list[str] | None, lo: int) -> set[str]:
    cte = old_walk(
        start, max_hops=64, direction=direction, types=types, no_backtrack=direction == "both"
    )
    with get_sync_engine().connect() as connection:
        rows = connection.execute(sa.select(cte.c.key).where(cte.c.depth >= lo)).all()
    return {r[0] for r in rows}


@pytest.mark.parametrize("seed", range(4))
def test_reach_matches_the_former_walk(sql_backend, seed) -> None:
    rng = random.Random(20 + seed)
    graph = _random_graph(rng)
    for u in rng.sample(graph.uids, 3):
        a = (MI, u)
        start = sa.select(
            sa.literal(MI, sa.Text).label("label"), T.model_instances.c.uid.label("key")
        ).where(T.model_instances.c.uid == u)
        cases = [
            (
                "MATCH (a:ModelInstance {uid: $u})-[:R|S*1..]->(b) RETURN DISTINCT b.uid",
                "out",
                ["R", "S"],
                1,
            ),
            ("MATCH (a:ModelInstance {uid: $u})<-[:R*]-(b) RETURN DISTINCT b.uid", "in", ["R"], 1),
            ("MATCH (a:ModelInstance {uid: $u})-[*0..]-(b) RETURN DISTINCT b.uid", "both", None, 0),
            (
                "MATCH (a:ModelInstance {uid: $u})-[:S*0..]->(b) "
                "RETURN collect(DISTINCT b.uid) AS bs",
                "out",
                ["S"],
                0,
            ),
        ]
        for query, direction, types, lo in cases:
            assert _strategy(query, {"u": u}) == "reach", query
            rows = _run(query, {"u": u})
            got = set(_json(rows[0][0])) if "collect" in query else {r[0] for r in rows}
            assert len(rows) == (1 if "collect" in query else len(got))
            want = {
                n[1]
                for n in _reach(
                    graph, a, direction, set(types) if types else None, lo, lambda n: True
                )
            }
            assert got == want, (query, u)
            assert got == _old_reach(start, direction, types, lo), (query, u)
        # The inner nodes apply their WHERE (the guard's P*) at every step.
        query = (
            "MATCH (a:ModelInstance {uid: $u})((x WHERE x.tenant_id IN $t)-[:R|S]->"
            "(y WHERE y.tenant_id IN $t))+(b) RETURN DISTINCT b.uid"
        )
        assert _strategy(query, {"u": u, "t": ["a"]}) == "reach"
        got = {r[0] for r in _run(query, {"u": u, "t": ["a"]})}
        want = {
            n[1]
            for n in _reach(graph, a, "out", {"R", "S"}, 1, lambda n: graph.tenant[n[1]] == "a")
        }
        assert got == want, u
    # EXISTS {}: which starts reach a goal.
    v = rng.choice(graph.uids)
    query = (
        "MATCH (a:ModelInstance) WHERE EXISTS { (a)-[:R*1..]->(:ModelInstance {uid: $v}) } "
        "RETURN a.uid"
    )
    got = sorted(r[0] for r in _run(query, {"v": v}))
    want = sorted(
        x for x in graph.uids if (MI, v) in _reach(graph, (MI, x), "out", {"R"}, 1, lambda n: True)
    )
    assert got == want


def test_strategy_choice_and_limits(sql_backend) -> None:
    _random_graph(random.Random(0))
    # Without DISTINCT the paths count: enumeration, up to 12 hops (D14, cypher_max_enumeration_hops; was 6 before WP12).
    assert _strategy("MATCH (a:ModelInstance)-[:R*1..12]->(b) RETURN b.uid") == "enumeration"
    for query in (
        "MATCH (a:ModelInstance)-[:R*1..13]->(b) RETURN b.uid",
        "MATCH (a:ModelInstance)-[:R*]->(b) RETURN b.uid",
        # DISTINCT, but a walk could reach more than a trail with 2 hops or more.
        "MATCH (a:ModelInstance)-[:R*2..]->(b) RETURN DISTINCT b.uid",
        # DISTINCT, but undirected with 1 hop or more may end where it started.
        "MATCH (a:ModelInstance)-[:R*1..]-(b) RETURN DISTINCT b.uid",
        # A named path or a used group variable needs the paths.
        "MATCH p = (a:ModelInstance)-[:R*1..]->(b) RETURN DISTINCT length(p)",
        "MATCH (a:ModelInstance)-[r:R*1..]->(b) RETURN DISTINCT size(r)",
    ):
        with pytest.raises(CypherUnsupportedError) as info:
            translate(query, {}, dialect=get_dialect_for_config())
        assert info.value.reason == "limits", query
    # count(*) after the MATCH: the paths count; count(DISTINCT ...) they do not.
    assert _strategy("MATCH (a:ModelInstance)-[:R*1..3]->(b) RETURN count(*)") == "enumeration"
    assert _strategy("MATCH (a:ModelInstance)-[:R*1..]->(b) RETURN count(DISTINCT b)") == "reach"
    # A relationship condition always enumerates.
    assert (
        _strategy("MATCH (a:ModelInstance)-[:R*1..3 {k: 1}]->(b) RETURN DISTINCT b")
        == "enumeration"
    )


# ── Tree types and example 2 (s8_tenants) ────────────────────────────────────


def _children(graph: dict[str, Any], types: set[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for r in graph["relationships"]:
        if r["type"] in types:
            out.setdefault(r["from"], []).append(r["to"])
    return out


def _descendants(
    children: dict[str, list[str]], key: str, lo: int, hi: int
) -> list[tuple[str, int]]:
    found: list[tuple[str, int]] = []
    frontier, depth = [key], 0
    while frontier and depth <= hi:
        if depth >= lo:
            found.extend((k, depth) for k in frontier)
        frontier = [c for k in frontier for c in children.get(k, [])]
        depth += 1
    return found


def test_tree_types_use_the_walk(cypher_s8) -> None:
    db = cypher_s8
    children = _children(db.graph, {"HAS_STRUCTURE", "HAS_CHILD"})
    query = "MATCH (d:Document)-[:HAS_STRUCTURE|HAS_CHILD*1..]->(s) RETURN d.name, s.title"
    compiled = db.translate(query)
    # Tree types: with option A (WP14, on since 2026-12-02) the rows count, so the trails are
    # enumerated (up to 64 hops), and the walk only with DISTINCT. On a tree both give one row
    # per reached node.
    counted = "__enum" if paths._TREE_REACH_ONLY_WHEN_FREE else "__w"
    assert counted in str(compiled.statement.compile(dialect=db.engine.dialect))
    free = db.translate(query.replace("RETURN", "RETURN DISTINCT"))
    assert "__w" in str(free.statement.compile(dialect=db.engine.dialect))
    want = Counter(
        (d["props"]["name"], db.node(k)["props"].get("title"))
        for d in db.nodes("Document")
        for k, _ in _descendants(children, d["key"], 1, 64)
    )
    assert want and Counter(db.execute(compiled)) == want
    # [r*1..3] with r used as a list; *0..n (zero hops: the node itself).
    rows = db.run_cypher(
        "MATCH (d:Document)-[r:HAS_STRUCTURE|HAS_CHILD*1..3]->(s) RETURN d.name, s.title, size(r)"
    )
    want = Counter(
        (d["props"]["name"], db.node(k)["props"].get("title"), depth)
        for d in db.nodes("Document")
        for k, depth in _descendants(children, d["key"], 1, 3)
    )
    assert Counter(rows) == want
    rows = db.run_cypher("MATCH (s:StructureNode)-[:HAS_CHILD*0..1]->(t) RETURN s.title, t.title")
    child = _children(db.graph, {"HAS_CHILD"})
    want = Counter(
        (s["props"].get("title"), db.node(k)["props"].get("title"))
        for s in db.nodes("StructureNode")
        for k, _ in _descendants(child, s["key"], 0, 1)
    )
    assert Counter(rows) == want
    # A named path over tree types takes any bound (one trail per reached node).
    rows = db.run_cypher(
        "MATCH p = (doc:Document)-[:HAS_STRUCTURE]->(a:StructureNode)-[:HAS_CHILD*0..]->(t) "
        "RETURN t.title, length(p), size(nodes(p))"
    )
    want = Counter()
    for d in db.nodes("Document"):
        for root in _children(db.graph, {"HAS_STRUCTURE"}).get(d["key"], []):
            for k, depth in _descendants(child, root, 0, 64):
                want[(db.node(k)["props"].get("title"), depth + 1, depth + 2)] += 1
    assert Counter(rows) == want


SN = "StructureNode"


def _not_a_tree() -> Graph:
    """``HAS_CHILD`` (a tree type) on data that is not a tree: a ring ``s0 -> ... -> s4 ->
    s0`` and ``s6`` with two parents (``s1`` and ``s5``)."""
    pairs = [("s0", "s1"), ("s1", "s2"), ("s2", "s3"), ("s3", "s4"), ("s4", "s0")]
    pairs += [("s1", "s6"), ("s5", "s6"), ("s6", "s7")]
    uids = [f"s{i}" for i in range(8)]
    ensure_schema()
    with get_sync_engine().begin() as connection:
        for table in (T.edges, T.catalog_edges, T.structure_nodes):
            connection.execute(sa.delete(table))
        connection.execute(
            sa.insert(T.structure_nodes), [{"id": u, "tenant_id": "a", "props": {}} for u in uids]
        )
        rows = [
            {
                "tenant_id": "a",
                "type": "HAS_CHILD",
                "src_label": SN,
                "src_key": a,
                "dst_label": SN,
                "dst_key": b,
                "_ident": "",
                "props": {},
            }
            for a, b in pairs
        ]
        connection.execute(sa.insert(T.edges), rows)
        stored = connection.execute(
            sa.select(T.edges.c.id, T.edges.c.src_key, T.edges.c.dst_key)
        ).all()
    edges = [Edge(int(r.id), "HAS_CHILD", (SN, r.src_key), (SN, r.dst_key), 0) for r in stored]
    return Graph(uids, {}, {u: "a" for u in uids}, edges)


def test_tree_types_on_data_that_is_not_a_tree(sql_backend) -> None:
    """WP14, option A of the owner (on since 2026-12-02): over tree types the walk is taken
    only when the rows do not count. When they count, the enumeration gives one row per
    trail, as Neo4j does, also when the data breaks the tree assumption (the walk would give
    each end once per walk reaching it: in a ring of 5, ``*`` gives each node about 13
    times)."""
    graph = _not_a_tree()
    counted = [
        ("MATCH (a:StructureNode {id: $u})-[:HAS_CHILD*]->(b) RETURN b.id", "out", 1, 64),
        ("MATCH (a:StructureNode {id: $u})-[:HAS_CHILD*1..3]->(b) RETURN b.id", "out", 1, 3),
        ("MATCH (a:StructureNode {id: $u})<-[:HAS_CHILD*0..]-(b) RETURN b.id", "in", 0, 64),
        ("MATCH (a:StructureNode {id: $u})-[:HAS_CHILD*0..4]-(b) RETURN b.id", "both", 0, 4),
    ]
    for u in graph.uids:
        start = (SN, u)
        for query, direction, lo, hi in counted:
            assert _strategy(query, {"u": u}) == "enumeration", query
            got = Counter(r[0] for r in _run(query, {"u": u}))
            trails = _trails(graph, start, direction, {"HAS_CHILD"}, lo, hi)
            assert got == Counter(end[1] for end, _ in trails), (query, u)
        # DISTINCT: the rows do not count, the walk reaches the ends of the trails.
        query = "MATCH (a:StructureNode {id: $u})-[:HAS_CHILD*1..]->(b) RETURN DISTINCT b.id"
        assert _strategy(query, {"u": u}) == "reach"
        trails = _trails(graph, start, "out", {"HAS_CHILD"}, 1, 64)
        assert {r[0] for r in _run(query, {"u": u})} == {end[1] for end, _ in trails}, u
    query = "MATCH (a:StructureNode)-[:HAS_CHILD*1..]->(b) RETURN a.id, count(*)"
    assert _strategy(query) == "enumeration"
    want = {u: len(_trails(graph, (SN, u), "out", {"HAS_CHILD"}, 1, 64)) for u in graph.uids}
    assert dict(_run(query)) == {u: n for u, n in want.items() if n}


def _child_keys(graph: Graph, key: str) -> list[str]:
    return [e.dst[1] for e in graph.edges if e.src == (SN, key)]


def test_enumeration_starts_from_the_bound_nodes(sql_backend) -> None:
    """WP14, option A (c): when the first node of an enumerated quantified pattern is bound by
    an earlier clause or reached by a relationship, the enumeration starts from the distinct
    nodes of the layer so far (``SELECT DISTINCT``), not from every candidate. Same rows as
    the trails of the oracle, on data that is not a tree, with the multiplicity of the rows
    before the pattern (a node reached twice starts twice)."""
    graph = _not_a_tree()

    def trails_from(key: str, lo: int, hi: int) -> list[tuple[Node, tuple[Any, ...]]]:
        return _trails(graph, (SN, key), "out", {"HAS_CHILD"}, lo, hi)

    for u in graph.uids:
        children = _child_keys(graph, u)
        # bound by an earlier MATCH, reached through a relationship
        query = (
            "MATCH (p:StructureNode {id: $u})-[:HAS_CHILD]->(a) "
            "MATCH (a)-[:HAS_CHILD*1..3]->(b) RETURN a.id, b.id"
        )
        want = Counter((c, end[1]) for c in children for end, _ in trails_from(c, 1, 3))
        assert Counter(_run(query, {"u": u})) == want, (query, u)
        # reached by a relationship of the same MATCH; *0.. includes a itself
        query = (
            "MATCH (p:StructureNode {id: $u})-[:HAS_CHILD]->(a)-[:HAS_CHILD*0..2]->(b) "
            "RETURN a.id, b.id"
        )
        want = Counter((c, end[1]) for c in children for end, _ in trails_from(c, 0, 2))
        assert Counter(_run(query, {"u": u})) == want, (query, u)
        # a alone in an earlier MATCH, filtered by its WHERE (in the layer, not in a's pattern)
        query = "MATCH (a:StructureNode) WHERE a.id = $u MATCH (a)-[:HAS_CHILD*]->(b) RETURN b.id"
        want = Counter(end[1] for end, _ in trails_from(u, 1, 64))
        assert Counter(r[0] for r in _run(query, {"u": u})) == want, (query, u)
        # a named path from a bound node
        query = (
            "MATCH (p:StructureNode {id: $u})-[:HAS_CHILD]->(a) "
            "MATCH q = (a)-[:HAS_CHILD*1..2]->(b) RETURN length(q), b.id"
        )
        want = Counter(
            ((len(path) - 1) // 2, end[1]) for c in children for end, path in trails_from(c, 1, 2)
        )
        assert Counter(_run(query, {"u": u})) == want, (query, u)
    # every node with a parent; s6 has two parents, so its trails count twice
    query = (
        "MATCH (p:StructureNode)-[:HAS_CHILD]->(a) MATCH (a)-[:HAS_CHILD*1..2]->(b) "
        "RETURN a.id, count(*)"
    )
    want: Counter[str] = Counter()
    for e in graph.edges:
        want[e.dst[1]] += len(trails_from(e.dst[1], 1, 2))
    assert dict(_run(query)) == {k: n for k, n in want.items() if n}
    # COUNT { } from a node of the enclosing query: the start reads the outer row
    query = (
        "MATCH (p:StructureNode) RETURN p.id, "
        "COUNT { MATCH (p)-[:HAS_CHILD]->(a)-[:HAS_CHILD*1..2]->(b) RETURN b } AS n"
    )
    want = {u: sum(len(trails_from(c, 1, 2)) for c in _child_keys(graph, u)) for u in graph.uids}
    assert dict(_run(query)) == want
    # the SQL: the bound start is a SELECT DISTINCT over the layer; a first node alone in
    # the FROM keeps the start of its own conditions
    dialect = get_sync_engine().dialect

    def sql(query: str) -> str:
        compiled = translate(query, {"u": "s0"}, dialect=get_dialect_for_config())
        return str(compiled.statement.compile(dialect=dialect))

    bound = sql(
        "MATCH (p:StructureNode {id: $u})-[:HAS_CHILD]->(a) "
        "MATCH (a)-[:HAS_CHILD*1..3]->(b) RETURN b.id"
    )
    assert "__enum" in bound and "SELECT DISTINCT" in bound
    alone = sql("MATCH (a:StructureNode {id: $u})-[:HAS_CHILD*1..3]->(b) RETURN b.id")
    assert "__enum" in alone and "SELECT DISTINCT" not in alone


def test_bound_start_in_other_contexts(sql_backend) -> None:
    """Option A (c) where the layer before the pattern is not only tables (a quantified
    pattern, a WITH, an OPTIONAL MATCH whose first node may be null): same rows as the
    oracle, whether or not the start can be correlated."""
    graph = _not_a_tree()

    def trails_from(key: str, lo: int, hi: int) -> list[tuple[Node, tuple[Any, ...]]]:
        return _trails(graph, (SN, key), "out", {"HAS_CHILD"}, lo, hi)

    for u in graph.uids:
        # chained in two MATCH clauses (no uniqueness between them)
        query = (
            "MATCH (p:StructureNode {id: $u})-[:HAS_CHILD*1..2]->(a) "
            "MATCH (a)-[:HAS_CHILD*1..2]->(b) RETURN a.id, b.id"
        )
        want = Counter(
            (end[1], far[1])
            for end, _ in trails_from(u, 1, 2)
            for far, _ in trails_from(end[1], 1, 2)
        )
        assert Counter(_run(query, {"u": u})) == want, (query, u)
        # through a WITH
        query = (
            "MATCH (p:StructureNode {id: $u})-[:HAS_CHILD]->(a) WITH a "
            "MATCH (a)-[:HAS_CHILD*1..2]->(b) RETURN a.id, b.id"
        )
        want = Counter(
            (c, end[1]) for c in _child_keys(graph, u) for end, _ in trails_from(c, 1, 2)
        )
        assert Counter(_run(query, {"u": u})) == want, (query, u)
    # OPTIONAL MATCH: the first node of the pattern may be null
    query = (
        "MATCH (p:StructureNode) OPTIONAL MATCH (p)-[:HAS_CHILD]->(a) "
        "OPTIONAL MATCH (a)-[:HAS_CHILD*1..2]->(b) RETURN p.id, a.id, b.id"
    )
    want = Counter()
    for u in graph.uids:
        children = _child_keys(graph, u)
        if not children:
            want[(u, None, None)] += 1
        for c in children:
            ends = [end[1] for end, _ in trails_from(c, 1, 2)] or [None]
            for end in ends:
                want[(u, c, end)] += 1
    assert Counter(_run(query)) == want
    # the same, *0..: a null a reaches nothing (not itself)
    query = query.replace("*1..2", "*0..1")
    want = Counter()
    for u in graph.uids:
        children = _child_keys(graph, u)
        if not children:
            want[(u, None, None)] += 1
        for c in children:
            for end, _ in trails_from(c, 0, 1):
                want[(u, c, end[1])] += 1
    assert Counter(_run(query)) == want


def test_example_2(cypher_s8) -> None:
    """00-maestro 12, example 2: no StructureNode is the source of IS_COMPOSED_OF."""
    db = cypher_s8
    query = (
        "MATCH (s:StructureNode)(()-[:IS_COMPOSED_OF]->()){1,3}(c) RETURN s.title, c.title LIMIT 5"
    )
    assert db.run_cypher(query) == []
    guarded = (
        "MATCH (s:StructureNode WHERE s.tenant_id IN $__scope_tenants)"
        "((__n0 WHERE (__n0.tenant_id IN $__scope_tenants OR (__n0.tenant_id IS NULL AND "
        "__n0:CatalogModel|EntityLabel|ModelField|Theme)))-[:IS_COMPOSED_OF]->"
        "(__n1 WHERE (__n1.tenant_id IN $__scope_tenants OR (__n1.tenant_id IS NULL AND "
        "__n1:CatalogModel|EntityLabel|ModelField|Theme)))){1,3}"
        "(c WHERE (c.tenant_id IN $__scope_tenants OR (c.tenant_id IS NULL AND "
        "c:CatalogModel|EntityLabel|ModelField|Theme))) RETURN s.title, c.title LIMIT 5"
    )
    compiled = db.translate(guarded, {"__scope_tenants": ["golden-b", "__public__"]})
    # Tree type: the rows count, so with option A of WP14 (on) trails, "__enum" (else reach).
    counted = "__enum" if paths._TREE_REACH_ONLY_WHEN_FREE else "__w"
    assert counted in str(compiled.statement.compile(dialect=db.engine.dialect))
    assert db.execute(compiled) == []
    # The same pattern from the documents (IS_COMPOSED_OF is Document -> Document).
    composed = _children(db.graph, {"IS_COMPOSED_OF"})
    rows = db.run_cypher(
        guarded.replace("(s:StructureNode", "(s:Document").replace(
            "s.title, c.title", "s.name, c.name"
        ),
        {"__scope_tenants": ["golden-b", "__public__"]},
    )
    tenants = {"golden-b", "__public__"}
    want = Counter(
        (d["props"]["name"], db.node(k)["props"]["name"])
        for d in db.nodes("Document", lambda p: p.get("tenant_id") in tenants)
        for k, _ in _descendants(composed, d["key"], 1, 3)
        if db.node(k)["props"].get("tenant_id") in tenants
    )
    assert want and Counter(rows) == want


# ── SHORTEST ─────────────────────────────────────────────────────────────────


async def _find(compiled: CompiledQuery) -> list[dict[str, Any]]:
    plan = compiled.shortest
    assert isinstance(plan, ShortestPlan)
    async with get_async_engine().connect() as connection:
        found = await plan.find_paths(connection, compiled.params)
        await connection.rollback()
    return found


def _bfs_paths(
    graph: Graph,
    a: Node,
    b: Node,
    direction: str,
    types: set[str],
    ok: Callable[[Node], bool],
    hi: int,
):
    """``(length, smallest path string)`` of the shortest paths from *a* to *b* (inner nodes
    pass *ok*), as ``_bfs`` defines the tie-break; ``None`` when there is none."""
    best: dict[Node, str] = {a: _bfs.path_token(a)}
    frontier = [a]
    for depth in range(1, hi + 1):
        nxt: dict[Node, str] = {}
        for node in frontier:
            if node != a and not ok(node):
                continue
            for _, far in _hops(graph, node, direction, types):
                if far in best:
                    continue
                text = best[node] + PATH_SEP + _bfs.path_token(far)
                if far not in nxt or text < nxt[far]:
                    nxt[far] = text
        if b in nxt:
            return depth, nxt[b]
        best.update(nxt)
        frontier = sorted(nxt)
    return None


def _tokens(element: dict[str, Any]) -> tuple[int, str]:
    nodes = [tuple(x) for x in element["path"][0::2]]
    return len(nodes) - 1, PATH_SEP.join(_bfs.path_token(n) for n in nodes)  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", range(5))
async def test_shortest_callbacks_match_the_former_cte(sql_backend, seed) -> None:
    rng = random.Random(30 + seed)
    graph = _random_graph(rng)
    nav = SqlGraphNavigator()
    await nav.connect()
    try:
        dialect = get_dialect_for_config()
        for _ in range(6):
            u, v = rng.sample(graph.uids, 2)
            query = (
                "MATCH p = ANY SHORTEST (a:ModelInstance {uid: $u})-[:R|S]-{1,6}"
                "(b:ModelInstance {uid: $v}) RETURN p"
            )
            found = await _find(translate(query, {"u": u, "v": v}, dialect=dialect))
            old = await old_shortest_path(
                nav,
                NodeSelector(type=MI, key="uid", value=u),
                NodeSelector(type=MI, key="uid", value=v),
                max_hops=6,
                edge_types=["R", "S"],
            )
            if old is None:
                assert found == []
                continue
            assert len(found) == 1
            length, _ = _tokens(found[0])
            assert length == old.length
            assert [n[1] for n in found[0]["path"][0::2]] == [
                n.properties["uid"] for n in old.nodes
            ]
            # Scoped: the inner nodes inside tenant "a" (the guard's P*), ends in "a" too.
            if graph.tenant[u] == graph.tenant[v] == "a":
                scoped = (
                    "MATCH p = ANY SHORTEST (a:ModelInstance {uid: $u})((x WHERE x.tenant_id = 'a')"
                    "-[:R|S]-(y WHERE y.tenant_id = 'a')){1,6}(b:ModelInstance {uid: $v}) RETURN p"
                )
                found = await _find(translate(scoped, {"u": u, "v": v}, dialect=dialect))
                old = await old_shortest_path(
                    nav,
                    NodeSelector(type=MI, key="uid", value=u),
                    NodeSelector(type=MI, key="uid", value=v),
                    max_hops=6,
                    edge_types=["R", "S"],
                    tenant_id="a",
                )
                got = [n[1] for n in found[0]["path"][0::2]] if found else None
                assert got == ([n.properties["uid"] for n in old.nodes] if old else None)
    finally:
        await nav.close()


@pytest.mark.parametrize("seed", range(5))
async def test_directed_shortest_and_the_statement(sql_backend, seed) -> None:
    rng = random.Random(40 + seed)
    graph = _random_graph(rng)
    dialect = get_dialect_for_config()
    for _ in range(6):
        u, v = rng.sample(graph.uids, 2)
        params = {"u": u, "v": v}
        query = (
            "MATCH p = ANY SHORTEST (a:ModelInstance {uid: $u})-[r:R|S]->+(b:ModelInstance {uid: $v}) "
            "WHERE a.n >= 0 RETURN p, length(p), size(r), [x IN r | x] AS rs, b.uid"
        )
        compiled = translate(query, params, dialect=dialect)
        found = await _find(compiled)
        want = _bfs_paths(graph, (MI, u), (MI, v), "out", {"R", "S"}, lambda n: True, 64)
        assert [_tokens(f) for f in found] == ([want] if want else [])
        plan = compiled.shortest
        rows = _execute(compiled, {plan.param: found})
        if not found:
            assert rows == []
            continue
        element = found[0]
        (row,) = rows
        assert _json(row[0]) == {"$p": element["path"]}
        assert row[1] == row[2] == len(element["rels"])
        assert _json(row[3]) == plain_references(element["rels"], compiled.nonce)
        assert row[4] == v
        # Every hop is a relationship of the pattern, oriented from a to b, the smallest id.
        nodes = element["path"][0::2]
        for (tbl, id_), x, y in zip(element["path"][1::2], nodes, nodes[1:], strict=False):
            candidates = [
                e.id
                for e in graph.edges
                if e.type in ("R", "S") and e.src == tuple(x) and e.dst == tuple(y)
            ]
            assert tbl == "e" and id_ == min(candidates)
    # Without the plan's paths the statement returns nothing.
    assert (
        _execute(
            translate(
                "MATCH ANY SHORTEST (a:ModelInstance)-[:R]-+(b:ModelInstance) RETURN a, b",
                {},
                dialect=dialect,
            )
        )
        == []
    )


async def test_shortest_zero_hops_and_cycles(sql_backend) -> None:
    graph = _random_graph(random.Random(7))
    dialect = get_dialect_for_config()
    u = graph.uids[1]
    compiled = translate(
        "MATCH p = ANY SHORTEST (a:ModelInstance {uid: $u})-[:R|S]-{0,3}(b:ModelInstance {uid: $u}) "
        "RETURN p",
        {"u": u},
        dialect=dialect,
    )
    found = await _find(compiled)
    assert found == [
        {
            "a_label": MI,
            "a_key": u,
            "b_label": MI,
            "b_key": u,
            "path": [[MI, u]],
            "rels": [],
            "xs": [],
            "ys": [],
        }
    ]
    rows = _execute(compiled, {compiled.shortest.param: found})
    assert [_json(r[0]) for r in rows] == [{"$p": [[MI, u]]}]
    cycle = translate(
        "MATCH ANY SHORTEST (a:ModelInstance {uid: $u})-[:R|S]-+(b:ModelInstance {uid: $u}) "
        "RETURN b",
        {"u": u},
        dialect=dialect,
    )
    with pytest.raises(CypherUnsupportedError) as info:
        await _find(cycle)
    assert info.value.reason == "phase_b"
