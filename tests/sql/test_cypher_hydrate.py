"""
tests/sql/test_cypher_hydrate.py -- Hydration of translated queries on both engines
(plans/cypher-sql-translator WP9; 00-maestro 4.6, D12, D18, D19).

``translate()`` -> the statement on an ``AsyncConnection`` -> ``cypher/hydrate.py`` on the
same connection -> ``CypherResult`` (what ``cypher/run.py`` will chain in WP10), on a SQLite
file and a disposable Postgres schema (``sql_backend``):

* round trip of a node of **every** node table (``sql/rows.py`` ``row_to_node``), of
  relationships of ``edges`` and ``catalog_edges``, of paths and of entities inside lists
  and maps, with the identity of D12 and ``data()``;
* D19: a node deleted between the query and its hydration is ``None`` and is reported in
  ``CypherResult.missing``;
* one statement per table (``before_cursor_execute``) for 1,000 rows that reference 10
  nodes;
* the entities read from lists inside expressions (``[x IN nodes(p) | x.k]``,
  ``type(r[-1])``, ``all(x IN [r] WHERE startNode(x)...)``...), ``UNWIND`` of a path and
  paths returned by a ``UNION`` inside ``CALL``, against Python oracles on random graphs;
* two compiler defects found while running the corpus with hydration: subqueries nested two
  levels deep that read an outer column (they lost their correlation), and the conditions of
  an unlabeled start node of a quantified path (compiled once per candidate label).
"""

from __future__ import annotations

import json
import logging
import random
from collections import Counter, deque
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
import sqlalchemy as sa

from scinr.newton.cypher import translate
from scinr.newton.cypher.compile import CompiledQuery
from scinr.newton.cypher.hydrate import hydrate
from scinr.newton.cypher.values import CypherNode, CypherPath, CypherRelationship, CypherResult
from scinr.newton.exceptions import CypherUnsupportedError
from scinr.newton.ingest.nodes import ROLE_TO_LABEL
from scinr.newton.navigation.sql._bfs import path_token
from scinr.newton.navigation.sql._walk import LABEL_SEP
from scinr.newton.sql import tables as T
from scinr.newton.sql.engine import get_async_engine, get_dialect_for_config, get_sync_engine
from scinr.newton.sql.names import CATALOG_LABELS, KEY_COLUMN, LABEL_TABLE
from scinr.newton.sql.rows import row_to_node
from scinr.newton.sql.schema import ensure_schema
from scinr.newton.sql.tables import LIST_COLUMNS
from tests.sql._cypher_harness import plain_references

MI = "ModelInstance"


# ── Running a query as execute_cypher will (WP10) ────────────────────────────


@contextmanager
def _counting() -> Iterator[list[str]]:
    """The SQL statements run on the async engine while the block runs."""
    statements: list[str] = []

    def count(conn: Any, cursor: Any, statement: str, *args: Any) -> None:
        statements.append(statement)

    engine = get_async_engine().sync_engine
    sa.event.listen(engine, "before_cursor_execute", count)
    try:
        yield statements
    finally:
        sa.event.remove(engine, "before_cursor_execute", count)


async def _result(
    query: str, params: dict[str, Any] | None = None, *, hydration: list[str] | None = None
) -> CypherResult:
    """``translate`` -> statement -> ``hydrate``, on one connection (D18); *hydration*
    receives the statements of the hydration alone."""
    compiled = translate(query, params, dialect=get_dialect_for_config())
    async with get_async_engine().connect() as conn:
        values = dict(compiled.params)
        if compiled.shortest is not None:
            values[compiled.shortest.param] = await compiled.shortest.find_paths(conn, values)
        rows = [tuple(r) for r in await conn.execute(compiled.statement, values)]
        if hydration is None:
            got, missing = await hydrate(
                conn, rows, compiled.hydration, compiled.references, nonce=compiled.nonce
            )
        else:
            with _counting() as statements:
                got, missing = await hydrate(
                    conn, rows, compiled.hydration, compiled.references, nonce=compiled.nonce
                )
            hydration.extend(statements)
        await conn.rollback()
    return CypherResult(compiled.columns, got, missing)


def _raw(compiled: CompiledQuery) -> list[tuple[Any, ...]]:
    with get_sync_engine().connect() as connection:
        rows = [
            plain_references(tuple(r), compiled.nonce)
            for r in connection.execute(compiled.statement, compiled.params)
        ]
        connection.rollback()
    return rows


# ── A node in every table ────────────────────────────────────────────────────


def _key(label: str) -> str:
    return f"k-{label}"


def _node_row(label: str) -> dict[str, Any]:
    """One row of the table of *label* with every typed column set and extra ``props``."""
    table_name = LABEL_TABLE[label]
    table = T.metadata.tables[table_name]
    lists = LIST_COLUMNS.get(table_name, frozenset())
    row: dict[str, Any] = {KEY_COLUMN[label]: _key(label)}
    for column in table.columns:
        name = column.name
        if name in row or name == "props" or name.startswith("_"):
            continue
        if name == "role":
            value: Any = "table"
        elif name in lists:
            value = [f"{name}-1", f"{name}-2"]
        elif isinstance(column.type, sa.Boolean):
            value = True
        elif isinstance(column.type, sa.Integer):
            value = 7
        else:
            value = f"{name}-{label}"
        row[name] = value
    row["props"] = {"extra": label, "nested": [1, 2.5, "x"], "flag": False}
    return row


def _write_graph() -> dict[str, dict[str, Any]]:
    """A node of every table, two ``R`` relationships between ModelInstances (``edges``) and
    a ``HAS_FIELD`` between catalog nodes (``catalog_edges``)."""
    ensure_schema()
    rows = {label: _node_row(label) for label in LABEL_TABLE}
    rows["Document"]["_key"] = _key("Document")
    with get_sync_engine().begin() as connection:
        for label, row in rows.items():
            connection.execute(sa.insert(T.metadata.tables[LABEL_TABLE[label]]), [row])
        connection.execute(
            sa.insert(T.model_instances),
            [{"uid": "m2", "tenant_id": "t", "props": {"n": 2}}],
        )
        connection.execute(
            sa.insert(T.edges),
            [
                {
                    "tenant_id": "t",
                    "type": "R",
                    "src_label": MI,
                    "src_key": _key(MI),
                    "dst_label": MI,
                    "dst_key": "m2",
                    "_ident": "",
                    "props": {"w": 1, "tags": ["a"]},
                },
                {
                    "tenant_id": "t",
                    "type": "S",
                    "src_label": MI,
                    "src_key": "m2",
                    "dst_label": MI,
                    "dst_key": _key(MI),
                    "_ident": "",
                    "props": {},
                },
            ],
        )
        connection.execute(
            sa.insert(T.catalog_edges),
            [
                {
                    "tenant_id": "t",
                    "type": "HAS_FIELD",
                    "src_label": "CatalogModel",
                    "src_key": _key("CatalogModel"),
                    "dst_label": "ModelField",
                    "dst_key": _key("ModelField"),
                    "_ident": "",
                    "props": {"required": True},
                }
            ],
        )
    return rows


def _stored(label: str) -> tuple[tuple[str, ...], dict[str, Any]]:
    """``row_to_node`` of the stored row (what the navigators return for that node)."""
    table = T.metadata.tables[LABEL_TABLE[label]]
    with get_sync_engine().connect() as connection:
        row = (
            connection.execute(sa.select(table).where(table.c[KEY_COLUMN[label]] == _key(label)))
            .mappings()
            .one()
        )
    return row_to_node(LABEL_TABLE[label], row)


async def test_nodes_of_every_table(sql_backend) -> None:
    rows = _write_graph()
    assert len(rows) == len(LABEL_TABLE) == 16
    for label in LABEL_TABLE:
        result = await _result(f"MATCH (n:{label}) WHERE n.extra = $l RETURN n", {"l": label})
        ((node,),) = result.rows
        labels, properties = _stored(label)
        assert isinstance(node, CypherNode)
        assert (node.label, node.key) == (label, _key(label))
        assert node.element_id == path_token((label, _key(label))) == f"{label}{LABEL_SEP}k-{label}"
        assert node.labels == frozenset(labels)
        assert node.properties == properties
        assert node["extra"] == label and node["nested"] == [1, 2.5, "x"] and node["flag"] is False
        assert not any(k.startswith("_") for k in node.properties)  # invariant I4
        for name in LIST_COLUMNS.get(LABEL_TABLE[label], ()):
            assert node[name] == [f"{name}-1", f"{name}-2"]
        assert result.data() == [{"n": properties}]
        assert result.missing == ()
        if label not in CATALOG_LABELS:
            assert node["tenant_id"] == f"tenant_id-{label}"
    structure = (await _result("MATCH (n:Table) RETURN n")).rows[0][0]
    assert structure.labels == frozenset({"StructureNode", ROLE_TO_LABEL["table"]})


async def test_relationships_of_both_tables(sql_backend) -> None:
    _write_graph()
    result = await _result(
        "MATCH (a:ModelInstance)-[r:R]->(b) RETURN r, a, b, elementId(r), elementId(a)"
    )
    ((r, a, b, rel_id, node_id),) = result.rows
    assert isinstance(r, CypherRelationship)
    assert (r.type, r.properties, r.element_id[:2]) == (
        "R",
        {"w": 1, "tags": ["a"]},
        f"e{LABEL_SEP}",
    )
    assert r.element_id == rel_id and a.element_id == node_id  # elementId() in SQL (D12)
    assert r.start_node is a and r.end_node is b and b.key == "m2"
    assert result.data()[0]["r"] == (dict(a), "R", dict(b))
    result = await _result(
        "MATCH (m:CatalogModel)-[r:HAS_FIELD]->(f:ModelField) RETURN r, m, f, elementId(r)"
    )
    ((r, m, f, rel_id),) = result.rows
    assert r.element_id == rel_id and r.element_id.startswith(f"c{LABEL_SEP}")
    assert (r.type, r.properties, r.start_node, r.end_node) == (
        "HAS_FIELD",
        {"required": True},
        m,
        f,
    )
    assert r.start_node is m


async def test_paths_lists_and_maps(sql_backend) -> None:
    _write_graph()
    result = await _result(
        "MATCH p = (a:ModelInstance {uid: $u})-[:R]->(b)-[:S]->(c) "
        "RETURN p, [a, b] AS l, {a: a, rs: relationships(p), n: 1, s: 's'} AS m, nodes(p) AS ns, "
        "[[a], {x: b}] AS deep, collect(a) AS c",
        {"u": _key(MI)},
    )
    ((p, listed, mapping, nodes, deep, collected),) = result.rows
    assert isinstance(p, CypherPath) and len(p) == 2
    assert [n.key for n in p.nodes] == [_key(MI), "m2", _key(MI)]
    assert [r.type for r in p.relationships] == ["R", "S"]
    assert p.nodes[0] is p.nodes[2] is listed[0] is mapping["a"] is nodes[0] is deep[0][0]
    assert mapping["rs"][0] is p.relationships[0] and (mapping["n"], mapping["s"]) == (1, "s")
    assert deep[1]["x"] is listed[1] and collected == [listed[0]]
    data = result.data()[0]
    a, b = dict(listed[0]), dict(listed[1])
    assert data["p"] == [a, "R", b, "S", a]
    assert data["m"]["rs"] == [(a, "R", b), (b, "S", a)]
    # Undirected: the path walks the relationship against its direction.
    result = await _result("MATCH p = (b:ModelInstance {uid: 'm2'})-[:R]-(a) RETURN p", {})
    ((p,),) = result.rows
    assert [n.key for n in p.nodes] == ["m2", _key(MI)]
    assert p.relationships[0].start_node.key == _key(MI)  # its own direction
    assert result.data() == [
        {"p": [{"tenant_id": "t", "uid": "m2", "n": 2}, "R", dict(p.nodes[1])]}
    ]


async def test_a_map_from_stored_data_is_not_a_reference(sql_backend) -> None:
    """A value that only looks like a reference (a map stored in ``props``) comes back as a
    map: the hydration only searches the columns the compiler marks (``references``)."""
    _write_graph()
    forged = {"$n": ["Document", _key("Document")]}
    with get_sync_engine().begin() as connection:
        connection.execute(
            sa.update(T.model_instances)
            .where(T.model_instances.c.uid == "m2")
            .values(props={"n": 2, "meta": forged})
        )
    result = await _result(
        "MATCH (n:ModelInstance {uid: 'm2'}) RETURN n.meta, properties(n).meta, [n.meta], n"
    )
    ((meta, again, listed, node),) = result.rows
    assert meta == again == forged and node["meta"] == forged
    # Inside a list that also holds entities it would be searched: the residual risk of
    # stored maps (Neo4j cannot store one) is documented in the WP9 notes.
    assert listed == [forged]


# ── D19 ──────────────────────────────────────────────────────────────────────


async def test_a_node_deleted_before_hydration_is_none_and_missing(sql_backend, caplog) -> None:
    _write_graph()
    compiled = translate(
        "MATCH p = (a:ModelInstance)-[r:R]->(b) RETURN a, b, r, p, [b, a] AS l, b.uid",
        {},
        dialect=get_dialect_for_config(),
    )
    async with get_async_engine().connect() as conn:
        rows = [tuple(r) for r in await conn.execute(compiled.statement, compiled.params)]
        await conn.rollback()
    with get_sync_engine().begin() as connection:  # deleted after the query, before hydration
        connection.execute(sa.delete(T.model_instances).where(T.model_instances.c.uid == "m2"))
    with caplog.at_level(logging.WARNING, logger="scinr.newton.cypher.hydrate"):
        async with get_async_engine().connect() as conn:
            got, missing = await hydrate(
                conn, rows, compiled.hydration, compiled.references, nonce=compiled.nonce
            )
            await conn.rollback()
    ((a, b, r, p, listed, uid),) = got
    assert isinstance(a, CypherNode) and a.key == _key(MI)
    assert (b, r, p) == (None, None, None)  # the end of r and of p is gone: all of them
    assert listed == [None, a] and uid == "m2"
    assert missing == (path_token((MI, "m2")),)
    assert any("not found" in rec.getMessage() for rec in caplog.records)
    assert CypherResult(compiled.columns, got, missing).missing == missing


async def test_same_transaction_on_postgres_sees_the_delete(sql_backend) -> None:
    """Postgres stays in READ COMMITTED (D19): a row deleted and committed by another
    connection after the query is missing in the hydration of the same transaction. SQLite
    reads one snapshot per transaction: the hydration still finds it there."""
    _write_graph()
    compiled = translate(
        "MATCH (n:ModelInstance {uid: 'm2'}) RETURN n", {}, dialect=get_dialect_for_config()
    )
    async with get_async_engine().connect() as conn:
        rows = [tuple(r) for r in await conn.execute(compiled.statement, compiled.params)]
        if sql_backend.backend == "postgres":
            with get_sync_engine().begin() as other:
                other.execute(sa.delete(T.model_instances).where(T.model_instances.c.uid == "m2"))
            got, missing = await hydrate(
                conn, rows, compiled.hydration, compiled.references, nonce=compiled.nonce
            )
            assert got == [(None,)] and missing == (path_token((MI, "m2")),)
        else:
            got, missing = await hydrate(
                conn, rows, compiled.hydration, compiled.references, nonce=compiled.nonce
            )
            assert got[0][0].key == "m2" and missing == ()
        await conn.rollback()


# ── One statement per table ──────────────────────────────────────────────────


async def test_one_statement_per_table(sql_backend) -> None:
    ensure_schema()
    with get_sync_engine().begin() as connection:
        connection.execute(
            sa.insert(T.model_instances),
            [{"uid": f"m{i}", "tenant_id": "t", "props": {"n": i}} for i in range(11)],
        )
        connection.execute(
            sa.insert(T.edges),
            [
                {
                    "tenant_id": "t",
                    "type": "R",
                    "src_label": MI,
                    "src_key": f"m{i}",
                    "dst_label": MI,
                    "dst_key": f"m{i + 1}",
                    "_ident": "",
                    "props": {},
                }
                for i in range(10)
            ],
        )
    statements: list[str] = []
    result = await _result(
        "UNWIND range(1, 100) AS i MATCH (n:ModelInstance) WHERE n.n < 10 RETURN i, n, [n] AS l",
        hydration=statements,
    )
    assert len(result.rows) == 1000 and len({r[1].key for r in result.rows}) == 10
    assert len(statements) == 1 and "model_instances" in statements[0]
    assert len({id(r[1]) for r in result.rows}) == 10
    # Relationships and paths: their table and the table of their ends, once each.
    statements.clear()
    result = await _result(
        "UNWIND range(1, 100) AS i MATCH p = (a:ModelInstance)-[r:R]->(b) RETURN i, r, p",
        hydration=statements,
    )
    assert len(result.rows) == 1000
    assert len(statements) == 2
    assert "edges" in statements[0] and "model_instances" in statements[1]
    # Scalars only: no statement.
    statements.clear()
    await _result("MATCH (n:ModelInstance) RETURN n.uid, [n.n]", hydration=statements)
    assert statements == []


# ── Entities read from lists inside expressions ──────────────────────────────


def _random_graph(rng: random.Random) -> tuple[list[str], dict[str, int], list[tuple]]:
    """ModelInstance ``m0``.. with ``n``; ``R``/``S`` relationships with cycles."""
    uids = [f"m{i}" for i in range(rng.randint(5, 7))]
    n = {u: rng.randint(0, 9) for u in uids}
    edges: list[tuple[str, str, str, int]] = []
    seen = set()
    for _ in range(rng.randint(len(uids), 2 * len(uids))):
        t, a, b = rng.choice("RS"), rng.choice(uids), rng.choice(uids)
        if (t, a, b) not in seen and a != b:
            seen.add((t, a, b))
            edges.append((t, a, b, rng.randint(0, 3)))
    ensure_schema()
    with get_sync_engine().begin() as connection:
        connection.execute(
            sa.insert(T.model_instances),
            [{"uid": u, "tenant_id": "t" if n[u] % 3 else "u", "props": {"n": n[u]}} for u in uids],
        )
        connection.execute(
            sa.insert(T.edges),
            [
                {
                    "tenant_id": "t",
                    "type": t,
                    "src_label": MI,
                    "src_key": a,
                    "dst_label": MI,
                    "dst_key": b,
                    "_ident": "",
                    "props": {"w": w},
                }
                for t, a, b, w in edges
            ],
        )
    return uids, n, edges


def _trails(
    edges: list[tuple], start: str, lo: int, hi: int
) -> list[tuple[list[str], list[tuple]]]:
    """``(nodes, relationships)`` of every directed trail of *lo*..*hi* hops from *start*."""
    out = []
    queue = deque([([start], [])])
    while queue:
        nodes, rels = queue.popleft()
        if len(rels) >= lo:
            out.append((nodes, rels))
        if len(rels) == hi:
            continue
        for e in edges:
            if e[1] == nodes[-1] and e not in rels:
                queue.append(([*nodes, e[2]], [*rels, e]))
    return out


def _json(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


@pytest.mark.parametrize("seed", range(3))
async def test_entities_of_lists_in_expressions(sql_backend, seed) -> None:
    rng = random.Random(seed)
    uids, n, edges = _random_graph(rng)
    u = rng.choice(uids)
    tenant = {x: "t" if n[x] % 3 else "u" for x in uids}
    query = (
        "MATCH p = (a:ModelInstance {uid: $u})-[rs:R|S*1..3]->(b) "
        "RETURN [x IN nodes(p) | x.n] AS ns, type(rs[-1]) AS last_type, "
        "head(nodes(p)).uid AS first, last(relationships(p)).w AS last_w, "
        "[r IN relationships(p) | startNode(r).uid + '>' + endNode(r).uid] AS hops, "
        "all(r IN rs WHERE type(r) = 'R') AS all_r, "
        "[x IN nodes(p) WHERE x.n > 4 | properties(x)] AS big, "
        "[x IN nodes(p) | x:ModelInstance] AS tests, [x IN nodes(p) | labels(x)] AS labels, "
        "[x IN nodes(p) | keys(x)] AS keys, [x IN nodes(p)[1..] | x {.n, t: x.tenant_id}] AS maps"
    )
    rows = (await _result(query, {"u": u})).rows
    want = Counter()
    for nodes, rels in _trails(edges, u, 1, 3):
        want[
            json.dumps(
                [
                    [n[x] for x in nodes],
                    rels[-1][0],
                    u,
                    rels[-1][3],
                    [f"{e[1]}>{e[2]}" for e in rels],
                    all(e[0] == "R" for e in rels),
                    [{"uid": x, "tenant_id": tenant[x], "n": n[x]} for x in nodes if n[x] > 4],
                    [True] * len(nodes),
                    [[MI]] * len(nodes),
                    [sorted(["uid", "tenant_id", "n"])] * len(nodes),
                    [{"n": n[x], "t": tenant[x]} for x in nodes[1:]],
                ],
                sort_keys=True,
            )
        ] += 1
    got = Counter(
        json.dumps(
            [
                r[0],
                r[1],
                r[2],
                r[3],
                r[4],
                bool(r[5]),
                [dict(x) for x in r[6]],
                [bool(t) for t in r[7]],
                r[8],
                [sorted(k) for k in r[9]],
                r[10],
            ],
            sort_keys=True,
        )
        for r in rows
    )
    assert got == want
    # The guard's form: all(x IN [r] WHERE startNode(x)...) reads r itself.
    query = (
        "MATCH (a:ModelInstance {uid: $u})-[r]->(b:ModelInstance) "
        "WHERE all(x IN [r] WHERE startNode(x).tenant_id IN $t AND endNode(x).tenant_id IN $t) "
        "RETURN b.uid, type(r)"
    )
    got = Counter(tuple(r) for r in (await _result(query, {"u": u, "t": ["t"]})).rows)
    want = Counter((e[2], e[0]) for e in edges if e[1] == u and tenant[u] == tenant[e[2]] == "t")
    assert got == want
    # Entities of collect() lists, merged (xs + ys) and UNWIND: properties again.
    query = (
        "MATCH (a:ModelInstance)-[:R]->(b:ModelInstance) "
        "WITH collect(DISTINCT a) AS xs, collect(DISTINCT b) AS ys "
        "UNWIND xs + ys AS x RETURN DISTINCT x.uid, x.n"
    )
    got = sorted(tuple(r) for r in (await _result(query)).rows)
    ends = {e[1] for e in edges if e[0] == "R"} | {e[2] for e in edges if e[0] == "R"}
    assert got == sorted((x, n[x]) for x in ends)
    got = (
        await _result(
            "MATCH (a:ModelInstance) WITH collect(a) AS xs "
            "RETURN [x IN xs WHERE x.n >= 5 | x.uid] AS big, [x IN xs | x][0].uid IS NOT NULL AS one"
        )
    ).rows
    assert sorted(got[0][0]) == sorted(x for x in uids if n[x] >= 5) and bool(got[0][1])


@pytest.mark.parametrize("seed", range(2))
async def test_unwind_of_a_path_and_paths_of_a_union(sql_backend, seed) -> None:
    rng = random.Random(10 + seed)
    uids, n, edges = _random_graph(rng)
    u = rng.choice(uids)
    trails = _trails(edges, u, 1, 2)
    rows = (
        await _result(
            "MATCH p = (a:ModelInstance {uid: $u})-[:R|S*1..2]->(b) UNWIND p AS q "
            "RETURN length(q), [x IN nodes(q) | x.uid]",
            {"u": u},
        )
    ).rows
    assert Counter((r[0], tuple(r[1])) for r in rows) == Counter(
        (len(rels), tuple(nodes)) for nodes, rels in trails
    )
    optional = (
        await _result(
            "MATCH (a:ModelInstance {uid: $u}) OPTIONAL MATCH p = (a)-[:NONE]->(b) "
            "UNWIND p AS q RETURN q",
            {"u": u},
        )
    ).rows
    assert optional == []  # UNWIND null: no row
    union = (
        "MATCH (a:ModelInstance {uid: $u}) CALL (a) { "
        "MATCH p = (a)-[:R]->(b) RETURN p UNION MATCH p = (a)-[:S]->(b) RETURN p } "
        "RETURN length(p), [x IN nodes(p) | x.uid], [r IN relationships(p) | type(r)], p"
    )
    if sql_backend.backend == "sqlite":  # CALL (a) {...} with a UNION: no LATERAL (D17)
        with pytest.raises(CypherUnsupportedError) as info:
            translate(union, {"u": u}, dialect=get_dialect_for_config())
        assert info.value.reason == "unsupported"
    else:
        rows = (await _result(union, {"u": u})).rows
        want = Counter((1, (u, e[2]), (e[0],)) for e in edges if e[1] == u)
        assert Counter((r[0], tuple(r[1]), tuple(r[2])) for r in rows) == want
        assert all(isinstance(r[3], CypherPath) for r in rows)
    # Computed paths: elements of collect(p).
    rows = (
        await _result(
            "MATCH p = (a:ModelInstance {uid: $u})-[:R|S*1..2]->(b) WITH collect(p) AS ps "
            "RETURN [q IN ps | length(q)] AS ls, [q IN ps | [x IN nodes(q) | x.n]] AS ns",
            {"u": u},
        )
    ).rows
    ((lengths, ns),) = rows
    assert Counter(lengths) == Counter(len(rels) for _, rels in trails)
    assert Counter(map(tuple, ns)) == Counter(tuple(n[x] for x in nodes) for nodes, _ in trails)


async def test_nested_subqueries_correlate_with_every_enclosing_query(sql_backend) -> None:
    """A subquery inside another (a slice or a comprehension inside a comprehension, or
    inside the one-row derived table of a large operand) reads the columns of the outer
    query: it used to add the outer table to its own FROM (a cross join)."""
    nodes = {
        "a": {"l": [1, 2, 3], "m": [5, 1, 7, 2], "n": 2},
        "b": {"l": [4], "m": [9, 3], "n": 3},
        "c": {"l": [0, 6], "m": [], "n": 0},
    }
    ensure_schema()
    with get_sync_engine().begin() as connection:
        connection.execute(
            sa.insert(T.model_instances),
            [{"uid": u, "tenant_id": "t", "props": props} for u, props in nodes.items()],
        )
    cases = [
        (
            "[x IN a.l | [y IN a.m WHERE y > a.n | y]]",
            lambda d: [[y for y in d["m"] if y > d["n"]] for _ in d["l"]],
        ),
        ("[x IN a.l | a.m[1..]]", lambda d: [d["m"][1:] for _ in d["l"]]),
        ("[x IN a.l[1..] | x + a.n]", lambda d: [x + d["n"] for x in d["l"][1:]]),
        (
            "[x IN a.l | any(y IN a.m WHERE y = a.n + x)]",
            lambda d: [any(y == d["n"] + x for y in d["m"]) for x in d["l"]],
        ),
        ("[x IN a.l | reverse(a.m)]", lambda d: [d["m"][::-1] for _ in d["l"]]),
        ("[x IN a.l | a.n IN a.m]", lambda d: [d["n"] in d["m"] for _ in d["l"]]),
        (
            "[x IN a.l | size([y IN a.m WHERE y < x + a.n])]",
            lambda d: [sum(y < x + d["n"] for y in d["m"]) for x in d["l"]],
        ),
    ]
    for expression, oracle in cases:
        rows = (await _result(f"MATCH (a:ModelInstance) RETURN a.uid, {expression}", {})).rows
        got = {r[0]: _json(r[1]) for r in rows}
        assert got == {u: oracle(d) for u, d in nodes.items()}, expression


@pytest.mark.parametrize("seed", range(2))
async def test_conditions_of_an_unlabeled_start_of_a_quantified_path(sql_backend, seed) -> None:
    """``(o)-[*]->(s)`` with conditions on ``o``: they are compiled once over the candidate
    labels (``paths._shared_start``), not once per label (the SQL of a corpus query was 1.6
    MB and over SQLite's 32,766 variables)."""
    rng = random.Random(20 + seed)
    uids, n, edges = _random_graph(rng)
    s = rng.choice(uids)
    query = (
        "MATCH (s:ModelInstance {uid: $s}) MATCH p = (o)-[r:R|S*1..2]->(s) "
        "WHERE any(l IN labels(o) WHERE l IN $labels) AND o.n > 3 "
        "AND (o.tenant_id IN $tenants OR any(x IN $tenants WHERE x IN coalesce(o.tl, []))) "
        "RETURN DISTINCT o.uid"
    )
    params = {"s": s, "labels": [MI, "Document"], "tenants": ["t"]}
    compiled = translate(query, params, dialect=get_dialect_for_config())
    assert len(str(compiled.statement.compile(dialect=get_sync_engine().dialect))) < 400_000
    rows = (await _result(query, params)).rows
    reversed_edges = [(t, b, a, w) for t, a, b, w in edges]
    want = {
        nodes[-1]
        for nodes, _ in _trails(reversed_edges, s, 1, 2)
        if n[nodes[-1]] > 3 and n[nodes[-1]] % 3
    }
    assert {r[0] for r in rows} == want


def test_compiled_queries_mark_reference_columns(sql_backend) -> None:
    """The flags of ``CompiledQuery.references`` on the queries above (both dialects)."""
    dialect = get_dialect_for_config()
    compiled = translate(
        "MATCH p = (a:ModelInstance)-[r:R]->(b) RETURN a, r, p, a.uid, [x IN nodes(p) | x.n], "
        "nodes(p), {k: a}, properties(a)",
        {},
        dialect=dialect,
    )
    assert compiled.references == (True, True, True, False, False, True, True, False)
    ensure_schema()
    assert _raw(compiled) == []
