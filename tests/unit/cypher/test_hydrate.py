"""
tests/unit/cypher/test_hydrate.py -- ``cypher/hydrate.py`` and ``cypher/values.py`` without a
database (plans/cypher-sql-translator WP9; 00-maestro 4.6, D12, D19).

The hydration runs here on a fake ``AsyncConnection`` that answers the ``SELECT`` statements of
``compile/lookup.py`` from in-memory tables, so the references found, the statements issued
(one per table and batch of ``FRONTIER_BATCH`` keys), the references not found (D19) and the
memory used can be checked exactly. ``tests/sql/test_cypher_hydrate.py`` runs the same on
both engines, from translated queries.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import tracemalloc
from typing import Any

import pytest

from scinr.newton.cypher import check_parameters, translate
from scinr.newton.cypher.compile import ColumnKind
from scinr.newton.cypher.hydrate import hydrate, is_reference, relationship_element_id
from scinr.newton.cypher.values import CypherNode, CypherPath, CypherRelationship, CypherResult
from scinr.newton.exceptions import CypherUnsupportedError
from scinr.newton.navigation.sql._bfs import FRONTIER_BATCH, path_token
from scinr.newton.navigation.sql._walk import LABEL_SEP
from scinr.newton.sql.dialect import PostgresDialect, SqliteDialect, reference_key

K = ColumnKind
MI = "ModelInstance"

#: The nonce of the references of these tests (``run_compiled`` draws one per execution) and
#: the keys it gives: a reference is ``{"$n:<nonce>": [...]}``, never a bare ``"$n"``.
NONCE = "0123456789abcdef" * 2
GOLDEN_KEY = '["__global__","Golden"]'
N, R, P = (reference_key(tag, NONCE) for tag in ("$n", "$r", "$p"))


class _Result:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def mappings(self) -> _Result:
        return self

    def all(self) -> list[dict[str, Any]]:
        return self._rows


class FakeConnection:
    """Answers ``SELECT * FROM <table> WHERE <column> IN (...)`` from *tables*."""

    def __init__(self, tables: dict[str, list[dict[str, Any]]]) -> None:
        self.tables = tables
        self.statements: list[tuple[str, int]] = []

    async def execute(self, statement: Any) -> _Result:
        (table,) = statement.get_final_froms()
        column = statement.whereclause.left.name
        (values,) = statement.compile().params.values()
        self.statements.append((table.name, len(values)))
        wanted = set(values)
        return _Result([r for r in self.tables.get(table.name, []) if r[column] in wanted])


def _instance(uid: str, **props: Any) -> dict[str, Any]:
    return {"uid": uid, "tenant_id": "t", "model_class": "C", "props": props}


def _edge(id_: int, src: str, dst: str, rel_type: str = "R", **props: Any) -> dict[str, Any]:
    return {
        "id": id_,
        "tenant_id": "t",
        "type": rel_type,
        "src_label": MI,
        "src_key": src,
        "dst_label": MI,
        "dst_key": dst,
        "_ident": "",
        "props": props,
    }


def _n(key: str, label: str = MI) -> dict[str, Any]:
    return {N: [label, key]}


def _r(id_: int, tbl: str = "e") -> dict[str, Any]:
    return {R: [tbl, id_]}


def _run(conn: FakeConnection, rows: list[tuple], kinds: tuple, refs: tuple = ()) -> Any:
    return asyncio.run(hydrate(conn, rows, kinds, refs, nonce=NONCE))


def _graph() -> FakeConnection:
    return FakeConnection(
        {
            "model_instances": [_instance(f"m{i}", n=i) for i in range(4)],
            "edges": [_edge(1, "m0", "m1", w=1), _edge(2, "m1", "m2", "S"), _edge(3, "m2", "m9")],
            "catalog_models": [
                {"_key": GOLDEN_KEY, "tenant_id": "__global__", "name": "Golden", "props": {"x": 1}}
            ],
            "catalog_edges": [
                {
                    "id": 1,
                    "type": "AGGREGATES",
                    "src_label": "CatalogModel",
                    "src_key": GOLDEN_KEY,
                    "dst_label": "CatalogModel",
                    "dst_key": GOLDEN_KEY,
                    "tenant_id": "__global__",
                    "_ident": "",
                    "props": {"field_name": "self"},
                }
            ],
        }
    )


# ── References ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "value, expected",
    [
        (_n("m0"), True),
        (_r(1), True),
        (_r(1, "c"), True),
        ({P: [[MI, "m0"], ["e", 1], [MI, "m1"]]}, True),
        ({P: [[MI, "m0"]]}, True),
        ({N: [MI, "m0"], "x": 1}, False),  # one key only
        ({N: ["Nope", "m0"]}, False),  # not a label of newton
        ({N: [MI, 3]}, False),
        ({R: ["x", 1]}, False),
        ({R: ["e", True]}, False),
        ({R: ["e", "1"]}, False),
        ({P: [[MI, "m0"], ["e", 1]]}, False),  # ends with a relationship
        ({P: [[MI, "m0"], [MI, "m1"], [MI, "m2"]]}, False),
        ({"$q": [MI, "m0"]}, False),
        ([MI, "m0"], False),
        ('{"$n": ["ModelInstance", "m0"]}', False),
        # without the nonce of the execution (hardening): a map stored in the data
        ({"$n": [MI, "m0"]}, False),
        ({"$r": ["e", 1]}, False),
        ({"$p": [[MI, "m0"]]}, False),
        ({reference_key("$n", "f" * 32): [MI, "m0"]}, False),  # another execution's
        ({N.upper(): [MI, "m0"]}, False),
    ],
)
def test_reference_shapes(value: Any, expected: bool) -> None:
    assert is_reference(value, NONCE) is expected


def test_nodes_relationships_and_paths() -> None:
    conn = _graph()
    path = {P: [[MI, "m0"], ["e", 1], [MI, "m1"], ["e", 2], [MI, "m2"]]}
    back = {P: [[MI, "m1"], ["e", 1], [MI, "m0"]]}  # walked against the relationship
    rows = [(_n("m0"), _r(1), path, back, _r(1, "c"), "m0")]
    kinds = (K.NODE, K.RELATIONSHIP, K.PATH, K.PATH, K.RELATIONSHIP, K.SCALAR)
    (row,), missing = _run(conn, rows, kinds)
    assert missing == ()
    node, rel, walked, reversed_, catalog, scalar = row
    assert isinstance(node, CypherNode)
    assert (node.element_id, node.label, node.key) == (path_token((MI, "m0")), MI, "m0")
    assert node.labels == frozenset({MI}) and node["n"] == 0 and node.get("x", 5) == 5
    assert node.properties == {"uid": "m0", "tenant_id": "t", "model_class": "C", "n": 0}
    assert isinstance(rel, CypherRelationship)
    assert (rel.element_id, rel.type, rel.properties) == (f"e{LABEL_SEP}1", "R", {"w": 1})
    assert rel.start_node is node and rel.end_node.key == "m1"
    assert isinstance(walked, CypherPath) and len(walked) == 2
    assert [n.key for n in walked.nodes] == ["m0", "m1", "m2"]
    assert walked.relationships[0] is rel and list(walked)[1].type == "S"
    assert walked.start_node is node and walked.end_node.key == "m2"
    assert [n.key for n in reversed_.nodes] == ["m1", "m0"]
    assert reversed_.relationships[0].start_node.key == "m0"  # its own direction
    assert catalog.element_id == relationship_element_id("c", 1)
    assert catalog.start_node is catalog.end_node and catalog.start_node.label == "CatalogModel"
    assert scalar == "m0"


def test_references_inside_lists_and_maps_are_the_same_objects() -> None:
    conn = _graph()
    value = {"a": _n("m0"), "l": [_n("m0"), [_r(1)], {"deep": _n("m1")}], "s": "x", "k": 1}
    rows = [(value, [_n("m0"), None, 3], {N: [MI, "m0"], "x": 1})]
    (row,), missing = _run(conn, rows, (K.JSON, K.JSON, K.JSON))
    assert missing == ()
    mapping, listed, lookalike = row
    assert mapping["a"] is mapping["l"][0] is listed[0]
    assert mapping["l"][1][0].start_node is mapping["a"]
    assert mapping["l"][2]["deep"].key == "m1"
    assert (mapping["s"], mapping["k"], listed[1:]) == ("x", 1, [None, 3])
    assert lookalike == {N: [MI, "m0"], "x": 1}  # not a reference: a map


def test_only_the_columns_that_may_hold_references_are_searched() -> None:
    conn = _graph()
    forged = _n("m0")
    rows = [(forged, [forged], forged, f'{{"{N}": ["ModelInstance", "m0"]}}')]
    kinds = (K.JSON, K.JSON, K.NODE, K.SCALAR)
    (row,), _ = _run(conn, rows, kinds, (False, True, True, False))
    assert row[0] == forged  # a JSON column the compiler marks free of entities
    assert isinstance(row[1][0], CypherNode) and isinstance(row[2], CypherNode)
    assert row[3] == f'{{"{N}": ["ModelInstance", "m0"]}}'  # SCALAR: never decoded
    # An entity column read as JSON text is decoded.
    (row,), _ = _run(conn, [(f'{{"{N}": ["ModelInstance", "m1"]}}',)], (K.NODE,))
    assert row[0].key == "m1"
    assert _run(conn, [(None, None)], (K.NODE, K.JSON)) == ([(None, None)], ())
    with pytest.raises(ValueError):
        _run(conn, [(1,)], (K.JSON,), (True, False))


def test_parameters_cannot_forge_references() -> None:
    for value in ({"$n": [MI, "m0"]}, [{"a": {"$r": ["e", 1]}}], {"k": [{"$p": []}]}):
        with pytest.raises(CypherUnsupportedError) as info:
            translate("RETURN [$x] AS l", {"x": value}, dialect=SqliteDialect())
        assert info.value.reason == "unsupported" and "$x" in str(info.value)
    check_parameters({"x": {"a": "$n", "b": ["$r"]}, "y": "$p"})  # values may hold "$"
    # A value read from a parameter or from props is never a reference column.
    for dialect in (PostgresDialect(), SqliteDialect()):
        compiled = translate(
            "MATCH (n:ModelInstance) RETURN n, n.meta, $x AS x, [n, 1] AS l, properties(n)",
            {"x": {"a": 1}},
            dialect=dialect,
        )
        assert compiled.references == (True, False, False, True, False)
        compiled = translate(
            "MATCH p = (n:ModelInstance)-[:R*1..2]->(m) "
            "RETURN [x IN nodes(p) | x.n], [x IN nodes(p) | x], [x IN nodes(p) WHERE x.n > 1], "
            "[x IN [1, 2] | n], n[$k]",
            {"k": "$n"},
            dialect=dialect,
        )
        assert compiled.references == (False, True, True, True, False)


@pytest.mark.parametrize(
    "query",
    [
        "RETURN {`$n`: ['ModelInstance', 'm0']} AS m",
        "MATCH (a:ModelInstance) RETURN a {`$n`: ['ModelInstance', 'm0']} AS m",
        "MATCH (a:ModelInstance) RETURN {`$r`: ['e', 1], x: a} AS m",
        "MATCH (a:ModelInstance) RETURN a.`$p` AS m",
    ],
)
def test_a_query_cannot_write_a_reference_key(query: str) -> None:
    """4.6.1: a map key or property key of a query never starts with ``$``."""
    with pytest.raises(CypherUnsupportedError) as info:
        translate(query, {}, dialect=SqliteDialect())
    assert info.value.reason == "unsupported"


# ── D19: references not found ────────────────────────────────────────────────


def test_missing_references_are_none_and_reported(caplog: pytest.LogCaptureFixture) -> None:
    conn = _graph()
    gone = _n("m7")
    rows = [
        (gone, _r(9), _r(3), {P: [[MI, "m0"], ["e", 1], [MI, "m1"], ["e", 3], [MI, "m9"]]}),
        ([gone, _n("m0")], _r(1), None, {P: [[MI, "m0"]]}),
    ]
    kinds = (K.JSON, K.RELATIONSHIP, K.RELATIONSHIP, K.PATH)
    with caplog.at_level(logging.WARNING, logger="scinr.newton.cypher.hydrate"):
        hydrated, missing = _run(conn, rows, kinds)
    first, second = hydrated
    assert first == (None, None, None, None)  # edge 3 ends at m9, which does not exist
    assert second[0][0] is None and second[0][1].key == "m0"
    assert second[1].type == "R" and second[2] is None and len(second[3]) == 0
    assert missing == (path_token((MI, "m7")), f"e{LABEL_SEP}9", path_token((MI, "m9")))
    (record,) = [r for r in caplog.records if r.name == "scinr.newton.cypher.hydrate"]
    assert record.levelno == logging.WARNING and "3 entities" in record.getMessage()


# ── Statements and memory ────────────────────────────────────────────────────


def test_one_statement_per_table_for_repeated_references() -> None:
    conn = FakeConnection({"model_instances": [_instance(f"m{i}") for i in range(10)]})
    rows = [(_n(f"m{i % 10}"), [_n(f"m{(i + 1) % 10}")]) for i in range(1000)]
    hydrated, missing = _run(conn, rows, (K.NODE, K.JSON))
    assert len(hydrated) == 1000 and missing == ()
    assert conn.statements == [("model_instances", 10)]
    assert len({id(r[0]) for r in hydrated}) == 10  # one object per node
    # Relationships: their table, then the nodes (their ends in the same statement).
    conn = FakeConnection(
        {
            "model_instances": [_instance(f"m{i}") for i in range(11)],
            "edges": [_edge(i, f"m{i}", f"m{i + 1}") for i in range(10)],
        }
    )
    rows = [(_r(i % 10), _n("m0")) for i in range(1000)]
    _run(conn, rows, (K.RELATIONSHIP, K.NODE))
    assert conn.statements == [("edges", 10), ("model_instances", 11)]
    # More keys than FRONTIER_BATCH: one statement per batch.
    many = 2 * FRONTIER_BATCH + 100
    conn = FakeConnection({"model_instances": [_instance(f"m{i}") for i in range(many)]})
    _run(conn, [(_n(f"m{i}"),) for i in range(many)], (K.NODE,))
    assert [n for _, n in conn.statements] == [FRONTIER_BATCH, FRONTIER_BATCH, 100]
    # No reference, no statement.
    conn = FakeConnection({})
    assert _run(conn, [(1, [2], {"a": "b"})], (K.SCALAR, K.JSON, K.JSON)) == (
        [(1, [2], {"a": "b"})],
        (),
    )
    assert conn.statements == []


def _peak(rows: int) -> int:
    conn = FakeConnection({"model_instances": [_instance(f"m{i}", n=i) for i in range(10)]})
    data = [(_n(f"m{i % 10}"), [_n(f"m{(i + 3) % 10}"), i], i) for i in range(rows)]
    kinds = (K.NODE, K.JSON, K.SCALAR)
    gc.collect()
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        hydrated, _ = asyncio.run(hydrate(conn, data, kinds, nonce=NONCE))
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    assert len(hydrated) == rows
    return peak


def test_memory_grows_linearly_with_the_rows() -> None:
    """The peak of the hydration (its own allocations, the input rows excluded) for 4x the
    rows that reference the same 10 nodes is about 4x, never superlinear."""
    small, large = _peak(5_000), _peak(20_000)
    assert large < 4.6 * small, (small, large)
    assert large / 20_000 < 600  # bytes per row: the new row, its list, no copy per entity


# ── Values ───────────────────────────────────────────────────────────────────


def test_values_behave_like_the_driver_graph() -> None:
    a = CypherNode("A\x1ea", frozenset({"A"}), {"x": 1, "l": [1, 2]}, "A", "a")
    b = CypherNode("A\x1eb", frozenset({"A"}), {"x": 2}, "A", "b")
    r = CypherRelationship("e\x1e1", "KNOWS", {"w": 1}, a, b)
    p = CypherPath((a, b), (r,))
    assert a == CypherNode("A\x1ea", frozenset(), {}) and a != b and hash(a) == hash(a)
    assert a != CypherRelationship("A\x1ea", "T", {}, a, b)  # different kinds
    assert dict(a) == {"x": 1, "l": [1, 2]} and "x" in a and len(a) == 2
    assert list(a.keys()) == ["x", "l"] and list(a.values()) == [1, [1, 2]]
    assert r.nodes == (a, b) and r["w"] == 1 and r.get("z") is None
    assert len(p) == 1 and list(p) == [r] and (p.start_node, p.end_node) == (a, b)
    with pytest.raises(KeyError):
        _ = a["missing"]
    with pytest.raises(AttributeError):
        a.label = "B"  # type: ignore[misc]


def test_data_is_record_data_of_the_driver() -> None:
    """``CypherResult.data()`` against ``neo4j._data.RecordExporter`` (what
    ``neo4j.Record.data()`` uses) on the same values built with ``neo4j.graph``."""
    from neo4j._data import RecordExporter
    from neo4j.graph import Graph, Node, Path

    graph = Graph()
    na = Node(graph, "a", 1, ["A"], {"x": 1, "l": [1, 2]})
    nb = Node(graph, "b", 2, ["A"], {"x": 2})
    rel = graph.relationship_type("KNOWS")(graph, "r", 3, {"w": 1})
    rel._start_node, rel._end_node = na, nb
    driver_values = [na, rel, Path(na, rel), [na, {"k": rel}, (1, "s")], {"p": Path(nb)}, None]

    a = CypherNode("A\x1ea", frozenset({"A"}), {"x": 1, "l": [1, 2]}, "A", "a")
    b = CypherNode("A\x1eb", frozenset({"A"}), {"x": 2}, "A", "b")
    r = CypherRelationship("e\x1e1", "KNOWS", {"w": 1}, a, b)
    ours = [
        a,
        r,
        CypherPath((a, b), (r,)),
        [a, {"k": r}, (1, "s")],
        {"p": CypherPath((b,), ())},
        None,
    ]

    columns = tuple(f"c{i}" for i in range(len(ours)))
    expected = {
        c: RecordExporter().transform(v) for c, v in zip(columns, driver_values, strict=True)
    }
    assert CypherResult(columns, [tuple(ours)]).data() == [expected]
    assert CypherResult(("n",), []).data() == []


# ── Compiler: x IN [r] is r itself ───────────────────────────────────────────


@pytest.mark.parametrize("dialect", [PostgresDialect(), SqliteDialect()], ids=["pg", "sqlite"])
def test_the_guard_form_reads_the_relationship_itself(dialect) -> None:
    """``all(x IN [r] WHERE startNode(x).k ...)`` (the guard's form) compiles ``startNode(x)``
    as ``startNode(r)`` (a join by key), not as a node read back from a JSON reference, also
    when ``[r]`` is a shared operand of ``_compile_sharing``. It was 7 times larger."""
    match = "MATCH (a:Document)-[r]->(b) WHERE "
    tail = " RETURN type(r)"
    params = {"t": ["x", "y"]}

    def size(condition: str) -> int:
        compiled = translate(match + condition + tail, params, dialect=dialect)
        return len(str(compiled.statement.compile()))

    direct = size("startNode(r).tenant_id IN $t AND endNode(r).tenant_id IN $t")
    guard = size("all(x IN [r] WHERE startNode(x).tenant_id IN $t AND endNode(x).tenant_id IN $t)")
    assert guard < 2 * direct
