"""
tests/cypher/test_execute_neo4j.py -- ``execute_cypher`` on Neo4j (plans/cypher-sql-translator
WP10; 00-maestro D7, D12, 4.6).

Runs against the disposable Neo4j container of the golden harness (``tests/golden/_runner.py``,
port 7698; the database is wiped first). Without ``SCINR_GOLDEN_ALLOW_WIPE=1``,
``PYTHONHASHSEED=0`` and the containers, every test is skipped, which does not count as passing:

    SCINR_GOLDEN_ALLOW_WIPE=1 PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/cypher/test_execute_neo4j.py -q

The query runs as written; nodes, relationships and paths of the driver come back as
``CypherNode``, ``CypherRelationship`` and ``CypherPath`` with the portable identity of D12.
"""

from __future__ import annotations

import pytest

from scinr.newton.cypher.values import CypherNode, CypherPath, CypherRelationship
from scinr.newton.exceptions import NavigationError
from scinr.newton.navigation.neo4j.navigator import Neo4jGraphNavigator
from tests.golden import _runner

DOC_KEY = '["acme","a.txt",1]'


@pytest.fixture
async def nav():
    try:
        _runner.guard()
        _runner.wipe_databases()
    except _runner.GoldenUnavailable as exc:
        pytest.skip(f"Neo4j golden container unavailable: {exc}")
    _runner.configure_harness()
    navigator = Neo4jGraphNavigator()
    await navigator.connect()
    try:
        driver = navigator._live_driver()
        async with driver.session(database=_runner.NEO4J_DATABASE) as session:
            await session.run(
                "CREATE (d:Document {tenant_id: 'acme', path: 'a.txt', version: 1, name: 'a'})"
                "-[:HAS_STRUCTURE {w: 1}]->(s:StructureNode {id: 's1', title: 'T'})"
                "-[:HAS_CHILD]->(c:StructureNode {id: 's2', title: 'U'}) "
                "CREATE (:Mystery {x: 1})"
            )
        yield navigator
    finally:
        await navigator.close()


async def test_nodes_relationships_and_paths_are_converted(nav) -> None:
    result = await nav.execute_cypher(
        "MATCH p = (d:Document)-[r:HAS_STRUCTURE]->(s:StructureNode)-[:HAS_CHILD]->(c) "
        "RETURN d, r, s, p, [d, c] AS ends, s.title AS title, d.version = 1 AS first"
    )
    assert result.columns == ("d", "r", "s", "p", "ends", "title", "first")
    assert result.missing == ()
    ((d, r, s, p, ends, title, first),) = result.rows
    assert isinstance(d, CypherNode) and isinstance(r, CypherRelationship)
    assert d.labels == frozenset({"Document"})
    assert (d.label, d.key) == ("Document", DOC_KEY)  # node_identity + encode_key (D12)
    assert (s.label, s.key) == ("StructureNode", "s1") and s["title"] == "T"
    assert d.element_id and d.element_id != s.element_id
    assert r.type == "HAS_STRUCTURE" and r["w"] == 1
    assert (r.start_node, r.end_node) == (d, s)
    assert isinstance(p, CypherPath) and len(p) == 2
    assert [n.key for n in p.nodes] == [DOC_KEY, "s1", "s2"]
    assert [x.key for x in ends] == [DOC_KEY, "s2"]
    assert ends[0] is d and p.nodes[1] is s  # one object per entity
    assert (title, first) == ("T", True)
    data = result.data()[0]
    assert data["d"]["path"] == "a.txt" and data["r"][1] == "HAS_STRUCTURE"
    assert data["p"][1] == "HAS_STRUCTURE" and data["p"][3] == "HAS_CHILD"


async def test_a_node_without_a_known_identity_has_no_label_or_key(nav) -> None:
    ((node,),) = (await nav.execute_cypher("MATCH (m:Mystery) RETURN m")).rows
    assert node.labels == frozenset({"Mystery"}) and node["x"] == 1
    assert (node.label, node.key) == (None, None)
    assert node.element_id


async def test_parameters_max_rows_and_a_bare_relationship(nav) -> None:
    result = await nav.execute_cypher(
        "MATCH ()-[r]->() RETURN r, type(r) AS t ORDER BY t", max_rows=1
    )
    assert len(result.rows) == 2
    assert result.rows[0][0].type == result.rows[0][1]
    assert isinstance(result.rows[0][0].start_node, CypherNode)
    result = await nav.execute_cypher(
        "MATCH (s:StructureNode {id: $id}) RETURN s.title AS title", {"id": "s2"}
    )
    assert result.rows == [("U",)]
    assert (await nav.execute_cypher("MATCH (n:Nope) RETURN n")).rows == []


async def test_writes_and_bad_limits_are_refused(nav) -> None:
    with pytest.raises(NavigationError):
        await nav.execute_cypher("MATCH (n) SET n.x = 1")
    with pytest.raises(NavigationError):
        await nav.execute_cypher("MATCH (n) RETURN n", max_rows=-1)
    with pytest.raises(NavigationError) as info:
        await nav.execute_cypher("MATC (n) RETURN n")
    assert info.value.code and info.value.code.startswith("Neo.ClientError")


async def test_a_scoped_navigator_refuses_execute_cypher(nav) -> None:
    with pytest.raises(NavigationError, match="scoped"):
        await nav.scoped(tenant_id="acme").execute_cypher("MATCH (n) RETURN n")
