"""tests/unit/cypher/test_validate.py — read-only validator (WP3, 5.2)."""

from __future__ import annotations

import pytest

from scinr.newton.cypher.inventory import CLASSIFICATION
from scinr.newton.cypher.parser import parse
from scinr.newton.cypher.validate import validate
from scinr.newton.exceptions import CypherUnsupportedError

WRITES = {
    "CREATE": "CREATE (n:Document {name: 'x'})",
    "CREATE after MATCH": "MATCH (a) CREATE (a)-[:T]->(b:B) RETURN b",
    "MERGE": "MERGE (n:Document {name: 'x'})",
    "MERGE ON CREATE": "MERGE (n:A) ON CREATE SET n.x = 1 ON MATCH SET n.y = 2",
    "SET property": "MATCH (n) SET n.x = 1",
    "SET replace": "MATCH (n) SET n = {x: 1}",
    "SET add": "MATCH (n) SET n += {x: 1}",
    "SET label": "MATCH (n) SET n:Extra",
    "DELETE": "MATCH (n) DELETE n",
    "DETACH DELETE": "MATCH (n) DETACH DELETE n",
    "REMOVE property": "MATCH (n) REMOVE n.x",
    "REMOVE label": "MATCH (n) REMOVE n:Extra",
    "FOREACH": "MATCH (n) FOREACH (x IN [1, 2] | SET n.v = x)",
    "LOAD CSV": "LOAD CSV FROM 'file:///x.csv' AS row RETURN row",
    "INSERT": "INSERT (:Person {name: 'a'})",
    "CALL IN TRANSACTIONS": "CALL { MATCH (n) RETURN n } IN TRANSACTIONS",
    "CALL IN TRANSACTIONS OF": "CALL { MATCH (n) RETURN n } IN TRANSACTIONS OF 10 ROWS",
    "write inside CALL subquery": "CALL { MATCH (n) SET n.x = 1 RETURN n } RETURN n",
    "write inside EXISTS": "MATCH (n) WHERE EXISTS { MATCH (n)-->(m) SET m.x = 1 RETURN m } RETURN n",
    "write inside COLLECT": "RETURN COLLECT { CREATE (n) RETURN n } AS xs",
    "write after UNION": "RETURN 1 AS x UNION CREATE (n) RETURN 1 AS x",
    "USE then write": "USE g CREATE (n)",
    "SHOW DATABASES": "SHOW DATABASES",
    "SHOW INDEXES": "SHOW INDEXES",
    "SHOW SETTINGS": "SHOW SETTINGS",
    "TERMINATE TRANSACTIONS": "TERMINATE TRANSACTIONS 'neo4j-transaction-1'",
    "CREATE DATABASE": "CREATE DATABASE foo",
    "DROP DATABASE": "DROP DATABASE foo",
    "ALTER DATABASE": "ALTER DATABASE foo SET ACCESS READ ONLY",
    "START DATABASE": "START DATABASE foo",
    "STOP DATABASE": "STOP DATABASE foo",
    "CREATE INDEX": "CREATE INDEX FOR (n:Person) ON (n.name)",
    "DROP INDEX": "DROP INDEX my_index",
    "CREATE CONSTRAINT": "CREATE CONSTRAINT FOR (n:Person) REQUIRE n.name IS UNIQUE",
    "DROP CONSTRAINT": "DROP CONSTRAINT my_constraint",
    "CREATE USER": "CREATE USER alice SET PASSWORD 'x'",
    "DROP USER": "DROP USER alice",
    "ALTER USER": "ALTER USER alice SET PASSWORD 'y'",
    "CREATE ROLE": "CREATE ROLE reader",
    "GRANT": "GRANT ROLE reader TO alice",
    "GRANT privilege": "GRANT MATCH {*} ON GRAPH neo4j TO reader",
    "DENY": "DENY MATCH {*} ON GRAPH neo4j TO reader",
    "REVOKE": "REVOKE ROLE reader FROM alice",
    "RENAME": "RENAME ROLE reader TO viewer",
    "ENABLE SERVER": "ENABLE SERVER 'abc'",
    "ALLOCATE": "DEALLOCATE DATABASES FROM SERVER 'abc'",
    "CREATE ALIAS": "CREATE ALIAS a FOR DATABASE b",
}

REASONS_OTHER = {
    "USE": ("USE g MATCH (n) RETURN n", "unsupported"),
    "procedure CALL": ("CALL db.labels()", "unsupported"),
    "procedure CALL YIELD": ("CALL db.labels() YIELD label RETURN label", "unsupported"),
    "OPTIONAL procedure CALL": ("OPTIONAL CALL db.labels()", "unsupported"),
    "DEFINE": ("DEFINE FUNCTION f(a) = a RETURN f(1)", "unsupported"),
    "SEARCH": (
        "MATCH (n) SEARCH n IN (VECTOR INDEX i FOR [1.0] LIMIT 5) RETURN n",
        "unsupported",
    ),
    "shortestPath()": ("MATCH p = shortestPath((a)-[*]-(b)) RETURN p", "unsupported"),
    "allShortestPaths()": ("MATCH p = allShortestPaths((a)-[*]-(b)) RETURN p", "unsupported"),
    "shortestPath in expression": (
        "MATCH (a), (b) RETURN shortestPath((a)-[*]-(b)) AS p",
        "unsupported",
    ),
    "REPEATABLE ELEMENTS": ("MATCH REPEATABLE ELEMENTS (a)-->(b) RETURN a", "unsupported"),
    "SHORTEST k GROUPS": ("MATCH SHORTEST 2 GROUPS (a)-->+(b) RETURN a", "unsupported"),
    "vector()": ("RETURN vector([1.0, 2.0], 2, FLOAT32) AS v", "unsupported"),
    "vector_distance()": (
        "MATCH (n) RETURN vector_distance(n.a, n.b, EUCLIDEAN) AS d",
        "unsupported",
    ),
    "vector_norm()": ("MATCH (n) RETURN vector_norm(n.a, EUCLIDEAN) AS d", "unsupported"),
    "NEXT": ("RETURN 1 AS x NEXT RETURN 2 AS y", "unsupported"),
    "several statements": ("RETURN 1 AS x; RETURN 2 AS y", "unsupported"),
    "dynamic label": ("MATCH (n:$('A')) RETURN n", "phase_b"),
    "ANY k": ("MATCH ANY 2 (a)-->+(b) RETURN a", "phase_b"),
    "path mode": ("MATCH TRAIL (a)-->+(b) RETURN a", "phase_b"),
    "explicit match mode": ("MATCH DIFFERENT RELATIONSHIPS (a)-->(b) RETURN a", "phase_b"),
    "conditional query": ("WHEN true THEN RETURN 1 AS x ELSE RETURN 2 AS x", "phase_b"),
    "FOR": ("FOR x IN [1, 2] RETURN x", "phase_b"),
    "NORMALIZE": ("RETURN normalize('a') AS s", "phase_b"),
    "interpolated string": ("RETURN s'a{1}' AS s", "phase_b"),
}

# Constructs of Phase A: the validator accepts them (the binder applies the finer limits).
ACCEPTED = [
    "RETURN 1 AS ok",
    "MATCH (d:Document {latest: true}) RETURN d.name AS n ORDER BY n DESC SKIP 1 LIMIT 5",
    "MATCH (d:Document)-[:HAS_STRUCTURE]->(s:StructureNode) WHERE s.title CONTAINS 'x' "
    "RETURN d.name, count(s) AS n",
    "OPTIONAL MATCH (n:Document) RETURN n",
    "MATCH (n) WITH n, count(*) AS c WHERE c > 1 RETURN n",
    "UNWIND [1, 2] AS x RETURN x",
    "MATCH (a)-[r:T*1..3]->(b) RETURN r",
    "MATCH (s)(()-[:IS_COMPOSED_OF]->()){1,3}(c) RETURN c",
    "MATCH (n:A|B) WHERE n:!C RETURN n",
    "MATCH ANY SHORTEST (a)-[:T]->+(b) RETURN a",
    "MATCH SHORTEST 1 (a)-[:T]->+(b) RETURN a",
    "MATCH (n) WHERE EXISTS { (n)-->() } RETURN n",
    "MATCH (n) RETURN COUNT { (n)-->() } AS c",
    "MATCH (n) RETURN COLLECT { MATCH (n)-->(m) RETURN m } AS ms",
    "MATCH (n) RETURN [(n)-->(m) | m.x] AS xs",
    "MATCH (n) RETURN [x IN [1, 2] WHERE x > 1 | x * 2] AS xs",
    "MATCH (n) RETURN reduce(a = 0, x IN [1, 2] | a + x) AS s",
    "MATCH (n) RETURN n { .a, b: 1, .* } AS m",
    "MATCH (n) RETURN CASE n.x WHEN 1 THEN 'a' ELSE 'b' END AS c",
    "MATCH (n) RETURN CASE WHEN n.x > 1 THEN 'a' END AS c",
    "MATCH (n) RETURN all(x IN n.l WHERE x > 1) AS b, n.k IS NOT NULL AS c",
    "MATCH (n) WHERE n.x IN $xs AND n.y =~ 'a.*' AND n.z STARTS WITH 'q' RETURN n",
    "MATCH (n) RETURN toLower(n.x) AS t, trim(n.y) AS u",
    "MATCH (n) WHERE n.x IS :: INTEGER RETURN n",
    "RETURN 1 AS x UNION ALL RETURN 2 AS x",
    "CALL { MATCH (n) RETURN n } RETURN n",
    "MATCH (d) CALL (d) { MATCH (d)-->(s) RETURN count(s) AS c } RETURN d, c",
    "MATCH (d) CALL { WITH d MATCH (d)-->(s) RETURN count(s) AS c } RETURN d, c",
    "LET x = 1 RETURN x",
    "MATCH (n) FILTER n.x > 1 RETURN n",
    "MATCH (n) RETURN n ORDER BY n.x LIMIT 3",
    "MATCH (n) WITH n ORDER BY n.x SKIP 1 LIMIT 2 RETURN n",
    "MATCH (n) ORDER BY n.x LIMIT 2 RETURN n",
    "MATCH (n) FINISH",
    "MATCH (a:Document) USING INDEX a:Document(name) RETURN a",
    "MATCH (a) WHERE (a)-->() RETURN a",
    "MATCH p = (a)-->(b) RETURN length(p), nodes(p), elementId(a)",
    "CYPHER 25 RETURN 1 AS ok",
]


def _validate(query: str) -> None:
    validate(parse(query))


@pytest.mark.parametrize("query", WRITES.values(), ids=WRITES.keys())
def test_writes_and_administration_are_rejected_as_write(query: str) -> None:
    with pytest.raises(CypherUnsupportedError) as info:
        _validate(query)
    assert info.value.reason == "write", str(info.value)
    assert "read-only" in str(info.value)


@pytest.mark.parametrize(("query", "reason"), REASONS_OTHER.values(), ids=REASONS_OTHER.keys())
def test_other_rejections_carry_their_reason(query: str, reason: str) -> None:
    with pytest.raises(CypherUnsupportedError) as info:
        _validate(query)
    assert info.value.reason == reason, str(info.value)


@pytest.mark.parametrize("query", ACCEPTED)
def test_phase_a_queries_are_accepted(query: str) -> None:
    _validate(query)


def test_write_wins_over_other_rejections() -> None:
    with pytest.raises(CypherUnsupportedError) as info:
        _validate("USE g CALL db.labels() YIELD label CREATE (n)")
    assert info.value.reason == "write"


def test_first_rejection_in_query_order() -> None:
    with pytest.raises(CypherUnsupportedError) as info:
        _validate("MATCH (n:$('A')) CALL db.labels() YIELD label RETURN n")
    assert info.value.reason == "phase_b"


def test_messages_suggest_a_rewrite() -> None:
    hints = {
        "CALL db.labels()": "MATCH",
        "FOR x IN [1] RETURN x": "UNWIND",
        "MATCH p = shortestPath((a)-[*]-(b)) RETURN p": "SHORTEST",
        "MATCH ANY 2 (a)-->+(b) RETURN a": "ANY SHORTEST",
    }
    for query, hint in hints.items():
        with pytest.raises(CypherUnsupportedError, match=hint):
            _validate(query)


def test_unclassified_class_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    patched = {k: v for k, v in CLASSIFICATION.items() if k != "ReturnClause"}
    monkeypatch.setattr("scinr.newton.cypher.validate.CLASSIFICATION", patched)
    with pytest.raises(CypherUnsupportedError, match="Unclassified"):
        _validate("RETURN 1")


def test_deeply_nested_tree_does_not_recurse() -> None:
    """The walk is iterative: nesting is bounded by the parser, not by the validator."""
    _validate("RETURN " + "(" * 40 + "1" + ")" * 40)
