"""
tests/sql/test_cypher_subqueries.py -- Translated subqueries (WP7): EXISTS {}, COUNT {},
COLLECT {}, pattern comprehensions, CALL () {} / CALL (x) {} (OPTIONAL CALL and the old form
CALL { WITH x ... }, D17), list comprehensions, all/any/none/single and reduce().

Every query runs through ``translate()`` on the ``s8_tenants`` golden scenario in SQLite and in
the disposable ``postgres-test`` container (fixture ``cypher_s8``, ``tests/sql/_cypher_harness``).
The expected result of each test is computed in Python from the normalized ``graph`` with a
filter written by hand for that query, never copied from the translator's output.

SQLite has no LATERAL: a CALL that imports variables runs there only as a pure aggregate (one
correlated scalar subquery per returned column, D17); anything else is rejected with
``reason="unsupported"`` and a message that explains it. ``reduce()`` compiles on both engines.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

import pytest

from scinr.newton.cypher.compile import ColumnKind
from scinr.newton.cypher.functions import MIN_SQLITE_REDUCE_VERSION
from scinr.newton.cypher.limits import DEFAULT_MAX_UNION_BRANCHES
from scinr.newton.exceptions import CypherUnsupportedError
from scinr.newton.graph.identity import encode_key, node_identity
from scinr.newton.sql.dialect import SqliteDialect
from tests.sql._cypher_harness import CypherDatabase, cypher_s8, neo4j_labels

#: The fixture of the harness (imported to be visible here; listed so it counts as used).
FIXTURES = (cypher_s8,)

# ── Helpers: expected values from the normalized graph ───────────────────────


def _bag(rows: Iterable[Iterable[Any]]) -> list[str]:
    """Rows as a sorted multiset (order-insensitive comparison)."""
    return sorted(json.dumps(list(r), sort_keys=True, default=str) for r in rows)


def _ref(node: dict[str, Any]) -> dict[str, list[str]]:
    primary, _ = node_identity(node["labels"])
    return {"$n": [primary, encode_key(primary, node["props"])]}


def _nodes(db: CypherDatabase) -> dict[str, dict[str, Any]]:
    return {n["key"]: n for n in db.graph["nodes"]}


def _labelled(db: CypherDatabase, label: str) -> list[dict[str, Any]]:
    return [n for n in db.graph["nodes"] if label in n["labels"]]


def _out(db: CypherDatabase, rel_type: str) -> dict[str, list[dict[str, Any]]]:
    """Node key -> the nodes it points to with *rel_type* (one entry per relationship)."""
    nodes = _nodes(db)
    found: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in db.relationships(rel_type):
        found[r["from"]].append(nodes[r["to"]])
    return found


def _in(db: CypherDatabase, rel_type: str) -> dict[str, list[dict[str, Any]]]:
    """Node key -> the nodes that point to it with *rel_type*."""
    nodes = _nodes(db)
    found: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in db.relationships(rel_type):
        found[r["to"]].append(nodes[r["from"]])
    return found


def _p(node: dict[str, Any] | None, key: str) -> Any:
    return None if node is None else node["props"].get(key)


def _sorted(values: Iterable[Any]) -> list[Any]:
    return sorted(values, key=lambda v: json.dumps(v, sort_keys=True, default=str))


def _unsupported(db: CypherDatabase, query: str) -> CypherUnsupportedError:
    with pytest.raises(CypherUnsupportedError) as info:
        db.translate(query)
    return info.value


# ── EXISTS {} and pattern predicates ─────────────────────────────────────────


def test_wp7_exists_forms(cypher_s8: CypherDatabase) -> None:
    """Pattern form, full query form, pattern predicate, NOT, and EXISTS as a value."""
    structure = _out(cypher_s8, "HAS_STRUCTURE")
    docs = _labelled(cypher_s8, "Document")
    having = [[_p(d, "path"), _p(d, "tenant_id")] for d in docs if structure[d["key"]]]
    lacking = [[_p(d, "path"), _p(d, "tenant_id")] for d in docs if not structure[d["key"]]]
    assert having and lacking
    run = cypher_s8.run_cypher
    for query in (
        "MATCH (d:Document) WHERE EXISTS { (d)-[:HAS_STRUCTURE]->(:StructureNode) } "
        "RETURN d.path, d.tenant_id",
        "MATCH (d:Document) WHERE EXISTS { MATCH (d)-[:HAS_STRUCTURE]->(s) RETURN s } "
        "RETURN d.path, d.tenant_id",
        "MATCH (d:Document) WHERE (d)-[:HAS_STRUCTURE]->() RETURN d.path, d.tenant_id",
    ):
        assert _bag(run(query)) == _bag(having), query
    query = (
        "MATCH (d:Document) WHERE NOT EXISTS { (d)-[:HAS_STRUCTURE]->() } "
        "RETURN d.path, d.tenant_id"
    )
    assert _bag(run(query)) == _bag(lacking)
    query = (
        "MATCH (d:Document) RETURN d.path, d.tenant_id, EXISTS { (d)-[:HAS_STRUCTURE]->() } AS has"
    )
    expected = [[_p(d, "path"), _p(d, "tenant_id"), bool(structure[d["key"]])] for d in docs]
    assert _bag(run(query)) == _bag(expected)
    assert cypher_s8.translate(query).hydration[-1] is ColumnKind.SCALAR


def test_wp7_exists_where_and_outer_properties(cypher_s8: CypherDatabase) -> None:
    """``WHERE`` inside, conditions on outer properties (rule 1 inside the subquery) and on a
    variable carried by ``WITH`` (rule 3 joins inside the subquery)."""
    refs = _out(cypher_s8, "REFERENCES")
    items = _labelled(cypher_s8, "ModelInstance")
    run = cypher_s8.run_cypher
    query = (
        "MATCH (m:ModelInstance) WHERE EXISTS { MATCH (m)-[:REFERENCES]->(e) "
        "WHERE e.tenant_id = m.tenant_id AND e.value IS NOT NULL } RETURN m.uid"
    )
    expected = [
        [_p(m, "uid")]
        for m in items
        if any(
            _p(e, "tenant_id") == _p(m, "tenant_id") and _p(e, "value") is not None
            for e in refs[m["key"]]
        )
    ]
    assert expected
    assert _bag(run(query)) == _bag(expected)
    query = (
        "MATCH (m:ModelInstance) WITH m WHERE EXISTS { (m)-[:REFERENCES]->(e) "
        "WHERE e.tenant_id = m.tenant_id } RETURN m.uid, m.part_code"
    )
    expected = [
        [_p(m, "uid"), _p(m, "part_code")]
        for m in items
        if any(_p(e, "tenant_id") == _p(m, "tenant_id") for e in refs[m["key"]])
    ]
    assert _bag(run(query)) == _bag(expected)
    # A parameter list inside (the shape of the guard), and D21: the SQL depends only on types.
    query = (
        "MATCH (m:ModelInstance WHERE m.tenant_id IN $t) WHERE EXISTS { "
        "(m)-[:REFERENCES]->(e WHERE e.tenant_id IN $t) } RETURN m.uid"
    )
    for tenants in (["golden-a"], ["golden-a", "golden-b", "__public__"], []):
        expected = [
            [_p(m, "uid")]
            for m in items
            if _p(m, "tenant_id") in tenants
            and any(_p(e, "tenant_id") in tenants for e in refs[m["key"]])
        ]
        assert _bag(run(query, {"t": tenants})) == _bag(expected)
    statements = {
        str(cypher_s8.translate(query, {"t": v}).statement) for v in ([], ["a"], ["a", "b", "c"])
    }
    assert len(statements) == 1


def test_wp7_exists_after_optional_match_and_union(cypher_s8: CypherDatabase) -> None:
    """A null outer node matches nothing (``false``); a body with ``UNION``."""
    structure = _out(cypher_s8, "HAS_STRUCTURE")
    children = _out(cypher_s8, "HAS_CHILD")
    docs = _labelled(cypher_s8, "Document")
    query = (
        "MATCH (d:Document) OPTIONAL MATCH (d)-[:HAS_STRUCTURE]->(s) "
        "RETURN d.path, d.tenant_id, s.title, EXISTS { (s)-[:HAS_CHILD]->() } AS parent"
    )
    expected = [
        [_p(d, "path"), _p(d, "tenant_id"), _p(s, "title"), bool(s and children[s["key"]])]
        for d in docs
        for s in (structure[d["key"]] or [None])
    ]
    assert any(row[3] for row in expected) and any(not row[3] for row in expected)
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    parents = _in(cypher_s8, "HAS_CHILD")
    query = (
        "MATCH (s:StructureNode) WHERE EXISTS { MATCH (s)-[:HAS_CHILD]->(c) RETURN c "
        "UNION MATCH (s)<-[:HAS_CHILD]-(c) RETURN c } RETURN s.title"
    )
    expected = [
        [_p(s, "title")]
        for s in _labelled(cypher_s8, "StructureNode")
        if children[s["key"]] or parents[s["key"]]
    ]
    assert expected
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


# ── COUNT {} ─────────────────────────────────────────────────────────────────


def test_wp7_count(cypher_s8: CypherDatabase) -> None:
    refs = _out(cypher_s8, "REFERENCES")
    items = _labelled(cypher_s8, "ModelInstance")
    run = cypher_s8.run_cypher
    query = "MATCH (m:ModelInstance) RETURN m.uid, COUNT { (m)-[:REFERENCES]->() } AS n"
    expected = [[_p(m, "uid"), len(refs[m["key"]])] for m in items]
    assert len({n for _, n in expected}) > 1
    assert _bag(run(query)) == _bag(expected)
    # WHERE inside; RETURN DISTINCT (counts rows of the body); a body that aggregates.
    query = (
        "MATCH (m:ModelInstance) RETURN m.uid, "
        "COUNT { MATCH (m)-[:REFERENCES]->(e) WHERE e.tenant_id = m.tenant_id } AS same, "
        "COUNT { MATCH (m)-[:REFERENCES]->(e) RETURN DISTINCT e.value } AS values, "
        "COUNT { MATCH (m)-[:REFERENCES]->(e) RETURN count(e) AS c } AS one"
    )
    expected = [
        [
            _p(m, "uid"),
            sum(_p(e, "tenant_id") == _p(m, "tenant_id") for e in refs[m["key"]]),
            len({json.dumps(_p(e, "value")) for e in refs[m["key"]]}),
            1,
        ]
        for m in items
    ]
    assert _bag(run(query)) == _bag(expected)
    # In WHERE, in ORDER BY, as a grouping key, inside an aggregate.
    query = (
        "MATCH (m:ModelInstance) WHERE COUNT { (m)-[:REFERENCES]->() } > 1 "
        "RETURN m.uid ORDER BY COUNT { (m)-[:REFERENCES]->() } DESC, m.uid"
    )
    expected = sorted(
        (m for m in items if len(refs[m["key"]]) > 1),
        key=lambda m: (-len(refs[m["key"]]), _p(m, "uid")),
    )
    assert expected
    assert run(query) == [(_p(m, "uid"),) for m in expected]
    query = "MATCH (m:ModelInstance) RETURN COUNT { (m)-[:REFERENCES]->() } AS n, count(*) AS k"
    by_count = Counter(len(refs[m["key"]]) for m in items)
    assert _bag(run(query)) == _bag([[n, k] for n, k in by_count.items()])
    query = "MATCH (m:ModelInstance) RETURN sum(COUNT { (m)-[:REFERENCES]->() }) AS total"
    assert run(query) == [(sum(len(v) for v in refs.values()),)]
    # UNION ALL inside (both directions).
    query = (
        "MATCH (e:LabeledEntity) RETURN e.value, COUNT { MATCH (e)<-[:REFERENCES]-(m) RETURN m "
        "UNION ALL MATCH (e)-[:REFERENCES]->(m) RETURN m } AS n"
    )
    incoming = _in(cypher_s8, "REFERENCES")
    expected = [
        [_p(e, "value"), len(incoming[e["key"]]) + len(refs[e["key"]])]
        for e in _labelled(cypher_s8, "LabeledEntity")
    ]
    assert _bag(run(query)) == _bag(expected)


# ── COLLECT {} and pattern comprehensions ────────────────────────────────────


def test_wp7_collect(cypher_s8: CypherDatabase) -> None:
    refs = _out(cypher_s8, "REFERENCES")
    items = _labelled(cypher_s8, "ModelInstance")
    run = cypher_s8.run_cypher
    query = (
        "MATCH (m:ModelInstance) RETURN m.uid, "
        "COLLECT { MATCH (m)-[:REFERENCES]->(e) RETURN e.value } AS vs"
    )
    expected = [[_p(m, "uid"), _sorted(_p(e, "value") for e in refs[m["key"]])] for m in items]
    got = [[uid, _sorted(vs)] for uid, vs in run(query)]
    assert _bag(got) == _bag(expected)
    assert any(vs == [] for _, vs in expected)  # no match: [] (never null)
    assert cypher_s8.translate(query).hydration[-1] is ColumnKind.JSON
    # In the order of its RETURN ... ORDER BY (compared in order), with LIMIT.
    query = (
        "MATCH (m:ModelInstance) RETURN m.uid, COLLECT { MATCH (m)-[:REFERENCES]->(e) "
        "RETURN e.uid ORDER BY e.uid DESC } AS desc, COLLECT { MATCH (m)-[:REFERENCES]->(e) "
        "RETURN e.uid ORDER BY e.uid LIMIT 1 } AS first"
    )
    expected = [
        [
            _p(m, "uid"),
            sorted((_p(e, "uid") for e in refs[m["key"]]), reverse=True),
            sorted(_p(e, "uid") for e in refs[m["key"]])[:1],
        ]
        for m in items
    ]
    assert any(len(row[1]) > 1 for row in expected)
    assert _bag(run(query)) == _bag(expected)
    # Nulls are kept (unlike collect()); DISTINCT inside.
    query = (
        "MATCH (m:ModelInstance) RETURN m.uid, "
        "COLLECT { MATCH (m)-[:REFERENCES]->(e) RETURN e.no_such_key } AS nulls, "
        "COLLECT { MATCH (m)-[:REFERENCES]->(e) RETURN DISTINCT e.tenant_id } AS tenants"
    )
    expected = [
        [
            _p(m, "uid"),
            [None] * len(refs[m["key"]]),
            sorted({_p(e, "tenant_id") for e in refs[m["key"]]}),
        ]
        for m in items
    ]
    got = [[uid, nulls, sorted(ts)] for uid, nulls, ts in run(query)]
    assert _bag(got) == _bag(expected)


def test_wp7_collect_of_entities(cypher_s8: CypherDatabase) -> None:
    """A COLLECT of nodes returns references and keeps their template: ``UNWIND`` gives the
    nodes back (properties through rule 3), and so does an element read inside an
    expression (WP9)."""
    refs = _out(cypher_s8, "REFERENCES")
    items = _labelled(cypher_s8, "ModelInstance")
    run = cypher_s8.run_cypher
    query = (
        "MATCH (m:ModelInstance) RETURN m.uid, COLLECT { MATCH (m)-[:REFERENCES]->(e) RETURN e }"
    )
    expected = [[_p(m, "uid"), _sorted(_ref(e) for e in refs[m["key"]])] for m in items]
    got = [[uid, _sorted(es)] for uid, es in run(query)]
    assert _bag(got) == _bag(expected)
    query = (
        "MATCH (m:ModelInstance) WITH m, COLLECT { MATCH (m)-[:REFERENCES]->(e) RETURN e } AS es "
        "UNWIND es AS e RETURN m.uid, e.value, labels(e)"
    )
    expected = [
        [_p(m, "uid"), _p(e, "value"), neo4j_labels(e)] for m in items for e in refs[m["key"]]
    ]
    assert _bag(run(query)) == _bag(expected)
    query = (
        "MATCH (m:ModelInstance) WITH [(m)-[:REFERENCES]->(e) | e] AS es "
        "UNWIND es AS e RETURN e.uid"
    )
    expected = [[_p(e, "uid")] for m in items for e in refs[m["key"]]]
    assert _bag(run(query)) == _bag(expected)
    # WP9: an element of the list is a node again (its properties: a correlated lookup).
    query = (
        "MATCH (m:ModelInstance) RETURN m.uid, "
        "[x IN COLLECT { MATCH (m)-[:REFERENCES]->(e) RETURN e } | x.uid], "
        "head(COLLECT { MATCH (m)-[:REFERENCES]->(e) RETURN e }).uid"
    )
    for uid, uids, first in run(query):
        (m,) = [m for m in items if _p(m, "uid") == uid]
        assert _sorted(uids) == _sorted(_p(e, "uid") for e in refs[m["key"]])
        assert first == (uids[0] if uids else None)
    query = "MATCH (m:ModelInstance) RETURN m.uid, [x IN [(m)-[:REFERENCES]->(e) | e] | x.uid]"
    expected = [[_p(m, "uid"), _sorted(_p(e, "uid") for e in refs[m["key"]])] for m in items]
    assert _bag([uid, _sorted(uids)] for uid, uids in run(query)) == _bag(expected)


def test_wp7_collect_order_needs_sqlite_3_44(
    cypher_s8: CypherDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D13: an ordered COLLECT on SQLite < 3.44 is rejected; without order it still works.
    Postgres (no version limit) runs the ordered one."""
    monkeypatch.setattr(SqliteDialect, "cypher_ordered_aggregates", lambda self: False)
    refs = _out(cypher_s8, "REFERENCES")
    items = _labelled(cypher_s8, "ModelInstance")
    ordered = (
        "MATCH (m:ModelInstance) RETURN m.uid, "
        "COLLECT { MATCH (m)-[:REFERENCES]->(e) RETURN e.uid ORDER BY e.uid }"
    )
    if cypher_s8.backend == "sqlite":
        error = _unsupported(cypher_s8, ordered)
        assert error.reason == "unsupported" and "3.44" in str(error)
    else:
        expected = [[_p(m, "uid"), sorted(_p(e, "uid") for e in refs[m["key"]])] for m in items]
        assert _bag(cypher_s8.run_cypher(ordered)) == _bag(expected)
    plain = (
        "MATCH (m:ModelInstance) RETURN m.uid, "
        "COLLECT { MATCH (m)-[:REFERENCES]->(e) RETURN e.uid } AS l"
    )
    got = [[uid, sorted(us)] for uid, us in cypher_s8.run_cypher(plain)]
    expected = [[_p(m, "uid"), sorted(_p(e, "uid") for e in refs[m["key"]])] for m in items]
    assert _bag(got) == _bag(expected)


def test_wp7_pattern_comprehension(cypher_s8: CypherDatabase) -> None:
    refs = _out(cypher_s8, "REFERENCES")
    items = _labelled(cypher_s8, "ModelInstance")
    run = cypher_s8.run_cypher
    query = (
        "MATCH (m:ModelInstance) RETURN m.uid, "
        "[(m)-[:REFERENCES]->(e) WHERE e.tenant_id = m.tenant_id | e.uid + '!'] AS same, "
        "size([(m)-[:REFERENCES]->() | 1]) AS n"
    )
    expected = [
        [
            _p(m, "uid"),
            _sorted(
                _p(e, "uid") + "!"
                for e in refs[m["key"]]
                if _p(e, "tenant_id") == _p(m, "tenant_id")
            ),
            len(refs[m["key"]]),
        ]
        for m in items
    ]
    got = [[uid, _sorted(same), n] for uid, same, n in run(query)]
    assert _bag(got) == _bag(expected)
    # Catalog relationships (catalog_edges), and a comprehension inside a list comprehension.
    fields = _out(cypher_s8, "HAS_FIELD")
    query = (
        "MATCH (c:CatalogModel) RETURN c.name, "
        "[x IN [(c)-[:HAS_FIELD]->(f) | f.name] WHERE x IS NOT NULL | toUpper(x)] AS names"
    )
    expected = [
        [
            _p(c, "name"),
            _sorted(_p(f, "name").upper() for f in fields[c["key"]] if _p(f, "name") is not None),
        ]
        for c in _labelled(cypher_s8, "CatalogModel")
    ]
    assert any(row[1] for row in expected)
    got = [[name, _sorted(names)] for name, names in run(query)]
    assert _bag(got) == _bag(expected)


# ── Aggregates inside a body: the outer variables are re-based ───────────────


def test_wp7_aggregates_of_outer_variables(cypher_s8: CypherDatabase) -> None:
    """``count(m)`` / ``collect(m.uid)`` inside a subquery aggregate the rows of the
    subquery, not those of the outer query (SQL would give the aggregate to the outer level)."""
    refs = _out(cypher_s8, "REFERENCES")
    items = _labelled(cypher_s8, "ModelInstance")
    query = (
        "MATCH (m:ModelInstance) RETURN m.uid, "
        "COLLECT { MATCH (m)-[:REFERENCES]->(e) RETURN count(m) AS c } AS counted, "
        "COLLECT { MATCH (m)-[:REFERENCES]->(e) RETURN collect(m.uid) AS c } AS uids"
    )
    expected = [
        [_p(m, "uid"), [len(refs[m["key"]])], [[_p(m, "uid")] * len(refs[m["key"]])]] for m in items
    ]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    query = "MATCH (m:ModelInstance) CALL (m) { RETURN count(m) AS c, collect(m.uid) AS u } RETURN m.uid, c, u"
    expected = [[_p(m, "uid"), 1, [_p(m, "uid")]] for m in items]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


# ── CALL ─────────────────────────────────────────────────────────────────────


def test_wp7_call_old_form_equals_new_form(cypher_s8: CypherDatabase) -> None:
    """The acceptance test of WP7: ``CALL { WITH d ... }`` (D17) is ``CALL (d) { ... }`` in
    both engines, SQLite included (a pure aggregate: a correlated scalar subquery)."""
    structure = _out(cypher_s8, "HAS_STRUCTURE")
    old = (
        "MATCH (d:Document) CALL { WITH d MATCH (d)-[:HAS_STRUCTURE]->(n:StructureNode) "
        "RETURN count(n) AS c } RETURN d.name, c"
    )
    new = (
        "MATCH (d:Document) CALL (d) { MATCH (d)-[:HAS_STRUCTURE]->(n:StructureNode) "
        "RETURN count(n) AS c } RETURN d.name, c"
    )
    expected = [[_p(d, "name"), len(structure[d["key"]])] for d in _labelled(cypher_s8, "Document")]
    assert any(c for _, c in expected) and any(not c for _, c in expected)
    old_rows, new_rows = cypher_s8.run_cypher(old), cypher_s8.run_cypher(new)
    assert _bag(old_rows) == _bag(new_rows) == _bag(expected)
    assert cypher_s8.translate(old).columns == cypher_s8.translate(new).columns == ("d.name", "c")
    sql = str(cypher_s8.translate(new).statement.compile(dialect=cypher_s8.engine.dialect))
    assert ("LATERAL" in sql) is (cypher_s8.backend == "postgres")


def test_wp7_call_pure_aggregates(cypher_s8: CypherDatabase) -> None:
    """Pure aggregates in both engines: several columns, OPTIONAL CALL, the values used later
    (WITH, ORDER BY), a collect() of nodes unwound after the CALL."""
    refs = _out(cypher_s8, "REFERENCES")
    items = _labelled(cypher_s8, "ModelInstance")
    run = cypher_s8.run_cypher
    query = (
        "MATCH (m:ModelInstance) CALL (m) { MATCH (m)-[:REFERENCES]->(e) "
        "RETURN count(e) AS n, collect(e.uid) AS uids, count(DISTINCT e.tenant_id) + 0 AS t } "
        "RETURN m.uid, n, uids, t"
    )
    expected = [
        [
            _p(m, "uid"),
            len(refs[m["key"]]),
            sorted(_p(e, "uid") for e in refs[m["key"]]),
            len({_p(e, "tenant_id") for e in refs[m["key"]]}),
        ]
        for m in items
    ]
    got = [[uid, n, sorted(uids), t] for uid, n, uids, t in run(query)]
    assert _bag(got) == _bag(expected)
    # OPTIONAL CALL of a pure aggregate: always one row.
    query = (
        "MATCH (m:ModelInstance) OPTIONAL CALL (m) { MATCH (m)-[:REFERENCES]->(e) "
        "RETURN count(e) AS n } WITH m, n WHERE n > 1 RETURN m.uid, n ORDER BY n DESC, m.uid"
    )
    expected = sorted(
        ([_p(m, "uid"), len(refs[m["key"]])] for m in items if len(refs[m["key"]]) > 1),
        key=lambda row: (-row[1], row[0]),
    )
    assert expected
    assert [list(r) for r in run(query)] == expected
    query = (
        "MATCH (m:ModelInstance) CALL (m) { MATCH (m)-[:REFERENCES]->(e) RETURN collect(e) AS es } "
        "UNWIND es AS e RETURN m.uid, e.uid, e.value"
    )
    expected = [[_p(m, "uid"), _p(e, "uid"), _p(e, "value")] for m in items for e in refs[m["key"]]]
    assert _bag(run(query)) == _bag(expected)


def test_wp7_call_without_imports(cypher_s8: CypherDatabase) -> None:
    """``CALL () { ... }``: a product with the rows of the subquery, both engines; first
    clause; UNION inside; OPTIONAL CALL with no row keeps the row with nulls."""
    docs = _labelled(cypher_s8, "Document")
    themes = _labelled(cypher_s8, "Theme")
    run = cypher_s8.run_cypher
    query = (
        "MATCH (d:Document) CALL () { MATCH (t:Theme) RETURN t.name AS theme } RETURN d.path, theme"
    )
    expected = [[_p(d, "path"), _p(t, "name")] for d in docs for t in themes]
    assert _bag(run(query)) == _bag(expected)
    query = "CALL () { RETURN 1 AS x UNION RETURN 2 AS x UNION RETURN 1 AS x } RETURN x"
    assert _bag(run(query)) == _bag([[1], [2]])
    query = (
        "MATCH (d:Document) CALL () { MATCH (t:Theme) RETURN count(t) AS n } RETURN d.tenant_id, n"
    )
    assert _bag(run(query)) == _bag([[_p(d, "tenant_id"), len(themes)] for d in docs])
    query = (
        "MATCH (d:Document) OPTIONAL CALL () { MATCH (x:Document {path: 'nope'}) RETURN x } "
        "RETURN d.path, x, x.path"
    )
    assert _bag(run(query)) == _bag([[_p(d, "path"), None, None] for d in docs])
    query = "OPTIONAL CALL () { MATCH (x:Document {path: 'nope'}) RETURN x } RETURN x"
    assert run(query) == [(None,)]
    query = "CALL () { MATCH (t:Theme) RETURN t } RETURN t.name, labels(t)"
    assert _bag(run(query)) == _bag([[_p(t, "name"), ["Theme"]] for t in themes])


def test_wp7_call_unit_subquery(cypher_s8: CypherDatabase) -> None:
    """A unit subquery (``FINISH``) does not change the rows."""
    docs = _labelled(cypher_s8, "Document")
    query = "MATCH (d:Document) CALL (d) { MATCH (d)-->(x) FINISH } RETURN d.path, d.tenant_id"
    expected = [[_p(d, "path"), _p(d, "tenant_id")] for d in docs]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp7_call_lateral_or_unsupported(cypher_s8: CypherDatabase) -> None:
    """CALL (x) that is not a pure aggregate: Postgres runs it (LATERAL); SQLite rejects it
    with ``reason="unsupported"`` and a message that explains why and how to rewrite it."""
    refs = _out(cypher_s8, "REFERENCES")
    incoming = _in(cypher_s8, "REFERENCES")
    items = _labelled(cypher_s8, "ModelInstance")
    entities = _labelled(cypher_s8, "LabeledEntity")
    cases = {
        # One row per match: entities out of the subquery (properties, labels).
        (
            "MATCH (m:ModelInstance) CALL (m) { MATCH (m)-[:REFERENCES]->(e) RETURN e } "
            "RETURN m.uid, e, e.value, labels(e)"
        ): [
            [_p(m, "uid"), _ref(e), _p(e, "value"), neo4j_labels(e)]
            for m in items
            for e in refs[m["key"]]
        ],
        # OPTIONAL CALL: the rows without a match stay, with nulls.
        (
            "MATCH (m:ModelInstance) OPTIONAL CALL (m) { MATCH (m)-[:REFERENCES]->(e) "
            "RETURN e.uid AS u, e } RETURN m.uid, u, e IS NULL AS missing, e:LabeledEntity AS l"
        ): [
            [_p(m, "uid"), _p(e, "uid"), e is None, None if e is None else True]
            for m in items
            for e in (refs[m["key"]] or [None])
        ],
        # Grouping keys, LIMIT.
        (
            "MATCH (m:ModelInstance) CALL (m) { MATCH (m)-[:REFERENCES]->(e) "
            "RETURN e.tenant_id AS t, count(*) AS n } RETURN m.uid, t, n"
        ): [
            [_p(m, "uid"), t, n]
            for m in items
            for t, n in Counter(_p(e, "tenant_id") for e in refs[m["key"]]).items()
        ],
        (
            "MATCH (m:ModelInstance) CALL (m) { MATCH (m)-[:REFERENCES]->(e) "
            "RETURN e.uid AS u ORDER BY u LIMIT 1 } RETURN m.uid, u"
        ): [
            [_p(m, "uid"), sorted(_p(e, "uid") for e in refs[m["key"]])[0]]
            for m in items
            if refs[m["key"]]
        ],
        # UNION inside (entities of both branches).
        (
            "MATCH (x:ModelInstance|LabeledEntity) CALL (x) { MATCH (x)-[:REFERENCES]->(y) "
            "RETURN y UNION MATCH (x)<-[:REFERENCES]-(y) RETURN y } RETURN x.uid, y.uid"
        ): [
            [_p(x, "uid"), _p(y, "uid")]
            for x in items + entities
            for y in _unique(refs[x["key"]] + incoming[x["key"]])
        ],
        # The old form, not a pure aggregate.
        (
            "MATCH (m:ModelInstance) CALL { WITH m MATCH (m)-[:REFERENCES]->(e) "
            "RETURN e.uid AS u } RETURN m.uid, u"
        ): [[_p(m, "uid"), _p(e, "uid")] for m in items for e in refs[m["key"]]],
    }
    for query, expected in cases.items():
        if cypher_s8.backend == "sqlite":
            error = _unsupported(cypher_s8, query)
            assert error.reason == "unsupported", query
            message = str(error)
            assert "LATERAL" in message and "pure aggregate" in message, message
        else:
            assert expected, query
            assert _bag(cypher_s8.run_cypher(query)) == _bag(expected), query
    if cypher_s8.backend == "postgres":
        query = next(iter(cases))
        sql = str(cypher_s8.translate(query).statement.compile(dialect=cypher_s8.engine.dialect))
        assert "LATERAL" in sql


def _unique(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """UNION: each node once."""
    return list({n["key"]: n for n in nodes}.values())


def test_wp7_nested_subqueries(cypher_s8: CypherDatabase) -> None:
    """Subqueries inside subqueries, and in a CALL body; a comprehension variable seen by an
    EXISTS inside its WHERE."""
    refs = _out(cypher_s8, "REFERENCES")
    items = _labelled(cypher_s8, "ModelInstance")
    run = cypher_s8.run_cypher
    query = (
        "MATCH (m:ModelInstance) CALL (m) { MATCH (m)-[:REFERENCES]->(e) "
        "WHERE EXISTS { (e)<-[:REFERENCES]-(:ModelInstance) } RETURN count(e) AS n } "
        "RETURN m.uid, n"
    )
    expected = [[_p(m, "uid"), len(refs[m["key"]])] for m in items]
    assert _bag(run(query)) == _bag(expected)
    query = (
        "MATCH (m:ModelInstance) RETURN m.uid, COUNT { MATCH (m)-[:REFERENCES]->(e) "
        "WHERE COUNT { (e)<-[:REFERENCES]-() } > 1 } AS shared"
    )
    incoming = _in(cypher_s8, "REFERENCES")
    expected = [
        [_p(m, "uid"), sum(len(incoming[e["key"]]) > 1 for e in refs[m["key"]])] for m in items
    ]
    assert _bag(run(query)) == _bag(expected)
    paths = sorted({_p(d, "path") for d in _labelled(cypher_s8, "Document")})
    query = "RETURN [p IN $paths WHERE EXISTS { MATCH (d:Document) WHERE d.path = p }] AS found"
    assert run(query, {"paths": ["nope", *paths]}) == [(paths,)]


def test_wp7_union_branches_count_towards_the_limit(cypher_s8: CypherDatabase) -> None:
    """00-maestro 5.4: the branches of a UNION inside a CALL count too (the configured limit, 96 by default)."""
    limit = DEFAULT_MAX_UNION_BRANCHES
    body = " UNION ALL ".join(["RETURN 1 AS x"] * limit)
    assert cypher_s8.run_cypher(f"CALL () {{ {body} }} RETURN x") == [(1,)] * limit
    error = _unsupported(cypher_s8, f"CALL () {{ {body} UNION ALL RETURN 1 AS x }} RETURN x")
    assert error.reason == "limits"
    error = _unsupported(cypher_s8, f"RETURN 1 AS y UNION ALL CALL () {{ {body} }} RETURN x AS y")
    assert error.reason == "limits"


# ── List comprehensions, list predicates, reduce ─────────────────────────────


def test_wp7_list_comprehensions_and_predicates(cypher_s8: CypherDatabase) -> None:
    docs = _labelled(cypher_s8, "Document")
    sections = _labelled(cypher_s8, "StructureNode")
    run = cypher_s8.run_cypher
    query = (
        "MATCH (d:Document) RETURN d.path, d.tenant_id, "
        "[p IN split(d.path, '/') WHERE p <> 'Shared' | toUpper(p)] AS rest, "
        "[p IN split(d.path, '/') | size(p)] AS sizes"
    )
    expected = [
        [
            _p(d, "path"),
            _p(d, "tenant_id"),
            [p.upper() for p in _p(d, "path").split("/") if p != "Shared"],
            [len(p) for p in _p(d, "path").split("/")],
        ]
        for d in docs
    ]
    assert _bag(run(query)) == _bag(expected)  # comprehensions keep the order of the list
    query = (
        "MATCH (s:StructureNode) RETURN s.title, "
        "any(l IN labels(s) WHERE l = 'Section') AS a, "
        "all(x IN s.source_paragraphs WHERE x STARTS WITH '1') AS al, "
        "none(x IN s.source_paragraphs WHERE x STARTS WITH '1') AS no, "
        "single(x IN s.source_paragraphs WHERE x ENDS WITH '-1') AS si"
    )
    expected = [
        [
            _p(s, "title"),
            "Section" in s["labels"],
            all(x.startswith("1") for x in _p(s, "source_paragraphs")),
            not any(x.startswith("1") for x in _p(s, "source_paragraphs")),
            sum(x.endswith("-1") for x in _p(s, "source_paragraphs")) == 1,
        ]
        for s in sections
    ]
    assert {row[2] for row in expected} == {True, False}
    assert _bag(run(query)) == _bag(expected)


def test_wp7_reduce(cypher_s8: CypherDatabase) -> None:
    query = (
        "MATCH (d:Document) RETURN d.path, d.tenant_id, "
        "reduce(acc = '', p IN split(d.path, '/') | acc + '<' + p + '>') AS r, "
        "reduce(n = 0, p IN split(d.path, '/') | n + size(p)) AS total"
    )
    if cypher_s8.backend == "sqlite" and sqlite3.sqlite_version_info < MIN_SQLITE_REDUCE_VERSION:
        error = _unsupported(cypher_s8, query)
        assert error.reason == "unsupported" and "reduce" in str(error)
        return
    expected = [
        [
            _p(d, "path"),
            _p(d, "tenant_id"),
            "".join(f"<{p}>" for p in _p(d, "path").split("/")),
            sum(len(p) for p in _p(d, "path").split("/")),
        ]
        for d in _labelled(cypher_s8, "Document")
    ]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp7_dynamic_operands_are_evaluated_once(cypher_s8: CypherDatabase) -> None:
    """Nested operators over ``DYNAMIC`` values (``reduce`` bodies, ``x + 1 + 1``, ``CASE x
    WHEN``, property access, comprehension sources) grow linearly: a large operand goes to a
    correlated one-row derived table (``OFFSET 0``: never flattened back) instead of being
    repeated in every branch of the ``CASE`` (``+`` grew ~33x per level: 275 MB for four)."""
    dialect = cypher_s8.engine.dialect
    forms = {
        "+": lambda e: f"{e} + 1",
        "case": lambda e: f"CASE {e} WHEN 1 THEN x WHEN 2 THEN x END",
        "extended case": lambda e: (
            f"CASE {e} WHEN > 1 THEN x WHEN < 0 THEN x WHEN IS NULL THEN x END"
        ),
        "property": lambda e: f"{{a: {e}}}.a",
        "comprehension": lambda e: f"[y IN [{e}, 1] | y + 1][0]",
    }

    def size(form: Any, n: int) -> int:
        expression = "x"
        for _ in range(n):
            expression = form(expression)
        compiled = cypher_s8.translate(f"UNWIND $xs AS x RETURN {expression}", {"xs": [1]})
        return len(str(compiled.statement.compile(dialect=dialect)))

    for name, form in forms.items():
        # Up to 8 levels: the extended CASE lowering repeats its subject *object*, and the
        # IR walks of the binder and of the projection (``_has_aggregate``) are still
        # exponential in its nesting (CPU, not SQL size; outside WP7).
        sizes = [size(form, n) for n in (1, 2, 4, 8)]
        growth = [b - a for a, b in zip(sizes, sizes[1:], strict=False)]
        # Each step doubles the levels added: linear growth doubles too, never more.
        assert all(b < 2.5 * a for a, b in zip(growth, growth[1:], strict=False)), (name, sizes)
        assert sizes[-1] < 400_000, (name, sizes)
    run = cypher_s8.run_cypher
    values = [1, 2.5, "a", None, 1]
    query = "UNWIND $xs AS x RETURN x + 1 + 1 + 1 AS k"
    assert _bag(run(query, {"xs": values})) == _bag([[4], [5.5], ["a111"], [None], [4]])
    query = (
        "UNWIND $xs AS x RETURN CASE CASE x + 1 + 1 WHEN 3 THEN x + 1 + 1 WHEN 'a11' THEN 'b' "
        "END WHEN > 2 THEN 'big' WHEN IS NULL THEN 'none' ELSE 'other' END AS k"
    )
    expected = [["big"], ["none"], ["other"], ["none"], ["big"]]
    assert _bag(run(query, {"xs": values})) == _bag(expected)
    # Grouping key, WHERE, ORDER BY.
    query = (
        "UNWIND $xs AS x WITH x WHERE x + 1 + 1 + 1 > 3 "
        "RETURN x + 1 + 1 + 1 AS k, count(*) AS c ORDER BY k + 1 + 1 + 1 DESC"
    )
    assert run(query, {"xs": [1, 2, 1, 0]}) == [(5, 1), (4, 2)]
    # Aggregates are never moved into the derived table: count(*) there would count its one
    # row (the expression around them is compiled over the grouped layer).
    query = "UNWIND $xs AS x RETURN sum(x) + 1 + 1 + 1 AS s, collect(x)[0] + 1 + 1 AS f"
    assert run(query, {"xs": [1, 2, 3]}) == [(9, 3)]
    query = "UNWIND $xs AS x RETURN count(*) + head($xs) + head($xs) + head($xs) AS c"
    assert run(query, {"xs": [1, 2, 3]}) == [(6,)]
    query = "UNWIND $xs AS x RETURN x, head($xs) + count(*) + head($xs) AS c"
    assert _bag(run(query, {"xs": [1, 2, 3]})) == _bag([[1, 3], [2, 3], [3, 3]])
