"""
tests/sql/test_cypher_clauses.py -- Translated WITH, aggregation, ORDER BY (WP6c), OPTIONAL
MATCH, UNWIND, UNION and FINISH (WP6d).

Every query runs through ``translate()`` on the ``s8_tenants`` golden scenario in SQLite and in
the disposable ``postgres-test`` container (fixture ``cypher_s8``, ``tests/sql/_cypher_harness``).
The expected result of each test is computed in Python from the normalized ``graph`` with a
filter written by hand for that query, never copied from the translator's output.

WP6c (03-compilador.md): ``WITH``, ``WITH *``, ``WHERE`` after ``WITH``, ``LET``, ``FILTER``,
``ORDER BY ... SKIP ... LIMIT`` as a clause; implicit aggregation grouped by identity
(00-maestro 4.3.1 rule 4) with ``count``/``sum``/``avg``/``min``/``max``/``collect`` and
``DISTINCT``; the order inside ``collect`` (4.3.2, D13), compared in order; ``ORDER BY`` with
4.7, ``SKIP``/``LIMIT`` with parameters; the joins of rule 3 (nodes, any_node,
relationships of both tables), the example of rule 5.

WP6d: ``OPTIONAL MATCH`` (Postgres ``LEFT JOIN LATERAL``; SQLite ``LEFT JOIN`` on the shared
nodes, and the rejections with ``reason="unsupported"`` when it depends on anything else),
variables that may be ``NULL`` afterwards (rule 3 with ``LEFT JOIN``, ``n:Label`` ``NULL``);
``UNWIND`` of literals, parameters and an earlier ``collect`` (entities included), keeping the
order of the layer; ``UNION``/``UNION ALL``; ``FINISH``; entities inside ``DYNAMIC`` values
read as maps: rejected with ``reason="phase_b"``.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

import pytest

from scinr.newton.cypher.limits import DEFAULT_MAX_UNION_BRANCHES
from scinr.newton.exceptions import CypherSyntaxError, CypherUnsupportedError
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


def _rels(db: CypherDatabase, rel_type: str) -> list[tuple[dict, dict, dict]]:
    nodes = _nodes(db)
    return [(nodes[r["from"]], r, nodes[r["to"]]) for r in db.relationships(rel_type)]


def _labelled(db: CypherDatabase, label: str) -> list[dict[str, Any]]:
    return [n for n in db.graph["nodes"] if label in n["labels"]]


def _asc(values: Iterable[Any]) -> list[Any]:
    """Cypher ascending order of texts or numbers: by code point / value, nulls last."""
    return sorted(values, key=lambda v: (v is None, v if v is not None else 0))


def _desc(values: Iterable[Any]) -> list[Any]:
    """Cypher descending order: nulls first."""
    present = sorted((v for v in values if v is not None), reverse=True)
    return [None] * sum(v is None for v in values) + present


# ── WITH, WITH *, LET, FILTER, ORDER BY ... as a clause ──────────────────────


def test_wp6c_with_carries_entities(cypher_s8: CypherDatabase) -> None:
    """``WITH d``: the next layer joins ``documents`` again by key for ``d.path`` (rule 3)."""
    got = cypher_s8.run_cypher("MATCH (d:Document) WITH d RETURN d, d.path, d.version")
    expected = [
        [_ref(n), n["props"]["path"], n["props"]["version"]]
        for n in _labelled(cypher_s8, "Document")
    ]
    assert _bag(got) == _bag(expected)


def test_wp6c_with_values_and_aliases(cypher_s8: CypherDatabase) -> None:
    query = (
        "MATCH (d:Document) WITH d.path AS p, d.version * 10 AS v, d AS doc "
        "WITH p, v + 1 AS v, doc RETURN p, v, doc.tenant_id"
    )
    expected = [
        [n["props"]["path"], n["props"]["version"] * 10 + 1, n["props"]["tenant_id"]]
        for n in _labelled(cypher_s8, "Document")
    ]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    # An alias that reuses a variable name: from then on it is the value.
    query = "MATCH (d:Document) WITH d.path AS d RETURN d"
    expected = [[n["props"]["path"]] for n in _labelled(cypher_s8, "Document")]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp6c_with_star_and_relationships(cypher_s8: CypherDatabase) -> None:
    """``WITH *`` keeps every variable; a carried relationship joins ``edges`` by id."""
    query = (
        "MATCH (a:ModelInstance)-[r:REFERENCES]->(b) WITH * "
        "RETURN a.uid, type(r), r.role, b.value, startNode(r).uid AS start"
    )
    expected = [
        [
            a["props"]["uid"],
            "REFERENCES",
            r["props"].get("role"),
            b["props"].get("value"),
            a["props"]["uid"],
        ]
        for a, r, b in _rels(cypher_s8, "REFERENCES")
    ]
    assert expected
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp6c_carried_relationships_of_both_tables(cypher_s8: CypherDatabase) -> None:
    """A relationship of ``edge_union`` and an any_node join again with their union."""
    query = (
        "MATCH (a)-[r:SUPPLIED_BY|MADE_BY]->(b) WITH a, r, b "
        "RETURN a, type(r), r.via_field AS via, b.name AS name, b.value AS value, "
        "labels(b) AS labels, keys(r) AS keys"
    )
    rows = []
    for t in ("SUPPLIED_BY", "MADE_BY"):
        for a, r, b in _rels(cypher_s8, t):
            rows.append(
                [
                    _ref(a),
                    t,
                    r["props"].get("via_field"),
                    b["props"].get("name"),
                    b["props"].get("value"),
                    neo4j_labels(b),
                    sorted(r["props"]),
                ]
            )
    got = [[*row[:6], sorted(row[6])] for row in cypher_s8.run_cypher(query)]
    assert _bag(got) == _bag(rows)


def test_wp6c_where_after_with(cypher_s8: CypherDatabase) -> None:
    docs = _labelled(cypher_s8, "Document")
    query = "MATCH (d:Document) WITH d.path AS p, d WHERE p STARTS WITH 'Shared/' RETURN p"
    expected = [[n["props"]["path"]] for n in docs if n["props"]["path"].startswith("Shared/")]
    assert expected
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    # WHERE of a plain WITH can see the variables of before the projection.
    query = "MATCH (d:Document) WITH d.path AS p WHERE d.tenant_id = 'golden-b' RETURN p"
    expected = [[n["props"]["path"]] for n in docs if n["props"]["tenant_id"] == "golden-b"]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp6c_where_applies_after_order_and_limit(cypher_s8: CypherDatabase) -> None:
    """Neo4j applies the ``WHERE`` of a ``WITH`` after ``ORDER BY``/``SKIP``/``LIMIT``."""
    query = (
        "MATCH (s:StructureNode) WITH s ORDER BY s.id LIMIT 2 "
        "WHERE s.appearance_order = 2 RETURN s.id"
    )
    first_two = sorted(_labelled(cypher_s8, "StructureNode"), key=lambda n: n["props"]["id"])[:2]
    expected = [[n["props"]["id"]] for n in first_two if n["props"]["appearance_order"] == 2]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    assert len(expected) == 1  # the filter really runs after the LIMIT (else 2 rows)


def test_wp6c_let_and_filter(cypher_s8: CypherDatabase) -> None:
    docs = _labelled(cypher_s8, "Document")
    query = (
        "MATCH (d:Document) LET n = d.version * 10, folder = d.is_folder RETURN d.path, n, folder"
    )
    expected = [
        [n["props"]["path"], n["props"]["version"] * 10, n["props"]["is_folder"]] for n in docs
    ]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    query = "MATCH (d:Document) FILTER d.is_folder = false RETURN d.path"
    expected = [[n["props"]["path"]] for n in docs if n["props"]["is_folder"] is False]
    assert expected
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    query = "MATCH (d:Document) FILTER WHERE d.is_folder RETURN count(*) AS c"
    assert cypher_s8.run_cypher(query) == [(sum(n["props"]["is_folder"] for n in docs),)]


def test_wp6c_order_skip_limit_clause(cypher_s8: CypherDatabase) -> None:
    """``ORDER BY ... SKIP ... LIMIT`` as a clause; the final RETURN keeps that order."""
    keys = [(n["props"]["path"], n["props"]["tenant_id"]) for n in _labelled(cypher_s8, "Document")]
    query = (
        "MATCH (d:Document) ORDER BY d.path DESC, d.tenant_id SKIP 1 LIMIT 2 "
        "RETURN d.path, d.tenant_id"
    )
    ordered = sorted(keys, key=lambda k: k[1])
    ordered = sorted(ordered, key=lambda k: k[0], reverse=True)
    assert cypher_s8.run_cypher(query) == ordered[1:3]


def test_wp6c_skip_limit_with_parameters(cypher_s8: CypherDatabase) -> None:
    ids = sorted(n["props"]["id"] for n in _labelled(cypher_s8, "StructureNode"))
    query = "MATCH (s:StructureNode) RETURN s.id ORDER BY s.id SKIP $s LIMIT $l"
    for skip, limit in ((0, 2), (1, 2), (3, 10), (0, 0)):
        got = cypher_s8.run_cypher(query, {"s": skip, "l": limit})
        assert got == [(i,) for i in ids[skip : skip + limit]]
    query = "MATCH (s:StructureNode) WITH s ORDER BY s.id DESC SKIP $s LIMIT $l RETURN s.id"
    assert cypher_s8.run_cypher(query, {"s": 1, "l": 2}) == [(i,) for i in ids[::-1][1:3]]
    with pytest.raises(CypherSyntaxError):
        cypher_s8.translate("MATCH (s:StructureNode) RETURN s.id LIMIT $l", {"l": "2"})
    with pytest.raises(CypherSyntaxError):  # SQLite would read LIMIT -1 as "no limit"
        cypher_s8.translate("MATCH (s:StructureNode) RETURN s.id LIMIT -1")


def test_wp6c_rule_5_example(cypher_s8: CypherDatabase) -> None:
    """00-maestro 4.3.1 rule 5: the LIMIT closes the layer; the next MATCH joins again."""
    query = (
        "MATCH (d:Document)-[:HAS_STRUCTURE]->(s)\n"
        "WITH d, count(s) AS n ORDER BY n DESC LIMIT 10\n"
        "MATCH (d)-[:HAS_STRUCTURE]->(s2:StructureNode)\n"
        "RETURN d.name, n, s2.title"
    )
    pairs = _rels(cypher_s8, "HAS_STRUCTURE")
    counts = Counter(d["key"] for d, _, _ in pairs)
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:10]
    nodes = _nodes(cypher_s8)
    expected = [
        [nodes[key]["props"]["name"], n, s["props"].get("title")]
        for key, n in top
        for d, _, s in pairs
        if d["key"] == key
    ]
    assert expected
    got = cypher_s8.run_cypher(query)
    assert _bag(got) == _bag(expected)
    assert [row[1] for row in got] == sorted((row[1] for row in got), reverse=True)
    compiled = cypher_s8.translate(query)
    sql = str(compiled.statement.compile(dialect=cypher_s8.engine.dialect))
    assert sql.count("JOIN documents") == 1  # d.name: rule 3, once
    # The LIMIT is applied to the first layer, before the second MATCH.
    query = query.replace("LIMIT 10", "LIMIT 1")
    got = cypher_s8.run_cypher(query)
    assert {row[0] for row in got} == {nodes[top[0][0]]["props"]["name"]}
    assert len(got) == top[0][1]


# ── Aggregation ──────────────────────────────────────────────────────────────


def test_wp6c_grouping_by_identity(cypher_s8: CypherDatabase) -> None:
    """Entities group by identity (rule 4), fixed table and any_node."""
    fields = _rels(cypher_s8, "HAS_FIELD")
    by_model: dict[str, list[dict]] = defaultdict(list)
    for c, _, f in fields:
        by_model[c["key"]].append(f)
    nodes = _nodes(cypher_s8)
    query = (
        "MATCH (c:CatalogModel)-[:HAS_FIELD]->(f) "
        "RETURN c, c.name, count(f) AS n, collect(f.name) AS names"
    )
    got = [[c, name, n, sorted(names)] for c, name, n, names in cypher_s8.run_cypher(query)]
    expected = [
        [_ref(nodes[k]), nodes[k]["props"]["name"], len(fs), sorted(f["props"]["name"] for f in fs)]
        for k, fs in by_model.items()
    ]
    assert _bag(got) == _bag(expected)
    query = "MATCH (x)-[:SUPPLIED_BY|MADE_BY]->(y) RETURN y, count(x) AS n"
    targets = Counter(
        b["key"] for t in ("SUPPLIED_BY", "MADE_BY") for _, _, b in _rels(cypher_s8, t)
    )
    expected = [[_ref(nodes[k]), n] for k, n in targets.items()]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp6c_aggregate_functions(cypher_s8: CypherDatabase) -> None:
    sections = [n["props"] for n in _labelled(cypher_s8, "StructureNode")]
    orders = [p["appearance_order"] for p in sections]
    titles = [p["title"] for p in sections]
    query = (
        "MATCH (s:StructureNode) RETURN count(*) AS c, count(s.appearance_order) AS co, "
        "count(DISTINCT s.appearance_order) AS cd, sum(s.appearance_order) AS su, "
        "sum(DISTINCT s.appearance_order) AS sd, avg(s.appearance_order) AS av, "
        "min(s.title) AS mi, max(s.title) AS ma, min(s.appearance_order) AS mo, "
        "collect(DISTINCT s.appearance_order) AS cl, count(s.no_such) AS cn"
    )
    ((c, co, cd, su, sd, av, mi, ma, mo, cl, cn),) = cypher_s8.run_cypher(query)
    assert (c, co, cd, su, sd) == (
        len(sections),
        len(orders),
        len(set(orders)),
        sum(orders),
        sum(set(orders)),
    )
    assert av == pytest.approx(sum(orders) / len(orders))
    assert (mi, ma, mo) == (min(titles), max(titles), min(orders))
    assert sorted(cl) == sorted(set(orders)) and cn == 0
    # No input rows: one row, count 0, sum 0, avg / min null, collect [].
    query = (
        "MATCH (s:StructureNode {title: 'no such title'}) "
        "RETURN count(*), sum(s.appearance_order), avg(s.appearance_order), min(s.title), "
        "collect(s.id)"
    )
    assert cypher_s8.run_cypher(query) == [(0, 0, None, None, [])]
    # Grouped and DYNAMIC values (properties of any_node come from ``_doc``).
    query = (
        "MATCH (m:ModelInstance)-[:REFERENCES]->(e) "
        "RETURN m.uid, count(DISTINCT e) AS d, collect(DISTINCT e.value) AS vs, min(e.value) AS mi"
    )
    groups: dict[str, list[dict]] = defaultdict(list)
    for a, _, b in _rels(cypher_s8, "REFERENCES"):
        groups[a["props"]["uid"]].append(b)
    expected = []
    for uid, es in groups.items():
        values = {e["props"].get("value") for e in es} - {None}
        expected.append([uid, len({e["key"] for e in es}), sorted(values), min(values)])
    got = [[u, d, sorted(vs), mi] for u, d, vs, mi in cypher_s8.run_cypher(query)]
    assert _bag(got) == _bag(expected)


def test_wp6c_aggregation_in_with_and_having(cypher_s8: CypherDatabase) -> None:
    """``WITH c, count(f) AS n WHERE n > k``: the WHERE runs over the groups."""
    sizes = Counter(c["props"]["name"] for c, _, _ in _rels(cypher_s8, "HAS_FIELD"))
    threshold = sorted(sizes.values())[len(sizes) // 2]
    query = (
        "MATCH (c:CatalogModel)-[:HAS_FIELD]->(f) WITH c, count(f) AS n WHERE n > $k "
        "RETURN c.name, n"
    )
    expected = [[name, n] for name, n in sizes.items() if n > threshold]
    assert expected and len(expected) < len(sizes)
    assert _bag(cypher_s8.run_cypher(query, {"k": threshold})) == _bag(expected)
    query = "MATCH (c:CatalogModel)-[:HAS_FIELD]->(f) WITH DISTINCT c RETURN c.name"
    assert _bag(cypher_s8.run_cypher(query)) == _bag([[name] for name in sizes])
    query = (
        "MATCH (c:CatalogModel)-[:HAS_FIELD]->(f) WITH c.name AS name, count(*) AS n "
        "WITH sum(n) AS total, max(n) AS biggest RETURN total, biggest"
    )
    assert cypher_s8.run_cypher(query) == [(sum(sizes.values()), max(sizes.values()))]


def test_wp6c_aggregates_mixed_with_grouping_keys(cypher_s8: CypherDatabase) -> None:
    """``c.name + ...count(f)``: the non-aggregated part must be a grouping key (Neo4j)."""
    sizes = Counter(c["props"]["name"] for c, _, _ in _rels(cypher_s8, "HAS_FIELD"))
    query = (
        "MATCH (c:CatalogModel)-[:HAS_FIELD]->(f) "
        "RETURN c.name, c.name + ':' + toString(count(f)) AS label, count(f) * 2 AS twice"
    )
    expected = [[name, f"{name}:{n}", n * 2] for name, n in sizes.items()]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    query = "MATCH (c:CatalogModel)-[:HAS_FIELD]->(f) RETURN c, size(c.name) + count(f) AS x"
    nodes = {c["props"]["name"]: c for c, _, _ in _rels(cypher_s8, "HAS_FIELD")}
    expected = [[_ref(nodes[name]), len(name) + n] for name, n in sizes.items()]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    with pytest.raises(CypherSyntaxError):
        cypher_s8.translate(
            "MATCH (c:CatalogModel)-[:HAS_FIELD]->(f) RETURN c.name, f.name + toString(count(*))"
        )


# ── Order (4.7) and the order inside collect (4.3.2) ─────────────────────────


def test_wp6c_order_by_text_nulls_and_dynamic(cypher_s8: CypherDatabase) -> None:
    """Texts by code point; nulls last ascending and first descending; DYNAMIC values of
    any_node by the global order of types, then value."""
    labels = {"CatalogModel", "Theme", "EntityLabel"}
    nodes = [n for n in cypher_s8.graph["nodes"] if labels & set(n["labels"])]
    names = [n["props"].get("name") for n in nodes]
    assert None in names  # entity labels have no name
    assert any(v and v[0].islower() for v in names) and any(v and v[0].isupper() for v in names)
    query = "MATCH (n:CatalogModel|Theme|EntityLabel) RETURN n.name ORDER BY n.name"
    assert [r[0] for r in cypher_s8.run_cypher(query)] == _asc(names)
    query = "MATCH (n:CatalogModel|Theme|EntityLabel) RETURN n.name ORDER BY n.name DESC"
    assert [r[0] for r in cypher_s8.run_cypher(query)] == _desc(names)
    titles = [n["props"]["title"] for n in _labelled(cypher_s8, "StructureNode")]
    query = "MATCH (s:StructureNode) RETURN s.title ORDER BY toUpper(s.title) DESC"
    expected = sorted(titles, key=str.upper, reverse=True)
    assert [r[0] for r in cypher_s8.run_cypher(query)] == expected
    # Strings before numbers (00-maestro 4.7, global order of types; checked against Neo4j
    # in WP12).
    query = (
        "MATCH (n:Document|Theme) WITH CASE WHEN n:Theme THEN n.path ELSE n.version END AS k "
        "RETURN k ORDER BY k"
    )
    texts = sorted(n["props"]["path"] for n in _labelled(cypher_s8, "Theme"))
    numbers = sorted(n["props"]["version"] for n in _labelled(cypher_s8, "Document"))
    assert [r[0] for r in cypher_s8.run_cypher(query)] == texts + numbers


def test_wp6c_distinct_with_order(cypher_s8: CypherDatabase) -> None:
    orders = {n["props"]["appearance_order"] for n in _labelled(cypher_s8, "StructureNode")}
    query = "MATCH (s:StructureNode) RETURN DISTINCT s.appearance_order AS o ORDER BY o DESC"
    assert cypher_s8.run_cypher(query) == [(o,) for o in sorted(orders, reverse=True)]
    query = "MATCH (d:Document) RETURN DISTINCT d.name ORDER BY d.name SKIP 1"
    names = sorted({n["props"]["name"] for n in _labelled(cypher_s8, "Document")})
    assert cypher_s8.run_cypher(query) == [(n,) for n in names[1:]]
    query = "MATCH (d:Document) WITH DISTINCT d.name AS name ORDER BY name DESC RETURN name"
    assert cypher_s8.run_cypher(query) == [(n,) for n in names[::-1]]


def test_wp6c_collect_follows_the_previous_order(cypher_s8: CypherDatabase) -> None:
    """4.3.2: ``WITH x ORDER BY ... RETURN collect(x)`` keeps the order; compared in order."""
    ids = sorted(n["props"]["id"] for n in _labelled(cypher_s8, "StructureNode"))
    query = "MATCH (s:StructureNode) WITH s ORDER BY s.id DESC RETURN collect(s.id) AS ids"
    assert cypher_s8.run_cypher(query) == [(ids[::-1],)]
    # Kept through clauses that do not reorder (LET, MATCH), and per group.
    sections = [n["props"] for n in _labelled(cypher_s8, "StructureNode")]
    parents = Counter(
        s["props"]["id"] for t in ("HAS_STRUCTURE", "HAS_CHILD") for _, _, s in _rels(cypher_s8, t)
    )
    assert set(parents.values()) == {1}  # a tree: the MATCH keeps one row per section
    query = (
        "MATCH (s:StructureNode) WITH s ORDER BY s.appearance_order DESC, s.id LET t = s.title "
        "MATCH (s)<-[:HAS_STRUCTURE|HAS_CHILD]-(p) RETURN collect(t) AS titles"
    )
    ordered = sorted(sorted(sections, key=lambda p: p["id"]), key=lambda p: -p["appearance_order"])
    assert cypher_s8.run_cypher(query) == [([p["title"] for p in ordered],)]
    query = (
        "MATCH (s:StructureNode) WITH s ORDER BY s.appearance_order, s.id DESC "
        "RETURN s.appearance_order AS o, collect(s.id) AS ids"
    )
    by_order: dict[int, list[str]] = defaultdict(list)
    for p in sorted(sections, key=lambda p: p["id"], reverse=True):
        by_order[p["appearance_order"]].append(p["id"])
    assert _bag(cypher_s8.run_cypher(query)) == _bag([[o, v] for o, v in by_order.items()])
    query = (
        "MATCH (s:StructureNode) WITH s ORDER BY s.title "
        "RETURN collect(s.title)[0] AS first, collect(s.title) AS all"
    )
    titles = sorted(p["title"] for p in sections)
    assert cypher_s8.run_cypher(query) == [(titles[0], titles)]


def test_wp6c_collect_order_needs_sqlite_3_44(cypher_s8: CypherDatabase, monkeypatch) -> None:
    """D13: with SQLite < 3.44, ``collect()`` after ``ORDER BY`` is rejected."""
    monkeypatch.setattr(SqliteDialect, "cypher_ordered_aggregates", lambda self: False)
    query = "MATCH (s:StructureNode) WITH s ORDER BY s.id RETURN collect(s.id) AS ids"
    if cypher_s8.backend == "sqlite":
        with pytest.raises(CypherUnsupportedError) as info:
            cypher_s8.translate(query)
        assert info.value.reason == "unsupported"
        # Without the previous ORDER BY, collect() works on any version.
        unordered = "MATCH (s:StructureNode) RETURN collect(s.id) AS ids"
        ((ids,),) = cypher_s8.run_cypher(unordered)
        assert sorted(ids) == sorted(
            n["props"]["id"] for n in _labelled(cypher_s8, "StructureNode")
        )
    else:
        assert cypher_s8.run_cypher(query)


# ── WP6d: OPTIONAL MATCH ─────────────────────────────────────────────────────


def _children(db: CypherDatabase, rel_type: str) -> dict[str, list[dict[str, Any]]]:
    """Node key -> the nodes it points to with *rel_type*."""
    found: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a, _, b in _rels(db, rel_type):
        found[a["key"]].append(b)
    return found


def _or_none(items: list[Any]) -> list[Any]:
    """OPTIONAL MATCH: the matches, or one ``null`` row when there is none."""
    return items or [None]


def _p(node: dict[str, Any] | None, key: str) -> Any:
    return None if node is None else node["props"].get(key)


def test_wp6d_optional_match_keeps_every_row(cypher_s8: CypherDatabase) -> None:
    """The rows without a match stay, with nulls; ``s:Section`` of a null node is null."""
    structure = _children(cypher_s8, "HAS_STRUCTURE")
    docs = _labelled(cypher_s8, "Document")
    query = (
        "MATCH (d:Document) OPTIONAL MATCH (d)-[r:HAS_STRUCTURE]->(s) "
        "RETURN d.path, d.tenant_id, s.title, s:Section AS sec, s IS NULL AS missing, type(r)"
    )
    expected = [
        [
            _p(d, "path"),
            _p(d, "tenant_id"),
            _p(s, "title"),
            None if s is None else "Section" in s["labels"],
            s is None,
            None if s is None else "HAS_STRUCTURE",
        ]
        for d in docs
        for s in _or_none(structure[d["key"]])
    ]
    assert any(row[2] is None for row in expected) and any(row[2] for row in expected)
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    sql = str(cypher_s8.translate(query).statement.compile(dialect=cypher_s8.engine.dialect))
    assert ("LATERAL" in sql) is (cypher_s8.backend == "postgres")
    assert "LEFT OUTER JOIN" in sql
    # Carried to the next layer: the joins of rule 3 are LEFT JOINs (the row stays).
    query = (
        "MATCH (d:Document) OPTIONAL MATCH (d)-[r:HAS_STRUCTURE]->(s) WITH d, r, s "
        "RETURN d.path, s.title, s:Section AS sec, type(r), s"
    )
    expected = [
        [
            _p(d, "path"),
            _p(s, "title"),
            None if s is None else "Section" in s["labels"],
            None if s is None else "HAS_STRUCTURE",
            None if s is None else _ref(s),
        ]
        for d in docs
        for s in _or_none(structure[d["key"]])
    ]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp6d_optional_match_where_is_part_of_the_pattern(cypher_s8: CypherDatabase) -> None:
    structure = _children(cypher_s8, "HAS_STRUCTURE")
    query = (
        "MATCH (d:Document) OPTIONAL MATCH (d)-[:HAS_STRUCTURE]->(s) "
        "WHERE s.appearance_order = 2 RETURN d.path, d.tenant_id, s.title"
    )
    expected = [
        [_p(d, "path"), _p(d, "tenant_id"), _p(s, "title")]
        for d in _labelled(cypher_s8, "Document")
        for s in _or_none([s for s in structure[d["key"]] if _p(s, "appearance_order") == 2])
    ]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    # A property of a shared node (read again after a WITH: rule 3 inside the subquery).
    query = (
        "MATCH (d:Document) WITH d OPTIONAL MATCH (d)-[:HAS_STRUCTURE]->(s) "
        "WHERE d.path STARTS WITH 'Shared/' RETURN d.path, d.tenant_id, s.title"
    )
    expected = [
        [_p(d, "path"), _p(d, "tenant_id"), _p(s, "title")]
        for d in _labelled(cypher_s8, "Document")
        for s in _or_none(structure[d["key"]] if _p(d, "path").startswith("Shared/") else [])
    ]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    # Only nodes of before: the rows stay (OPTIONAL MATCH never removes one).
    query = "MATCH (a:Document) OPTIONAL MATCH (a) WHERE a.is_folder RETURN a.path"
    assert _bag(cypher_s8.run_cypher(query)) == _bag(
        [[_p(d, "path")] for d in _labelled(cypher_s8, "Document")]
    )


def test_wp6d_optional_match_chains_and_aggregates(cypher_s8: CypherDatabase) -> None:
    structure = _children(cypher_s8, "HAS_STRUCTURE")
    children = _children(cypher_s8, "HAS_CHILD")
    docs = _labelled(cypher_s8, "Document")
    query = (
        "MATCH (d:Document) OPTIONAL MATCH (d)-[:HAS_STRUCTURE]->(s) "
        "OPTIONAL MATCH (s)-[:HAS_CHILD]->(c) RETURN d.path, d.tenant_id, s.title, c.title"
    )
    expected = [
        [_p(d, "path"), _p(d, "tenant_id"), _p(s, "title"), _p(c, "title")]
        for d in docs
        for s in _or_none(structure[d["key"]])
        for c in _or_none(children[s["key"]] if s is not None else [])
    ]
    assert any(row[3] for row in expected) and any(row[2] and not row[3] for row in expected)
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    # A later MATCH on a null node removes the row.
    query = (
        "MATCH (d:Document) OPTIONAL MATCH (d)-[:HAS_STRUCTURE]->(s) "
        "MATCH (s)-[:HAS_CHILD]->(c) RETURN d.path, s.title, c.title"
    )
    expected = [
        [_p(d, "path"), _p(s, "title"), _p(c, "title")]
        for d in docs
        for s in structure[d["key"]]
        for c in children[s["key"]]
    ]
    assert expected
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    # count() and collect() leave the nulls out.
    query = (
        "MATCH (d:Document) OPTIONAL MATCH (d)-[:HAS_STRUCTURE]->(s) "
        "RETURN d.tenant_id, d.path, count(s) AS n, collect(s.title) AS titles"
    )
    expected = [
        [
            _p(d, "tenant_id"),
            _p(d, "path"),
            len(structure[d["key"]]),
            sorted(_p(s, "title") for s in structure[d["key"]]),
        ]
        for d in docs
    ]
    got = [[t, p, n, sorted(ts)] for t, p, n, ts in cypher_s8.run_cypher(query)]
    assert _bag(got) == _bag(expected)


def test_wp6d_optional_match_first_and_any_node(cypher_s8: CypherDatabase) -> None:
    """As the first clause: one row of nulls when nothing matches. A shared node with several
    candidate labels joins by label and key."""
    query = "OPTIONAL MATCH (x:Document {path: 'nope'}) RETURN x, x.path, x:Document AS doc"
    assert cypher_s8.run_cypher(query) == [(None, None, None)]
    query = "OPTIONAL MATCH (x:Document {path: 'Shared'}) RETURN x.tenant_id"
    expected = [
        [_p(d, "tenant_id")] for d in _labelled(cypher_s8, "Document") if _p(d, "path") == "Shared"
    ]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    query = "OPTIONAL MATCH (n:NoSuchLabel) WITH n UNWIND [1, 2] AS k RETURN n, k"
    assert _bag(cypher_s8.run_cypher(query)) == _bag([[None, 1], [None, 2]])
    structure = _children(cypher_s8, "HAS_STRUCTURE")
    query = (
        "MATCH (x:Document|Theme) OPTIONAL MATCH (x)-[:HAS_STRUCTURE]->(s) RETURN x.path, s.title"
    )
    nodes = _labelled(cypher_s8, "Document") + _labelled(cypher_s8, "Theme")
    expected = [
        [_p(x, "path"), _p(s, "title")] for x in nodes for s in _or_none(structure[x["key"]])
    ]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp6d_optional_match_outside_its_pattern(cypher_s8: CypherDatabase) -> None:
    """Depending on a variable of before that is not a node of the pattern: Postgres
    (LATERAL) runs it; SQLite rejects it with ``reason="unsupported"``."""
    structure = _children(cypher_s8, "HAS_STRUCTURE")
    docs = _labelled(cypher_s8, "Document")
    queries = {
        (
            "MATCH (d:Document), (e:Document) OPTIONAL MATCH (d)-[:HAS_STRUCTURE]->(s) "
            "WHERE e.path = 'Shared/shared.txt' AND s.tenant_id = e.tenant_id "
            "RETURN d.path, d.tenant_id, e.path, e.tenant_id, s.title"
        ): [
            [_p(d, "path"), _p(d, "tenant_id"), _p(e, "path"), _p(e, "tenant_id"), _p(s, "title")]
            for d in docs
            for e in docs
            for s in _or_none(
                [
                    s
                    for s in structure[d["key"]]
                    if _p(e, "path") == "Shared/shared.txt"
                    and _p(s, "tenant_id") == _p(e, "tenant_id")
                ]
            )
        ],
        (
            "MATCH (d:Document) WITH d.tenant_id AS t, count(*) AS c "
            "OPTIONAL MATCH (s:StructureNode {tenant_id: t}) RETURN t, c, count(s)"
        ): [
            [t, c, sum(_p(s, "tenant_id") == t for s in _labelled(cypher_s8, "StructureNode"))]
            for t, c in Counter(_p(d, "tenant_id") for d in docs).items()
        ],
    }
    for query, expected in queries.items():
        if cypher_s8.backend == "sqlite":
            with pytest.raises(CypherUnsupportedError) as info:
                cypher_s8.translate(query)
            assert info.value.reason == "unsupported"
            assert "LATERAL" in str(info.value)
        else:
            assert any(row[-1] for row in expected)
            assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp6d_patterns_still_rejected(cypher_s8: CypherDatabase) -> None:
    for query in (
        "MATCH (a:Document)-[r:IS_COMPOSED_OF]->(b) OPTIONAL MATCH (a)-[r]->(c) RETURN 1",
        "UNWIND [1] AS n MATCH (n)-->(m) RETURN m",
        "UNWIND [1] AS n OPTIONAL MATCH (n)-->(m) RETURN m",
    ):
        with pytest.raises(CypherUnsupportedError) as info:
            cypher_s8.translate(query)
        assert info.value.reason == "phase_b", query


# ── WP6d: UNWIND ─────────────────────────────────────────────────────────────


def test_wp6d_unwind_literals_and_parameters(cypher_s8: CypherDatabase) -> None:
    run = cypher_s8.run_cypher
    assert _bag(run("UNWIND [1, 2, 3] AS x RETURN x, x * 10")) == _bag([[1, 10], [2, 20], [3, 30]])
    assert _bag(run("UNWIND $l AS x RETURN x + 1", {"l": [4, 5]})) == _bag([[5], [6]])
    assert run("UNWIND $l AS x RETURN x", {"l": []}) == []
    statements = {  # D21: the SQL depends on the type of the list, never on its value
        str(cypher_s8.translate("UNWIND $l AS x RETURN x", {"l": v}).statement)
        for v in ([], [1], [1, 2, 3])
    }
    assert len(statements) == 1
    assert run("UNWIND null AS x RETURN x") == []
    assert run("UNWIND [] AS x RETURN x") == []
    assert run("UNWIND 5 AS x RETURN x") == [(5,)]  # a single value: a list of one
    got = run("WITH [1, 'a', null, [2, 3], {k: true}] AS l UNWIND l AS x RETURN x")
    assert _bag(got) == _bag([[1], ["a"], [None], [[2, 3]], [{"k": True}]])
    got = run("UNWIND [[1, 2], [3]] AS l UNWIND l AS x RETURN x, size(l)")
    assert _bag(got) == _bag([[1, 2], [2, 2], [3, 1]])
    # Per row of the layer: the list of each row.
    docs = _labelled(cypher_s8, "Document")
    query = "MATCH (d:Document) UNWIND [d.path, d.tenant_id] AS v RETURN v"
    expected = [[_p(d, k)] for d in docs for k in ("path", "tenant_id")]
    assert _bag(run(query)) == _bag(expected)
    query = "MATCH (d:Document) WITH collect(d.path) AS paths UNWIND paths AS p RETURN p, count(*)"
    expected = Counter(_p(d, "path") for d in docs)
    assert _bag(run(query)) == _bag([[p, n] for p, n in expected.items()])
    with pytest.raises(CypherSyntaxError):
        cypher_s8.translate("MATCH (d:Document) UNWIND collect(d) AS x RETURN x")


def test_wp6d_unwind_collected_entities(cypher_s8: CypherDatabase) -> None:
    """``UNWIND`` of a ``collect(n)``: nodes and relationships again (properties, labels,
    patterns, rule 3), never maps."""
    sections = _labelled(cypher_s8, "StructureNode")
    query = (
        "MATCH (s:StructureNode) WITH collect(s) AS ss UNWIND ss AS x "
        "RETURN x, x.title, x:Section AS sec, labels(x) AS labels"
    )
    expected = [[_ref(s), _p(s, "title"), True, neo4j_labels(s)] for s in sections]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    children = _children(cypher_s8, "HAS_CHILD")
    query = (
        "MATCH (s:StructureNode) WITH collect(DISTINCT s) AS ss UNWIND ss AS x "
        "MATCH (x)-[:HAS_CHILD]->(c) RETURN x.title, c.title"
    )
    expected = [[_p(s, "title"), _p(c, "title")] for s in sections for c in children[s["key"]]]
    assert expected
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    # Any node, compared with a node of the layer.
    query = (
        "MATCH (n:Document|Theme) WITH collect(n) AS ns UNWIND ns AS x "
        "MATCH (m:Document|Theme) WHERE m = x RETURN x.path, count(*)"
    )
    nodes = _labelled(cypher_s8, "Document") + _labelled(cypher_s8, "Theme")
    by_path = Counter(_p(n, "path") for n in nodes)  # each x equals exactly one m
    assert _bag(cypher_s8.run_cypher(query)) == _bag([[p, c] for p, c in by_path.items()])
    # Relationships of both tables (``edges`` and ``catalog_edges``).
    query = (
        "MATCH (a)-[r:SUPPLIED_BY|MADE_BY]->(b) WITH collect(r) AS rs UNWIND rs AS r "
        "RETURN type(r), r.via_field, endNode(r).name"
    )
    expected = [
        [t, rel["props"].get("via_field"), _p(b, "name")]
        for t in ("SUPPLIED_BY", "MADE_BY")
        for _, rel, b in _rels(cypher_s8, t)
    ]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    # After an OPTIONAL MATCH: collect() leaves the nulls out.
    structure = _children(cypher_s8, "HAS_STRUCTURE")
    query = (
        "MATCH (d:Document) OPTIONAL MATCH (d)-[:HAS_STRUCTURE]->(s) "
        "WITH d, collect(s) AS ss UNWIND ss AS x RETURN d.path, x.title"
    )
    expected = [
        [_p(d, "path"), _p(s, "title")]
        for d in _labelled(cypher_s8, "Document")
        for s in structure[d["key"]]
    ]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp6d_unwind_keeps_the_order(cypher_s8: CypherDatabase) -> None:
    """The order of the layer (and then the position in the list) is kept for collect()."""
    ids = sorted(_p(s, "id") for s in _labelled(cypher_s8, "StructureNode"))
    query = (
        "MATCH (s:StructureNode) WITH s ORDER BY s.id DESC UNWIND [1, 2] AS k "
        "RETURN collect(s.id + ':' + toString(k)) AS c"
    )
    expected = [f"{i}:{k}" for i in ids[::-1] for k in (1, 2)]
    assert cypher_s8.run_cypher(query) == [(expected,)]
    query = "MATCH (s:StructureNode) WITH s ORDER BY s.id UNWIND [s.id] AS v RETURN v"
    assert cypher_s8.run_cypher(query) == [(i,) for i in ids]


def test_wp6d_entities_inside_values(cypher_s8: CypherDatabase) -> None:
    """A node inside a list, map, CASE...: returned and compared as the node; read as a map
    (properties, keys, map projection, IS :: MAP), ordered or used as a node pattern: rejected
    with ``reason="phase_b"`` (never translated as the map ``{"$n": [...]}``)."""
    docs = _labelled(cypher_s8, "Document")
    query = "MATCH (n:Document) WITH n, [n] AS l UNWIND l AS x RETURN x, x = n, n IN l"
    expected = [[_ref(d), True, True] for d in docs]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    query = "MATCH (n:Document) WITH [n, n] AS l UNWIND l AS x RETURN count(DISTINCT x)"
    assert cypher_s8.run_cypher(query) == [(len(docs),)]
    query = "MATCH (n:Document) WITH n {.path} AS m RETURN m.path"  # no node inside
    assert _bag(cypher_s8.run_cypher(query)) == _bag([[_p(d, "path")] for d in docs])
    # WP9: an element of a list of nodes with a known template is a node again.
    run = cypher_s8.run_cypher
    paths = {_p(d, "path") for d in docs}
    query = "MATCH (n:Document) WITH [n] AS l UNWIND l AS x RETURN x.path"
    assert _bag(run(query)) == _bag([[_p(d, "path")] for d in docs])
    for query in (
        "MATCH (n:Document) WITH collect(n)[0] AS x RETURN x.path",
        "MATCH (n:Document) WITH collect(n) AS l RETURN l[0]['path']",
    ):
        ((path,),) = run(query)
        assert path in paths, query
    ((keys,),) = run("MATCH (n:Document) RETURN keys(head(collect(n)))")
    assert sorted(keys) in [sorted(k) for (k,) in run("MATCH (n:Document) RETURN keys(n)")]
    ((props,),) = run("MATCH (n:Document) RETURN properties(last(collect(n)))")
    assert props in [p for (p,) in run("MATCH (n:Document) RETURN properties(n)")]
    query = "MATCH (n:Document) RETURN [x IN collect(n) WHERE x.is_folder] AS f"
    ((folders,),) = run(query)
    assert _bag([f] for f in folders) == _bag([_ref(d)] for d in docs if _p(d, "is_folder"))
    for query, same in (
        ("WITH [n] AS l UNWIND l AS x RETURN x ORDER BY x", "RETURN n"),
        ("WITH [n] AS l UNWIND l AS x RETURN x IS :: MAP", "RETURN n IS :: MAP"),
        ("WITH [n] AS l UNWIND l AS x MATCH (x)-->(m) RETURN m", "MATCH (n)-->(m) RETURN m"),
        ("WITH [n] AS l UNWIND l AS x RETURN labels(x)", "RETURN labels(n)"),
    ):
        got = run(f"MATCH (n:Document) {query}")
        assert _bag(got) == _bag(run(f"MATCH (n:Document) {same}")), query
    with pytest.raises(CypherSyntaxError):  # as min(n): nodes are not ordered by min()
        cypher_s8.translate("MATCH (n:Document) WITH [n] AS l UNWIND l AS x RETURN min(x)")
    for query in (
        "MATCH (n:Document) WITH CASE WHEN n.is_folder THEN n END AS x RETURN x.path",
        "MATCH (n:Document) WITH coalesce(n, n) AS x RETURN x {.path}",
        "MATCH (n:Document) WITH n {.path, self: n} AS m RETURN m.self.path",
    ):
        with pytest.raises(CypherUnsupportedError) as info:
            cypher_s8.translate(query)
        assert info.value.reason == "phase_b", query


# ── WP6d: UNION, FINISH ──────────────────────────────────────────────────────


def test_wp6d_union(cypher_s8: CypherDatabase) -> None:
    docs = _labelled(cypher_s8, "Document")
    paths = [_p(d, "path") for d in docs]
    run = cypher_s8.run_cypher
    query = "MATCH (d:Document) RETURN d.path AS p UNION RETURN 'x' AS p"
    assert _bag(run(query)) == _bag([[p] for p in {*paths, "x"}])
    assert cypher_s8.translate(query).columns == ("p",)
    query = "MATCH (d:Document) RETURN d.path AS p UNION ALL RETURN 'x' AS p"
    assert _bag(run(query)) == _bag([[p] for p in [*paths, "x"]])
    # Different types in the branches: DYNAMIC (NULL takes the type of the others).
    query = (
        "MATCH (d:Document) RETURN d.version AS v UNION ALL RETURN 'x' AS v "
        "UNION ALL RETURN null AS v"
    )
    assert _bag(run(query)) == _bag([[_p(d, "version")] for d in docs] + [["x"], [None]])
    query = "MATCH (d:Document) RETURN d.is_folder AS f UNION RETURN null AS f"
    assert _bag(run(query)) == _bag([[f] for f in {_p(d, "is_folder") for d in docs}] + [[None]])
    # Entities (by identity), aggregates, several columns.
    sections = _labelled(cypher_s8, "StructureNode")
    query = "MATCH (d:Document) RETURN d AS x UNION MATCH (d:Document) RETURN d AS x"
    assert _bag(run(query)) == _bag([[_ref(n)] for n in docs])
    query = "MATCH (d:Document) RETURN d AS x UNION ALL MATCH (s:StructureNode) RETURN s AS x"
    assert _bag(run(query)) == _bag([[_ref(n)] for n in docs + sections])
    query = "MATCH (d:Document) RETURN d AS x UNION ALL RETURN 1 AS x"  # node and number
    assert _bag(run(query)) == _bag([[_ref(n)] for n in docs] + [[1]])
    query = (
        "MATCH (d:Document) RETURN d.tenant_id AS t, count(*) AS c "
        "UNION ALL RETURN 'all' AS t, $n AS c"
    )
    expected = [[t, c] for t, c in Counter(_p(d, "tenant_id") for d in docs).items()]
    assert _bag(run(query, {"n": len(docs)})) == _bag([*expected, ["all", len(docs)]])
    # A branch orders only to cut; a branch's own LIMIT stays in that branch.
    query = (
        "MATCH (d:Document) RETURN d.path AS p ORDER BY p LIMIT 1 "
        "UNION ALL MATCH (s:StructureNode) RETURN s.id AS p ORDER BY p DESC LIMIT 1"
    )
    ids = sorted(_p(s, "id") for s in sections)
    assert _bag(run(query)) == _bag([[sorted(paths)[0]], [ids[-1]]])
    query = "MATCH (d:Document) WITH d ORDER BY d.path RETURN d.path AS p UNION ALL RETURN 'x' AS p"
    statement = cypher_s8.translate(query).statement
    assert "ORDER BY" not in str(statement.compile(dialect=cypher_s8.engine.dialect))
    with pytest.raises(CypherSyntaxError):
        cypher_s8.translate("RETURN 1 AS a UNION RETURN 2 AS b")


def test_wp6d_union_branches_count_towards_the_limit(cypher_s8: CypherDatabase) -> None:
    """00-maestro 5.4: every branch of a UNION counts (the configured limit, 96 by default)."""
    limit = DEFAULT_MAX_UNION_BRANCHES
    union = " UNION ALL ".join(["RETURN 1 AS x"] * limit)
    assert cypher_s8.run_cypher(union) == [(1,)] * limit
    with pytest.raises(CypherUnsupportedError) as info:
        cypher_s8.translate(union + " UNION ALL RETURN 1 AS x")
    assert info.value.reason == "limits"
    # Branches of any_node count too: 4 candidate labels + (limit - 3) RETURNs > limit.
    nodes = "MATCH (n:Document|Theme|CatalogModel|EntityLabel) RETURN 1 AS x"
    with pytest.raises(CypherUnsupportedError) as info:
        cypher_s8.translate(" UNION ALL ".join([nodes] + ["RETURN 1 AS x"] * (limit - 3)))
    assert info.value.reason == "limits"


def test_wp6d_finish(cypher_s8: CypherDatabase) -> None:
    """``FINISH``: the query runs and returns no row and no column."""
    for query in (
        "MATCH (d:Document) FINISH",
        "MATCH (d:Document) WITH d.path AS p ORDER BY p LIMIT 2 FINISH",
        "UNWIND [1, 2] AS x FINISH",
    ):
        compiled = cypher_s8.translate(query)
        assert compiled.columns == () and compiled.hydration == ()
        assert cypher_s8.execute(compiled) == []
