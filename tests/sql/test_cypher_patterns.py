"""
tests/sql/test_cypher_patterns.py -- Translated MATCH / RETURN on SQLite and Postgres (WP6a-b).

Every query runs through ``translate()`` on the ``s8_tenants`` golden scenario
(``tests/sql/_cypher_harness.py``, fixture ``cypher_s8``: SQLite and the disposable
``postgres-test`` container). The expected result of each test is computed in Python from the
normalized ``graph`` that ``run_scenario`` returned, with a filter written by hand for that
query: never copied from the output of the translator.

WP6a (03-compilador.md): example 1 of 00-maestro 12 (input and guard output) and one test per
construction: fixed and role labels, impossible and unknown labels, ``{k: v}``, inline and
``MATCH`` ``WHERE``, directed relationships of ``edges``, several patterns, relationship
uniqueness, ``RETURN`` of properties and scalars, ``DISTINCT``, aliases and column names.

WP6b: example 3 of 00-maestro 12 (guard output), ``any_node`` and label expressions,
candidate labels from the relationship ends, label tests, ``tenant_id`` ``NULL`` in the
catalog, undirected relationships, ``edges`` and ``catalog_edges`` mixed (``edge_union``),
untyped and multi-type relationships, their properties and ``WHERE``, uniqueness by
``(_tbl, id)``, whole documents (``properties``, ``keys``, ``labels``, ``n[$k]``,
``elementId``, ``startNode``/``endNode``) and the provisional self-loop rule.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Iterable
from typing import Any

import pytest

from scinr.newton.exceptions import CypherUnsupportedError
from scinr.newton.graph.identity import encode_key, node_identity
from tests.golden._dump import _OBJECT_ID_RE, _TIMESTAMP_RE, TIMESTAMP_PLACEHOLDER
from tests.sql._cypher_harness import CypherDatabase, cypher_s8, neo4j_labels

#: The fixture of the harness (imported to be visible here; listed so it counts as used).
FIXTURES = (cypher_s8,)

# ── Helpers: expected values from the normalized graph ───────────────────────


def _bag(rows: Iterable[Iterable[Any]]) -> list[str]:
    """Rows as a sorted multiset (order-insensitive comparison)."""
    return sorted(json.dumps(list(r), sort_keys=True, default=str) for r in rows)


def _ref(node: dict[str, Any]) -> dict[str, list[str]]:
    """The JSON reference of a node of ``graph`` (00-maestro 4.6.1): label and ``_key``."""
    primary, _ = node_identity(node["labels"])
    return {"$n": [primary, encode_key(primary, node["props"])]}


def _nodes(db: CypherDatabase) -> dict[str, dict[str, Any]]:
    return {n["key"]: n for n in db.graph["nodes"]}


def _pairs(
    db: CypherDatabase,
    rel_type: str,
    source: str,
    target: str,
    where: Callable[[dict, dict, dict], bool] | None = None,
) -> list[tuple[dict, dict, dict]]:
    """``(source node, relationship, target node)`` of *rel_type* with those labels."""
    nodes = _nodes(db)
    found = []
    for rel in db.relationships(rel_type):
        a, b = nodes[rel["from"]], nodes[rel["to"]]
        if source in a["labels"] and target in b["labels"]:
            if where is None or where(a["props"], rel["props"], b["props"]):
                found.append((a["props"], rel["props"], b["props"]))
    return found


def _p(props: dict[str, Any], key: str) -> Any:
    return props.get(key)


# ── Example 1 of 00-maestro 12 ───────────────────────────────────────────────

_EXAMPLE_1 = (
    "MATCH (d:Document {latest: true})-[:HAS_STRUCTURE]->(s:StructureNode)\n"
    "WHERE s.title CONTAINS 'riesgo'\n"
    "RETURN d.name AS doc, count(s) AS n ORDER BY n DESC LIMIT 10"
)

_EXAMPLE_1_GUARD = (
    "CYPHER 25 MATCH (d:Document {latest: true} WHERE d.tenant_id IN $__scope_tenants)\n"
    "  -[:HAS_STRUCTURE]->(s:StructureNode WHERE s.tenant_id IN $__scope_tenants)\n"
    "WHERE s.title CONTAINS $__scope_s0\n"
    "RETURN d.name AS doc, count(s) AS n ORDER BY n DESC LIMIT 10"
)


def _example_1_expected(
    db: CypherDatabase, needle: str, tenants: list[str] | None
) -> list[tuple[str, int]]:
    def keep(d: dict, _r: dict, s: dict) -> bool:
        title = s.get("title")
        in_tenants = tenants is None or (
            d.get("tenant_id") in tenants and s.get("tenant_id") in tenants
        )
        return d.get("latest") is True and in_tenants and title is not None and needle in title

    counts = Counter(
        d.get("name") for d, _, s in _pairs(db, "HAS_STRUCTURE", "Document", "StructureNode", keep)
    )
    return sorted(counts.items(), key=lambda item: -item[1])[:10]


def _assert_ordered_counts(got: list[tuple], expected: list[tuple[str, int]]) -> None:
    assert _bag(got) == _bag(expected)
    counts = [n for _, n in got]
    assert counts == sorted(counts, reverse=True)  # ORDER BY n DESC (ties in any order)


@pytest.mark.parametrize("needle", ["riesgo", "Widget", "1", ""])
def test_wp6a_example_1_input(cypher_s8: CypherDatabase, needle: str) -> None:
    query = _EXAMPLE_1 if needle == "riesgo" else _EXAMPLE_1.replace("'riesgo'", repr(needle))
    compiled = cypher_s8.translate(query)
    assert compiled.columns == ("doc", "n")
    got = cypher_s8.execute(compiled)
    expected = _example_1_expected(cypher_s8, needle, None)
    _assert_ordered_counts(got, expected)
    if needle == "":
        assert expected, "the scenario has documents with structure"


@pytest.mark.parametrize(
    "tenants, needle",
    [
        (["acme", "__public__"], "riesgo"),  # the exact guard example: no such tenant
        (["golden-b", "__public__"], "riesgo"),
        (["golden-b", "__public__"], "Widget"),
        (["golden-b"], ""),
        (["golden-a", "__public__"], ""),
        ([], ""),
    ],
)
def test_wp6a_example_1_guard_output(
    cypher_s8: CypherDatabase, tenants: list[str], needle: str
) -> None:
    params = {"__scope_tenants": tenants, "__scope_s0": needle}
    got = cypher_s8.run_cypher(_EXAMPLE_1_GUARD, params)
    _assert_ordered_counts(got, _example_1_expected(cypher_s8, needle, tenants))


def test_wp6a_example_1_guard_sql_shape(cypher_s8: CypherDatabase) -> None:
    """The tenant list is one expanding ``pN`` used twice; labels and types are bound."""
    compiled = cypher_s8.translate(
        _EXAMPLE_1_GUARD, {"__scope_tenants": ["acme"], "__scope_s0": "x"}
    )
    tenant_params = [k for k, v in compiled.params.items() if v == ["acme"]]
    assert len(tenant_params) == 1
    sql = str(compiled.statement.compile(dialect=cypher_s8.engine.dialect))
    assert sql.count(f"POSTCOMPILE_{tenant_params[0]}]") == 2
    for text in ("HAS_STRUCTURE", "Document", "StructureNode", "acme"):
        assert text not in sql  # always bound, never in the SQL text
    assert set(compiled.params) >= {"p0", "p1"}


# ── One test per construction ────────────────────────────────────────────────


def test_wp6a_fixed_label(cypher_s8: CypherDatabase) -> None:
    got = cypher_s8.run_cypher("MATCH (d:Document) RETURN d, d.path, d.tenant_id, d.version")
    expected = [
        (_ref(n), _p(n["props"], "path"), _p(n["props"], "tenant_id"), _p(n["props"], "version"))
        for n in cypher_s8.nodes("Document")
    ]
    assert expected
    assert _bag(got) == _bag(expected)


@pytest.mark.parametrize(
    "pattern, has_labels",
    [
        ("s:Section", lambda labels: "Section" in labels),
        ("s:Table", lambda labels: "Table" in labels),
        ("s:StructureNode:Section", lambda labels: {"StructureNode", "Section"} <= labels),
        ("s:Section|Table", lambda labels: bool({"Section", "Table"} & labels)),
        (
            "s:StructureNode&!Table",
            lambda labels: "StructureNode" in labels and "Table" not in labels,
        ),
    ],
)
def test_wp6a_role_labels(cypher_s8: CypherDatabase, pattern: str, has_labels) -> None:
    got = cypher_s8.run_cypher(f"MATCH ({pattern}) RETURN s.id, s.role")
    expected = [
        (n["props"]["id"], n["props"].get("role"))
        for n in cypher_s8.graph["nodes"]
        if has_labels(set(n["labels"]))
    ]
    assert _bag(got) == _bag(expected)


@pytest.mark.parametrize("labels", ["Document:Theme", "Section:Table", "Document&InfoUnit"])
def test_wp6a_impossible_label_combination(cypher_s8: CypherDatabase, labels: str) -> None:
    wanted = set(labels.replace("&", ":").split(":"))
    matching = [n for n in cypher_s8.graph["nodes"] if wanted <= set(n["labels"])]
    assert cypher_s8.run_cypher(f"MATCH (n:{labels}) RETURN n.name") == [
        (n["props"].get("name"),) for n in matching
    ]
    assert cypher_s8.run_cypher(f"MATCH (n:{labels}) RETURN count(n) AS c") == [(len(matching),)]


def test_wp6a_unknown_label(cypher_s8: CypherDatabase) -> None:
    """An unknown label is not an error: the pattern has no rows (00-maestro 4.2)."""
    assert not cypher_s8.nodes("NoSuchLabel")
    assert cypher_s8.run_cypher("MATCH (n:NoSuchLabel) RETURN n.name") == []
    assert cypher_s8.run_cypher("MATCH (n:NoSuchLabel) RETURN count(*) AS c") == [(0,)]
    query = "MATCH (d:Document)-[:HAS_STRUCTURE]->(x:NoSuchLabel) RETURN d.path"
    assert cypher_s8.run_cypher(query) == []


def test_wp6a_inline_properties(cypher_s8: CypherDatabase) -> None:
    query = "MATCH (d:Document {tenant_id: 'golden-b', is_folder: false}) RETURN d.path"
    expected = [
        (p["path"],)
        for p in (n["props"] for n in cypher_s8.nodes("Document"))
        if p.get("tenant_id") == "golden-b" and p.get("is_folder") is False
    ]
    assert expected
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    # A parameter, a property kept in ``props`` (DYNAMIC) and null (never equal).
    query = "MATCH (m:ModelInstance {part_code: $code}) RETURN m.uid"
    for code in ("P-2", "nope"):
        expected = [
            (p["uid"],)
            for p in (n["props"] for n in cypher_s8.nodes("ModelInstance"))
            if p.get("part_code") == code
        ]
        assert _bag(cypher_s8.run_cypher(query, {"code": code})) == _bag(expected)
    assert cypher_s8.run_cypher("MATCH (d:Document {name: null}) RETURN d.path") == []


def test_wp6a_inline_where(cypher_s8: CypherDatabase) -> None:
    query = (
        "MATCH (s:StructureNode WHERE s.appearance_order = 1 AND s.tenant_id = $t) "
        "RETURN s.id, s.title"
    )
    for tenant in ("golden-b", "golden-a"):
        expected = [
            (p["id"], p.get("title"))
            for p in (n["props"] for n in cypher_s8.nodes("StructureNode"))
            if p.get("appearance_order") == 1 and p.get("tenant_id") == tenant
        ]
        assert _bag(cypher_s8.run_cypher(query, {"t": tenant})) == _bag(expected)


def test_wp6a_match_where(cypher_s8: CypherDatabase) -> None:
    query = (
        "MATCH (m:ModelInstance) WHERE m.model_class = 'GoldenPart' AND "
        "(m.part_code STARTS WITH 'P' OR m.description CONTAINS $text) "
        "RETURN m.uid, m.part_code, m.description"
    )

    def keep(p: dict[str, Any]) -> bool:
        code, description = p.get("part_code"), p.get("description")
        starts = code.startswith("P") if isinstance(code, str) else None
        contains = "ut" in description if isinstance(description, str) else None
        return p.get("model_class") == "GoldenPart" and (starts is True or contains is True)

    expected = [
        (p["uid"], p.get("part_code"), p.get("description"))
        for p in (n["props"] for n in cypher_s8.nodes("ModelInstance", keep))
    ]
    assert expected
    assert _bag(cypher_s8.run_cypher(query, {"text": "ut"})) == _bag(expected)


def test_wp6a_directed_relationship_out(cypher_s8: CypherDatabase) -> None:
    query = (
        "MATCH (d:Document)-[r:HAS_STRUCTURE]->(s:StructureNode) RETURN d.path, s.id, type(r) AS t"
    )
    expected = [
        (d["path"], s["id"], "HAS_STRUCTURE")
        for d, _, s in _pairs(cypher_s8, "HAS_STRUCTURE", "Document", "StructureNode")
    ]
    assert expected
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    # Properties of the relationship ({k: v}, WHERE and RETURN; they live in ``props``).
    query = (
        "MATCH (e:ExtractionResult)-[r:HAS_ENTITY {role: $role} WHERE r.role <> 'x']->(x:Entity) "
        "RETURN e.uid, x.value, r.role"
    )
    expected = [
        (e["uid"], x.get("value"), r["role"])
        for e, r, x in _pairs(
            cypher_s8,
            "HAS_ENTITY",
            "ExtractionResult",
            "Entity",
            lambda _e, r, _x: r.get("role") == "subject",
        )
    ]
    assert expected
    assert _bag(cypher_s8.run_cypher(query, {"role": "subject"})) == _bag(expected)


def test_wp6a_directed_relationship_in(cypher_s8: CypherDatabase) -> None:
    query = "MATCH (child:StructureNode)<-[:HAS_CHILD]-(parent:StructureNode) RETURN parent.id, child.id"
    expected = [
        (p["id"], c["id"])
        for p, _, c in _pairs(cypher_s8, "HAS_CHILD", "StructureNode", "StructureNode")
    ]
    assert expected
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    # The wrong direction does not match (a Document is never the target of HAS_STRUCTURE).
    query = "MATCH (d:Document)<-[:HAS_STRUCTURE]-(s:StructureNode) RETURN d.path"
    assert cypher_s8.run_cypher(query) == []


def test_wp6a_several_patterns(cypher_s8: CypherDatabase) -> None:
    # Joined on the shared variable s.
    query = (
        "MATCH (d:Document)-[:HAS_STRUCTURE]->(s:StructureNode), "
        "(s)-[:HAS_INFO_UNIT]->(i:InfoUnit) RETURN d.path, s.id, i.title"
    )
    units: dict[str, list[str]] = {}
    for s, _, i in _pairs(cypher_s8, "HAS_INFO_UNIT", "StructureNode", "InfoUnit"):
        units.setdefault(s["id"], []).append(i.get("title"))
    expected = [
        (d["path"], s["id"], title)
        for d, _, s in _pairs(cypher_s8, "HAS_STRUCTURE", "Document", "StructureNode")
        for title in units.get(s["id"], [])
    ]
    assert expected
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    # No shared variable: the product of the two patterns.
    query = "MATCH (d:Document {path: 'Shared'}), (t:Theme) RETURN d.tenant_id, t.path"
    expected = [
        (d["props"]["tenant_id"], t["props"]["path"])
        for d in cypher_s8.nodes("Document", lambda p: p.get("path") == "Shared")
        for t in cypher_s8.nodes("Theme")
    ]
    assert len(expected) > 1
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp6a_relationship_uniqueness(cypher_s8: CypherDatabase) -> None:
    """Two relationships of one MATCH are different (anonymous ones too); not across MATCHes."""
    children: dict[str, list[str]] = {}
    for p, _, c in _pairs(cypher_s8, "HAS_CHILD", "StructureNode", "StructureNode"):
        children.setdefault(p["id"], []).append(c["id"])
    different = [(a, b) for kids in children.values() for a in kids for b in kids if a != b]
    every = [(a, b) for kids in children.values() for a in kids for b in kids]
    assert different and len(every) > len(different)
    one_match = (
        "MATCH (p:StructureNode)-[:HAS_CHILD]->(a:StructureNode), "
        "(p)-[:HAS_CHILD]->(b:StructureNode) RETURN a.id, b.id"
    )
    assert _bag(cypher_s8.run_cypher(one_match)) == _bag(different)
    two_matches = (
        "MATCH (p:StructureNode)-[:HAS_CHILD]->(a:StructureNode) "
        "MATCH (p)-[:HAS_CHILD]->(b:StructureNode) RETURN a.id, b.id"
    )
    assert _bag(cypher_s8.run_cypher(two_matches)) == _bag(every)
    # Different types can never be the same relationship: no condition, same rows.
    query = (
        "MATCH (d:Document)-[:HAS_STRUCTURE]->(s:StructureNode)-[:HAS_CHILD]->(c:StructureNode) "
        "RETURN d.path, c.id"
    )
    structure = {
        s["id"]: d["path"]
        for d, _, s in _pairs(cypher_s8, "HAS_STRUCTURE", "Document", "StructureNode")
    }
    expected = [(structure[p], c) for p, kids in children.items() if p in structure for c in kids]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp6a_return_properties(cypher_s8: CypherDatabase) -> None:
    # Typed columns, a list column, properties in ``props`` of every JSON kind, a missing one.
    query = (
        "MATCH (m:ModelDecision) RETURN m.uid, m.matched_model_class, m.confidence, "
        "m.coverage_gaps, m.propose_new_model, m.no_such_property"
    )
    expected = [
        (
            p["uid"],
            p.get("matched_model_class"),
            p.get("confidence"),
            p.get("coverage_gaps"),
            p.get("propose_new_model"),
            None,
        )
        for p in (n["props"] for n in cypher_s8.nodes("ModelDecision"))
    ]
    assert expected
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    query = "MATCH (s:StructureNode) RETURN s.id, s.source_paragraphs, s.appearance_order, s.title"
    expected = [
        (p["id"], p.get("source_paragraphs"), p.get("appearance_order"), p.get("title"))
        for p in (n["props"] for n in cypher_s8.nodes("StructureNode"))
    ]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp6a_return_scalars(cypher_s8: CypherDatabase) -> None:
    query = (
        "MATCH (d:Document) RETURN d.version + 1 AS v, 'x' AS s, $p AS p, "
        "d.path + '/' AS q, 2 * 3 AS six, d.is_folder AND true AS f, null AS nothing"
    )
    expected = [
        (p["version"] + 1, "x", [1, "a"], p["path"] + "/", 6, p.get("is_folder"), None)
        for p in (n["props"] for n in cypher_s8.nodes("Document"))
    ]
    assert _bag(cypher_s8.run_cypher(query, {"p": [1, "a"]})) == _bag(expected)
    assert cypher_s8.run_cypher("RETURN 1 + 2 AS three, $x AS x", {"x": "y"}) == [(3, "y")]
    # Booleans come back as booleans on both engines.
    rows = cypher_s8.run_cypher("MATCH (d:Document) RETURN d.latest")
    assert {type(v) for (v,) in rows} == {bool}


def test_wp6a_return_distinct(cypher_s8: CypherDatabase) -> None:
    paths = [n["props"]["path"] for n in cypher_s8.nodes("Document")]
    assert len(set(paths)) < len(paths)
    got = cypher_s8.run_cypher("MATCH (d:Document) RETURN DISTINCT d.path")
    assert _bag(got) == _bag((p,) for p in set(paths))
    # With ORDER BY over the projected items (the projection closes the layer).
    got = cypher_s8.run_cypher("MATCH (d:Document) RETURN DISTINCT d.path ORDER BY d.path DESC")
    assert got == [(p,) for p in sorted(set(paths), reverse=True)]
    tenants = {n["props"]["tenant_id"] for n in cypher_s8.nodes("Document")}
    got = cypher_s8.run_cypher("MATCH (d:Document) RETURN DISTINCT d.tenant_id AS t ORDER BY t")
    assert got == [(t,) for t in sorted(tenants)]  # by code point
    # Entities by their reference.
    got = cypher_s8.run_cypher(
        "MATCH (d:Document)-[:HAS_STRUCTURE]->(s:StructureNode) RETURN DISTINCT d"
    )
    nodes = _nodes(cypher_s8)
    expected = {
        json.dumps(_ref(nodes[r["from"]])) for r in cypher_s8.relationships("HAS_STRUCTURE")
    }
    assert sorted(json.dumps(d) for (d,) in got) == sorted(expected)


def test_wp6a_aliases_and_column_names(cypher_s8: CypherDatabase) -> None:
    """Alias, else the item as written (00-maestro 4.6.7)."""
    query = "MATCH (d:Document) RETURN d.path, d.name AS doc, d.version  +1, d, count(*) AS `n n`"
    compiled = cypher_s8.translate(query)
    assert compiled.columns == ("d.path", "doc", "d.version  +1", "d", "n n")
    groups = Counter(
        (p["path"], p.get("name"), p["version"] + 1, json.dumps(_ref(n)))
        for n in cypher_s8.nodes("Document")
        for p in [n["props"]]
    )
    expected = [(a, b, c, json.loads(d), k) for (a, b, c, d), k in groups.items()]
    assert _bag(cypher_s8.execute(compiled)) == _bag(expected)


# ── More WP6a behaviour ──────────────────────────────────────────────────────


def test_wp6a_order_skip_limit_without_projection(cypher_s8: CypherDatabase) -> None:
    """ORDER BY a property that is not returned; SKIP/LIMIT bound (also as parameters)."""
    nodes = [n["props"] for n in cypher_s8.nodes("StructureNode")]
    ordered = sorted(nodes, key=lambda p: p["title"])  # by code point
    ordered = sorted(ordered, key=lambda p: -p["appearance_order"])  # stable: then title
    query = (
        "MATCH (s:StructureNode) RETURN s.id "
        "ORDER BY s.appearance_order DESC, s.title SKIP $skip LIMIT 2"
    )
    for skip in (0, 1, 3):
        got = cypher_s8.run_cypher(query, {"skip": skip})
        assert got == [(p["id"],) for p in ordered[skip : skip + 2]]


def test_wp6a_consecutive_match(cypher_s8: CypherDatabase) -> None:
    query = (
        "MATCH (d:Document {is_folder: false}) "
        "MATCH (d)-[:HAS_STRUCTURE]->(s:Section) RETURN d.path, s.id"
    )
    expected = [
        (d["path"], s["id"])
        for d, _, s in _pairs(cypher_s8, "HAS_STRUCTURE", "Document", "Section")
        if d.get("is_folder") is False
    ]
    assert expected
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp6a_relationship_types(cypher_s8: CypherDatabase) -> None:
    """``[r]`` without type and ``[r:A|B]`` between fixed labels."""
    targets = {"HAS_INFO_UNIT": "InfoUnit", "HAS_CHILD": "StructureNode"}
    query = "MATCH (s:StructureNode)-[r]->(i:InfoUnit) RETURN s.id, i.uid, type(r)"
    expected = [
        (s["id"], i["uid"], "HAS_INFO_UNIT")
        for s, _, i in _pairs(cypher_s8, "HAS_INFO_UNIT", "StructureNode", "InfoUnit")
    ]
    assert expected
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    query = (
        "MATCH (s:StructureNode)-[r:HAS_CHILD|HAS_EXTRACTION]->(c:StructureNode) "
        "RETURN s.id, c.id, type(r)"
    )
    expected = [
        (s["id"], c["id"], "HAS_CHILD")
        for s, _, c in _pairs(cypher_s8, "HAS_CHILD", "StructureNode", targets["HAS_CHILD"])
    ]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp6a_label_tests_in_expressions(cypher_s8: CypherDatabase) -> None:
    query = (
        "MATCH (s:StructureNode) RETURN s.id, s:Section AS sec, s:Table AS tab, "
        "NOT s:Table AS not_tab, s:StructureNode AS sn, s:Document AS doc"
    )
    expected = [
        (
            n["props"]["id"],
            "Section" in n["labels"],
            "Table" in n["labels"],
            "Table" not in n["labels"],
            True,
            False,
        )
        for n in cypher_s8.nodes("StructureNode")
    ]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp6a_catalog_nodes_have_a_tenant(cypher_s8: CypherDatabase) -> None:
    query = "MATCH (t:Theme) RETURN t.path, t.tenant_id, t.tenant_id IS NULL AS no_tenant"
    expected = [(n["props"]["path"], "__global__", False) for n in cypher_s8.nodes("Theme")]
    assert expected
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


# ── Security ─────────────────────────────────────────────────────────────────


def test_wp6a_reference_keys_never_collide_with_properties(cypher_s8: CypherDatabase) -> None:
    """``{"$n": …}`` keys cannot be property names (00-maestro 4.6.1)."""
    keys = {k for n in cypher_s8.graph["nodes"] for k in n["props"]}
    keys |= {k for r in cypher_s8.graph["relationships"] for k in r["props"]}
    assert keys and not any(k.startswith("$") for k in keys)
    for query in (
        "MATCH (d:Document) RETURN d.`$n`",
        "MATCH (d:Document) RETURN {`$n`: d.path}",
        "MATCH (d:Document) RETURN d {.path, `$r`: 1}",
        "MATCH (d:Document {`$n`: 1}) RETURN d.path",
    ):
        with pytest.raises(CypherUnsupportedError):
            cypher_s8.run_cypher(query)
    # A map of the user is never taken for a reference: its keys are identifiers.
    ((value,),) = cypher_s8.run_cypher("RETURN {n: 1} AS m")
    assert value == {"n": 1}
    for (ref,) in cypher_s8.run_cypher("MATCH (d:Document) RETURN d"):
        assert list(ref) == ["$n"]


def test_wp6a_identifiers_never_come_from_the_query(cypher_s8: CypherDatabase) -> None:
    """Variable names are dictionary keys of the compiler, never SQL identifiers (5.1.3)."""
    name = '`x"; DROP TABLE documents; --`'
    query = (
        f"MATCH ({name}:Document)-[`r]--`:HAS_STRUCTURE]->(s:StructureNode) RETURN {name}.path AS p"
    )
    compiled = cypher_s8.translate(query)
    sql = str(compiled.statement.compile(dialect=cypher_s8.engine.dialect))
    assert "DROP" not in sql and 'x"' not in sql
    expected = [
        (d["path"],) for d, _, _ in _pairs(cypher_s8, "HAS_STRUCTURE", "Document", "StructureNode")
    ]
    assert _bag(cypher_s8.execute(compiled)) == _bag(expected)


def test_wp6a_not_of_compound_conditions(cypher_s8: CypherDatabase) -> None:
    """``NOT (a AND b)`` / ``(a OR b) IS NULL`` keep their grouping (``NOT`` and SQLite's
    ``= 0`` do not group a coerced operand by themselves)."""
    query = (
        "MATCH (s:StructureNode) WHERE NOT (s.appearance_order = 1 AND s.title STARTS WITH '1') "
        "RETURN s.id, NOT (s.appearance_order = 2 OR s.title = 'x') AS n, "
        "(s.appearance_order = 9 OR s.no_such_property = 1) IS NULL AS u"
    )
    expected = [
        (p["id"], not (p["appearance_order"] == 2 or p["title"] == "x"), True)
        for p in (n["props"] for n in cypher_s8.nodes("StructureNode"))
        if not (p["appearance_order"] == 1 and p["title"].startswith("1"))
    ]
    assert expected
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp6a_entities_in_return_and_comparisons(cypher_s8: CypherDatabase) -> None:
    """Nodes and relationships come back as references (not hydrated) and compare by identity."""
    compiled = cypher_s8.translate(
        "MATCH (d:Document)-[r:HAS_STRUCTURE]->(s:StructureNode) RETURN r, s, d = d AS same"
    )
    assert [k.value for k in compiled.hydration] == ["relationship", "node", "scalar"]
    rows = cypher_s8.execute(compiled)
    pairs = _pairs(cypher_s8, "HAS_STRUCTURE", "Document", "StructureNode")
    assert len(rows) == len(pairs)
    assert all(
        list(r) == ["$r"] and r["$r"][0] == "e" and isinstance(r["$r"][1], int) for r, _, _ in rows
    )
    assert len({r["$r"][1] for r, _, _ in rows}) == len(pairs)  # one row per relationship
    expected_nodes = [{"$n": ["StructureNode", s["id"]]} for _, _, s in pairs]
    assert _bag([s] for _, s, _ in rows) == _bag([n] for n in expected_nodes)
    assert {same for _, _, same in rows} == {True}
    documents = cypher_s8.nodes("Document")
    query = "MATCH (a:Document), (b:Document) WHERE a <> b RETURN count(*) AS c"
    assert cypher_s8.run_cypher(query) == [(len(documents) * (len(documents) - 1),)]
    # A node of another table is never equal, even with the same key text.
    query = "MATCH (a:Document), (s:StructureNode) WHERE a = s RETURN count(*) AS c"
    assert cypher_s8.run_cypher(query) == [(0,)]


def test_wp6a_ordered_projection_of_entities(cypher_s8: CypherDatabase) -> None:
    """DISTINCT / aggregation + ORDER BY close the layer: entities survive by identity."""
    nodes = _nodes(cypher_s8)
    per_document = Counter(r["from"] for r in cypher_s8.relationships("HAS_STRUCTURE"))
    query = (
        "MATCH (d:Document)-[:HAS_STRUCTURE]->(s:StructureNode) "
        "RETURN d, count(s) AS c ORDER BY c DESC, d"
    )
    got = cypher_s8.run_cypher(query)
    expected = [(_ref(nodes[key]), count) for key, count in per_document.items()]
    assert expected
    assert _bag(got) == _bag(expected)
    assert [c for _, c in got] == sorted((c for _, c in got), reverse=True)
    query = "MATCH (s:StructureNode) RETURN DISTINCT s ORDER BY s DESC"
    got = cypher_s8.run_cypher(query)
    keys = sorted((n["props"]["id"] for n in cypher_s8.nodes("StructureNode")), reverse=True)
    assert got == [({"$n": ["StructureNode", k]},) for k in keys]  # by key (rule 4)


# ══ WP6b: any_node, undirected relationships, catalog ═══════════════════════
#
# Expected values again from ``graph``: a node's primary label is ``node_identity(labels)``;
# a relationship between two catalog nodes lives in ``catalog_edges`` (``_tbl`` ``"c"``),
# any other in ``edges`` (``"e"``).

_CATALOG = {"CatalogModel", "EntityLabel", "ModelField", "Theme"}
_GUARD_CATALOG = "`CatalogModel`|`EntityLabel`|`ModelField`|`Theme`"


def _primary(node: dict[str, Any]) -> str:
    return node_identity(node["labels"])[0]


def _tbl(a: dict[str, Any], b: dict[str, Any]) -> str:
    return "c" if _primary(a) in _CATALOG and _primary(b) in _CATALOG else "e"


def _rels(db: CypherDatabase, types: set[str] | None = None) -> list[tuple[dict, dict, dict]]:
    """``(source node, relationship, target node)`` of every relationship (of *types*)."""
    nodes = _nodes(db)
    return [
        (nodes[r["from"]], r, nodes[r["to"]])
        for r in db.graph["relationships"]
        if types is None or r["type"] in types
    ]


def _both(db: CypherDatabase, types: set[str] | None = None) -> list[tuple[dict, dict, dict]]:
    """Both orientations of every relationship (a self-loop once): undirected patterns."""
    found = []
    for a, r, b in _rels(db, types):
        found.append((a, r, b))
        if a["key"] != b["key"]:
            found.append((b, r, a))
    return found


def _guard_tenant(node: dict[str, Any], tenants: list[str]) -> bool:
    """The guard's predicate on a node: its tenant, or a global catalog node."""
    tenant = node["props"].get("tenant_id")
    return tenant in tenants or (tenant == "__global__" and _primary(node) in _CATALOG)


# ── Example 3 of 00-maestro 12 (guard output) ────────────────────────────────

_EXAMPLE_3_GUARD = (
    "CYPHER 25 MATCH (mi:{source} WHERE mi.tenant_id IN $__scope_tenants)\n"
    "  -[:{type}]->(e WHERE (e.tenant_id IN $__scope_tenants OR (e.tenant_id IS NULL AND "
    "e:" + _GUARD_CATALOG + ")))\n"
    "WHERE CASE WHEN (e IS NULL OR (e.tenant_id IN $__scope_tenants OR (e.tenant_id IS NULL "
    "AND e:" + _GUARD_CATALOG + ")))\n"
    "           THEN (toLower(e.value) = $__scope_s0) ELSE false END\n"
    "RETURN mi.uid"
)


def _example_3_expected(
    db: CypherDatabase, source: str, rel_type: str, tenants: list[str], needle: str
) -> list[tuple[str]]:
    rows = []
    for mi, _, e in _rels(db, {rel_type}):
        if source not in mi["labels"] or mi["props"].get("tenant_id") not in tenants:
            continue
        value = e["props"].get("value")
        if _guard_tenant(e, tenants) and isinstance(value, str) and value.lower() == needle:
            rows.append((mi["props"]["uid"],))
    return rows


@pytest.mark.parametrize(
    "source, rel_type",
    [
        ("ModelInstance", "HAS_ENTITY"),  # the example as written (no such relationships)
        ("ExtractionResult", "HAS_ENTITY"),
        ("ModelInstance", "REFERENCES"),
        ("ExtractionResult", "USES_PRIMARY_MODEL"),  # ends in the catalog
        ("ExtractionResult", "HAS_GOLDEN_PRODUCT"),  # dynamic type
    ],
)
@pytest.mark.parametrize(
    "tenants", [["golden-b", "__public__"], ["golden-a", "__public__"], ["golden-b"], []]
)
def test_wp6b_example_3_guard_output(
    cypher_s8: CypherDatabase, source: str, rel_type: str, tenants: list[str]
) -> None:
    query = _EXAMPLE_3_GUARD.replace("{source}", source).replace("{type}", rel_type)
    values = sorted(
        {
            e["props"]["value"].lower()
            for _, _, e in _rels(cypher_s8, {rel_type})
            if isinstance(e["props"].get("value"), str)
        }
    )
    for needle in [*values, "acme", ""]:
        params = {"__scope_tenants": tenants, "__scope_s0": needle}
        got = cypher_s8.run_cypher(query, params)
        assert _bag(got) == _bag(_example_3_expected(cypher_s8, source, rel_type, tenants, needle))
    if source == "ExtractionResult" and rel_type == "HAS_ENTITY" and "golden-b" in tenants:
        assert any(_example_3_expected(cypher_s8, source, rel_type, tenants, v) for v in values)


def test_wp6b_example_3_shape(cypher_s8: CypherDatabase) -> None:
    """``e`` is narrowed by the ends of ``HAS_ENTITY`` to one table: no ``UNION``; the
    catalog label tests are constants (no label text in the SQL)."""
    query = _EXAMPLE_3_GUARD.replace("{source}", "ModelInstance").replace("{type}", "HAS_ENTITY")
    params = {"__scope_tenants": ["golden-a"], "__scope_s0": "acme"}
    compiled = cypher_s8.translate(query, params)
    sql = str(compiled.statement.compile(dialect=cypher_s8.engine.dialect))
    assert "UNION" not in sql and "entities" in sql
    for label in ("CatalogModel", "Theme", "Entity", "HAS_ENTITY", "acme"):
        assert label not in sql


# ── any_node and label expressions ───────────────────────────────────────────


@pytest.mark.parametrize(
    "pattern, keep",
    [
        ("n", lambda labels: True),
        ("n:%", lambda labels: bool(labels)),
        ("n:Document|Theme", lambda labels: bool(labels & {"Document", "Theme"})),
        ("n:!Document", lambda labels: "Document" not in labels),
        ("n:Section|CatalogModel", lambda labels: bool(labels & {"Section", "CatalogModel"})),
        ("n:!Section&!ModelField", lambda labels: not labels & {"Section", "ModelField"}),
        ("n:StructureNode&!Section", lambda labels: False),
        ("n:Document:Theme", lambda labels: False),
        ("n:NoSuchLabel|Theme", lambda labels: "Theme" in labels),
    ],
)
def test_wp6b_any_node_label_expressions(
    cypher_s8: CypherDatabase, pattern: str, keep: Callable[[frozenset[str]], bool]
) -> None:
    got = cypher_s8.run_cypher(f"MATCH ({pattern}) RETURN n")
    expected = [[_ref(n)] for n in cypher_s8.graph["nodes"] if keep(frozenset(n["labels"]))]
    assert _bag(got) == _bag(expected)


def test_wp6b_any_node_properties(cypher_s8: CypherDatabase) -> None:
    """Properties of an ``any_node`` come from ``_doc`` (every property, DYNAMIC)."""
    query = (
        "MATCH (n:Document|Theme|Section|ModelInstance) "
        "RETURN n, n.path, n.title, n.tenant_id, n.version + 1 AS next, n.no_such IS NULL AS u"
    )
    expected = []
    for n in cypher_s8.graph["nodes"]:
        if set(n["labels"]) & {"Document", "Theme", "Section", "ModelInstance"}:
            p = n["props"]
            version = p.get("version")
            expected.append(
                [
                    _ref(n),
                    p.get("path"),
                    p.get("title"),
                    p.get("tenant_id"),
                    version + 1 if isinstance(version, int) else None,
                    True,
                ]
            )
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def _like_graph(value: Any) -> Any:
    """*value* with timestamps and ObjectIds replaced as ``graph`` has them (the dump of
    ``tests/golden/_dump.py``; ``<oid:n>`` numbers are per dump, so any ObjectId is ``<oid>``)."""
    if isinstance(value, str):
        value = _TIMESTAMP_RE.sub(TIMESTAMP_PLACEHOLDER, value)
        return re.sub(r"<oid:\d+>", "<oid>", _OBJECT_ID_RE.sub("<oid>", value))
    if isinstance(value, dict):
        return {k: _like_graph(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_like_graph(v) for v in value]
    return value


def test_wp6b_whole_documents(cypher_s8: CypherDatabase) -> None:
    """``properties()``, ``keys()``, ``labels()``, ``n[$k]`` on fixed tables and any_node."""
    for pattern in ("n", "n:Document", "n:Section", "n:CatalogModel|ModelInstance"):
        query = f"MATCH ({pattern}) RETURN n, properties(n), keys(n), labels(n), n[$k] AS v"
        got = cypher_s8.run_cypher(query, {"k": "name"})
        rows = []
        for n, props, keys, labels, value in got:
            rows.append([n, _like_graph(props), sorted(keys), labels, value])
        expected = [
            [
                _ref(n),
                _like_graph(n["props"]),
                sorted(n["props"]),
                neo4j_labels(n),
                n["props"].get("name"),
            ]
            for n in cypher_s8.graph["nodes"]
            if pattern == "n" or set(pattern[2:].split("|")) & set(n["labels"])
        ]
        assert _bag(rows) == _bag(expected), pattern


def test_wp6b_element_ids(cypher_s8: CypherDatabase) -> None:
    """``elementId()``: ``label + LABEL_SEP + key`` / ``tbl + LABEL_SEP + id`` (4.6.5)."""
    sep = "\x1e"
    got = cypher_s8.run_cypher(
        "MATCH (a)-[r:MADE_BY]->(b) RETURN elementId(a), elementId(b), elementId(r), r"
    )
    expected_nodes = sorted(
        (sep.join(_ref(a)["$n"]), sep.join(_ref(b)["$n"]))
        for a, _, b in _rels(cypher_s8, {"MADE_BY"})
    )
    assert sorted((x, y) for x, y, _, _ in got) == expected_nodes
    for _, _, element_id, ref in got:
        assert element_id == f"{ref['$r'][0]}{sep}{ref['$r'][1]}"


def test_wp6b_label_tests_on_any_node(cypher_s8: CypherDatabase) -> None:
    query = (
        "MATCH (n) RETURN n, n:Section AS sec, n:CatalogModel|Theme AS cat, "
        "n:StructureNode&!Section AS bare, n.tenant_id IS NULL AS no_tenant"
    )
    expected = []
    for n in cypher_s8.graph["nodes"]:
        labels = set(n["labels"])
        expected.append(
            [
                _ref(n),
                "Section" in labels,
                bool(labels & {"CatalogModel", "Theme"}),
                "StructureNode" in labels and "Section" not in labels,
                n["props"].get("tenant_id") is None,
            ]
        )
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp6b_catalog_nodes_are_global(cypher_s8: CypherDatabase) -> None:
    """The catalog is ``'__global__'`` (or a tenant's): the guard's ``x.tenant_id = '__global__'``."""
    query = (
        "MATCH (n) WHERE n.tenant_id = '__global__' AND n:"
        + _GUARD_CATALOG
        + " RETURN n, n.tenant_id"
    )
    expected = [
        [_ref(n), "__global__"]
        for n in cypher_s8.graph["nodes"]
        if _primary(n) in _CATALOG and n["props"]["tenant_id"] == "__global__"
    ]
    assert expected
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    tenants = ["golden-b", "__public__"]
    query = (
        "MATCH (n WHERE n.tenant_id IN $t OR (n.tenant_id = '__global__' AND n:"
        + _GUARD_CATALOG
        + "))"
        " RETURN n"
    )
    expected = [[_ref(n)] for n in cypher_s8.graph["nodes"] if _guard_tenant(n, tenants)]
    assert _bag(cypher_s8.run_cypher(query, {"t": tenants})) == _bag(expected)


def test_wp6b_candidates_from_relationship_ends(cypher_s8: CypherDatabase) -> None:
    """An unlabelled end is narrowed by ``catalog.edge_endpoints`` (dynamic types too)."""
    query = "MATCH (d:Document)-[:HAS_STRUCTURE]->(s) RETURN d.path, s.title, s.appearance_order"
    expected = [
        (d["props"]["path"], s["props"].get("title"), s["props"].get("appearance_order"))
        for d, _, s in _rels(cypher_s8, {"HAS_STRUCTURE"})
    ]
    compiled = cypher_s8.translate(query)
    assert "UNION" not in str(compiled.statement.compile(dialect=cypher_s8.engine.dialect))
    assert [k.value for k in compiled.hydration] == ["scalar", "scalar", "scalar"]
    assert _bag(cypher_s8.execute(compiled)) == _bag(expected)
    query = "MATCH (x)-[:HAS_GOLDEN_PRODUCT|SUPPLIED_BY]->(y) RETURN x, y, y.model_class"
    expected = [
        [_ref(a), _ref(b), b["props"].get("model_class")]
        for a, _, b in _rels(cypher_s8, {"HAS_GOLDEN_PRODUCT", "SUPPLIED_BY"})
    ]
    assert len({_primary(a) for a, _, _ in _rels(cypher_s8, {"SUPPLIED_BY"})}) == 2  # mixed
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


# ── Relationships ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "query, types",
    [
        ("MATCH (a:Document)-[r:IS_COMPOSED_OF]-(b) RETURN a, r, b", {"IS_COMPOSED_OF"}),
        ("MATCH (a)-[r:SUPPLIED_BY]-(b) RETURN a, r, b", {"SUPPLIED_BY"}),  # edges + catalog
        ("MATCH (a)-[r:MADE_BY|HAS_FIELD]-(b) RETURN a, r, b", {"MADE_BY", "HAS_FIELD"}),
        ("MATCH (a:ModelDecision)<-[r]-(b) RETURN b, r, a", None),
    ],
)
def test_wp6b_undirected_and_mixed_relationships(
    cypher_s8: CypherDatabase, query: str, types: set[str] | None
) -> None:
    got = cypher_s8.run_cypher(query)
    if types is None:  # the directed query of the list: every relationship into a decision
        rels = [(a, r, b) for a, r, b in _rels(cypher_s8) if "ModelDecision" in b["labels"]]
        expected_rels = [(a, r, b) for a, r, b in rels]
        got_pairs = [(x, y["$r"][0], z) for x, y, z in got]
        expected = [(_ref(a), _tbl(a, b), _ref(b)) for a, _, b in expected_rels]
        assert _bag(got_pairs) == _bag(expected)
        return
    first = query.split("(")[1].split(")")[0]
    label = first[2:] if ":" in first else None
    expected = [
        (_ref(a), _tbl(a, b), _ref(b))
        for a, _, b in _both(cypher_s8, types)
        if label is None or label in a["labels"]
    ]
    assert expected
    assert _bag((a, r["$r"][0], b) for a, r, b in got) == _bag(expected)
    # Each relationship id appears once per orientation it matches.
    ids = Counter((r["$r"][0], r["$r"][1]) for _, r, _ in got)
    assert all(count <= 2 for count in ids.values())


def test_wp6b_relationship_types_properties_and_where(cypher_s8: CypherDatabase) -> None:
    query = (
        "MATCH (c:CatalogModel)-[r:AGGREGATES {is_list: false} WHERE r.required = false]->(d) "
        "RETURN c.name, type(r), r.field_name, d.name, properties(r), keys(r)"
    )
    expected = [
        [
            a["props"]["name"],
            "AGGREGATES",
            r["props"].get("field_name"),
            b["props"]["name"],
            r["props"],
            sorted(r["props"]),
        ]
        for a, r, b in _rels(cypher_s8, {"AGGREGATES"})
        if r["props"].get("is_list") is False and r["props"].get("required") is False
    ]
    assert expected
    got = [[*row[:5], sorted(row[5])] for row in cypher_s8.run_cypher(query)]
    assert _bag(got) == _bag(expected)
    query = "MATCH (d:Document)-[r]->(x) RETURN d.path, type(r), x"
    expected = [
        [a["props"]["path"], r["type"], _ref(b)]
        for a, r, b in _rels(cypher_s8)
        if "Document" in a["labels"]
    ]
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    query = "MATCH (x)-[r]-(y:EntityLabel) WHERE r:MADE_BY|PRODUCES_ENTITY RETURN x, type(r), y"
    expected = [
        [_ref(a), r["type"], _ref(b)]
        for a, r, b in _both(cypher_s8, {"MADE_BY", "PRODUCES_ENTITY"})
        if "EntityLabel" in b["labels"]
    ]
    assert expected
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp6b_start_and_end_nodes(cypher_s8: CypherDatabase) -> None:
    query = (
        "MATCH (a)-[r:SUPPLIED_BY]-(b) "
        "RETURN a, b, startNode(r), endNode(r), startNode(r) = a AS forward"
    )
    expected = []
    for a, r, b in _both(cypher_s8, {"SUPPLIED_BY"}):
        start, end = _nodes(cypher_s8)[r["from"]], _nodes(cypher_s8)[r["to"]]
        expected.append([_ref(a), _ref(b), _ref(start), _ref(end), a["key"] == r["from"]])
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)


def test_wp6b_uniqueness_across_tables(cypher_s8: CypherDatabase) -> None:
    """``(r1._tbl, r1.id) <> (r2._tbl, r2.id)`` with ``edge_union``: two hops never reuse one
    relationship, catalog and tenant relationships with the same id are different."""
    query = "MATCH (a)-[r1:SUPPLIED_BY|MADE_BY]-(b)-[r2:SUPPLIED_BY|MADE_BY]-(c) RETURN a, b, c"
    hops = [(a, r, b) for a, r, b in _both(cypher_s8, {"SUPPLIED_BY", "MADE_BY"})]
    expected = [
        [_ref(a), _ref(b), _ref(c)]
        for a, r1, b in hops
        for b2, r2, c in hops
        if b["key"] == b2["key"] and r1 is not r2
    ]
    assert expected
    assert _bag(cypher_s8.run_cypher(query)) == _bag(expected)
    # Same id in both tables: a catalog and a tenant relationship are never "the same".
    query = "MATCH (a)-[r1:SUPPLIED_BY]->(b), (c)-[r2:SUPPLIED_BY]->(d) RETURN count(*) AS pairs"
    n = len(cypher_s8.relationships("SUPPLIED_BY"))
    assert cypher_s8.run_cypher(query) == [(n * (n - 1),)]


def test_wp6b_self_loop_counts_once_undirected(cypher_s8: CypherDatabase) -> None:
    """Provisional rule (00-maestro 4.7, to check against Neo4j in WP12): one row per
    orientation, except a self-loop, which matches once."""
    assert not cypher_s8.relationships("HAS_NEWER_VERSION")  # Document -> Document, unused
    (doc, *_) = cypher_s8.nodes("Document")
    key = _ref(doc)["$n"][1]
    loop = {
        "tenant_id": doc["props"]["tenant_id"],
        "type": "HAS_NEWER_VERSION",
        "src_label": "Document",
        "src_key": key,
        "dst_label": "Document",
        "dst_key": key,
        "_ident": "",
        "props": {},
    }
    with cypher_s8.with_edges([loop]) as run:
        both = run("MATCH (a:Document)-[r:HAS_NEWER_VERSION]-(b) RETURN a, b", None)
        assert both == [(_ref(doc), _ref(doc))]
        assert len(run("MATCH (a)-[r:HAS_NEWER_VERSION]->(b) RETURN a", None)) == 1
        assert len(run("MATCH (a)<-[r:HAS_NEWER_VERSION]-(b) RETURN a", None)) == 1
        assert len(run("MATCH (a)-[r]-(b) WHERE a = b RETURN r", None)) == 1


def test_wp6b_projections_of_any_node(cypher_s8: CypherDatabase) -> None:
    """Grouping, DISTINCT and ORDER BY of an any_node use its identity (label, key)."""
    pairs = _both(cypher_s8, {"SUPPLIED_BY", "MADE_BY"})
    got = cypher_s8.run_cypher(
        "MATCH (a)-[:SUPPLIED_BY|MADE_BY]-(b) RETURN DISTINCT a ORDER BY a DESC"
    )
    refs = {tuple(_ref(a)["$n"]) for a, _, _ in pairs}
    assert got == [({"$n": list(r)},) for r in sorted(refs, reverse=True)]
    got = cypher_s8.run_cypher(
        "MATCH (a)-[:SUPPLIED_BY|MADE_BY]-(b) "
        "RETURN a, count(b) AS n, count(DISTINCT b) AS d ORDER BY n DESC, a"
    )
    degree = Counter(a["key"] for a, _, _ in pairs)
    distinct = {k: len({b["key"] for a, _, b in pairs if a["key"] == k}) for k in degree}
    nodes = _nodes(cypher_s8)
    expected = sorted(
        ((_ref(nodes[k]), degree[k], distinct[k]) for k in degree),
        key=lambda row: (-row[1], row[0]["$n"]),
    )
    assert got == expected
    got = cypher_s8.run_cypher("MATCH (n:Theme|CatalogModel) RETURN n.name ORDER BY n.name")
    names = sorted(
        (
            n["props"].get("name")
            for n in cypher_s8.graph["nodes"]
            if {"Theme", "CatalogModel"} & set(n["labels"])
        ),
        key=lambda v: (v is None, v),
    )
    assert [r[0] for r in got] == names
