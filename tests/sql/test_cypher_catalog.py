"""
tests/sql/test_cypher_catalog.py -- ``cypher/catalog.py`` against the golden scenarios (SQLite).

Every golden scenario runs through the public API on SQLite (``_cypher_harness``). Then:

* every relationship goes between labels allowed by ``EDGE_ENDPOINTS`` (a type outside the
  map must fit a ``DYNAMIC_EDGE_ENDPOINTS`` group);
* in every ``TREE_TYPES`` type no destination has two sources.
"""

from __future__ import annotations

from collections import defaultdict

from scinr.newton.cypher import catalog
from scinr.newton.sql.names import CATALOG_LABELS
from tests.sql._cypher_harness import golden_sqlite, read_edges  # noqa: F401

#: Tree types the golden scenarios must exercise, so the checks below are not vacuous.
_OBSERVED_TREE_TYPES = {
    "IS_COMPOSED_OF",
    "HAS_STRUCTURE",
    "HAS_CHILD",
    "HAS_INFO_UNIT",
    "HAS_EXTRACTION",
}


def _fits_dynamic(src: str, dst: str) -> bool:
    return any(
        src in sources and dst in targets for sources, targets in catalog.DYNAMIC_EDGE_ENDPOINTS
    )


def test_every_relationship_falls_inside_edge_endpoints(golden_sqlite) -> None:  # noqa: F811
    outside: list[str] = []
    observed: set[str] = set()
    for name, database in golden_sqlite.items():
        for edge in read_edges(database):
            rel_type, src, dst = edge["type"], edge["src_label"], edge["dst_label"]
            observed.add(rel_type)
            known = catalog.EDGE_ENDPOINTS.get(rel_type)
            if known is not None:
                ok = src in known[0] and dst in known[1]
            else:
                ok = _fits_dynamic(src, dst)
            # Catalog relationships have no tenant, and only they.
            ok = ok and (edge["tenant_id"] is None) == (
                src in CATALOG_LABELS and dst in CATALOG_LABELS
            )
            if not ok:
                outside.append(f"{name}: ({src})-[:{rel_type}]->({dst}) tenant={edge['tenant_id']}")
    assert not outside, "relationships outside the catalog:\n" + "\n".join(sorted(set(outside)))
    assert len(observed) > 20, f"the scenarios wrote too few relationship types: {observed}"


def test_tree_types_have_one_source_per_destination(golden_sqlite) -> None:  # noqa: F811
    sources: dict[str, dict[tuple[str, str], set[tuple[str, str]]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for database in golden_sqlite.values():
        for edge in read_edges(database):
            if edge["type"] in catalog.TREE_TYPES:
                destination = (edge["dst_label"], edge["dst_key"])
                sources[edge["type"]][destination].add((edge["src_label"], edge["src_key"]))
    assert _OBSERVED_TREE_TYPES <= sources.keys(), _OBSERVED_TREE_TYPES - sources.keys()
    forked = {
        (rel_type, destination): sorted(found)
        for rel_type, by_destination in sources.items()
        for destination, found in by_destination.items()
        if len(found) > 1
    }
    assert not forked, f"destinations with two sources: {forked}"


def test_structure_tree_union_has_one_source_per_destination(golden_sqlite) -> None:  # noqa: F811
    """``HAS_STRUCTURE|HAS_CHILD`` is walked as one tree: the union must also be a tree."""
    by_destination: dict[str, set[str]] = defaultdict(set)
    for database in golden_sqlite.values():
        for edge in read_edges(database):
            if edge["type"] in ("HAS_STRUCTURE", "HAS_CHILD"):
                by_destination[edge["dst_key"]].add(edge["src_key"])
    assert by_destination
    assert not {k: v for k, v in by_destination.items() if len(v) > 1}
