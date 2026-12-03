"""tests/unit/cypher/test_catalog.py — Schema catalog of the Cypher translator (WP2)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from scinr.newton.cypher import catalog
from scinr.newton.ingest.nodes import ROLE_TO_LABEL
from scinr.newton.sql.names import CATALOG_TABLES, KEY_COLUMN, LABEL_TABLE
from scinr.newton.sql.tables import TYPED_COLUMNS

LIBRARY = Path(__file__).parents[2] / "cypher" / "corpus" / "library.jsonl"
_REL_TYPES = re.compile(r"\[\s*\w*\s*:\s*([A-Za-z_|]+)")


def test_label_maps_come_from_the_sql_modules() -> None:
    assert catalog.LABEL_TABLE is LABEL_TABLE
    assert catalog.KEY_COLUMN is KEY_COLUMN
    assert set(LABEL_TABLE) == set(KEY_COLUMN)
    assert {LABEL_TABLE[label] for label in catalog.CATALOG_LABELS} == set(CATALOG_TABLES)


def test_role_labels_invert_role_to_label() -> None:
    assert catalog.ROLE_LABELS["Section"] == "section"
    assert catalog.ROLE_LABELS["FreeformBlock"] == "freeform_block"
    assert len(catalog.ROLE_LABELS) == len(ROLE_TO_LABEL)
    assert {catalog.ROLE_LABELS[label] for label in ROLE_TO_LABEL.values()} == set(ROLE_TO_LABEL)
    assert not set(catalog.ROLE_LABELS) & set(LABEL_TABLE)


@pytest.mark.parametrize(
    ("label", "primary"),
    [
        ("Document", "Document"),
        ("StructureNode", "StructureNode"),
        ("Section", "StructureNode"),
        ("Row", "StructureNode"),
        ("Theme", "Theme"),
        ("Nope", None),
        ("section", None),
    ],
)
def test_primary_label_of(label: str, primary: str | None) -> None:
    assert catalog.primary_label_of(label) == primary
    assert catalog.is_primary_label(label) is (label in LABEL_TABLE)


def test_typed_columns() -> None:
    assert catalog.typed_columns("Document") >= {"path", "version", "latest", "tenant_id"}
    assert "props" not in catalog.typed_columns("Document")
    assert "_key" not in catalog.typed_columns("Document")
    # A role label has the columns of structure_nodes.
    assert catalog.typed_columns("Section") == TYPED_COLUMNS["structure_nodes"]
    assert "title" in catalog.typed_columns("Section")
    assert catalog.typed_columns("Theme") == {"path"}
    with pytest.raises(KeyError):
        catalog.typed_columns("Nope")


def test_list_columns() -> None:
    assert catalog.list_columns("StructureNode") == {"source_page_ids", "source_paragraphs"}
    assert catalog.list_columns("Table") == {"source_page_ids", "source_paragraphs"}
    assert catalog.list_columns("Entity") == {"created_by_user_ids", "job_ids"}
    assert catalog.list_columns("Document") == frozenset()
    with pytest.raises(KeyError):
        catalog.list_columns("Nope")


def test_has_tenant_is_false_exactly_for_the_catalog() -> None:
    for label in LABEL_TABLE:
        assert catalog.has_tenant(label) is (label not in catalog.CATALOG_LABELS), label
    assert catalog.has_tenant("Section") is True
    with pytest.raises(KeyError):
        catalog.has_tenant("Nope")


def test_edge_endpoints_use_primary_labels() -> None:
    for rel_type, (sources, targets) in catalog.EDGE_ENDPOINTS.items():
        assert sources and targets, rel_type
        assert sources <= set(LABEL_TABLE), rel_type
        assert targets <= set(LABEL_TABLE), rel_type
    for sources, targets in catalog.DYNAMIC_EDGE_ENDPOINTS:
        assert sources <= set(LABEL_TABLE)
        assert targets <= set(LABEL_TABLE)


def test_edge_endpoints_lookup() -> None:
    assert catalog.edge_endpoints("HAS_STRUCTURE") == (
        frozenset({"Document"}),
        frozenset({"StructureNode"}),
    )
    sources, targets = catalog.edge_endpoints("HAS_WHATEVER_FIELD")
    assert {"ExtractionResult", "ModelInstance", "Entity"} <= sources
    assert {"ModelInstance", "Entity", "LabeledEntity"} <= targets
    assert "Document" not in sources | targets


def test_catalog_edges_only_join_catalog_or_tenant_to_catalog() -> None:
    # A relationship whose two ends are catalog labels lives in ``catalog_edges``.
    for rel_type in ("HAS_FIELD", "AGGREGATES", "PRODUCES_ENTITY", "BELONGS_TO_THEME"):
        sources, targets = catalog.EDGE_ENDPOINTS[rel_type]
        assert sources | targets <= catalog.CATALOG_LABELS, rel_type


def test_tree_types() -> None:
    assert catalog.TREE_TYPES <= catalog.EDGE_ENDPOINTS.keys()
    assert {"IS_COMPOSED_OF", "HAS_STRUCTURE", "HAS_CHILD"} <= catalog.TREE_TYPES
    # A decision is shared by the rows of a table, and versions can fork: not trees.
    assert not {"HAS_MODEL_DECISION", "HAS_NEWER_VERSION"} & catalog.TREE_TYPES


@pytest.mark.skipif(not LIBRARY.exists(), reason="the WP0 corpus is not generated")
def test_every_relationship_type_of_the_corpus_is_known() -> None:
    found: set[str] = set()
    for line in LIBRARY.read_text(encoding="utf-8").splitlines():
        found.update(
            rel_type
            for group in _REL_TYPES.findall(json.loads(line)["query"])
            for rel_type in group.split("|")
        )
    assert found
    assert found <= catalog.EDGE_ENDPOINTS.keys(), sorted(found - catalog.EDGE_ENDPOINTS.keys())
