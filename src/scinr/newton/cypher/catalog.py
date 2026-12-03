"""
cypher/catalog.py — The newton schema as the Cypher translator sees it.

Built **only** from ``sql/names.py``, ``sql/tables.py`` and ``ingest/nodes.py``; the only data
written by hand here are the relationship endpoints and the tree types, which no module
declares and which ``tests/sql/test_cypher_catalog.py`` checks against the golden scenarios.

Every table and column name the translator emits comes from this module (the identifiers
never come from the query text). A *primary label* has a table (``Document``,
``StructureNode``, ...); a *role label* (``Section``, ``Table``, ...) is a ``StructureNode``
whose ``role`` column has a given value.
"""

from __future__ import annotations

from typing import Any

from scinr.newton.ingest.nodes import ROLE_TO_LABEL
from scinr.newton.sql.names import CATALOG_LABELS, KEY_COLUMN, LABEL_TABLE
from scinr.newton.sql.tables import (
    LIST_COLUMNS,
    TYPED_COLUMNS,
    all_edges,
    catalog_edges,
    edges,
    metadata,
)

__all__ = [
    "CATALOG_EDGES_TBL",
    "CATALOG_LABELS",
    "DERIVED",
    "DYNAMIC_EDGE_ENDPOINTS",
    "EDGES_TBL",
    "EDGE_ENDPOINTS",
    "KEY_COLUMN",
    "LABEL_TABLE",
    "ROLE_LABELS",
    "ROLE_TABLE_LABEL",
    "TREE_TYPES",
    "all_edges_view",
    "catalog_edge_table",
    "edge_endpoints",
    "edge_table",
    "has_tenant",
    "is_primary_label",
    "key_column",
    "list_columns",
    "node_table",
    "primary_label_of",
    "typed_columns",
]

#: Primary label that holds the role labels (``Section``, ``Table``, ...).
ROLE_TABLE_LABEL = "StructureNode"

#: Role label -> value of ``structure_nodes.role`` (``ROLE_TO_LABEL`` inverted).
ROLE_LABELS: dict[str, str] = {label: role for role, label in ROLE_TO_LABEL.items()}


def is_primary_label(label: str) -> bool:
    """Whether *label* is a primary label (it has its own table)."""
    return label in LABEL_TABLE


def primary_label_of(label: str) -> str | None:
    """The primary label whose table holds the nodes labelled *label*.

    *label* itself for a primary label, ``StructureNode`` for a role label and ``None`` for
    any other label (a label that no node has).
    """
    if label in LABEL_TABLE:
        return label
    if label in ROLE_LABELS:
        return ROLE_TABLE_LABEL
    return None


def _table_of(label: str) -> str:
    primary = primary_label_of(label)
    if primary is None:
        raise KeyError(f"unknown label: {label!r}")
    return LABEL_TABLE[primary]


def typed_columns(label: str) -> frozenset[str]:
    """Columns of the table of *label* that are node properties (not ``props``, not ``_x``)."""
    return TYPED_COLUMNS[_table_of(label)]


def list_columns(label: str) -> frozenset[str]:
    """The typed columns of *label* that hold a list of texts (``frozenset()`` when none)."""
    return LIST_COLUMNS.get(_table_of(label), frozenset())


def node_table(label: str) -> Any:
    """The SQLAlchemy table that holds the nodes labelled *label* (primary or role label)."""
    return metadata.tables[_table_of(label)]


def key_column(label: str) -> str:
    """The column of the table of *label* that holds the ``_key`` of its nodes."""
    primary = primary_label_of(label)
    if primary is None:
        raise KeyError(f"unknown label: {label!r}")
    return KEY_COLUMN[primary]


def edge_table() -> Any:
    """The table of the relationships with a tenant node at one end at least (``edges``)."""
    return edges


def catalog_edge_table() -> Any:
    """The table of the relationships between two catalog nodes (``catalog_edges``).

    Invariant of the writers (``graph/sql/_common.py`` ``edge_table``): a relationship is in
    ``catalog_edges`` exactly when both ends are catalog nodes (:data:`CATALOG_LABELS`).
    """
    return catalog_edges


def all_edges_view() -> Any:
    """The read-only view of both relationship tables (``all_edges``: no ``id``), for the
    reach walks of quantified paths (``navigation/sql/_walk.py`` ``walk``, 00-maestro 4.5)."""
    return all_edges


#: ``_tbl`` of a relationship (00-maestro 4.6.5): ``edges`` and ``catalog_edges``.
EDGES_TBL = "e"
CATALOG_EDGES_TBL = "c"

#: Columns of the derived tables of the translator (``any_node``, ``edges_both``,
#: ``edge_union``; 00-maestro 4.2). Fixed names of the translator, never from the query.
DERIVED = {
    "label": "_label",
    "key": "_key",
    "tenant_id": "tenant_id",
    "role": "role",
    "doc": "_doc",
    "tbl": "_tbl",
    "near_label": "near_label",
    "near_key": "near_key",
    "far_label": "far_label",
    "far_key": "far_key",
    "one": "_one",  # the column of a one-row derived table (OPTIONAL MATCH first, 4.3)
}


def has_tenant(label: str) -> bool:
    """Whether the table of *label* has a ``tenant_id`` column (the catalog tables do not)."""
    return "tenant_id" in metadata.tables[_table_of(label)].columns


def _labels(*names: str) -> frozenset[str]:
    unknown = [name for name in names if name not in LABEL_TABLE]
    if unknown:
        raise ValueError(f"not primary labels: {unknown}")
    return frozenset(names)


#: Relationship type -> (primary labels of its sources, primary labels of its destinations).
#: Read from the writers in ``graph/sql/``. Only the types with a fixed name are here; see
#: :data:`DYNAMIC_EDGE_ENDPOINTS` for the ones named after a model field or a predicate.
EDGE_ENDPOINTS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    # Documents.
    "IS_COMPOSED_OF": (_labels("Document"), _labels("Document")),
    "HAS_NEWER_VERSION": (_labels("Document"), _labels("Document")),
    "HAS_STRUCTURE": (_labels("Document"), _labels("StructureNode")),
    "HAS_CHILD": (_labels("StructureNode"), _labels("StructureNode")),
    "HAS_INFO_UNIT": (_labels("StructureNode"), _labels("InfoUnit")),
    # Annotation. A ModelDecision / ExtractionResult can also hang from a Document (restored
    # snapshots, ``graph/sql/restore.py`` ``_OWNERSHIP``).
    "HAS_MODEL_DECISION": (_labels("StructureNode", "Document"), _labels("ModelDecision")),
    "HAS_PROPOSED_MODEL": (_labels("ModelDecision"), _labels("ProposedModel")),
    "HAS_PROPOSED_FIELD": (_labels("ProposedModel"), _labels("ProposedField")),
    "HAS_COMPLEMENTARY_MATCH": (_labels("ModelDecision"), _labels("ComplementaryMatch")),
    "HAS_SUPPLEMENTARY_FIELD": (_labels("ModelDecision"), _labels("SupplementaryField")),
    "MATCHED_MODEL": (_labels("ModelDecision"), _labels("CatalogModel")),
    "REFERS_TO_MODEL": (_labels("ComplementaryMatch"), _labels("CatalogModel")),
    # Extraction.
    "HAS_EXTRACTION": (_labels("StructureNode", "Document"), _labels("ExtractionResult")),
    "USES_PRIMARY_MODEL": (_labels("ExtractionResult"), _labels("CatalogModel")),
    "USES_COMPLEMENTARY_MODEL": (_labels("ExtractionResult"), _labels("CatalogModel")),
    "REFERENCES": (_labels("ExtractionResult", "ModelInstance"), _labels("LabeledEntity")),
    "HAS_ENTITY": (_labels("ExtractionResult"), _labels("Entity")),
    # Global catalog.
    "HAS_FIELD": (_labels("CatalogModel"), _labels("ModelField")),
    "AGGREGATES": (_labels("CatalogModel"), _labels("CatalogModel")),
    "PRODUCES_ENTITY": (_labels("CatalogModel"), _labels("EntityLabel")),
    "BELONGS_TO_THEME": (_labels("CatalogModel"), _labels("Theme")),
    "HAS_SUBTOPIC": (_labels("Theme"), _labels("Theme")),
}

#: ``(sources, destinations)`` of the relationships whose type is **not** fixed: named after a
#: model field (``HAS_<FIELD>``, ``ExtractionResult``/``ModelInstance`` to the instance or
#: entity of the field), after a declared relationship between sub-models, or after the
#: predicate of a triple. Any type outside :data:`EDGE_ENDPOINTS` is one of these, so its
#: endpoints are the union of the groups: do not use them to discard a pattern.
DYNAMIC_EDGE_ENDPOINTS: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    (_labels("ExtractionResult", "ModelInstance"), _labels("ModelInstance")),
    (_labels("ExtractionResult"), _labels("Entity")),
    (_labels("ModelInstance"), _labels("ModelInstance")),
    (_labels("LabeledEntity"), _labels("LabeledEntity")),
    (_labels("Entity"), _labels("Entity")),
    (_labels("EntityLabel"), _labels("EntityLabel")),
    (_labels("CatalogModel"), _labels("CatalogModel")),
)


def edge_endpoints(rel_type: str) -> tuple[frozenset[str], frozenset[str]]:
    """``(source labels, destination labels)`` of *rel_type*, dynamic types included.

    A type that is not in :data:`EDGE_ENDPOINTS` gets the union of
    :data:`DYNAMIC_EDGE_ENDPOINTS`.
    """
    known = EDGE_ENDPOINTS.get(rel_type)
    if known is not None:
        return known
    sources: frozenset[str] = frozenset().union(*(s for s, _ in DYNAMIC_EDGE_ENDPOINTS))
    targets: frozenset[str] = frozenset().union(*(d for _, d in DYNAMIC_EDGE_ENDPOINTS))
    return sources, targets


#: Relationship types where every destination node has at most one source: between two nodes
#: there is at most one path, so a reachability walk and a path enumeration agree.
TREE_TYPES: frozenset[str] = frozenset(
    {
        "IS_COMPOSED_OF",
        "HAS_STRUCTURE",
        "HAS_CHILD",
        "HAS_INFO_UNIT",
        "HAS_PROPOSED_MODEL",
        "HAS_PROPOSED_FIELD",
        "HAS_COMPLEMENTARY_MATCH",
        "HAS_SUPPLEMENTARY_FIELD",
        "HAS_EXTRACTION",
    }
)
