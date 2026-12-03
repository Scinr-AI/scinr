"""
cypher/values.py — The values a Cypher query returns (00-maestro 3.2, 4.6.5, 4.6.6; WP9).

``CypherNode``, ``CypherRelationship`` and ``CypherPath`` mirror ``neo4j.graph.Node``,
``Relationship`` and ``Path`` closely enough for the callers of ``execute_cypher``: mapping
access to the properties (``get``, ``[]``, ``keys``, ``values``, ``items``, ``in``, ``len``,
iteration over the keys) and the same attributes. Identity follows D12:

* ``label`` / ``key``: the portable identity of newton (``graph/identity.py``), the same in
  every backend; the primary label of the node and its encoded key (``None`` in Neo4j for a
  node without a known identity);
* ``element_id``: SQL ``navigation/sql/_bfs.py`` ``path_token((label, key))`` for a node and
  ``tbl + LABEL_SEP + str(id)`` for a relationship (``tbl``: ``"e"`` for ``edges``, ``"c"``
  for ``catalog_edges``); in Neo4j the ``element_id`` of the driver. Equality and hashing go
  by class and ``element_id``, as in the driver.

``CypherResult.data()`` converts a result as ``neo4j.Record.data()`` does
(``neo4j._data.RecordExporter``): a node is the dict of its properties, a relationship the
tuple ``(start properties, type, end properties)`` and a path the list ``[node, type, node,
...]``; lists, tuples and maps are converted element by element.

This module imports neither SQLAlchemy nor the driver.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, field
from typing import Any

__all__ = ["CypherNode", "CypherPath", "CypherRelationship", "CypherResult"]


class _Entity:
    """Mapping access to ``properties`` (``neo4j.graph.Entity``)."""

    __slots__ = ()
    element_id: str
    properties: Mapping[str, Any]

    def get(self, name: str, default: Any = None) -> Any:
        """The value of property *name*, or *default* when the entity does not have it."""
        return self.properties.get(name, default)

    def __getitem__(self, name: str) -> Any:
        return self.properties[name]

    def __contains__(self, name: object) -> bool:
        return name in self.properties

    def __iter__(self) -> Iterator[str]:
        return iter(self.properties)

    def __len__(self) -> int:
        return len(self.properties)

    def keys(self) -> Any:
        return self.properties.keys()

    def values(self) -> Any:
        return self.properties.values()

    def items(self) -> Any:
        return self.properties.items()

    def __eq__(self, other: object) -> bool:
        return type(other) is type(self) and other.element_id == self.element_id  # type: ignore[attr-defined]

    def __hash__(self) -> int:
        return hash((type(self).__name__, self.element_id))


@dataclass(frozen=True, eq=False, repr=False)
class CypherNode(_Entity):
    """A node (``neo4j.graph.Node``).

    Attributes:
        element_id: See the module docstring (D12).
        labels: Every label of the node (the primary label and, for a ``StructureNode``,
            its role label).
        properties: The properties, as Neo4j returns them (``sql/rows.py`` ``row_to_node``).
        label: The primary label (portable identity).
        key: The encoded key (portable identity).
    """

    element_id: str
    labels: frozenset[str]
    properties: dict[str, Any] = field(default_factory=dict)
    label: str | None = None
    key: str | None = None

    def __repr__(self) -> str:
        return f"CypherNode(element_id={self.element_id!r}, labels={sorted(self.labels)!r})"


@dataclass(frozen=True, eq=False, repr=False)
class CypherRelationship(_Entity):
    """A relationship (``neo4j.graph.Relationship``); its portable identity is its type and
    the identity of its ends (``navigation.models.GraphEdge``)."""

    element_id: str
    type: str
    properties: dict[str, Any]
    start_node: CypherNode
    end_node: CypherNode

    @property
    def nodes(self) -> tuple[CypherNode, CypherNode]:
        """``(start_node, end_node)``."""
        return self.start_node, self.end_node

    def __repr__(self) -> str:
        return (
            f"CypherRelationship(element_id={self.element_id!r}, type={self.type!r}, "
            f"start={self.start_node.element_id!r}, end={self.end_node.element_id!r})"
        )


@dataclass(frozen=True)
class CypherPath:
    """A path (``neo4j.graph.Path``): ``nodes[i]`` and ``nodes[i + 1]`` are the ends of
    ``relationships[i]``, in the order the path walks them (which may be against the
    direction of the relationship)."""

    nodes: tuple[CypherNode, ...]
    relationships: tuple[CypherRelationship, ...]

    @property
    def start_node(self) -> CypherNode:
        return self.nodes[0]

    @property
    def end_node(self) -> CypherNode:
        return self.nodes[-1]

    def __len__(self) -> int:
        """The length of the path: its number of relationships."""
        return len(self.relationships)

    def __iter__(self) -> Iterator[CypherRelationship]:
        return iter(self.relationships)


def _export(value: Any) -> Any:
    """One value as ``neo4j.Record.data()`` gives it (``RecordExporter.transform``)."""
    if isinstance(value, CypherNode):
        return {k: _export(v) for k, v in value.properties.items()}
    if isinstance(value, CypherRelationship):
        return (_export(value.start_node), value.type, _export(value.end_node))
    if isinstance(value, CypherPath):
        exported: list[Any] = [_export(value.nodes[0])]
        for i, relationship in enumerate(value.relationships):
            exported.append(relationship.type)
            exported.append(_export(value.nodes[i + 1]))
        return exported
    if isinstance(value, str | bytes):
        return value
    if isinstance(value, Sequence | Set):
        return type(value)(map(_export, value))  # type: ignore[call-arg]
    if isinstance(value, Mapping):
        return type(value)((k, _export(v)) for k, v in value.items())  # type: ignore[call-arg]
    return value


@dataclass(frozen=True)
class CypherResult:
    """The result of ``execute_cypher`` (00-maestro 3.2).

    Attributes:
        columns: The column names, as Neo4j gives them.
        rows: One tuple per row, with the values of this module in place of the entities.
        missing: ``element_id`` of the references that hydration did not find (deleted
            between the query and the hydration, D19); their values are ``None``. Always
            empty in Neo4j.
    """

    columns: tuple[str, ...]
    rows: list[tuple[Any, ...]]
    missing: tuple[str, ...] = ()

    def data(self) -> list[dict[str, Any]]:
        """Every row as ``neo4j.Record.data()`` would give it (see the module docstring)."""
        return [
            {name: _export(value) for name, value in zip(self.columns, row, strict=True)}
            for row in self.rows
        ]
