"""navigation/neo4j/_cypher.py — Driver values to the value classes of ``scinr.newton.cypher``.

``execute_cypher`` on Neo4j runs the query as written; the records it gets hold
``neo4j.graph.Node``, ``Relationship`` and ``Path`` (also inside lists and maps). They become
:class:`~scinr.newton.cypher.values.CypherNode`, ``CypherRelationship`` and ``CypherPath``
(00-maestro 4.6, D7, D12): ``element_id`` is the driver's, and ``label`` / ``key`` the portable
identity of newton (``node_identity`` + ``encode_key``, as ``navigation._map.graph_node``),
``None`` when the node has no known identity.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from neo4j.graph import Node, Path, Relationship

from scinr.newton.cypher.values import CypherNode, CypherPath, CypherRelationship
from scinr.newton.exceptions import FreezeError
from scinr.newton.graph.identity import encode_key, node_identity

__all__ = ["Converter"]


class Converter:
    """Converts the values of one result; an entity seen twice is the same object."""

    def __init__(self) -> None:
        self._nodes: dict[str, CypherNode] = {}
        self._relationships: dict[str, CypherRelationship] = {}

    def value(self, value: Any) -> Any:
        """*value* with every driver entity replaced (recursively)."""
        if isinstance(value, Node):
            return self.node(value)
        if isinstance(value, Relationship):
            return self.relationship(value)
        if isinstance(value, Path):
            return CypherPath(
                nodes=tuple(self.node(n) for n in value.nodes),
                relationships=tuple(self.relationship(r) for r in value.relationships),
            )
        if isinstance(value, list):
            return [self.value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.value(item) for item in value)
        if isinstance(value, Mapping):
            return {key: self.value(item) for key, item in value.items()}
        return value

    def node(self, node: Node) -> CypherNode:
        cached = self._nodes.get(node.element_id)
        if cached is not None:
            return cached
        labels = [str(label) for label in node.labels]
        properties = {key: self.value(item) for key, item in node.items()}
        label: str | None = None
        key: str | None = None
        try:
            primary, _ = node_identity(labels)
            key = encode_key(primary, properties)
            label = primary
        except (FreezeError, KeyError):
            pass  # unknown labels or a missing key property: no portable identity
        converted = CypherNode(
            element_id=node.element_id,
            labels=frozenset(labels),
            properties=properties,
            label=label,
            key=key,
        )
        self._nodes[node.element_id] = converted
        return converted

    def relationship(self, relationship: Relationship) -> CypherRelationship:
        cached = self._relationships.get(relationship.element_id)
        if cached is not None:
            return cached
        start, end = relationship.start_node, relationship.end_node
        if start is None or end is None:
            raise ValueError("the driver returned a relationship without its end nodes")
        converted = CypherRelationship(
            element_id=relationship.element_id,
            type=relationship.type,
            properties={key: self.value(item) for key, item in relationship.items()},
            start_node=self.node(start),
            end_node=self.node(end),
        )
        self._relationships[relationship.element_id] = converted
        return converted
