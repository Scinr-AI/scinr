"""
cypher/hydrate.py — From the JSON references of a translated query to values (00-maestro 4.6;
WP9).

The SQL of a translation never returns whole entities: a node is ``{"$n:<nonce>": [label,
key]}``, a relationship ``{"$r:<nonce>": [tbl, id]}`` and a path ``{"$p:<nonce>": [[label,
key], [tbl, id], ...]}`` (4.6.1), where ``<nonce>`` is drawn for each execution and bound as a
parameter (``sql/dialect.py`` ``reference_parameters``). Only a map with that exact key is a
reference: a map stored in the data (``props``) that looks like one, ``{"$n": [...]}`` or with
an old nonce, is returned as the map, so the hydration can never be made to read an entity the
query did not return (another tenant's, for instance). :func:`hydrate` turns the references
into :class:`~.values.CypherNode`, :class:`~.values.CypherRelationship` and
:class:`~.values.CypherPath`:

1. one pass over the rows collects the **distinct** references of the columns that may hold
   them: ``ColumnKind`` ``NODE``, ``RELATIONSHIP`` and ``PATH``, and the ``JSON`` columns that
   ``CompiledQuery.references`` marks (``SCALAR`` columns and the other ``JSON`` ones are left
   as they are, so a map that only looks like a reference, from a parameter or from stored
   data, is never read as one);
2. the relationships first (``edges`` / ``catalog_edges`` by ``id``), whose two ends join the
   nodes to read; then the nodes, table by table. Each table is read with ``SELECT * ... WHERE
   <key> IN (...)`` in batches of ``navigation/sql/_bfs.py`` ``FRONTIER_BATCH`` keys, on the
   connection (and transaction) of the query (D18): one statement per table for up to that
   many distinct keys, whatever the number of rows;
3. a second pass rebuilds the rows. Every reference to the same entity is the same object,
   so memory grows with the rows plus the distinct entities.

A reference that is not found (deleted between the query and this read, D19: Postgres stays
in ``READ COMMITTED``) becomes ``None``, as does a relationship with an end that is not found
and a path with any element that is not found; the ``element_id`` of each missing entity is
returned in ``missing`` and logged once as a ``WARNING``. It is not an error.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from ..navigation.sql._bfs import FRONTIER_BATCH, path_token
from ..navigation.sql._walk import LABEL_SEP
from ..sql.dialect import reference_key
from ..sql.rows import row_to_node
from . import catalog
from .compile import ColumnKind
from .compile.lookup import node_rows, node_table_name, relationship_rows
from .values import CypherNode, CypherPath, CypherRelationship

__all__ = ["hydrate", "is_reference", "relationship_element_id"]

logger = logging.getLogger(__name__)

Node = tuple[str, str]
Rel = tuple[str, int]

#: Columns whose values may hold references.
_HYDRATED = frozenset({ColumnKind.NODE, ColumnKind.RELATIONSHIP, ColumnKind.PATH, ColumnKind.JSON})
_ENTITY_KINDS = frozenset({ColumnKind.NODE, ColumnKind.RELATIONSHIP, ColumnKind.PATH})
_TABLE_CODES = frozenset({catalog.EDGES_TBL, catalog.CATALOG_EDGES_TBL})
#: How many missing ``element_id`` the warning lists.
_WARN_LISTED = 10


def relationship_element_id(tbl: str, id_: int) -> str:
    """The ``element_id`` of a relationship in SQL (D12): ``tbl + LABEL_SEP + str(id)``."""
    return f"{tbl}{LABEL_SEP}{id_}"


# --------------------------------------------------------------------------------------------
# References
# --------------------------------------------------------------------------------------------


def _node_ref(items: Any) -> Node | None:
    if (
        type(items) is list
        and len(items) == 2
        and type(items[0]) is str
        and type(items[1]) is str
        and items[0] in catalog.LABEL_TABLE
    ):
        return items[0], items[1]
    return None


def _rel_ref(items: Any) -> Rel | None:
    if (
        type(items) is list
        and len(items) == 2
        and items[0] in _TABLE_CODES
        and type(items[1]) is int
    ):
        return items[0], items[1]
    return None


def _path_ref(items: Any) -> tuple[list[Node], list[Rel]] | None:
    if type(items) is not list or len(items) % 2 == 0:
        return None
    nodes = [_node_ref(x) for x in items[0::2]]
    rels = [_rel_ref(x) for x in items[1::2]]
    if any(n is None for n in nodes) or any(r is None for r in rels):
        return None
    return nodes, rels  # type: ignore[return-value]


def _keys(nonce: str) -> dict[str, str]:
    """The key of each reference tag for *nonce* (``ValueError`` for a malformed nonce)."""
    return {reference_key(tag, nonce): tag for tag in ("$n", "$r", "$p")}


def is_reference(value: Any, nonce: str) -> bool:
    """Whether *value* has the exact shape of a reference of 4.6.1 built with *nonce* (one
    key, ``tag:<nonce>``, valid items)."""
    return _reference(value, _keys(nonce)) is not None


def _reference(value: Any, keys: Mapping[str, str]) -> tuple[str, Any] | None:
    """``(tag, parsed items)`` of a reference whose key is in *keys* (key -> tag), ``None``
    for any other value."""
    if type(value) is not dict or len(value) != 1:
        return None
    ((key, items),) = value.items()
    tag = keys.get(key) if type(key) is str else None
    if tag == "$n":
        parsed: Any = _node_ref(items)
    elif tag == "$r":
        parsed = _rel_ref(items)
    elif tag == "$p":
        parsed = _path_ref(items)
    else:
        return None
    return None if parsed is None else (tag, parsed)


def _decoded(value: Any, kind: ColumnKind) -> Any:
    """An entity column read as JSON text (a driver that does not decode it) is decoded."""
    if kind in _ENTITY_KINDS and isinstance(value, str):
        return json.loads(value)
    return value


def _walk(value: Any, keys: Mapping[str, str]) -> Iterator[tuple[str, Any]]:
    """The references inside *value* (lists and maps are searched)."""
    stack = [value]
    while stack:
        item = stack.pop()
        reference = _reference(item, keys)
        if reference is not None:
            yield reference
        elif type(item) is list:
            stack.extend(item)
        elif type(item) is dict:
            stack.extend(item.values())


# --------------------------------------------------------------------------------------------
# Reading the entities
# --------------------------------------------------------------------------------------------


def _batches(values: Sequence[Any]) -> Iterator[Sequence[Any]]:
    for i in range(0, len(values), FRONTIER_BATCH):
        yield values[i : i + FRONTIER_BATCH]


def _as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        value = json.loads(value)
    return dict(value)


async def _read_relationships(
    conn: Any, wanted: Mapping[str, set[int]]
) -> dict[Rel, Mapping[str, Any]]:
    found: dict[Rel, Mapping[str, Any]] = {}
    for tbl in sorted(wanted):
        for batch in _batches(sorted(wanted[tbl])):
            result = await conn.execute(relationship_rows(tbl, batch))
            for row in result.mappings().all():
                found[(tbl, int(row["id"]))] = row
    return found


async def _read_nodes(conn: Any, wanted: Mapping[str, set[str]]) -> dict[Node, CypherNode]:
    found: dict[Node, CypherNode] = {}
    for label in sorted(wanted):
        table = node_table_name(label)
        key_column = catalog.key_column(label)
        for batch in _batches(sorted(wanted[label])):
            result = await conn.execute(node_rows(label, batch))
            for row in result.mappings().all():
                key = row[key_column]
                labels, properties = row_to_node(table, row)
                found[(label, key)] = CypherNode(
                    element_id=path_token((label, key)),
                    labels=frozenset(labels),
                    properties=properties,
                    label=label,
                    key=key,
                )
    return found


class _Entities:
    """The entities read, and the references not found (in order of first use)."""

    def __init__(
        self,
        nodes: dict[Node, CypherNode],
        relationships: dict[Rel, Mapping[str, Any]],
        keys: Mapping[str, str],
    ) -> None:
        self.keys = keys
        self.nodes = nodes
        self.rows = relationships
        self.relationships: dict[Rel, CypherRelationship | None] = {}
        self.missing: dict[str, None] = {}

    def node(self, ref: Node) -> CypherNode | None:
        found = self.nodes.get(ref)
        if found is None:
            self.missing[path_token(ref)] = None
        return found

    def relationship(self, ref: Rel) -> CypherRelationship | None:
        if ref in self.relationships:
            built = self.relationships[ref]
            if built is None:
                self._missing_relationship(ref)
            return built
        built = None
        row = self.rows.get(ref)
        if row is not None:
            start = self.node((row["src_label"], row["src_key"]))
            end = self.node((row["dst_label"], row["dst_key"]))
            if start is not None and end is not None:
                built = CypherRelationship(
                    element_id=relationship_element_id(*ref),
                    type=row["type"],
                    properties=_as_dict(row["props"]),
                    start_node=start,
                    end_node=end,
                )
        self.relationships[ref] = built
        if built is None:
            self._missing_relationship(ref)
        return built

    def _missing_relationship(self, ref: Rel) -> None:
        row = self.rows.get(ref)
        if row is None:
            self.missing[relationship_element_id(*ref)] = None
        else:  # its end was not found: that node is what is missing
            for end in ((row["src_label"], row["src_key"]), (row["dst_label"], row["dst_key"])):
                if end not in self.nodes:
                    self.missing[path_token(end)] = None

    def path(self, parsed: tuple[list[Node], list[Rel]]) -> CypherPath | None:
        nodes = [self.node(n) for n in parsed[0]]
        rels = [self.relationship(r) for r in parsed[1]]
        if any(n is None for n in nodes) or any(r is None for r in rels):
            return None
        return CypherPath(tuple(nodes), tuple(rels))  # type: ignore[arg-type]

    def value(self, value: Any) -> Any:
        """*value* with every reference replaced (lists and maps are rebuilt)."""
        reference = _reference(value, self.keys)
        if reference is not None:
            tag, parsed = reference
            if tag == "$n":
                return self.node(parsed)
            if tag == "$r":
                return self.relationship(parsed)
            return self.path(parsed)
        if type(value) is list:
            return [self.value(v) for v in value]
        if type(value) is dict:
            return {k: self.value(v) for k, v in value.items()}
        return value


async def hydrate(
    conn: Any,
    rows: Sequence[Sequence[Any]],
    kinds: Sequence[ColumnKind],
    references: Sequence[bool] = (),
    *,
    nonce: str,
) -> tuple[list[tuple[Any, ...]], tuple[str, ...]]:
    """Replace the references of *rows* by values (see the module docstring).

    Args:
        conn: The ``sqlalchemy.ext.asyncio.AsyncConnection`` the query ran on (D18).
        rows: The rows of the statement of a ``CompiledQuery``.
        kinds: ``CompiledQuery.hydration``: the :class:`ColumnKind` of each column.
        references: ``CompiledQuery.references``: which ``JSON`` columns may hold
            references (empty: all of them). Always pass it for a translated query.
        nonce: The nonce the statement ran with (``CompiledQuery.nonce``): only maps keyed
            ``tag:<nonce>`` are references.

    Raises:
        ValueError: *nonce* is not a nonce of ``new_reference_nonce``.

    Returns:
        The rows (tuples) with :class:`CypherNode`, :class:`CypherRelationship` and
        :class:`CypherPath` in place of their references, and the ``element_id`` of the
        references not found (D19), without repetitions.
    """
    keys = _keys(nonce)
    if references and len(references) != len(kinds):
        raise ValueError("references and kinds must have one entry per column")
    columns = [
        i
        for i, kind in enumerate(kinds)
        if kind in _ENTITY_KINDS or (kind in _HYDRATED and (not references or references[i]))
    ]
    if not columns:
        return [tuple(r) for r in rows], ()
    entity_columns = {i for i in columns if kinds[i] in _ENTITY_KINDS}
    node_keys: dict[str, set[str]] = {}
    rel_ids: dict[str, set[int]] = {}

    def want_node(ref: Node) -> None:
        node_keys.setdefault(ref[0], set()).add(ref[1])

    for row in rows:
        for i in columns:
            value = _decoded(row[i], kinds[i]) if i in entity_columns else row[i]
            for tag, parsed in _walk(value, keys):
                if tag == "$n":
                    want_node(parsed)
                elif tag == "$r":
                    rel_ids.setdefault(parsed[0], set()).add(parsed[1])
                else:
                    for node in parsed[0]:
                        want_node(node)
                    for tbl, id_ in parsed[1]:
                        rel_ids.setdefault(tbl, set()).add(id_)
    if not node_keys and not rel_ids:
        return [tuple(r) for r in rows], ()
    relationships = await _read_relationships(conn, rel_ids)
    for row in relationships.values():  # the ends of a relationship are part of it
        want_node((row["src_label"], row["src_key"]))
        want_node((row["dst_label"], row["dst_key"]))
    entities = _Entities(await _read_nodes(conn, node_keys), relationships, keys)
    hydrated: list[tuple[Any, ...]] = []
    for row in rows:
        values = list(row)
        for i in columns:
            value = _decoded(values[i], kinds[i]) if i in entity_columns else values[i]
            values[i] = entities.value(value)
        hydrated.append(tuple(values))
    missing = tuple(entities.missing)
    if missing:
        logger.warning(
            "Cypher hydration: %d entities returned by the query were not found (deleted "
            "since?): %s%s",
            len(missing),
            ", ".join(repr(m) for m in missing[:_WARN_LISTED]),
            " ..." if len(missing) > _WARN_LISTED else "",
        )
    return hydrated, missing
