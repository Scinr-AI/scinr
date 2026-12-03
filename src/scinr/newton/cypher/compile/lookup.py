"""The ``SELECT`` statements of the hydration (``cypher/hydrate.py``, 00-maestro 4.6.3; WP9).

They live here because SQLAlchemy is only imported in ``cypher/compile/`` and ``cypher/run.py``
(``tests/unit/test_sql_boundaries.py``); ``hydrate.py`` only runs them on the connection of
the query (D18). Tables and columns come from :mod:`..catalog`; the keys and ids are bound
(``IN`` with ``expanding`` parameters), never written into the SQL.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from .. import catalog

__all__ = ["node_rows", "node_table_name", "relationship_rows"]


def node_table_name(label: str) -> str:
    """The table of the primary label *label* (``KeyError`` for any other label)."""
    return catalog.LABEL_TABLE[label]


def node_rows(label: str, keys: Sequence[str]) -> sa.Select:
    """``SELECT * FROM <table of label> WHERE <key column> IN (:keys)``."""
    table = catalog.node_table(label)
    return sa.select(table).where(table.c[catalog.key_column(label)].in_(list(keys)))


def relationship_rows(tbl: str, ids: Sequence[int]) -> sa.Select:
    """``SELECT * FROM edges | catalog_edges WHERE id IN (:ids)`` (*tbl*: ``"e"`` / ``"c"``)."""
    if tbl == catalog.EDGES_TBL:
        table = catalog.edge_table()
    elif tbl == catalog.CATALOG_EDGES_TBL:
        table = catalog.catalog_edge_table()
    else:
        raise KeyError(f"unknown relationship table: {tbl!r}")
    return sa.select(table).where(table.c.id.in_([int(i) for i in ids]))
