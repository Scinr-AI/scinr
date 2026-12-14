"""
tests/unit/helpers/tabular_graph_snapshot.py -- parity harness for the tabular graph writer.

Ingests a small CSV through the real ``run_tabular_pipeline`` into a SQLite graph (no Neo4j, no
real LLM: ``FakeTabularLlm``) and returns a :class:`Snapshot`:

* ``graph``: a sorted, deterministic dump of every graph table (time stamps and random ObjectIds
  masked, auto-increment edge ids dropped), so two ingests of the same CSV compare with ``==``;
* ``transactions`` / ``statements``: how many transactions began and how many SQL statements ran
  while the ingest was going (every engine, sync and async).

Two CSV kinds: ``"model"`` (the sheet matches a spec model, the ``write_extraction_subgraph``
path) and ``"raw"`` (no model: the ``_write_raw_row_extraction`` path).
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import sqlalchemy as sa

from scinr.newton import configure
from scinr.newton.annotation.models import ThemeClassification
from scinr.newton.sql.engine import reset_engines
from scinr.newton.stages.tabular import run_tabular_pipeline
from tests.unit.spec._tabular_fake_llm import FakeTabularLlm, Script
from tests.unit.spec.test_dry_run_tabular import ORDER_MAPPING, decision, sales_spec

Kind = Literal["model", "raw"]

TENANT = "tenant_test"
HEADERS = ["Id", "Cliente", "Cantidad", "Direccion", "Notas"]
# Tables that hold no graph content (schema bookkeeping, full-text index internals, sequences).
_SKIPPED_TABLES = ("newton_schema", "sqlite_", "info_units_fts", "alembic")
_HEX24 = re.compile(r"\b[0-9a-f]{24}\b")
_ISO_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:\+00:00|Z)?")
_DROPPED_COLUMNS = {"edges": {"id"}}


class _ThemeAwareScript(Script):
    """``Script`` that also answers the theme classification the real pipeline asks for."""

    def __init__(self, theme: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.theme = theme

    def answer(self, schema: type, messages: list) -> Any:
        if schema is ThemeClassification:
            return ThemeClassification(justification="fixture", theme=self.theme)
        return super().answer(schema, messages)


@dataclass
class Snapshot:
    graph: dict[str, list[str]]
    transactions: int
    statements: int
    result: Any = None
    by_table: dict[str, int] = field(default_factory=dict)


def write_fixture_csv(path: Path, n_rows: int, *, duplicates: bool = False) -> Path:
    """The CSV of the harness. Repeated values ("cliente 0/1", "calle 0/1/2") hit shared entities."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(HEADERS)
        for r in range(n_rows):
            row_id = "o0" if duplicates and r % 2 else f"o{r}"
            address = "" if r % 4 == 3 else f"calle {r % 3}"
            writer.writerow([row_id, f"cliente {r % 2}", str(r + 1), address, f"nota {r}"])
    return path


def _mask(value: Any) -> Any:
    if isinstance(value, str):
        return _ISO_TIME.sub("<time>", _HEX24.sub("<oid>", value))
    if isinstance(value, bytes):
        return "<bytes>"
    return value


def _read_tables(db_path: Path) -> dict[str, list[dict[str, Any]]]:
    connection = sqlite3.connect(db_path)
    try:
        names = [
            name
            for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
            if not name.startswith(_SKIPPED_TABLES)
        ]
        tables: dict[str, list[dict[str, Any]]] = {}
        for name in sorted(names):
            cursor = connection.execute(f'SELECT * FROM "{name}"')  # noqa: S608
            columns = [d[0] for d in cursor.description]
            dropped = _DROPPED_COLUMNS.get(name, set())
            rows = [
                {c: _mask(v) for c, v in zip(columns, row, strict=True) if c not in dropped}
                for row in cursor.fetchall()
            ]
            if rows:
                tables[name] = rows
        return tables
    finally:
        connection.close()


def _instance_names(tables: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    """Stable name of every ModelInstance uid: the path from its ExtractionResult.

    Keyless instances get a random uid on every run (``uuid4`` in the graph mapper), so uids
    cannot be compared; the path ``<row>/<edge type>/<edge type>...`` can.
    """
    props = {r["uid"]: r.get("props") or "" for r in tables.get("model_instances", [])}
    names: dict[str, str] = {
        r["uid"]: f"ER[{r['node_full_id']}]" for r in tables.get("extraction_results", [])
    }
    incoming: dict[str, list[tuple[str, str]]] = {}
    for edge in tables.get("edges", []):
        if edge["dst_label"] == "ModelInstance" and edge["dst_key"] in props:
            incoming.setdefault(edge["dst_key"], []).append((edge["src_key"], edge["type"]))
    named: dict[str, str] = {}
    changed = True
    while changed:
        changed = False
        for uid, parents in incoming.items():
            known = sorted(
                f"{(named.get(src) or names.get(src))}/{etype}"
                for src, etype in parents
                if named.get(src) or names.get(src)
            )
            if known and named.get(uid) != f"MI[{known[0]}]":
                named[uid] = f"MI[{known[0]}]"
                changed = True
    # Siblings of the same parent and edge type: order them by their properties.
    by_name: dict[str, list[str]] = {}
    for uid, name in named.items():
        by_name.setdefault(name, []).append(uid)
    final: dict[str, str] = {}
    for name, uids in by_name.items():
        for ordinal, uid in enumerate(sorted(uids, key=lambda u: props[u])):
            final[uid] = f"{name}#{ordinal}" if len(uids) > 1 else name
    return final


def dump_graph(db_path: Path) -> dict[str, list[str]]:
    """Every non-empty graph table as sorted canonical JSON lines (volatile values masked)."""
    tables = _read_tables(db_path)
    renames = _instance_names(tables)
    dump: dict[str, list[str]] = {}
    for name, rows in tables.items():
        lines = []
        for row in rows:
            text = json.dumps(row, sort_keys=True, default=str)
            for uid, label in renames.items():
                text = text.replace(uid, label)
            lines.append(text)
        dump[name] = sorted(lines)
    return dump


class _Counter:
    """Counts transactions and statements of every SQLAlchemy engine while attached."""

    def __init__(self) -> None:
        self.transactions = 0
        self.statements = 0

    def _begin(self, conn) -> None:
        self.transactions += 1

    def _execute(self, conn, cursor, statement, parameters, context, executemany) -> None:
        self.statements += 1

    def __enter__(self) -> _Counter:
        sa.event.listen(sa.engine.Engine, "begin", self._begin)
        sa.event.listen(sa.engine.Engine, "before_cursor_execute", self._execute)
        return self

    def __exit__(self, *exc) -> None:
        sa.event.remove(sa.engine.Engine, "begin", self._begin)
        sa.event.remove(sa.engine.Engine, "before_cursor_execute", self._execute)


async def ingest_csv(
    workdir: Path,
    kind: Kind,
    *,
    n_rows: int = 8,
    duplicates: bool = False,
    update_mode: bool = False,
    **configure_overrides: Any,
) -> Snapshot:
    """Ingest the fixture CSV into ``workdir/newton.db`` and snapshot the graph.

    Calling it twice with the same ``workdir`` re-ingests over the loaded graph (use
    ``update_mode=True`` for a rewrite). Counters cover only the ``run_tabular_pipeline`` call.
    """
    reset_engines()
    inbox = workdir / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    write_fixture_csv(inbox / "ventas.csv", n_rows, duplicates=duplicates)
    db_path = workdir / "newton.db"

    if kind == "model":
        script = _ThemeAwareScript("sales", decision=decision(), mapping=ORDER_MAPPING)
    else:
        script = _ThemeAwareScript("default", decision=decision(model=None), mapping=ORDER_MAPPING)
    settings: dict[str, Any] = {
        "llm": FakeTabularLlm(script=script),
        "graph_backend": "sqlite",
        "storage_backend": "sqlite",
        "freeze_backend": "sqlite",
        "sql_url": f"sqlite:///{db_path}",
        "sql_schema": "newton",
        "user_theme_specs": [sales_spec()],
        "spec_namespace": "org_test",
        "spec_tenant_id": TENANT,
        "normalization_enabled": False,
    }
    settings.update(configure_overrides)
    configure(**settings)

    try:
        with _Counter() as counter:
            result = await run_tabular_pipeline(
                str(inbox), update_mode=update_mode, tenant_id=TENANT
            )
        graph = dump_graph(db_path)
    finally:
        reset_engines()
    return Snapshot(
        graph=graph,
        transactions=counter.transactions,
        statements=counter.statements,
        result=result,
        by_table={name: len(lines) for name, lines in graph.items()},
    )
