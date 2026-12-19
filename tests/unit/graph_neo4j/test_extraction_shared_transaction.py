"""
tests/unit/graph_neo4j/test_extraction_shared_transaction.py — a tabular row in ONE Neo4j transaction.

The tabular writer writes each row with ``write_extraction_subgraph(shared_transaction=True)``.
Over Neo4j that is one explicit transaction per row, committed at the end and rolled back on
failure, repeated whole on a transient error (a deadlock with another row): a row is written
entirely or not at all. Inside that transaction the sink avoids the locks other rows would
queue on, and ``prewrite_shared_nodes`` writes the nodes several rows share before the rows.

Fake async driver (no Neo4j). The behaviour against a real server (no truncated rows under
contention, no lock waits) was measured on a throwaway Neo4j; see the CHANGELOG.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

from scinr.newton.entity_extraction import graph_mapper
from scinr.newton.entity_extraction.graph_mapper import (
    prewrite_shared_nodes,
    write_extraction_subgraph,
)
from scinr.newton.exceptions import (
    GraphAuthenticationError,
    GraphConnectionError,
    GraphResourceError,
    TransientGraphError,
)
from scinr.newton.graph import reset_graph_store, set_graph_store
from scinr.newton.graph.neo4j import driver as driver_mod
from scinr.newton.graph.neo4j import extraction as extraction_mod
from scinr.newton.graph.neo4j import retry
from scinr.newton.graph.neo4j.extraction import Neo4jExtractionOps
from scinr.newton.graph.neo4j.store import Neo4jGraphStore
from scinr.newton.graph.types import Provenance
from scinr.newton.losses import LossCounter, collecting, record_loss

_PROVENANCE = {"cnt": 1, "tenant_id": "acme", "created_by_user_id": "u1", "job_id": "j1"}
_PROV = Provenance(tenant_id="acme", created_by_user_id="u1", job_id="j1")


class _Result:
    def __init__(self, single=None):
        self._single = single

    async def single(self):
        return self._single


class _Tx:
    """An explicit transaction: records its statements, and whether it committed."""

    def __init__(self, driver):
        self.driver = driver
        self.statements: list[tuple[str, dict]] = []
        self.outcome: str | None = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self.outcome = "rolled back" if exc_type else "committed"
        return False

    async def run(self, query, **params):
        query = " ".join(query.split())
        self.statements.append((query, params))
        return self.driver.respond(query, params, self)


class _Session:
    def __init__(self, driver):
        self.driver = driver

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def begin_transaction(self):
        tx = _Tx(self.driver)
        self.driver.transactions.append(tx)
        return tx

    async def run(self, query, **params):
        query = " ".join(query.split())
        self.driver.autocommit.append((query, params))
        return self.driver.respond(query, params, None)


class _Driver:
    def __init__(self, respond=None):
        self.transactions: list[_Tx] = []
        self.autocommit: list[tuple[str, dict]] = []
        self._respond = respond

    def respond(self, query, params, tx):
        if self._respond is not None:
            answer = self._respond(query, params, tx)
            if answer is not None:
                return answer
        if "RETURN count(n) AS cnt" in query:
            return _Result(single=_PROVENANCE)
        return _Result()

    def session(self, **kwargs):
        return _Session(self)


@pytest.fixture(autouse=True)
def _global_catalog(monkeypatch):
    registry = SimpleNamespace(
        catalog_tenant_for_class=lambda name: "__global__", theme_for_class=lambda name: None
    )
    monkeypatch.setattr("scinr.newton.utils.theme_registry.get_theme_registry", lambda: registry)


@pytest.fixture(autouse=True)
def _store(monkeypatch):
    monkeypatch.setattr(
        extraction_mod, "get_config", lambda: SimpleNamespace(neo4j_database="neo4j")
    )
    monkeypatch.setattr(retry, "_delay_for", lambda *args: 0.0)
    set_graph_store(Neo4jGraphStore())
    try:
        yield
    finally:
        reset_graph_store()


def _use(monkeypatch, respond=None) -> _Driver:
    driver = _Driver(respond)
    monkeypatch.setattr(driver_mod, "get_async_driver", lambda: driver)
    return driver


# ── A model shaped like the sheet that deadlocked ─────────────────────────────


class _Organization(BaseModel):
    name: str = Field(json_schema_extra={"instance_key": True, "entity_label": "Organization"})
    country: str | None = None


class _Record(BaseModel):
    ma_number: str
    holder: _Organization
    supplier: _Organization


class _Composite(BaseModel):
    record: _Record


def _row(i: int, holder: str = "Stada", supplier_country: str = "IN") -> _Composite:
    return _Composite(
        record=_Record(
            ma_number=f"MA-{i}",
            holder=_Organization(name=holder, country="DE"),
            supplier=_Organization(name="Aurobindo", country=supplier_country),
        )
    )


async def _write(row: BaseModel, node: str = "acme::sheet.csv::1::t/row_1") -> None:
    await write_extraction_subgraph(
        node, row, "_Composite", [], "sheet.csv", "er-1", shared_transaction=True
    )


# ── One transaction per row ───────────────────────────────────────────────────


def test_the_neo4j_store_supports_the_shared_transaction():
    assert Neo4jExtractionOps.supports_shared_transaction is True


async def test_a_row_is_one_transaction_committed_at_the_end(monkeypatch):
    driver = _use(monkeypatch)

    await _write(_row(1))

    (tx,) = driver.transactions
    assert tx.outcome == "committed"
    assert any("CREATE (er:ExtractionResult" in q for q, _ in tx.statements)
    assert any("MERGE (child:ModelInstance" in q for q, _ in tx.statements)
    assert driver.autocommit == []  # nothing of the row outside its transaction


async def test_a_row_that_fails_midway_is_rolled_back(monkeypatch):
    def respond(query, params, tx):
        if "MERGE (child:ModelInstance" in query:
            raise RuntimeError("boom")

    driver = _use(monkeypatch, respond)

    with pytest.raises(RuntimeError, match="boom"):
        await _write(_row(1))

    (tx,) = driver.transactions
    assert tx.outcome == "rolled back"  # the ExtractionResult it had created goes with it
    assert any("CREATE (er:ExtractionResult" in q for q, _ in tx.statements)


def _deadlock() -> Exception:
    from neo4j.exceptions import TransientError

    return TransientError._hydrate_neo4j(
        code="Neo.TransientError.Transaction.DeadlockDetected", message="deadlock"
    )


async def test_a_deadlock_repeats_the_whole_row(monkeypatch):
    attempts = {"n": 0}

    def respond(query, params, tx):
        if "MERGE (child:ModelInstance" in query and params.get("child_uid"):
            if tx is not None and attempts["n"] == 0:
                attempts["n"] += 1
                raise _deadlock()

    driver = _use(monkeypatch, respond)

    await _write(_row(1))

    first, second = driver.transactions
    assert first.outcome == "rolled back" and second.outcome == "committed"
    # The repeat writes the row from the start, in a new transaction
    assert "RETURN count(n) AS cnt" in second.statements[0][0]
    assert any("CREATE (er:ExtractionResult" in q for q, _ in second.statements)


async def test_a_statement_is_not_retried_alone_inside_the_transaction(monkeypatch):
    """A retried statement (a LabeledEntity MERGE) is not repeated in a spoiled transaction:
    the error goes to the row, which is repeated whole."""
    calls = {"n": 0}

    def respond(query, params, tx):
        if "MERGE (le:LabeledEntity" in query:
            calls["n"] += 1
            if calls["n"] == 1:
                raise _deadlock()

    driver = _use(monkeypatch, respond)

    await _write(_row(1))

    first, second = driver.transactions
    assert sum("MERGE (le:LabeledEntity" in q for q, _ in first.statements) == 1
    assert first.outcome == "rolled back" and second.outcome == "committed"


async def test_a_persistent_deadlock_loses_the_row_after_the_retries(monkeypatch):
    monkeypatch.setattr(retry, "EXP_RETRIES", 1)
    monkeypatch.setattr(retry, "PLATEAU_RETRIES", 1)

    def respond(query, params, tx):
        if "MERGE (child:ModelInstance" in query:
            raise _deadlock()

    driver = _use(monkeypatch, respond)
    original = Neo4jExtractionOps.retry_shared_transaction

    async def two_retries(self, work):
        return await retry.with_neo4j_retry(work, exp_retries=1, plateau_retries=1)

    monkeypatch.setattr(Neo4jExtractionOps, "retry_shared_transaction", two_retries)
    try:
        with pytest.raises(TransientGraphError):
            await _write(_row(1))
    finally:
        monkeypatch.setattr(Neo4jExtractionOps, "retry_shared_transaction", original)

    assert [tx.outcome for tx in driver.transactions] == ["rolled back"] * 3


async def test_without_the_shared_transaction_the_writes_stay_autocommit(monkeypatch):
    driver = _use(monkeypatch)

    await write_extraction_subgraph("acme::doc::1::n", _row(1), "_Composite", [], "doc", "er-1")

    assert driver.transactions == []
    assert any("CREATE (er:ExtractionResult" in q for q, _ in driver.autocommit)
    # Document writes keep the Cypher they always had
    assert any("ON MATCH SET" in q for q, _ in driver.autocommit)
    assert not any("FOREACH" in q or "NOT EXISTS" in q for q, _ in driver.autocommit)


# ── No lock other rows queue on ───────────────────────────────────────────────


async def test_links_from_the_rows_own_nodes_are_created_without_merge(monkeypatch):
    """MERGE of a relationship locks both ends until commit, and every row links the same
    CatalogModel: from a node the row just created, a guarded CREATE does the same."""
    driver = _use(monkeypatch)

    await _write(_row(1))

    (tx,) = driver.transactions
    [catalog] = [q for q, _ in tx.statements if "USES_PRIMARY_MODEL" in q]
    assert "NOT EXISTS { (er)-[:USES_PRIMARY_MODEL]->(cm) }" in catalog
    assert "CREATE (er)-[:USES_PRIMARY_MODEL]->(cm)" in catalog
    assert "MERGE (er)-[" not in catalog
    # The record hangs from the ExtractionResult (keyless): its links to the shared
    # organisations are created, not merged
    keyed = [q for q, _ in tx.statements if "MERGE (child:ModelInstance" in q]
    assert keyed and all("CREATE (parent)-[" in q for q in keyed)


async def test_links_from_a_shared_node_keep_merge(monkeypatch):
    """The organisation is shared with other rows: its REFERENCES may already be there."""
    driver = _use(monkeypatch)

    await _write(_row(1))

    (tx,) = driver.transactions
    refs = [q for q, p in tx.statements if "REFERENCES" in q and p.get("field_name") == "name"]
    assert refs and all("MERGE (parent)-[:REFERENCES" in q for q in refs)


async def test_a_matched_node_is_only_set_when_something_changes(monkeypatch):
    driver = _use(monkeypatch)

    await _write(_row(1))

    (tx,) = driver.transactions
    merges = [q for q, _ in tx.statements if "MERGE (child:ModelInstance" in q]
    for q in merges:
        assert "ON MATCH" not in q
        assert "FOREACH (_ IN CASE WHEN" in q and "$job_id IN child.job_ids" in q
    labeled = [q for q, _ in tx.statements if "MERGE (le:LabeledEntity" in q]
    assert labeled and all("FOREACH (_ IN CASE WHEN" in q for q in labeled)
    props = [
        q
        for q, _ in tx.statements
        if q.startswith("MATCH (parent:ModelInstance") and " SET parent.`" in q
    ]
    assert props and all("WHERE NOT coalesce(parent.`" in q for q in props)


# ── Shared nodes written once, before the rows ────────────────────────────────


async def test_prewrite_writes_only_what_two_or_more_rows_share(monkeypatch):
    driver = _use(monkeypatch)
    rows = [
        ("acme::sheet.csv::1::t/row_1", _row(1, holder="Stada")),
        ("acme::sheet.csv::1::t/row_2", _row(2, holder="Teva")),
    ]

    written = await prewrite_shared_nodes(rows)

    (tx,) = driver.transactions
    assert tx.outcome == "committed" and written == len(tx.statements)
    shells = [p for q, p in tx.statements if "MERGE (tgt:ModelInstance" in q]
    names = {p["name"] for p in shells}
    assert names == {"aurobindo"}  # the supplier both rows share; each holder is one row's
    # Its LabeledEntity, its link to it and its properties, written after the node
    queries = [q for q, _ in tx.statements]
    assert any("MERGE (le:LabeledEntity" in q for q in queries)
    assert any("MERGE (parent)-[:REFERENCES" in q for q in queries)
    assert any(" SET " in q and "parent.`country` = $country" in q for q in queries)
    # Nothing of a row's own nodes: no ExtractionResult, no keyless record
    assert not any("ExtractionResult" in q or "CREATE (child" in q for q in queries)
    assert all(p.get("job_id") in (None, "j1") for p in [s for _, s in tx.statements])


async def test_prewrite_leaves_a_write_only_one_row_makes_to_that_row(monkeypatch):
    """A row that fails must leave nothing of its own: its values stay in its transaction."""
    driver = _use(monkeypatch)
    rows = [
        ("acme::sheet.csv::1::t/row_1", _row(1, holder="Stada", supplier_country="IN")),
        ("acme::sheet.csv::1::t/row_2", _row(2, holder="Teva", supplier_country="PT")),
    ]

    await prewrite_shared_nodes(rows)

    (tx,) = driver.transactions
    shells = [p for q, p in tx.statements if "MERGE (tgt:ModelInstance" in q]
    assert {p["name"] for p in shells} == {"aurobindo"}  # the node both rows reach
    assert not any("parent.`country` = $country" in q for q, _ in tx.statements)


async def test_prewrite_does_nothing_on_a_store_that_does_not_prewrite(monkeypatch):
    """The SQL stores have the shared transaction but update a matched row anyway."""
    driver = _use(monkeypatch)
    monkeypatch.setattr(Neo4jExtractionOps, "prewrites_shared_nodes", False)
    rows = [("acme::s::1::t/row_1", _row(1)), ("acme::s::1::t/row_2", _row(2))]

    assert await prewrite_shared_nodes(rows) == 0
    assert driver.transactions == []


async def test_prewrite_does_nothing_without_shared_nodes(monkeypatch):
    driver = _use(monkeypatch)

    assert await prewrite_shared_nodes([("acme::s::1::t/row_1", _row(1))]) == 0
    assert driver.transactions == []


async def test_prewrite_does_nothing_on_a_store_without_the_mode(monkeypatch):
    opened = []

    class _Ops:
        def sink(self, **kwargs):
            opened.append(kwargs)
            raise AssertionError("no sink should be opened")

    set_graph_store(SimpleNamespace(extraction=_Ops()))
    rows = [("acme::s::1::t/row_1", _row(1)), ("acme::s::1::t/row_2", _row(2))]

    assert await prewrite_shared_nodes(rows) == 0
    assert opened == []


# ── The retry of a whole row ──────────────────────────────────────────────────


def test_only_translated_transient_errors_repeat_the_row():
    """The row is repeated by a caller that sees the store's translated exceptions."""
    assert retry._is_transient_error(TransientGraphError("deadlock")) is True
    assert retry._is_transient_error(RuntimeError("boom")) is False
    # An unreachable server would hold every row for the whole budget during an outage
    assert retry._is_transient_error(GraphConnectionError("unreachable")) is False
    assert retry._is_transient_error(GraphAuthenticationError("bad password")) is False
    # Its message still carries the driver's Neo.TransientError code, but a retry cannot help
    resource = GraphResourceError("{code: Neo.TransientError.General.MemoryPoolOutOfMemoryError}")
    assert retry._is_transient_error(resource) is False


async def test_an_outage_loses_the_row_without_retrying(monkeypatch):
    attempts = {"n": 0}

    async def once(*args, **kwargs):
        attempts["n"] += 1
        raise GraphConnectionError("unreachable")

    monkeypatch.setattr(graph_mapper, "_write_extraction_subgraph_once", once)

    with pytest.raises(GraphConnectionError):
        await _write(_row(1))
    assert attempts["n"] == 1


async def test_a_repeated_row_counts_its_losses_once(monkeypatch):
    attempts = {"n": 0}

    async def once(*args, **kwargs):
        attempts["n"] += 1
        record_loss("submodels_stringified")
        if attempts["n"] == 1:
            raise TransientGraphError("deadlock")

    monkeypatch.setattr(graph_mapper, "_write_extraction_subgraph_once", once)
    losses = LossCounter()

    with collecting(losses):
        await _write(_row(1))

    assert attempts["n"] == 2
    assert losses.get("submodels_stringified") == 1


async def test_a_lost_row_counts_no_losses(monkeypatch):
    async def once(*args, **kwargs):
        record_loss("submodels_stringified")
        raise RuntimeError("not transient")

    monkeypatch.setattr(graph_mapper, "_write_extraction_subgraph_once", once)
    losses = LossCounter()

    with collecting(losses), pytest.raises(RuntimeError):
        await _write(_row(1))

    assert not losses


async def test_the_retry_budget_gives_up_before_the_attempts_run_out(monkeypatch):
    attempts = {"n": 0}
    clock = {"t": 0.0}
    monkeypatch.setattr(retry.time, "monotonic", lambda: clock["t"])

    async def work():
        attempts["n"] += 1
        clock["t"] += 100.0  # each attempt takes 100 s
        raise TransientGraphError("deadlock")

    with pytest.raises(TransientGraphError):
        await retry.with_neo4j_retry(work, max_elapsed=250.0)

    assert attempts["n"] == 3  # 100 s, 200 s, then 300 s > 250 s: no fourth attempt
