"""
tests/sql/test_explore_parity_sql.py -- The memory summaries of ``SqlGraphNavigator`` (aggregated in
the database) must equal the Python oracle (``class_summaries`` / ``link_summaries`` /
``build_sources`` of ``navigation/_records.py``) fed with the same records.

The oracle reads the records straight from the tables (no navigator internals besides ``_read`` and
``_node``), so these tests keep their meaning when the navigator stops loading nodes. ``extracted``
(not computed by the oracle) is derived from the same records. SQLite only (no container).
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import pytest
import sqlalchemy as sa

from scinr.newton.navigation._records import build_sources, class_summaries, link_summaries
from scinr.newton.navigation.sql.navigator import SqlGraphNavigator
from scinr.newton.sql import tables as T
from scinr.newton.sql.engine import get_sync_engine

TENANT = "t"
BOOKKEEPING = [
    "uid",
    "tenant_id",
    "job_id",
    "job_ids",
    "created_by_user_id",
    "created_by_user_ids",
    "model_class",
    "embedding",
]
IGNORES = [(), BOOKKEEPING]
LIMITS = [None, 2]
SCOPES = [
    {"tenant_id": TENANT},
    {"tenant_id": TENANT, "job_id": "j2"},
    {},  # every tenant
]


def _mi(uid, model_class, jobs, props=None, tenant=TENANT):
    return T.model_instances.insert().values(
        uid=uid,
        tenant_id=tenant,
        model_class=model_class,
        created_by_user_ids=["u1"],
        job_ids=jobs,
        props=props or {},
    )


def _edge(rel, src, dst, tenant=TENANT):
    return T.edges.insert().values(
        tenant_id=tenant,
        type=rel,
        src_label=src[0],
        src_key=src[1],
        dst_label=dst[0],
        dst_key=dst[1],
        _ident="",
        props={},
    )


def _mm(uid):
    return ("ModelInstance", uid)


@pytest.fixture
async def nav(sql_backend):
    navigator = SqlGraphNavigator()
    await navigator.connect()
    with get_sync_engine().begin() as c:
        for stmt in (
            _mi("e0", "Drug", ["j1"], {}),  # 0 fields (before bookkeeping)
            _mi("x1", "Drug", ["j1"], {"name": "Aspirin"}),  # 1 field, extracted -> real
            _mi("p1", "Company", ["j1", "j2"], {"name": "Bayer"}),  # 1 field, not extracted
            _mi("k1", "Batch", ["j2"], {"code": "B1", "line": "L1"}),  # 2-field key, real
            _mi("r1", "Report", ["j1", "j2", "j3"], {"title": "R", "year": 2026}),
            _mi("s1", "Dose", ["j2"], {"amount": "1 mg"}),  # nested submodel, placeholder
            _mi("s2", "Dose", ["j2"], {"amount": "2 mg", "unit": "mg"}),  # nested, real
            _mi("n1", "Dose", [], {"amount": None}),  # null field, no jobs
            _mi("o1", "Drug", ["j9"], {"name": "Other"}, tenant="other"),
            _mi("o2", "Company", ["j9"], {"name": "OtherCo", "country": "ES"}, tenant="other"),
            _edge("MADE_BY", _mm("x1"), _mm("p1")),  # to a placeholder
            _edge("MADE_BY", _mm("e0"), _mm("p1")),
            _edge("MADE_BY", _mm("x1"), _mm("e0")),  # to an empty record
            _edge("HAS_BATCH", _mm("r1"), _mm("k1")),
            _edge("HAS_DOSE", _mm("r1"), _mm("s1")),
            _edge("HAS_DOSE", _mm("r1"), _mm("s2")),
            _edge("HAS_DOSE", _mm("r1"), _mm("n1")),
            _edge("MADE_BY", _mm("o1"), _mm("o2"), tenant="other"),
            T.extraction_results.insert().values(uid="er1", tenant_id=TENANT, job_id="j1", props={}),
            T.extraction_results.insert().values(uid="er2", tenant_id=TENANT, job_id="j2", props={}),
            _edge("EXTRACTED", ("ExtractionResult", "er1"), _mm("x1")),
            _edge("EXTRACTED", ("ExtractionResult", "er2"), _mm("s2")),
            _edge("EXTRACTED", ("ExtractionResult", "er2"), _mm("r1")),
            T.documents.insert().values(
                _key="t|a.pdf|1",
                tenant_id=TENANT,
                path="a.pdf",
                version=1,
                name="a.pdf",
                latest=True,
                is_folder=False,
                job_id="j1",
                created_by_user_id="u1",
                props={"load_date": "2026-01-01T00:00:00"},
            ),
            T.documents.insert().values(
                _key="t|b.pdf|1",
                tenant_id=TENANT,
                path="b.pdf",
                version=1,
                name="b.pdf",
                latest=True,
                is_folder=False,
                job_id="j2",
                created_by_user_id="u1",
                props={"load_date": "2026-02-01T00:00:00"},
            ),
        ):
            c.execute(stmt)
    try:
        yield navigator
    finally:
        await navigator.close()


def _in_scope(node: dict[str, Any], scope: dict[str, Any]) -> bool:
    if "tenant_id" in scope and node.get("tenant_id") != scope["tenant_id"]:
        return False
    return not ("job_id" in scope and scope["job_id"] not in (node.get("job_ids") or []))


async def _oracle_inputs(nav: SqlGraphNavigator, scope: dict[str, Any]):
    """``(uid -> node)``, the extracted uids and the ``ModelInstance -> ModelInstance`` edges."""
    mi, e = T.model_instances, T.edges
    nodes = {
        row["uid"]: nav._node("model_instances", row)
        for row in await nav._read(sa.select(mi).where(mi.c.model_class.is_not(None)))
    }
    nodes = {uid: n for uid, n in nodes.items() if _in_scope(n, scope)}
    edges = await nav._read(sa.select(e).where(e.c.dst_label == "ModelInstance"))
    extracted = {r["dst_key"] for r in edges if r["src_label"] == "ExtractionResult"}
    links = [r for r in edges if r["src_label"] == "ModelInstance"]
    return nodes, extracted, links


def _dump(rows: list[Any]) -> list[dict[str, Any]]:
    return [r.model_dump(exclude={"raw"}) for r in rows]


@pytest.mark.parametrize("scope", SCOPES, ids=["tenant", "tenant+job", "all"])
@pytest.mark.parametrize("limit", LIMITS, ids=["nolimit", "limit2"])
@pytest.mark.parametrize("ignore", IGNORES, ids=["ignore-none", "ignore-bookkeeping"])
async def test_summarize_model_classes_matches_the_oracle(nav, ignore, limit, scope) -> None:
    nodes, extracted, _ = await _oracle_inputs(nav, scope)
    pairs = [(n, uid in extracted) for uid, n in nodes.items()]
    # ``extracted`` is not part of the oracle: count it from the same pairs, for every class.
    per_class = Counter(n["model_class"] for n, ext in pairs if ext)
    full = class_summaries(pairs, {}, ignore, None)
    expected = [s.model_copy(update={"extracted": per_class[s.model_class]}) for s in full]
    expected = expected[:limit] if limit is not None else expected

    got = await nav.summarize_model_classes(ignore_keys=ignore, limit=limit, **scope)

    assert _dump(got) == _dump(expected)
    assert all(s.kind == "model" for s in got)


@pytest.mark.parametrize("scope", SCOPES, ids=["tenant", "tenant+job", "all"])
@pytest.mark.parametrize("limit", LIMITS, ids=["nolimit", "limit2"])
@pytest.mark.parametrize("ignore", IGNORES, ids=["ignore-none", "ignore-bookkeeping"])
async def test_summarize_model_instance_links_matches_the_oracle(nav, ignore, limit, scope) -> None:
    nodes, extracted, edges = await _oracle_inputs(nav, scope)
    links = [
        (r["src_key"], nodes[r["src_key"]]["model_class"], r["type"], nodes[r["dst_key"]],
         r["dst_key"] in extracted)
        for r in edges
        if r["src_key"] in nodes and r["dst_key"] in nodes
    ]
    expected = link_summaries(links, ignore, limit)

    got = await nav.summarize_model_instance_links(ignore_keys=ignore, limit=limit, **scope)

    assert _dump(got) == _dump(expected)
    assert all((s.to_kind, s.field_name, s.shared) == ("model", None, None) for s in got)


@pytest.mark.parametrize("ignore", IGNORES, ids=["ignore-none", "ignore-bookkeeping"])
async def test_summarize_sources_matches_the_oracle(nav, ignore) -> None:
    scope = {"tenant_id": TENANT}
    nodes, extracted, _ = await _oracle_inputs(nav, scope)
    doc = T.documents
    latest = [
        nav._node("documents", r)
        for r in await nav._read(sa.select(doc).where(doc.c.latest == sa.true()))
    ]
    versions = {(d["tenant_id"], d["path"]): [d] for d in latest}
    pairs = [(n, uid in extracted) for uid, n in nodes.items()]
    expected = build_sources(latest, versions, pairs, ignore, None)

    got = await nav.summarize_sources(ignore_keys=ignore, **scope)

    assert _dump(got) == _dump(expected)
    assert any(c.job_ids == ["j1", "j2", "j3"] for s in got for c in s.contributions)


async def test_extracted_counts_every_extraction_result_target(nav) -> None:
    """``x1``, ``s2`` and ``r1`` hang from an ``ExtractionResult``; ``p1`` does not."""
    got = {
        s.model_class: s
        for s in await nav.summarize_model_classes(ignore_keys=BOOKKEEPING, tenant_id=TENANT)
    }
    assert (got["Drug"].extracted, got["Dose"].extracted, got["Report"].extracted) == (1, 1, 1)
    assert (got["Company"].extracted, got["Batch"].extracted) == (0, 0)
    # kinds with the bookkeeping ignored: Company p1 is a placeholder, Batch k1 (2 fields) is real
    assert (got["Company"].placeholders, got["Batch"].records) == (1, 1)


async def test_fingerprint_counts_documents_and_records(nav) -> None:
    fp = await nav.memory_fingerprint(tenant_id=TENANT)
    assert (fp.documents, fp.versions, fp.frozen, fp.records) == (2, 2, 0, 8)
    assert (fp.last_load_date or "").startswith("2026-02-01")
    assert fp.last_frozen_at is None


@pytest.fixture
def entities(nav) -> None:
    """Shared values: ``L1`` is referenced by ``Drug`` and ``Report``, ``L2`` only by ``Drug``."""

    def entity(uid, label, value):
        return T.labeled_entities.insert().values(
            uid=uid, tenant_id=TENANT, label=label, value=value, job_ids=["j1"], props={}
        )

    def ref(src, dst, field):
        return T.edges.insert().values(
            tenant_id=TENANT,
            type="REFERENCES",
            src_label="ModelInstance",
            src_key=src,
            dst_label="LabeledEntity",
            dst_key=dst,
            _ident="",
            props={"field_name": field},
        )

    with get_sync_engine().begin() as c:
        for stmt in (
            entity("le1", "LotOrBatch", "L1"),
            entity("le2", "LotOrBatch", "L2"),
            entity("le3", "Org", "O1"),
            ref("x1", "le1", "batch"),
            ref("x1", "le2", "batch"),
            ref("r1", "le1", "batch"),
            ref("p1", "le3", "org"),
        ):
            c.execute(stmt)


async def test_include_entities_adds_entity_rows_and_keeps_the_model_rows(nav, entities) -> None:
    kw = {"ignore_keys": BOOKKEEPING, "tenant_id": TENANT}
    plain_types = await nav.summarize_model_classes(**kw)
    plain_links = await nav.summarize_model_instance_links(**kw)

    types = await nav.summarize_model_classes(include_entities=True, **kw)
    links = await nav.summarize_model_instance_links(include_entities=True, **kw)

    assert [s for s in types if s.kind == "model"] == plain_types
    assert {
        s.model_class: (s.records, s.empty, s.placeholders, s.extracted, s.selectable)
        for s in types
        if s.kind == "entity"
    } == {"LotOrBatch": (2, 0, 0, 0, None), "Org": (1, 0, 0, 0, None)}
    assert [s for s in links if s.to_kind == "model"] == plain_links
    assert {
        (s.from_class, s.rel_type, s.to_class, s.field_name): (
            s.links,
            s.to_empty,
            s.from_to_empty,
            s.shared,
        )
        for s in links
        if s.to_kind == "entity"
    } == {
        ("Drug", "REFERENCES", "LotOrBatch", "batch"): (2, 0, 0, 1),
        ("Report", "REFERENCES", "LotOrBatch", "batch"): (1, 0, 0, 1),
        ("Company", "REFERENCES", "Org", "org"): (1, 0, 0, 0),
    }


def _compiled_postgres(monkeypatch, build) -> str:
    """The statement *build(navigator)* returns, rendered with the PostgreSQL dialect."""
    from sqlalchemy.dialects import postgresql

    from scinr.newton.navigation.scope import make_scope
    from scinr.newton.sql.dialect import PostgresDialect

    navigator = SqlGraphNavigator()
    navigator._dialect_obj = PostgresDialect()
    statement = build(navigator, make_scope("t", False, None, None))
    return str(
        statement.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True})
    )


def test_postgres_rendering_has_no_sqlite_functions(monkeypatch) -> None:
    def kinds(navigator, scope):
        k = navigator._node_kinds(scope, ["created_by_user_ids"], "k")
        return sa.select(k.c.model_class, sa.func.count().filter(k.c.kind == "real")).group_by(
            k.c.model_class
        )

    sql = _compiled_postgres(monkeypatch, kinds)
    assert "jsonb_each(" in sql and "jsonb_typeof(" in sql
    assert "FILTER (WHERE" in sql
    assert "json_each(" not in sql.replace("jsonb_each(", "")
    assert "json_extract" not in sql
