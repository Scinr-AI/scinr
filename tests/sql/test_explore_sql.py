"""
tests/sql/test_explore_sql.py -- Memory summaries, explore methods and ``get_node_property_keys``
of ``SqlGraphNavigator`` over a small hand-built graph (expected values written by hand).

Graph (tenant ``t``): two classes of records (Drug x3 with one empty and one placeholder,
Company x1), one extracted record, links between them, a document with two versions, a folder
and a second document.
"""

from __future__ import annotations

import pytest

from scinr.newton.exceptions import NavigationError
from scinr.newton.navigation.sql.navigator import SqlGraphNavigator
from scinr.newton.sql import tables as T
from scinr.newton.sql.engine import get_sync_engine
from scinr.newton.sql.keys import encode_key

TENANT = "t"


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


def _doc(key, path, version, latest, job, load_date, folder=False):
    return T.documents.insert().values(
        _key=key,
        tenant_id=TENANT,
        path=path,
        version=version,
        name=path.rsplit("/", 1)[-1],
        latest=latest,
        is_folder=folder,
        job_id=job,
        created_by_user_id="u1",
        props={"load_date": load_date} if load_date else {},
    )


@pytest.fixture
async def nav(sql_backend):
    navigator = SqlGraphNavigator()
    await navigator.connect()
    with get_sync_engine().begin() as c:
        for stmt in (
            T.catalog_models.insert().values(
                _key=encode_key("CatalogModel", {"tenant_id": "__global__", "name": "Drug"}),
                tenant_id="__global__",
                name="Drug",
                props={"selectable": True},
            ),
            _mi("d1", "Drug", ["j1"], {"name": "Aspirin", "dose": "100 mg"}),
            _mi("d2", "Drug", ["j1"], {}),  # empty
            _mi("d3", "Drug", ["j2"], {"name": "Placebo"}),  # placeholder (not extracted)
            _mi("c1", "Company", ["j1"], {"name": "Bayer", "country": "DE"}),
            _mi("x1", "Drug", ["j1"], {"name": "Other"}, tenant="other"),
            _edge("MADE_BY", ("ModelInstance", "d1"), ("ModelInstance", "c1")),
            _edge("MADE_BY", ("ModelInstance", "d3"), ("ModelInstance", "c1")),
            _edge("RELATED", ("ModelInstance", "c1"), ("ModelInstance", "d2")),
            _doc("t|a.pdf|1", "a.pdf", 1, False, "j0", "2026-01-01T00:00:00"),
            _doc("t|a.pdf|2", "a.pdf", 2, True, "j1", "2026-02-01T00:00:00"),
            _doc("t|dir", "dir", 1, True, None, None, folder=True),
            _doc("t|b.pdf|1", "b.pdf", 1, True, "j2", "2026-03-01T00:00:00"),
            T.structure_nodes.insert().values(
                id="sn1", tenant_id=TENANT, role="Section", _document_key="t|a.pdf|2", props={}
            ),
            _edge("HAS_STRUCTURE", ("Document", "t|a.pdf|2"), ("StructureNode", "sn1")),
            T.extraction_results.insert().values(
                uid="er1", tenant_id=TENANT, job_id="j1", props={"text": "Aspirin 100 mg"}
            ),
            _edge("HAS_EXTRACTION", ("StructureNode", "sn1"), ("ExtractionResult", "er1")),
            _edge("EXTRACTED", ("ExtractionResult", "er1"), ("ModelInstance", "d1")),
        ):
            c.execute(stmt)
    try:
        yield navigator
    finally:
        await navigator.close()


KW = {"tenant_id": TENANT}
BOOK = {"ignore_keys": ["tenant_id", "job_ids", "created_by_user_ids"]}


async def test_summarize_model_classes(nav) -> None:
    rows = await nav.summarize_model_classes(**BOOK, **KW)
    got = [(r.model_class, r.records, r.empty, r.placeholders, r.selectable) for r in rows]
    assert got == [("Company", 1, 0, 0, None), ("Drug", 1, 1, 1, True)]


async def test_summarize_model_instance_links(nav) -> None:
    rows = await nav.summarize_model_instance_links(**BOOK, **KW)
    got = [
        (r.from_class, r.rel_type, r.to_class, r.links, r.to_empty, r.from_to_empty) for r in rows
    ]
    assert got == [
        ("Drug", "MADE_BY", "Company", 2, 0, 0),
        ("Company", "RELATED", "Drug", 1, 1, 1),
    ]


async def test_summarize_sources(nav) -> None:
    rows = await nav.summarize_sources(**BOOK, **KW)
    assert [r.path for r in rows] == ["b.pdf", "a.pdf"]  # newest first, the folder is absent
    a = rows[1]
    assert a.job_ids == ["j1", "j0"]
    assert [(c.model_class, c.job_ids, c.records) for c in a.contributions] == [
        ("Company", ["j1"], 1),
        ("Drug", ["j1"], 1),
    ]


async def test_get_model_instance_links(nav) -> None:
    rows = await nav.get_model_instance_links(["d1"], **KW)
    assert [(r.source.uid, r.rel_type, r.target.uid) for r in rows] == [("d1", "MADE_BY", "c1")]
    assert await nav.get_model_instance_links([], **KW) == []
    both = await nav.get_model_instance_links(["c1"], **KW)
    assert [(r.source.uid, r.target.uid) for r in both] == [
        ("c1", "d2"),
        ("d1", "c1"),
        ("d3", "c1"),
    ]
    assert len(await nav.get_model_instance_links(["c1"], limit=1, **KW)) == 1


async def test_extraction_links_and_keys(nav) -> None:
    rows = await nav.get_extraction_links(**KW)
    assert [
        (r.source.properties.get("uid") or r.source.uid, r.rel_type, r.target.uid) for r in rows
    ] == [("er1", "EXTRACTED", "d1")]
    assert "embedding" not in rows[0].source.properties
    assert len(await nav.get_extraction_links(field_contains=[("name", "Asp")], **KW)) == 1
    assert await nav.get_extraction_links(field_contains=[("name", "zzz")], **KW) == []
    assert await nav.get_extraction_links(document_paths=["b.pdf"], **KW) == []
    keys = await nav.list_extraction_field_keys(**KW)
    assert {"text", "name"} <= set(keys)
    with pytest.raises(NavigationError):
        await nav.get_extraction_links(document_paths=[], **KW)


async def test_get_model_instances_in_documents(nav) -> None:
    got = await nav.get_model_instances_in_documents("Drug", **KW)
    assert [r.uid for r in got] == ["d1"]
    only = await nav.get_model_instances_in_documents("Company", document_paths=["a.pdf"], **KW)
    assert [r.uid for r in only] == ["c1"]


async def test_search_model_instances(nav) -> None:
    hits = await nav.search_model_instances("aspir", **BOOK, **KW)
    assert [(h.instance.uid, h.field) for h in hits] == [("d1", "name")]
    assert [
        (h.instance.uid, h.field) for h in await nav.search_model_instances("c1", **BOOK, **KW)
    ] == [("c1", "uid")]
    assert (
        await nav.search_model_instances(
            "aspir", ignore_keys=["name", "tenant_id", "job_ids", "created_by_user_ids"], **KW
        )
        == []
    )
    with pytest.raises(NavigationError):
        await nav.search_model_instances("", **KW)


async def test_list_model_instance_field_keys(nav) -> None:
    assert await nav.list_model_instance_field_keys("Drug", **BOOK, **KW) == ["dose", "name"]
    assert await nav.list_model_instance_field_keys(
        "Drug", ignore_keys=["dose", "tenant_id", "job_ids", "created_by_user_ids"], **KW
    ) == ["name"]
    assert await nav.list_model_instance_field_keys("Drug", sample_limit=0, **KW) == []


async def test_get_node_property_keys(nav) -> None:
    assert "name" in await nav.get_node_property_keys("ModelInstance", **KW)
    assert await nav.get_node_property_keys("Entity", **KW) == []
    assert "text" in await nav.get_node_property_keys("ExtractionResult", **KW)
    assert "path" in await nav.get_node_property_keys("Document", **KW)
    with pytest.raises(NavigationError):
        await nav.get_node_property_keys("Nope", **KW)


@pytest.fixture
async def tree(sql_backend):
    """``top`` (folder) -> ``sub`` (folder) -> ``f1.pdf`` / ``f2.pdf``, ``top`` -> ``f3.pdf``.

    ``f1`` and ``f2`` share the record ``r1``; ``f2`` also has ``r2``; ``f3`` has ``r3`` (another
    class). ``f2`` has an old version (``latest`` false) with ``r4``, which is never counted.
    """
    navigator = SqlGraphNavigator()
    await navigator.connect()

    def compose(parent, child):
        return _edge("IS_COMPOSED_OF", ("Document", parent), ("Document", child))

    def leaf(doc_key, sn, er, records):
        out = [
            T.structure_nodes.insert().values(
                id=sn, tenant_id=TENANT, role="Section", _document_key=doc_key, props={}
            ),
            _edge("HAS_STRUCTURE", ("Document", doc_key), ("StructureNode", sn)),
            T.extraction_results.insert().values(
                uid=er, tenant_id=TENANT, job_id="j1", model_class="Drug", props={}
            ),
            _edge("HAS_EXTRACTION", ("StructureNode", sn), ("ExtractionResult", er)),
        ]
        out += [
            _edge("HAS_RECORD", ("ExtractionResult", er), ("ModelInstance", r)) for r in records
        ]
        return out

    with get_sync_engine().begin() as c:
        for stmt in (
            _mi("r1", "Drug", ["j1"], {"name": "Aspirin"}),
            _mi("r2", "Drug", ["j1"], {"name": "Placebo"}),
            _mi("r3", "Company", ["j1"], {"name": "Bayer"}),
            _mi("r4", "Company", ["j1"], {"name": "Old"}),
            _doc("t|top|1", "top", 1, True, None, None, folder=True),
            _doc("t|sub|1", "sub", 1, True, None, None, folder=True),
            _doc("t|f1.pdf|1", "f1.pdf", 1, True, "j1", None),
            _doc("t|f2.pdf|1", "f2.pdf", 1, False, "j1", None),
            _doc("t|f2.pdf|2", "f2.pdf", 2, True, "j1", None),
            _doc("t|f3.pdf|1", "f3.pdf", 1, True, "j1", None),
            compose("t|top|1", "t|sub|1"),
            compose("t|top|1", "t|f3.pdf|1"),
            compose("t|sub|1", "t|f1.pdf|1"),
            compose("t|sub|1", "t|f2.pdf|1"),
            compose("t|sub|1", "t|f2.pdf|2"),
            *leaf("t|f1.pdf|1", "s1", "e1", ["r1"]),
            *leaf("t|f2.pdf|1", "s2o", "e2o", ["r4"]),
            *leaf("t|f2.pdf|2", "s2", "e2", ["r1", "r2"]),
            *leaf("t|f3.pdf|1", "s3", "e3", ["r3"]),
        ):
            c.execute(stmt)
    try:
        yield navigator
    finally:
        await navigator.close()


async def _in_use(nav, document, **kw):
    rows = await nav.list_model_classes_in_use(document=document, tenant_id=TENANT, **kw)
    return {r.model_class: (r.model_instances, r.extraction_results) for r in rows}


async def test_in_use_include_descendants(tree) -> None:
    # Default: a folder has no structure of its own.
    assert await _in_use(tree, "top") == {}
    assert await _in_use(tree, "top", include_descendants=False) == {}
    # r1 is shared by f1 and f2 and counted once; the old version of f2 (r4) is left out.
    assert await _in_use(tree, "top", include_descendants=True) == {
        "Drug": (2, 3),
        "Company": (1, 0),
    }
    assert await _in_use(tree, "sub", include_descendants=True) == {"Drug": (2, 2)}
    # A leaf behaves as before.
    leaf = await _in_use(tree, "f1.pdf")
    assert leaf == {"Drug": (1, 1)}
    assert await _in_use(tree, "f1.pdf", include_descendants=True) == leaf


async def test_explore_include_descendants(tree) -> None:
    async def uids(**kw):
        got = await tree.get_model_instances_in_documents(
            "Drug", document_paths=["top"], tenant_id=TENANT, **kw
        )
        return [r.uid for r in got]

    assert await uids() == []
    assert await uids(include_descendants=True) == ["r1", "r2"]

    links = await tree.get_extraction_links(
        document_paths=["sub"], include_descendants=True, tenant_id=TENANT
    )
    assert sorted((r.source.properties["uid"], r.target.uid) for r in links) == [
        ("e1", "r1"),
        ("e2", "r1"),
        ("e2", "r2"),
    ]
    assert await tree.get_extraction_links(document_paths=["sub"], tenant_id=TENANT) == []
    assert await tree.list_extraction_field_keys(document_paths=["top"], tenant_id=TENANT) == []
    keys = await tree.list_extraction_field_keys(
        document_paths=["top"], include_descendants=True, tenant_id=TENANT
    )
    assert "name" in keys

    # A leaf path gives the same with or without the option.
    plain = await tree.get_extraction_links(document_paths=["f3.pdf"], tenant_id=TENANT)
    same = await tree.get_extraction_links(
        document_paths=["f3.pdf"], include_descendants=True, tenant_id=TENANT
    )
    assert (
        [(r.source.properties["uid"], r.target.uid) for r in same]
        == [("e3", "r3")]
        == [(r.source.properties["uid"], r.target.uid) for r in plain]
    )
