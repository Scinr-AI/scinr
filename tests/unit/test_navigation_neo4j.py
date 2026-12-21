"""
Unit tests for the Neo4j navigation backend — query construction & row mapping
against a fake async driver (no real Neo4j).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from _navigation_fakes import FakeAsyncDriver, make_fake_llm  # noqa: E402

from scinr.newton.config import configure  # noqa: E402
from scinr.newton.exceptions import NavigationError  # noqa: E402
from scinr.newton.navigation.filters import Gte, In  # noqa: E402
from scinr.newton.navigation.neo4j.navigator import Neo4jGraphNavigator  # noqa: E402

_NEO = {"neo4j_user": "neo4j", "neo4j_password": "pw", "llm": make_fake_llm()}


def _mk(responder) -> tuple[Neo4jGraphNavigator, FakeAsyncDriver]:
    configure(**_NEO)
    drv = FakeAsyncDriver(responder)
    return Neo4jGraphNavigator(driver=drv), drv


def _resp(mapping):
    """Return rows for the first mapping key that is a substring of the query."""

    def responder(cypher: str, params: dict):
        for needle, rows in mapping.items():
            if needle in cypher:
                return rows(params) if callable(rows) else rows
        return []

    return responder


def _has_query(drv, needle: str) -> bool:
    return any(needle in q for q, _ in drv.last_queries)


def _query_with(drv, needle: str) -> tuple[str, dict]:
    for q, p in drv.last_queries:
        if needle in q:
            return q, p
    raise AssertionError(f"no query contained {needle!r}")


async def test_ping_ok() -> None:
    nav, _ = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    assert await nav.ping() is True


async def test_list_root_documents_query_and_mapping() -> None:
    doc = {"path": "p", "name": "n", "version": 2, "latest": True, "is_folder": False}
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}], "NOT ( ()-[:IS_COMPOSED_OF]->(d) )": [{"d": doc}]}))
    out = await nav.list_root_documents()
    assert [d.path for d in out] == ["p"]
    q = drv.last_queries[-1][0]
    assert "d.latest = true" in q  # latest_only default
    assert "is_folder" not in q  # no only_* filter


async def test_list_root_documents_only_folders_and_leaves_conflict() -> None:
    nav, _ = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    with pytest.raises(NavigationError):
        await nav.list_root_documents(only_folders=True, only_leaves=True)


async def test_get_one_document_uses_composite_key() -> None:
    doc = {"path": "p", "name": "n", "version": 5, "latest": False, "is_folder": False}
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}], "{path: $path, version: $version}": [{"d": doc}]}))
    out = await nav.get_one_document("p", 5)
    assert out is not None and out.version == 5
    _, params = drv.last_queries[-1]
    assert params == {"path": "p", "version": 5}


async def test_get_documents_dynamic_where_only_supplied_filters() -> None:
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}], "MATCH (d:Document)": []}))
    await nav.get_documents(name_contains="foo", where={"version": Gte(value=3)})
    q, params = drv.last_queries[-1]
    assert "toLower(d.name) CONTAINS toLower($name_contains)" in q
    assert "d.`version` >= $w_version" in q
    assert "d.path = $path" not in q  # path not supplied → not in query
    assert params["name_contains"] == "foo"
    assert params["w_version"] == 3


async def test_get_child_documents_depth_interpolated() -> None:
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}], "IS_COMPOSED_OF*1..": []}))
    await nav.get_child_documents("root", depth=3)
    q = drv.last_queries[-1][0]
    assert "IS_COMPOSED_OF*1..3]->(c:Document)" in q
    assert "{path: $path, latest: true}" in q  # version omitted -> latest


async def test_get_child_documents_version_pins_match() -> None:
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}], "IS_COMPOSED_OF*1..": []}))
    await nav.get_child_documents("root", version=4)
    q, params = drv.last_queries[-1]
    assert "{path: $path, version: $version}" in q
    assert params["version"] == 4


async def test_get_structure_nodes_where_and_title_filter() -> None:
    node = {"id": "i", "node_id": "n", "role": "table", "_labels": ["StructureNode", "Table"]}
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}], "HAS_STRUCTURE|HAS_CHILD": [
        {"n": node, "dp": "d", "dv": 1}
    ]}))
    out = await nav.get_structure_nodes(
        "d", roles=["table"], title_contains="cap", where={"appearance_order": Gte(value=2)}
    )
    assert out[0].types == ["StructureNode", "Table"]
    assert out[0].document_path == "d"
    q = drv.last_queries[-1][0]
    assert "n.role IN $roles" in q
    assert "toLower(n.title) CONTAINS toLower($title_contains)" in q
    assert "n.`appearance_order` >= $w_appearance_order" in q


async def test_get_structure_nodes_by_ids_one_query_in_request_order() -> None:
    def node(i: str) -> dict:
        return {"id": i, "node_id": i, "role": "table", "source_page_ids": [f"p-{i}"]}

    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}], "n.id IN $ids": [
        {"n": node("b")}, {"n": node("a")}
    ]}))
    out = await nav.get_structure_nodes_by_ids(
        ["a", "missing", "b", "a"], tenant_id="acme", job_id="j1"
    )
    assert [(n.id, n.source_page_ids) for n in out] == [("a", ["p-a"]), ("b", ["p-b"])]
    q, params = _query_with(drv, "n.id IN $ids")
    assert q.startswith("MATCH (n:StructureNode) WHERE n.id IN $ids AND ")
    assert "$scope_tenant" in q and "$scope_job_ids" in q
    assert params["ids"] == ["a", "missing", "b"]
    assert params["scope_tenant"] == "acme"


async def test_get_structure_nodes_by_ids_empty_list_does_not_query() -> None:
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    assert await nav.get_structure_nodes_by_ids([], tenant_id="acme") == []
    assert not _has_query(drv, "StructureNode")


async def test_get_model_instances_by_class_where_verbatim_and_order() -> None:
    mi = {"uid": "u1", "model_class": "ProcedureTypeModel", "procedure_type": "ib"}
    nav, drv = _mk(_resp({
        "RETURN 1 AS ok": [{"ok": 1}],
        "MATCH (:CatalogModel {name: $mc})": [{"n": 1}],
        "MATCH (mi:ModelInstance {model_class: $model_class})": [{"mi": mi}],
    }))
    out = await nav.get_model_instances_by_class(
        "ProcedureTypeModel", where={"procedure_type": In(values=["ia", "ib"])}, order_by="procedure_type"
    )
    assert out[0].properties == {"procedure_type": "ib"}
    q, params = _query_with(drv, "MATCH (mi:ModelInstance {model_class: $model_class})")
    assert "mi.`procedure_type` IN $w_procedure_type" in q
    assert "ORDER BY mi.`procedure_type`" in q
    assert params["w_procedure_type"] == ["ia", "ib"]  # values passed through verbatim


async def test_is_shell_flag_computed() -> None:
    shell = {"uid": "u", "model_class": "M", "k1": "x"}  # 2 real props (+k1) -> <= 1 key + 2
    nav, _ = _mk(_resp({
        "RETURN 1 AS ok": [{"ok": 1}],
        "MATCH (cm:CatalogModel {name: $mc})": [{"n": 1}],
        "MATCH (mi:ModelInstance {uid: $uid}) RETURN mi": [{"mi": shell}],
    }))
    out = await nav.get_model_instance("u")
    assert out is not None and out.is_shell is True


async def test_incoming_outgoing_no_has_filter() -> None:
    other = {"uid": "o", "model_class": "M"}
    nav, drv = _mk(_resp({
        "RETURN 1 AS ok": [{"ok": 1}],
        "-[r*1..": [{"mi": other, "via_rel": "QA_MENTIONS_PROCEDURE_TYPE", "direction": "out"}],
    }))
    out = await nav.get_outgoing_model_instances("u", depth=2)
    assert out[0].via_rel == "QA_MENTIONS_PROCEDURE_TYPE"
    assert out[0].direction == "out"
    q = drv.last_queries[-1][0]
    assert "STARTS WITH 'HAS_'" not in q  # unfiltered


async def test_get_triples_optional_predicate() -> None:
    nav, drv = _mk(_resp({
        "RETURN 1 AS ok": [{"ok": 1}],
        "model_class: 'Triple'": [
            {"subject": "A", "predicate": "COVERS", "predicate_raw": "covers", "object": "B"},
            {"subject": "C", "predicate": None, "predicate_raw": None, "object": None},
        ],
    }))
    out = await nav.get_triples("nid")
    assert out[0].predicate == "COVERS"
    assert out[1].predicate is None and out[1].object is None
    assert "OPTIONAL MATCH (s)-[p]->(o:Entity)" in drv.last_queries[-1][0]


async def test_nodes_referencing_entity_navigates_via_model_instance() -> None:
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}], "REFERENCES]-(mi:ModelInstance)": []}))
    await nav.get_nodes_referencing_entity("le-uid")
    q = drv.last_queries[-1][0]
    assert "<-[:REFERENCES]-(mi:ModelInstance)" in q
    assert "(sn:StructureNode)-[:HAS_EXTRACTION]->(er)" in q


async def test_execute_raw_rejects_write() -> None:
    nav, _ = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    with pytest.raises(NavigationError):
        await nav.execute_raw("MATCH (n) SET n.x = 1")


async def test_execute_raw_dialect_mismatch() -> None:
    nav, _ = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    with pytest.raises(NavigationError):
        await nav.execute_raw("RETURN 1", dialect="gremlin")


async def test_execute_raw_passes_through_read() -> None:
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}], "RETURN 42 AS a": [{"a": 42}]}))
    rows = await nav.execute_raw("RETURN 42 AS a")
    assert rows == [{"a": 42}]


async def test_execute_raw_max_rows_returns_one_more_than_the_cap() -> None:
    rows = [{"n": i} for i in range(5)]
    nav, _ = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}], "UNWIND": rows}))
    assert len(await nav.execute_raw("UNWIND range(0, 4) AS n RETURN n", max_rows=2)) == 3
    assert len(await nav.execute_raw("UNWIND range(0, 4) AS n RETURN n")) == 5
    assert await nav.execute_raw_one("UNWIND range(0, 4) AS n RETURN n", max_rows=2) == {"n": 0}


@pytest.mark.parametrize("kwargs", [{"timeout_seconds": 0}, {"max_rows": -1}])
async def test_execute_raw_rejects_invalid_limits(kwargs) -> None:
    nav, _ = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    with pytest.raises(NavigationError):
        await nav.execute_raw("RETURN 1", **kwargs)


def _neo4j_error(code: str, message: str):
    from neo4j.exceptions import Neo4jError

    return Neo4jError._hydrate_neo4j(code=code, message=message)


async def test_execute_raw_translates_the_timeout_and_keeps_the_code() -> None:
    from scinr.newton.exceptions import QueryTimeoutError

    def responder(cypher: str, params: dict):
        raise _neo4j_error(
            "Neo.ClientError.Transaction.TransactionTimedOutClientConfiguration", "timed out"
        )

    nav, _ = _mk(responder)
    with pytest.raises(QueryTimeoutError) as caught:
        await nav.execute_raw("MATCH (n) RETURN n", timeout_seconds=1)
    assert caught.value.code == "Neo.ClientError.Transaction.TransactionTimedOutClientConfiguration"


async def test_execute_raw_wraps_a_client_error_with_its_code() -> None:
    def responder(cypher: str, params: dict):
        raise _neo4j_error("Neo.ClientError.Statement.SyntaxError", "Invalid input")

    nav, _ = _mk(responder)
    with pytest.raises(NavigationError) as caught:
        await nav.execute_raw("MATC (n) RETURN n")
    assert caught.value.code == "Neo.ClientError.Statement.SyntaxError"


async def test_list_relationship_types_structural_only_query() -> None:
    nav, drv = _mk(_resp({
        "RETURN 1 AS ok": [{"ok": 1}],
        "collect(DISTINCT (labels(a)[0]": [{"types": ["HAS_CHILD", "QA_MENTIONS_PROCEDURE_TYPE"]}],
    }))
    out = await nav.list_relationship_types()
    assert out == ["HAS_CHILD", "QA_MENTIONS_PROCEDURE_TYPE"]
    assert "NOT all(p IN pairs WHERE p = 'Entity->Entity')" in drv.last_queries[-1][0]


async def test_close_never_closes_a_driver_it_did_not_create() -> None:
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    await nav.close()
    assert drv.closed is False  # external driver — caller owns its lifecycle


# -- G. Catalogue in use by a scope -----------------------------------------

_CAT_ACME = "coalesce(cm.tenant_id, '__global__') IN $scope_catalog_tenants AND "
_MI_ACME = "EXISTS { MATCH (mi:ModelInstance {model_class: cm.name}) WHERE mi.tenant_id = $scope_tenant }"
_ER_ACME = "EXISTS { MATCH (er:ExtractionResult {model_class: cm.name}) WHERE er.tenant_id = $scope_tenant }"
_MD_MATCHED_ACME = "EXISTS { MATCH (md:ModelDecision)-[:MATCHED_MODEL]->(cm) WHERE md.tenant_id = $scope_tenant }"
_MD_COMPLEMENTARY_ACME = (
    "EXISTS { MATCH (md:ModelDecision)-[:HAS_COMPLEMENTARY_MATCH]->(:ComplementaryMatch)"
    "-[:REFERS_TO_MODEL]->(cm) WHERE md.tenant_id = $scope_tenant }"
)
_ACTIVE = "coalesce({a}.active, true)"
_CATALOG_ALL_FIELDS = (
    f"MATCH (cm:CatalogModel) WHERE {_ACTIVE.format(a='cm')} "
    f"OPTIONAL MATCH (cm)-[hf:HAS_FIELD]->(f:ModelField) WHERE {_ACTIVE.format(a='f')} "
    f"OPTIONAL MATCH (cm)-[:BELONGS_TO_THEME]->(t:Theme) WHERE {_ACTIVE.format(a='t')} "
    "RETURN cm, "
    "collect(DISTINCT {name: f.name, type: f.type, entity_label: f.entity_label, "
    "is_instance_key: f.is_instance_key, required: hf.required, description: hf.description, "
    "tenant_id: f.tenant_id, active: f.active}) AS fields, "
    "collect(DISTINCT t.name) AS themes "
    "ORDER BY cm.name, coalesce(cm.tenant_id, '__global__')"
)
_CATALOG_RELATIONS = (
    "MATCH (a)-[r]->(b) "
    "WHERE (a:CatalogModel OR a:EntityLabel) AND (b:CatalogModel OR b:EntityLabel) "
    "AND NOT type(r) IN ['HAS_FIELD', 'BELONGS_TO_THEME'] "
    "RETURN labels(a)[0] AS source_kind, coalesce(a.name, a.label) AS source, "
    "coalesce(a.tenant_id, '__global__') AS source_tenant, "
    "type(r) AS rel_type, properties(r) AS props, "
    "labels(b)[0] AS target_kind, coalesce(b.name, b.label) AS target, "
    "coalesce(b.tenant_id, '__global__') AS target_tenant"
)


async def test_list_model_classes_present_tenant_query() -> None:
    nav, drv = _mk(_resp({
        "RETURN 1 AS ok": [{"ok": 1}],
        "RETURN cm.name AS name": [{"name": "A"}, {"name": "Triple"}],
    }))
    out = await nav.list_model_classes_present(tenant_id="acme", presence="model_instances")
    assert out == ["A", "Triple"]
    q, p = _query_with(drv, "RETURN cm.name AS name ORDER BY name")
    # The OR sits inside the WHERE: a model present only through the
    # ExtractionResult branch is not dropped.
    assert f"MATCH (cm:CatalogModel) WHERE {_CAT_ACME}({_MI_ACME} OR {_ER_ACME}) RETURN" in q
    assert "ModelDecision" not in q
    assert p["scope_tenant"] == "acme"
    assert "model_classes" not in p


async def test_list_model_classes_present_include_public_and_provenance() -> None:
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    await nav.list_model_classes_present(
        tenant_id="acme", include_public=True, created_by_user_id="u1", job_id="j1"
    )
    q, p = _query_with(drv, "RETURN cm.name AS name")
    assert "mi.tenant_id IN $scope_tenants" in q and "er.tenant_id IN $scope_tenants" in q
    assert p["scope_tenants"] == ["acme", "__public__"]
    assert "coalesce(mi.created_by_user_ids, [])" in q
    assert "coalesce(mi.job_ids, [])" in q
    assert "er.created_by_user_id IN $scope_user_ids" in q
    assert "er.job_id IN $scope_job_ids" in q
    assert p["scope_user_ids"] == ["u1"] and p["scope_job_ids"] == ["j1"]


async def test_list_model_classes_present_model_classes_filter() -> None:
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    await nav.list_model_classes_present(
        model_classes=["A"], tenant_id="acme", presence="model_instances"
    )
    q, p = _query_with(drv, "RETURN cm.name AS name")
    assert f"WHERE {_CAT_ACME}cm.name IN $model_classes AND (EXISTS" in q
    assert p["model_classes"] == ["A"]


async def test_list_model_classes_present_empty_list_runs_no_query() -> None:
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    assert await nav.list_model_classes_present(model_classes=[], tenant_id="acme") == []
    assert not _has_query(drv, "CatalogModel")


async def test_list_model_classes_present_annotated_query() -> None:
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    await nav.list_model_classes_present(tenant_id="acme", presence="annotated")
    q, p = _query_with(drv, "RETURN cm.name AS name")
    assert (
        f"MATCH (cm:CatalogModel) WHERE {_CAT_ACME}({_MD_MATCHED_ACME} OR {_MD_COMPLEMENTARY_ACME}) RETURN"
        in q
    )
    assert "ModelInstance" not in q and "ExtractionResult" not in q
    assert p["scope_tenant"] == "acme"


async def test_list_model_classes_present_defaults_to_both() -> None:
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    await nav.list_model_classes_present(tenant_id="acme")
    default_q, _ = _query_with(drv, "RETURN cm.name AS name")
    assert (
        f"WHERE {_CAT_ACME}(({_MI_ACME} OR {_ER_ACME}) OR ({_MD_MATCHED_ACME} OR {_MD_COMPLEMENTARY_ACME})) RETURN"
        in default_q
    )
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    await nav.list_model_classes_present(tenant_id="acme", presence="both")
    assert _query_with(drv, "RETURN cm.name AS name")[0] == default_q


async def test_list_model_classes_present_annotated_scope_predicates() -> None:
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    await nav.list_model_classes_present(
        tenant_id="acme", include_public=True, created_by_user_id="u1", job_id="j1",
        presence="annotated",
    )
    q, p = _query_with(drv, "RETURN cm.name AS name")
    assert q.count("md.tenant_id IN $scope_tenants") == 2
    assert q.count("md.created_by_user_id IN $scope_user_ids") == 2
    assert q.count("md.job_id IN $scope_job_ids") == 2
    assert p["scope_tenants"] == ["acme", "__public__"]
    assert p["scope_user_ids"] == ["u1"] and p["scope_job_ids"] == ["j1"]


async def test_list_model_classes_present_annotated_unscoped() -> None:
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    await nav.list_model_classes_present(presence="annotated")
    q, _ = _query_with(drv, "RETURN cm.name AS name")
    assert "EXISTS { MATCH (md:ModelDecision)-[:MATCHED_MODEL]->(cm) }" in q
    assert "-[:REFERS_TO_MODEL]->(cm) }" in q
    assert "WHERE" in q and " WHERE md." not in q


@pytest.mark.parametrize("model_classes", [None, []])
async def test_list_model_classes_present_unknown_presence(model_classes) -> None:
    nav, _ = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    with pytest.raises(NavigationError, match="unknown presence"):
        await nav.list_model_classes_present(model_classes=model_classes, presence="otro")


def _in_use_responder(**overrides):
    mapping = {
        "RETURN 1 AS ok": [{"ok": 1}],
        "MATCH (el:EntityLabel)": [{"label": "Manufacturer"}, {"label": None}],
        "MATCH (a)-[r]->(b)": [
            {"source_kind": "CatalogModel", "source": "A", "source_tenant": "__global__", "target_tenant": "__global__", "rel_type": "AGGREGATES",
             "props": {}, "target_kind": "CatalogModel", "target": "B"},
            {"source_kind": "CatalogModel", "source": "A", "source_tenant": "__global__", "target_tenant": "__global__", "rel_type": "AGGREGATES",
             "props": {}, "target_kind": "CatalogModel", "target": "Absent"},
            {"source_kind": "CatalogModel", "source": "A", "source_tenant": "__global__", "target_tenant": "__global__", "rel_type": "SPECIFIED_IN",
             "props": {"via_field": "x"}, "target_kind": "EntityLabel", "target": "AbsentLabel"},
            {"source_kind": "EntityLabel", "source": "Manufacturer", "source_tenant": "__global__", "target_tenant": "__global__", "rel_type": "MAKES",
             "props": {}, "target_kind": "CatalogModel", "target": "B"},
        ],
        "MATCH (cm:CatalogModel)": [
            {"cm": {"name": "A", "tenant_id": "__global__"}, "fields": [], "themes": []},
            {"cm": {"name": "B", "tenant_id": "__global__"}, "fields": [], "themes": []},
        ],
    }
    mapping.update(overrides)
    return _resp(mapping)


async def test_get_catalog_graph_in_use_filters_relationships() -> None:
    nav, drv = _mk(_in_use_responder())
    g = await nav.get_catalog_graph_in_use(tenant_id="acme", presence="model_instances")
    assert [m.name for m in g.models] == ["A", "B"]
    assert g.entity_labels == ["Manufacturer"]
    assert [(r.source, r.target) for r in g.relationships] == [("A", "B"), ("Manufacturer", "B")]
    assert g.raw == {"models": 2, "relationships": 2, "presence": "model_instances"}
    q, p = _query_with(drv, "MATCH (cm:CatalogModel)")
    assert f"MATCH (cm:CatalogModel) WHERE {_CAT_ACME}({_MI_ACME} OR {_ER_ACME}) OPTIONAL MATCH" in q
    assert "HAS_FIELD" in q and p["scope_tenant"] == "acme"
    q, p = _query_with(drv, "MATCH (el:EntityLabel)")
    assert (
        "EXISTS { MATCH (le:LabeledEntity {label: el.label}) WHERE le.tenant_id = $scope_tenant }"
        in q
    )
    assert p["scope_tenant"] == "acme"


async def test_get_catalog_graph_in_use_without_fields_or_relationships() -> None:
    nav, drv = _mk(_in_use_responder())
    g = await nav.get_catalog_graph_in_use(
        tenant_id="acme", include_fields=False, include_relationships=False
    )
    assert g.relationships == []
    q, _ = _query_with(drv, "MATCH (cm:CatalogModel)")
    assert "HAS_FIELD" not in q
    assert not _has_query(drv, "MATCH (a)-[r]->(b)")


async def test_get_catalog_graph_in_use_annotated() -> None:
    nav, drv = _mk(_in_use_responder())
    g = await nav.get_catalog_graph_in_use(tenant_id="acme", presence="annotated")
    assert g.raw["presence"] == "annotated"
    q, _ = _query_with(drv, "MATCH (cm:CatalogModel)")
    assert f"WHERE {_CAT_ACME}({_MD_MATCHED_ACME} OR {_MD_COMPLEMENTARY_ACME}) OPTIONAL MATCH" in q
    assert "ModelInstance" not in q
    # Labels do not depend on presence: still LabeledEntity in the scope.
    q, _ = _query_with(drv, "MATCH (el:EntityLabel)")
    assert (
        "EXISTS { MATCH (le:LabeledEntity {label: el.label}) WHERE le.tenant_id = $scope_tenant }"
        in q
    )
    assert "ModelDecision" not in q


async def test_get_catalog_graph_in_use_defaults_to_both() -> None:
    nav, drv = _mk(_in_use_responder())
    g = await nav.get_catalog_graph_in_use(tenant_id="acme")
    assert g.raw["presence"] == "both"
    q, _ = _query_with(drv, "MATCH (cm:CatalogModel)")
    assert _MI_ACME in q and _ER_ACME in q
    assert _MD_MATCHED_ACME in q and _MD_COMPLEMENTARY_ACME in q


async def test_get_catalog_graph_in_use_unknown_presence() -> None:
    nav, _ = _mk(_in_use_responder())
    with pytest.raises(NavigationError, match="unknown presence"):
        await nav.get_catalog_graph_in_use(presence="otro")


async def test_scoped_navigator_passes_presence_through() -> None:
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    await nav.scoped(tenant_id="acme").list_model_classes_present(presence="annotated")
    q, p = _query_with(drv, "RETURN cm.name AS name")
    assert f"WHERE {_CAT_ACME}({_MD_MATCHED_ACME} OR {_MD_COMPLEMENTARY_ACME}) RETURN" in q
    assert p["scope_tenant"] == "acme"


async def test_catalog_queries_unchanged() -> None:
    nav, drv = _mk(_in_use_responder())
    await nav.list_catalog_models()
    await nav.get_catalog_graph()
    queries = [q for q, _ in drv.last_queries]
    assert (
        f"MATCH (cm:CatalogModel) WHERE {_ACTIVE.format(a='cm')} "
        "RETURN cm ORDER BY cm.name, coalesce(cm.tenant_id, '__global__')"
    ) in queries
    assert _CATALOG_ALL_FIELDS in queries
    assert "MATCH (el:EntityLabel) RETURN DISTINCT el.label AS label ORDER BY label" in queries
    assert _CATALOG_RELATIONS in queries


async def test_list_model_classes_in_use_counts_both_labels() -> None:
    nav, drv = _mk(_resp({
        "RETURN 1 AS ok": [{"ok": 1}],
        "UNION ALL": [
            {"model_class": "Triple", "model_instances": 0, "extraction_results": 7, "count": 7},
            {"model_class": "A", "model_instances": 3, "extraction_results": 2, "count": 5},
        ],
    }))
    out = await nav.list_model_classes_in_use(
        tenant_id="acme", created_by_user_id="u1", job_id="j1"
    )
    assert [(s.model_class, s.count, s.model_instances, s.extraction_results, s.kind) for s in out] == [
        ("Triple", 7, 0, 7, "in_use"),
        ("A", 5, 3, 2, "in_use"),
    ]
    q, p = _query_with(drv, "UNION ALL")
    mi_branch, er_branch = q.split("UNION ALL")
    assert "MATCH (mi:ModelInstance) WHERE mi.tenant_id = $scope_tenant" in mi_branch
    assert "coalesce(mi.created_by_user_ids, [])" in mi_branch
    assert "coalesce(mi.job_ids, [])" in mi_branch
    assert "MATCH (er:ExtractionResult) WHERE er.tenant_id = $scope_tenant" in er_branch
    assert "er.created_by_user_id IN $scope_user_ids" in er_branch
    assert "er.job_id IN $scope_job_ids" in er_branch
    assert "WHERE model_class IS NOT NULL" in q
    assert "ORDER BY count DESC, model_class" in q
    assert p["scope_tenant"] == "acme"


async def test_list_model_classes_in_use_by_document() -> None:
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    await nav.list_model_classes_in_use(document="p", tenant_id="acme")
    q, p = _query_with(drv, "UNION ALL")
    mi_branch, er_branch = q.split("UNION ALL")
    assert "(:Document {path: $doc_path})" in mi_branch
    assert "EXISTS { MATCH (er)<-[:HAS_EXTRACTION]-(:StructureNode)" in er_branch
    assert "(:Document {path: $doc_path})" in er_branch
    assert p["doc_path"] == "p"


async def test_list_model_classes_in_use_include_descendants() -> None:
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    await nav.list_model_classes_in_use(document="p", include_descendants=True, tenant_id="acme")
    q, p = _query_with(drv, "UNION ALL")
    for branch in q.split("UNION ALL"):
        assert "(dd:Document)<-[:IS_COMPOSED_OF*0..]-(:Document {path: $doc_path})" in branch
        assert "dd.latest = true OR dd.path = $doc_path" in branch
    assert p["doc_path"] == "p"


async def test_list_model_classes_in_use_unscoped_has_no_where() -> None:
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    await nav.list_model_classes_in_use()
    q, _ = _query_with(drv, "UNION ALL")
    assert "MATCH (mi:ModelInstance) RETURN" in q
    assert "MATCH (er:ExtractionResult) RETURN" in q


def test_model_class_stat_without_breakdown_leaves_none() -> None:
    from scinr.newton.navigation.neo4j import _map

    s = _map.model_class_stat({"model_class": "A", "count": 2}, kind="matched")
    assert (s.count, s.model_instances, s.extraction_results) == (2, None, None)


# ── memory summaries, explore & label keys ───────────────────────────────────

_BOOK = ["tenant_id", "job_ids", "created_by_user_ids"]


def _mi(uid: str, model_class: str, **props):
    return {"uid": uid, "model_class": model_class, "tenant_id": "t", **props}


async def test_summarize_model_classes_reads_the_aggregate_rows() -> None:
    rows = [{"model_class": "Drug", "records": 2, "empty": 1, "placeholders": 1, "extracted": 3}]
    nav, drv = _mk(
        _resp(
            {
                "MATCH (mi:ModelInstance)": rows,
                "MATCH (cm:CatalogModel)": [{"name": "Drug", "selectable": True}],
            }
        )
    )
    out = await nav.summarize_model_classes(ignore_keys=_BOOK, limit=5, tenant_id="t")
    assert [
        (s.model_class, s.records, s.empty, s.placeholders, s.extracted, s.selectable, s.kind)
        for s in out
    ] == [("Drug", 2, 1, 1, 3, True, "model")]
    cypher, params = drv.last_queries[0]
    assert "mi.model_class IS NOT NULL" in cypher and params["scope_tenant"] == "t"
    assert "ORDER BY records DESC, model_class LIMIT 5" in cypher
    assert params["ignore"] == sorted({"uid", "model_class", "_labels", "_elementId", "_id", *_BOOK})


async def test_summarize_model_classes_with_entities_merges_and_limits_in_python() -> None:
    nav, drv = _mk(
        _resp(
            {
                "MATCH (mi:ModelInstance)": [
                    {"model_class": "Drug", "records": 2, "empty": 0, "placeholders": 0, "extracted": 2}
                ],
                "MATCH (le:LabeledEntity)": [{"label": "LotOrBatch", "records": 5}],
            }
        )
    )
    out = await nav.summarize_model_classes(include_entities=True, limit=1)
    assert [(s.model_class, s.kind, s.records, s.selectable) for s in out] == [
        ("LotOrBatch", "entity", 5, None)
    ]
    assert "LIMIT" not in drv.last_queries[0][0]


async def test_summarize_model_instance_links_reads_the_aggregate_rows() -> None:
    rows = [
        {"from_type": "Drug", "link": "MADE_BY", "to_type": "Co", "links": 2, "to_empty": 1, "from_to_empty": 1}
    ]
    nav, _ = _mk(_resp({"MATCH (a:ModelInstance)-[r]->(b:ModelInstance)": rows}))
    out = await nav.summarize_model_instance_links(ignore_keys=_BOOK)
    assert [(s.from_class, s.rel_type, s.to_class, s.links, s.to_empty, s.from_to_empty) for s in out] == [
        ("Drug", "MADE_BY", "Co", 2, 1, 1)
    ]
    assert (out[0].to_kind, out[0].field_name, out[0].shared) == ("model", None, None)


async def test_summarize_model_instance_links_with_entities() -> None:
    nav, drv = _mk(
        _resp(
            {
                "[r:REFERENCES]": [
                    {"from_type": "A", "field_name": "batch", "label": "Lot", "links": 3, "shared": 2},
                    {"from_type": "B", "field_name": "lot", "label": "Lot", "links": 1, "shared": 1},
                ],
                "MATCH (a:ModelInstance)-[r]->(b:ModelInstance)": [
                    {"from_type": "A", "link": "X", "to_type": "B", "links": 2, "to_empty": 0, "from_to_empty": 0}
                ],
            }
        )
    )
    out = await nav.summarize_model_instance_links(include_entities=True, limit=2, tenant_id="t")
    assert [(s.from_class, s.rel_type, s.to_class, s.to_kind, s.field_name, s.shared) for s in out] == [
        ("A", "REFERENCES", "Lot", "entity", "batch", 2),
        ("A", "X", "B", "model", None, None),
    ]
    assert (out[0].to_empty, out[0].from_to_empty) == (0, 0)
    assert all("LIMIT" not in q for q, _ in drv.last_queries)
    assert all(p.get("scope_tenant") == "t" for q, p in drv.last_queries if "scope_tenant" in q)


async def test_summarize_sources_groups_records_by_job() -> None:
    docs = [{"d": {"path": "a.pdf", "tenant_id": "t", "version": 2, "job_id": "j1", "load_date": "2026-02-01"}}]
    nav, drv = _mk(
        _resp(
            {
                "d.latest = true": docs,
                "d.path IN $paths": docs
                + [{"d": {"path": "a.pdf", "tenant_id": "t", "version": 1, "job_id": "j0", "load_date": "2026-01-01"}}],
                "MATCH (mi:ModelInstance)": [{"jobs": ["j1"], "model_class": "Drug", "records": 1}],
            }
        )
    )
    [source] = await nav.summarize_sources(ignore_keys=_BOOK + ["job_ids"], tenant_id="t")
    assert source.job_ids == ["j1", "j0"]
    assert [(c.model_class, c.job_ids, c.records) for c in source.contributions] == [("Drug", ["j1"], 1)]
    assert "RETURN mi," not in drv.last_queries[-1][0]


async def test_memory_fingerprint_aggregates_documents_and_records() -> None:
    nav, drv = _mk(
        _resp(
            {
                "MATCH (d:Document)": [
                    {
                        "documents": 2,
                        "versions": 3,
                        "last_load_date": "2026-02-01T00:00:00Z",
                        "frozen": 1,
                        "last_frozen_at": None,
                    }
                ],
                "MATCH (mi:ModelInstance)": [{"records": 8}],
            }
        )
    )
    fp = await nav.memory_fingerprint(tenant_id="t")
    assert (fp.documents, fp.versions, fp.frozen, fp.records) == (2, 3, 1, 8)
    assert (fp.last_load_date, fp.last_frozen_at) == ("2026-02-01T00:00:00Z", None)
    assert len(drv.last_queries) == 2 and all("RETURN d," not in q for q, _ in drv.last_queries)


async def test_get_model_instance_links_orders_and_limits() -> None:
    nav, drv = _mk(
        _resp({"RETURN DISTINCT a": [{"a": _mi("a", "Drug"), "rel_type": "R", "b": _mi("b", "Co")}]})
    )
    out = await nav.get_model_instance_links(["a", "a"], limit=5, tenant_id="t")
    assert [(link.source.uid, link.rel_type, link.target.uid) for link in out] == [("a", "R", "b")]
    cypher, params = drv.last_queries[0]
    assert "ORDER BY a.uid, type(r), b.uid LIMIT 5" in cypher and params["uids"] == ["a"]
    assert await nav.get_model_instance_links([]) == []
    with pytest.raises(NavigationError):
        await nav.get_model_instance_links("a")


async def test_get_extraction_links_filters_are_parameters() -> None:
    nav, drv = _mk(_resp({}))
    await nav.get_extraction_links(
        document_paths=["a.pdf"], field_contains=[("name", "x'; DROP")], tenant_id="t"
    )
    cypher, params = drv.last_queries[0]
    assert "d.path IN $document_paths" in cypher and "x'; DROP" not in cypher
    assert params["document_paths"] == ["a.pdf"] and params["fk0"] == "name" and params["fv0"] == "x'; DROP"
    assert "HAS_STRUCTURE|HAS_CHILD*1.." in cypher and "embedding: null" in cypher
    for bad in ({"document_paths": []}, {"field_contains": [("bad key", "v")]}):
        with pytest.raises(NavigationError):
            await nav.get_extraction_links(**bad)


async def test_get_model_instances_in_documents_and_field_keys_queries() -> None:
    nav, drv = _mk(_resp({}))
    await nav.get_model_instances_in_documents("Drug", document_paths=["a.pdf"], limit=2)
    cypher, params = drv.last_queries[0]
    assert params["model_class"] == "Drug" and "LIMIT 2" in cypher and "mi.model_class = $model_class" in cypher
    assert await nav.list_extraction_field_keys(document_paths=["a.pdf"]) == []
    assert "UNWIND keys(n)" in drv.last_queries[-1][0]


async def test_search_model_instances_matches_uid_first_then_fields() -> None:
    rows = [
        {"mi": _mi("b", "Drug", name="Aspirin"), "extracted": True},
        {"mi": _mi("aspirin", "Drug", name="x"), "extracted": True},
    ]
    nav, _ = _mk(_resp({"MATCH (mi:ModelInstance)": rows}))
    out = await nav.search_model_instances("aspirin", ignore_keys=_BOOK)
    assert [(m.instance.uid, m.field) for m in out] == [("aspirin", "uid"), ("b", "name")]
    with pytest.raises(NavigationError):
        await nav.search_model_instances("")


async def test_list_model_instance_field_keys_skips_blank_text() -> None:
    nav, drv = _mk(
        _resp({"MATCH (mi:ModelInstance)": [{"mi": _mi("a", "Drug", name="x", note="  ", dose=None)}]})
    )
    assert await nav.list_model_instance_field_keys("Drug", ignore_keys=_BOOK, sample_limit=7) == ["name"]
    assert "LIMIT 7" in drv.last_queries[0][0]
    with pytest.raises(NavigationError):
        await nav.list_model_instance_field_keys("Drug", sample_limit=-1)


async def test_get_node_property_keys_scopes_by_label_kind_and_rejects_unknown() -> None:
    nav, drv = _mk(_resp({"keys(n)": [{"ks": ["uid", "name"]}]}))
    assert await nav.get_node_property_keys("ModelInstance", tenant_id="t") == ["name", "uid"]
    cypher, params = drv.last_queries[0]
    assert "MATCH (n:`ModelInstance`)" in cypher and "ORDER BY n.`uid` LIMIT 1" in cypher
    assert params["scope_tenant"] == "t"
    await nav.get_node_property_keys("CatalogModel", tenant_id="t")
    assert "scope_tenant" not in drv.last_queries[-1][1]  # the catalogue is not scoped
    with pytest.raises(NavigationError):
        await nav.get_node_property_keys("Nope")


async def test_execute_cypher_names_itself_when_it_refuses_a_write() -> None:
    """The read-only refusal names the method that was called (it used to say execute_raw)."""
    nav, _ = _mk(_resp({}))
    with pytest.raises(NavigationError, match="^execute_cypher is read-only"):
        await nav.execute_cypher("MATCH (n) SET n.x = 1")
    with pytest.raises(NavigationError, match="^execute_raw is read-only"):
        await nav.execute_raw("MATCH (n) SET n.x = 1")


async def test_document_frozen_properties_are_mapped() -> None:
    base = {"name": "n", "version": 1, "latest": True, "is_folder": False}
    stub = {
        **base,
        "path": "stub",
        "frozen": True,
        "frozen_at": "2026-01-01T00:00:00+00:00",
        "frozen_cleanup_pending": True,
    }
    live = {**base, "path": "live"}  # never frozen: no property at all
    nav, _ = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}], "MATCH (d:Document)": [{"d": stub}, {"d": live}]}))
    frozen, never = await nav.get_documents()
    assert frozen.frozen is True and frozen.frozen_at == "2026-01-01T00:00:00+00:00"
    assert frozen.frozen_cleanup_pending is True
    assert never.frozen is False and never.frozen_at is None
    assert never.frozen_cleanup_pending is False


@pytest.mark.parametrize(
    ("method", "kwargs"),
    [("list_root_documents", {}), ("count_root_documents", {}), ("get_documents", {})],
)
async def test_frozen_filter_clause(method: str, kwargs: dict) -> None:
    nav, drv = _mk(_resp({"RETURN 1 AS ok": [{"ok": 1}]}))
    expected = {True: "d.frozen = true", False: "coalesce(d.frozen, false) = false"}
    for value, clause in expected.items():
        await getattr(nav, method)(frozen=value, **kwargs)
        assert clause in drv.last_queries[-1][0]
    await getattr(nav, method)(**kwargs)
    assert "frozen" not in drv.last_queries[-1][0]
