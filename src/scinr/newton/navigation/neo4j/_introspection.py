"""navigation/neo4j/_introspection.py — Group G: catalogue & schema introspection."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from scinr.newton.exceptions import NavigationError
from scinr.newton.navigation.models import (
    CatalogGraph,
    CatalogModelRef,
    CatalogPresence,
    CatalogRelation,
    DocumentRef,
    GraphSummary,
    ModelClassStat,
    RoleStat,
    ThemeRef,
)
from scinr.newton.navigation.neo4j import _map
from scinr.newton.navigation.neo4j._common import _Neo4jRuntime
from scinr.newton.navigation.scope import (
    Scope,
    ScopeKind,
    hide_shadowed_globals,
    make_scope,
    resolve_selector,
)

#: Labels that carry ``tenant_id`` (and how they store their provenance) — the
#: ones a scoped :meth:`get_graph_summary` counts.
_SCOPED_LABELS: tuple[tuple[str, str], ...] = (
    ("Document", "scalar"),
    ("StructureNode", "scalar"),
    ("InfoUnit", "scalar"),
    ("ModelDecision", "scalar"),
    ("ProposedModel", "scalar"),
    ("ProposedField", "scalar"),
    ("ExtractionResult", "scalar"),
    ("ModelInstance", "array"),
    ("LabeledEntity", "array"),
    ("Entity", "array"),
)
#: Catalogue labels: counted by the tenants of the scope plus the global catalogue.
_CATALOG_LABELS: tuple[str, ...] = ("CatalogModel", "ModelField", "EntityLabel", "Theme")


def _model_ids_of(models: Sequence[CatalogModelRef]) -> set[tuple[str, str]]:
    return {(m.tenant_id, m.name) for m in models}


class _IntrospectionMixin(_Neo4jRuntime):
    async def _catalog_model_refs(
        self,
        include_fields: bool,
        where: str = "",
        params: dict[str, Any] | None = None,
        *,
        sc: Scope,
        include_inactive: bool = True,
    ) -> list[CatalogModelRef]:
        """``:CatalogModel`` nodes (optionally filtered by *where* on ``cm``).

        Within a tenant filter, a tenant's model hides the global one with the same name (after
        the ``active`` filter).
        """
        params = dict(params or {})
        clauses: list[str] = []
        self._catalog_where("cm", clauses, params, sc, include_inactive=include_inactive)
        clauses.extend([where] if where else [])
        match = "MATCH (cm:CatalogModel) " + (f"WHERE {' AND '.join(clauses)} " if clauses else "")
        if include_fields:
            field_clauses: list[str] = []
            self._catalog_where("f", field_clauses, params, sc, include_inactive=include_inactive)
            theme_clauses: list[str] = []
            self._catalog_where("t", theme_clauses, params, sc, include_inactive=include_inactive)
            field_where = f" WHERE {' AND '.join(field_clauses)}" if field_clauses else ""
            theme_where = f" WHERE {' AND '.join(theme_clauses)}" if theme_clauses else ""
            rows = await self._read(
                match + f"OPTIONAL MATCH (cm)-[hf:HAS_FIELD]->(f:ModelField){field_where} "
                f"OPTIONAL MATCH (cm)-[:BELONGS_TO_THEME]->(t:Theme){theme_where} "
                "RETURN cm, "
                "collect(DISTINCT {name: f.name, type: f.type, entity_label: f.entity_label, "
                "is_instance_key: f.is_instance_key, required: hf.required, description: hf.description, "
                "tenant_id: f.tenant_id, active: f.active}) AS fields, "
                "collect(DISTINCT t.name) AS themes "
                "ORDER BY cm.name, coalesce(cm.tenant_id, '__global__')",
                **params,
            )
            refs = [
                _map.catalog_model_ref(r["cm"], fields=r["fields"], themes=r["themes"])
                for r in rows
            ]
        else:
            rows = await self._read(
                match + "RETURN cm ORDER BY cm.name, coalesce(cm.tenant_id, '__global__')",
                **params,
            )
            refs = [_map.catalog_model_ref(r["cm"]) for r in rows]
        return hide_shadowed_globals(refs, sc)

    async def _catalog_relations(
        self, sc: Scope, visible_models: set[tuple[str, str]] | None = None
    ) -> list[CatalogRelation]:
        """The declared relationships between ``:CatalogModel`` / ``:EntityLabel`` nodes that
        the scope reads (both ends). With *visible_models* (``(tenant, name)`` of the models the
        caller shows), a relationship with another model at one end is left out."""
        params: dict[str, Any] = {}
        clauses = [
            "(a:CatalogModel OR a:EntityLabel)",
            "(b:CatalogModel OR b:EntityLabel)",
            "NOT type(r) IN ['HAS_FIELD', 'BELONGS_TO_THEME']",
        ]
        self._catalog_where("a", clauses, params, sc)
        self._catalog_where("b", clauses, params, sc)
        rows = await self._read(
            f"MATCH (a)-[r]->(b) WHERE {' AND '.join(clauses)} "
            "RETURN labels(a)[0] AS source_kind, coalesce(a.name, a.label) AS source, "
            "coalesce(a.tenant_id, '__global__') AS source_tenant, "
            "type(r) AS rel_type, properties(r) AS props, "
            "labels(b)[0] AS target_kind, coalesce(b.name, b.label) AS target, "
            "coalesce(b.tenant_id, '__global__') AS target_tenant",
            **params,
        )

        def shown(kind: str, tenant: str, name: str) -> bool:
            return (
                visible_models is None or kind != "CatalogModel" or (tenant, name) in visible_models
            )

        return [
            _map.catalog_relation(r)
            for r in rows
            if shown(r["source_kind"], r["source_tenant"], r["source"])
            and shown(r["target_kind"], r["target_tenant"], r["target"])
        ]

    def _present_in_scope(
        self,
        outer: str,
        label: str,
        key: str,
        inner: str,
        kind: ScopeKind,
        sc: Scope,
        params: dict[str, Any],
    ) -> str:
        """``EXISTS { MATCH (inner:label {key: outer}) WHERE <scope> }``.

        *label* and *key* are code constants, never user input.
        """
        clauses: list[str] = []
        self._scope_where(inner, clauses, params, sc, kind)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        return f"EXISTS {{ MATCH ({inner}:{label} {{{key}: {outer}}}){where} }}"

    def _model_extracted_in_scope(self, sc: Scope, params: dict[str, Any]) -> str:
        """Predicate on ``cm``: a ``:ModelInstance`` or an ``:ExtractionResult`` in the scope.

        ``:ModelInstance`` stores its provenance as arrays, ``:ExtractionResult``
        as scalars (see :data:`_SCOPED_LABELS`); both share the ``$scope_*`` params.
        """
        return (
            "("
            + self._present_in_scope(
                "cm.name", "ModelInstance", "model_class", "mi", "array", sc, params
            )
            + " OR "
            + self._present_in_scope(
                "cm.name", "ExtractionResult", "model_class", "er", "scalar", sc, params
            )
            + ")"
        )

    def _model_annotated_in_scope(self, sc: Scope, params: dict[str, Any]) -> str:
        """Predicate on ``cm``: a ``:ModelDecision`` in the scope matched it, as primary or complementary."""
        clauses: list[str] = []
        self._scope_where("md", clauses, params, sc, "scalar")
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        return (
            f"(EXISTS {{ MATCH (md:ModelDecision)-[:MATCHED_MODEL]->(cm){where} }}"
            f" OR EXISTS {{ MATCH (md:ModelDecision)-[:HAS_COMPLEMENTARY_MATCH]->(:ComplementaryMatch)"
            f"-[:REFERS_TO_MODEL]->(cm){where} }})"
        )

    def _model_present_in_scope(
        self, sc: Scope, params: dict[str, Any], presence: CatalogPresence
    ) -> str:
        """Predicate on ``cm`` for *presence* (see :meth:`list_model_classes_present`)."""
        if presence == "model_instances":
            return self._model_extracted_in_scope(sc, params)
        if presence == "annotated":
            return self._model_annotated_in_scope(sc, params)
        if presence == "both":
            return (
                "("
                + self._model_extracted_in_scope(sc, params)
                + " OR "
                + self._model_annotated_in_scope(sc, params)
                + ")"
            )
        raise NavigationError(f"unknown presence: {presence!r}")

    async def list_catalog_models(
        self,
        *,
        include_fields: bool = False,
        include_inactive: bool = False,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[CatalogModelRef]:
        sc = make_scope(tenant_id, include_public, created_by_user_id, job_id)
        return await self._catalog_model_refs(
            include_fields, sc=sc, include_inactive=include_inactive
        )

    async def _entity_labels(
        self, sc: Scope, where: str = "", params: dict[str, Any] | None = None
    ) -> list[str]:
        """The entity labels the scope reads, by name (a label of two tenants is listed once)."""
        params = dict(params or {})
        clauses = [where] if where else []
        self._catalog_where("el", clauses, params, sc)
        rows = await self._read(
            f"MATCH (el:EntityLabel) {'WHERE ' + ' AND '.join(clauses) + ' ' if clauses else ''}"
            "RETURN DISTINCT el.label AS label ORDER BY label",
            **params,
        )
        return [r["label"] for r in rows if r["label"]]

    async def get_catalog_graph(
        self,
        *,
        include_fields: bool = True,
        include_relationships: bool = True,
        include_inactive: bool = False,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> CatalogGraph:
        sc = make_scope(tenant_id, include_public, created_by_user_id, job_id)
        models = await self._catalog_model_refs(
            include_fields, sc=sc, include_inactive=include_inactive
        )
        entity_labels = await self._entity_labels(sc)
        relationships = (
            await self._catalog_relations(sc, _model_ids_of(models))
            if include_relationships
            else []
        )
        return CatalogGraph(
            raw={"models": len(models), "relationships": len(relationships)},
            models=models,
            entity_labels=entity_labels,
            relationships=relationships,
        )

    async def list_model_classes_present(
        self,
        *,
        model_classes: Sequence[str] | None = None,
        presence: CatalogPresence = "both",
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[str]:
        sc = make_scope(tenant_id, include_public, created_by_user_id, job_id)
        params: dict[str, Any] = {}
        # Built before the empty-list shortcut so an unknown *presence* always raises.
        present = self._model_present_in_scope(sc, params, presence)
        if model_classes is not None and not model_classes:
            return []
        clauses: list[str] = []
        self._catalog_where("cm", clauses, params, sc)
        if model_classes is not None:
            clauses.append("cm.name IN $model_classes")
            params["model_classes"] = list(model_classes)
        clauses.append(present)
        rows = await self._read(
            f"MATCH (cm:CatalogModel) WHERE {' AND '.join(clauses)} "
            "RETURN cm.name AS name ORDER BY name",
            **params,
        )
        return list(dict.fromkeys(r["name"] for r in rows))

    async def get_catalog_graph_in_use(
        self,
        *,
        include_fields: bool = True,
        include_relationships: bool = True,
        presence: CatalogPresence = "both",
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> CatalogGraph:
        sc = make_scope(tenant_id, include_public, created_by_user_id, job_id)
        model_params: dict[str, Any] = {}
        models = await self._catalog_model_refs(
            include_fields,
            where=self._model_present_in_scope(sc, model_params, presence),
            params=model_params,
            sc=sc,
        )
        label_params: dict[str, Any] = {}
        label_exists = self._present_in_scope(
            "el.label", "LabeledEntity", "label", "le", "array", sc, label_params
        )
        entity_labels = await self._entity_labels(sc, label_exists, label_params)
        relationships: list[CatalogRelation] = []
        if include_relationships:
            names = {m.name for m in models}
            labels = set(entity_labels)

            def kept(name: str, kind: str) -> bool:
                return name in names if kind == "CatalogModel" else name in labels

            relationships = [
                r
                for r in await self._catalog_relations(sc, _model_ids_of(models))
                if kept(r.source, r.source_kind) and kept(r.target, r.target_kind)
            ]
        return CatalogGraph(
            raw={"models": len(models), "relationships": len(relationships), "presence": presence},
            models=models,
            entity_labels=entity_labels,
            relationships=relationships,
        )

    async def list_model_classes_in_use(
        self,
        *,
        document: str | DocumentRef | None = None,
        include_descendants: bool = False,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ModelClassStat]:
        sc = make_scope(tenant_id, include_public, created_by_user_id, job_id)
        cd = self._containment_depth(None)
        params: dict[str, Any] = {}
        mi_clauses: list[str] = []
        er_clauses: list[str] = []
        if document is not None:
            path, sc = resolve_selector(document, sc)
            # The document, or with *include_descendants* it and the ``latest`` ones below it.
            doc = (
                "(dd:Document)<-[:IS_COMPOSED_OF*0..]-(:Document {path: $doc_path})"
                if include_descendants
                else "(:Document {path: $doc_path})"
            )
            below = " AND (dd.latest = true OR dd.path = $doc_path)" if include_descendants else ""
            mi_clauses.append(
                f"EXISTS {{ MATCH (mi)<-[hr*1..{cd}]-(:ExtractionResult)<-[:HAS_EXTRACTION]-"
                f"(:StructureNode)<-[:HAS_STRUCTURE|HAS_CHILD*1..]-{doc} "
                f"WHERE all(r IN hr WHERE type(r) STARTS WITH 'HAS_'){below} }}"
            )
            er_clauses.append(
                "EXISTS { MATCH (er)<-[:HAS_EXTRACTION]-(:StructureNode)"
                f"<-[:HAS_STRUCTURE|HAS_CHILD*1..]-{doc}"
                f"{' WHERE (dd.latest = true OR dd.path = $doc_path)' if include_descendants else ''} }}"
            )
            params["doc_path"] = path
        self._scope_where("mi", mi_clauses, params, sc, "array")
        self._scope_where("er", er_clauses, params, sc, "scalar")
        mi_where = f"WHERE {' AND '.join(mi_clauses)} " if mi_clauses else ""
        er_where = f"WHERE {' AND '.join(er_clauses)} " if er_clauses else ""
        rows = await self._read(
            "CALL () { "
            f"MATCH (mi:ModelInstance) {mi_where}"
            "RETURN mi.model_class AS model_class, count(*) AS model_instances, 0 AS extraction_results "
            "UNION ALL "
            f"MATCH (er:ExtractionResult) {er_where}"
            "RETURN er.model_class AS model_class, 0 AS model_instances, count(*) AS extraction_results "
            "} "
            "WITH model_class, sum(model_instances) AS model_instances, "
            "sum(extraction_results) AS extraction_results "
            "WHERE model_class IS NOT NULL "
            "RETURN model_class, model_instances, extraction_results, "
            "model_instances + extraction_results AS count "
            "ORDER BY count DESC, model_class",
            **params,
        )
        return [_map.model_class_stat(r, kind="in_use") for r in rows]

    async def get_model_properties(
        self,
        model_class: str,
        *,
        document: str | DocumentRef | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> dict[str, list[str]]:
        sc = make_scope(tenant_id, include_public, created_by_user_id, job_id)
        # ``declared`` comes from the catalogue the scope reads (the tenant's model, else the
        # global one); ``observed`` is sampled only from the instances inside the scope.
        model_clauses = ["cm.name = $mc"]
        model_params: dict[str, Any] = {"mc": model_class}
        self._catalog_where("cm", model_clauses, model_params, sc)
        declared_rec = await self._read_one(
            f"MATCH (cm:CatalogModel) WHERE {' AND '.join(model_clauses)} "
            "WITH cm ORDER BY coalesce(cm.tenant_id, '__global__') = '__global__' "
            "WITH collect(cm) AS found "
            + (
                "WITH [m IN found WHERE coalesce(m.tenant_id, '__global__') <> '__global__'] AS own, found "
                "WITH CASE WHEN size(own) > 0 THEN own ELSE found END AS models "
                if sc.catalog_tenants is not None
                else "WITH found AS models "
            )
            + "UNWIND models AS m MATCH (m)-[:HAS_FIELD]->(f:ModelField) "
            "RETURN collect(DISTINCT f.name) AS declared",
            **model_params,
        )
        clauses: list[str] = []
        params: dict[str, Any] = {"mc": model_class}
        self._scope_where("mi", clauses, params, sc, "array")
        where_sql = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        observed_rec = await self._read_one(
            f"MATCH (mi:ModelInstance {{model_class: $mc}}) {where_sql}WITH mi LIMIT 500 "
            "UNWIND keys(mi) AS k WITH DISTINCT k WHERE NOT k IN ['uid', 'model_class'] "
            "RETURN collect(k) AS observed",
            **params,
        )
        return {
            "declared": sorted((declared_rec or {}).get("declared", []) or []),
            "observed": sorted((observed_rec or {}).get("observed", []) or []),
        }

    async def list_node_roles(
        self,
        *,
        document: str | DocumentRef | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[RoleStat]:
        sc = make_scope(tenant_id, include_public, created_by_user_id, job_id)
        params: dict[str, Any] = {}
        clauses: list[str] = []
        if document is not None:
            path, sc = resolve_selector(document, sc)
            clauses.append(
                "EXISTS { MATCH (n)<-[:HAS_STRUCTURE|HAS_CHILD*1..]-(:Document {path: $doc_path}) }"
            )
            params["doc_path"] = path
        self._scope_where("n", clauses, params, sc)
        where_sql = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        rows = await self._read(
            f"MATCH (n:StructureNode) {where_sql}"
            "RETURN n.role AS role, count(*) AS count ORDER BY count DESC",
            **params,
        )
        return [_map.role_stat(r) for r in rows if r["role"]]

    async def list_themes(
        self,
        *,
        include_inactive: bool = False,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ThemeRef]:
        sc = make_scope(tenant_id, include_public, created_by_user_id, job_id)
        clauses: list[str] = []
        params: dict[str, Any] = {}
        self._catalog_where("t", clauses, params, sc, include_inactive=include_inactive)
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        rows = await self._read(
            f"MATCH (t:Theme) {where}RETURN t ORDER BY t.path, coalesce(t.tenant_id, '__global__')",
            **params,
        )
        if rows:
            return [_map.theme_ref(r["t"]) for r in rows]
        # Fallback: distinct StructureNode.theme values.
        rows = await self._read(
            "MATCH (n:StructureNode) WHERE n.theme IS NOT NULL "
            "RETURN DISTINCT n.theme AS name ORDER BY name"
        )
        return [ThemeRef(raw=r, name=r["name"]) for r in rows if r["name"]]

    async def _structural_rel_types(self) -> list[str]:
        rows = await self._read(
            "MATCH (a)-[r]->(b) "
            "WITH type(r) AS t, collect(DISTINCT (labels(a)[0] + '->' + labels(b)[0])) AS pairs "
            "WHERE NOT all(p IN pairs WHERE p = 'Entity->Entity') "
            "RETURN collect(DISTINCT t) AS types"
        )
        return sorted(rows[0]["types"]) if rows else []

    async def list_relationship_types(self, *, structural_only: bool = True) -> list[str]:
        if structural_only:
            return await self._structural_rel_types()
        rows = await self._read(
            "CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType AS t ORDER BY t"
        )
        return [r["t"] for r in rows]

    async def list_node_labels(self) -> list[str]:
        rows = await self._read("CALL db.labels() YIELD label RETURN label ORDER BY label")
        return [r["label"] for r in rows]

    async def get_graph_summary(
        self,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> GraphSummary:
        sc = make_scope(tenant_id, include_public, created_by_user_id, job_id)
        if not sc.is_unfiltered:
            return await self._scoped_graph_summary(sc)
        try:
            scalars = await self._read_one(
                "CALL apoc.meta.stats() YIELD nodeCount, relCount, labelCount, relTypeCount "
                "RETURN nodeCount, relCount, labelCount, relTypeCount"
            )
        except Exception:  # noqa: BLE001 — APOC not available
            scalars = None
        if scalars is None:
            n = await self._read_one("MATCH (x) RETURN count(x) AS c")
            r = await self._read_one("MATCH ()-[e]->() RETURN count(e) AS c")
            scalars = {
                "nodeCount": (n or {}).get("c", 0),
                "relCount": (r or {}).get("c", 0),
                "labelCount": 0,
                "relTypeCount": 0,
            }
        label_rows = await self._read(
            "CALL db.labels() YIELD label "
            "CALL { WITH label MATCH (x) WHERE label IN labels(x) RETURN count(x) AS c } "
            "RETURN label, c ORDER BY c DESC"
        )
        structural = await self._structural_rel_types()
        rel_rows = await self._read(
            "MATCH ()-[r]->() WITH type(r) AS t WHERE t IN $types "
            "RETURN t, count(*) AS c ORDER BY c DESC",
            types=structural,
        )
        docs = await self._read_one(
            "MATCH (d:Document) RETURN count(d) AS total, "
            "sum(CASE WHEN d.latest THEN 1 ELSE 0 END) AS latest"
        )
        return GraphSummary(
            raw=dict(scalars),
            node_counts={r["label"]: int(r["c"]) for r in label_rows},
            relationship_counts={r["t"]: int(r["c"]) for r in rel_rows},
            total_nodes=int(scalars.get("nodeCount", 0) or 0),
            total_relationships=int(scalars.get("relCount", 0) or 0),
            total_relationship_types=int(scalars.get("relTypeCount", 0) or 0),
            documents=int((docs or {}).get("total", 0) or 0),
            latest_documents=int((docs or {}).get("latest", 0) or 0),
        )

    async def _scoped_graph_summary(self, sc: Scope) -> GraphSummary:
        """Summary restricted to the scope.

        Per-label counts of the tenant-carrying labels are taken label by label
        (each is an index seek on ``tenant_id``). Catalogue nodes are counted under their
        own labels: the global ones and the ones of the scope's tenants.
        """
        node_counts: dict[str, int] = {}
        rel_counts: dict[str, int] = {}
        for label, kind in _SCOPED_LABELS:
            clauses: list[str] = []
            params: dict[str, Any] = {}
            self._scope_where("x", clauses, params, sc, kind)
            where_sql = f"WHERE {' AND '.join(clauses)} " if clauses else ""
            rec = await self._read_one(
                f"MATCH (x:{label}) {where_sql}RETURN count(x) AS c", **params
            )
            count = int((rec or {}).get("c", 0) or 0)
            if not count:
                continue
            node_counts[label] = count
            for r in await self._read(
                f"MATCH (x:{label})-[r]->() {where_sql}RETURN type(r) AS t, count(*) AS c",
                **params,
            ):
                rel_counts[r["t"]] = rel_counts.get(r["t"], 0) + int(r["c"])
        for label in _CATALOG_LABELS:
            label_clauses: list[str] = []
            label_params: dict[str, Any] = {}
            self._catalog_where("x", label_clauses, label_params, sc)
            label_where = f"WHERE {' AND '.join(label_clauses)} " if label_clauses else ""
            rec = await self._read_one(
                f"MATCH (x:{label}) {label_where}RETURN count(x) AS c", **label_params
            )
            count = int((rec or {}).get("c", 0) or 0)
            if count:
                node_counts[label] = count
        clauses = []
        params = {}
        self._scope_where("d", clauses, params, sc)
        where_sql = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        docs = await self._read_one(
            f"MATCH (d:Document) {where_sql}RETURN count(d) AS total, "
            "sum(CASE WHEN d.latest THEN 1 ELSE 0 END) AS latest",
            **params,
        )
        return GraphSummary(
            raw={"scope": {"tenants": sc.tenants, "user_ids": sc.user_ids, "job_ids": sc.job_ids}},
            node_counts=dict(sorted(node_counts.items(), key=lambda kv: -kv[1])),
            relationship_counts=dict(sorted(rel_counts.items(), key=lambda kv: -kv[1])),
            total_nodes=sum(node_counts.values()),
            total_relationships=sum(rel_counts.values()),
            total_relationship_types=len(rel_counts),
            documents=int((docs or {}).get("total", 0) or 0),
            latest_documents=int((docs or {}).get("latest", 0) or 0),
        )
