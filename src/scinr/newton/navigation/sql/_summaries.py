"""navigation/sql/_summaries.py — Memory summaries aggregated in the database (SQL).

``summarize_model_classes``, ``summarize_model_instance_links``, ``summarize_sources`` and
``memory_fingerprint`` never load a node: the number of fields of every record (typed columns
that are not ``NULL`` plus the members of ``props`` that are not a JSON ``null``, minus
``NON_FIELD_KEYS`` and ``ignore_keys``) is counted in SQL and the rows are grouped there. The
definitions are those of ``navigation/_records.py``, whose Python functions are the oracle of
``tests/sql/test_explore_parity_sql.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import sqlalchemy as sa

from scinr.newton.navigation._records import NON_FIELD_KEYS, build_sources_from_groups, cap
from scinr.newton.navigation._safe import safe_keys
from scinr.newton.navigation.models import (
    MemoryFingerprint,
    ModelClassSummary,
    ModelLinkSummary,
    SourceSummary,
)
from scinr.newton.navigation.scope import Scope, make_scope
from scinr.newton.navigation.sql._common import _SqlRuntime
from scinr.newton.sql import tables as T
from scinr.newton.utils.tenancy import GLOBAL_CATALOG_TENANT

_INSTANCES = "model_instances"
_REFERENCES = "REFERENCES"


class _SummariesMixin(_SqlRuntime):
    # -- per-node kind -----------------------------------------------------------

    @staticmethod
    def _extracted(mi: Any) -> sa.ColumnElement[bool]:
        """``EXISTS { (:ExtractionResult)-->(mi) }``."""
        e = T.edges.alias("extracted_by")
        return sa.exists(
            sa.select(sa.literal(1)).where(
                e.c.src_label == "ExtractionResult",
                e.c.dst_label == "ModelInstance",
                e.c.dst_key == mi.c.uid,
            )
        )

    def _field_count(self, mi: Any, ignore: Sequence[str]) -> sa.ColumnElement[int]:
        """Number of fields of each record of *mi*, as ``record_fields`` counts them."""
        skip = sorted(NON_FIELD_KEYS.union(ignore))
        typed = [
            sa.case((column.is_not(None), 1), else_=0)
            for column in mi.c
            if column.name in T.TYPED_COLUMNS[_INSTANCES] and column.name not in skip
        ]
        in_props = self._dl.json_member_count(mi.c.props, skip)
        return sa.cast(sum(typed, in_props), sa.Integer)

    def _node_kinds(self, sc: Scope, ignore: Sequence[str], name: str) -> sa.Subquery:
        """``(uid, model_class, extracted, kind)`` of the records of the scope, with ``kind``
        ``empty`` / ``placeholder`` / ``real`` (``record_kind``)."""
        mi = T.model_instances
        counted = (
            sa.select(
                mi.c.uid.label("uid"),
                mi.c.model_class.label("model_class"),
                self._field_count(mi, ignore).label("n_fields"),
                self._extracted(mi).label("extracted"),
            )
            .where(mi.c.model_class.is_not(None), *self._scope(mi, sc, "array"))
            .subquery(f"{name}_counted")
        )
        kind = sa.case(
            (counted.c.n_fields == 0, "empty"),
            (sa.and_(counted.c.n_fields == 1, sa.not_(counted.c.extracted)), "placeholder"),
            else_="real",
        )
        return sa.select(
            counted.c.uid,
            counted.c.model_class,
            counted.c.extracted,
            kind.label("kind"),
        ).subquery(name)

    # -- 2.2 summaries -----------------------------------------------------------

    async def summarize_model_classes(
        self,
        *,
        ignore_keys: Sequence[str] = (),
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
        include_entities: bool = False,
    ) -> list[ModelClassSummary]:
        """Records, empty records and placeholders of each ``model_class``."""
        sc = make_scope(tenant_id, include_public, created_by_user_id, job_id)
        ignore = safe_keys(ignore_keys, kind="ignore_keys key")
        k = self._node_kinds(sc, ignore, "k")
        records = sa.func.count().filter(k.c.kind == "real").label("records")
        stmt = (
            sa.select(
                k.c.model_class,
                records,
                sa.func.count().filter(k.c.kind == "empty").label("empty"),
                sa.func.count().filter(k.c.kind == "placeholder").label("placeholders"),
                sa.func.count().filter(k.c.extracted).label("extracted"),
            )
            .group_by(k.c.model_class)
            .order_by(records.desc(), self._dl.order_text(k.c.model_class))
        )
        rows = await self._read(stmt if include_entities else self._limit(stmt, limit))
        selectable = await self._selectable([r["model_class"] for r in rows], sc)
        out = [
            ModelClassSummary(
                model_class=r["model_class"],
                records=r["records"],
                empty=r["empty"],
                placeholders=r["placeholders"],
                extracted=r["extracted"],
                selectable=selectable.get(r["model_class"]),
            )
            for r in rows
        ]
        if not include_entities:
            return out
        out += await self._entity_types(sc)
        out.sort(key=lambda s: (-s.records, s.model_class, s.kind))
        return cap(out, limit)

    async def _selectable(self, classes: list[str], sc: Scope) -> dict[str, bool | None]:
        """``selectable`` of the catalogue model of each class (the tenant's takes over)."""
        selectable: dict[str, bool | None] = {}
        if not classes:
            return selectable
        cm = T.catalog_models
        models = await self._read(
            sa.select(cm)
            .where(cm.c.name.in_(classes), *self._catalog_conditions(cm, sc))
            .order_by(cm.c.tenant_id != GLOBAL_CATALOG_TENANT, cm.c.tenant_id)
        )
        for row in models:
            value = self._node("catalog_models", row).get("selectable")
            selectable[row["name"]] = None if value is None else bool(value)
        return selectable

    async def _entity_types(self, sc: Scope) -> list[ModelClassSummary]:
        """One ``kind="entity"`` row per label of the labeled entities of the scope."""
        le = T.labeled_entities
        count = sa.func.count().label("records")
        stmt = (
            sa.select(le.c.label.label("label"), count)
            .where(*self._scope(le, sc, "array"))
            .group_by(le.c.label)
            .order_by(count.desc(), self._dl.order_text(le.c.label))
        )
        return [
            ModelClassSummary(
                model_class=r["label"],
                kind="entity",
                records=r["records"],
                empty=0,
                placeholders=0,
                extracted=0,
                selectable=None,
            )
            for r in await self._read(stmt)
            if r["label"] is not None
        ]

    async def summarize_model_instance_links(
        self,
        *,
        ignore_keys: Sequence[str] = (),
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
        include_entities: bool = False,
    ) -> list[ModelLinkSummary]:
        """Relationships between records, aggregated by (from class, type, to class)."""
        sc = make_scope(tenant_id, include_public, created_by_user_id, job_id)
        ignore = safe_keys(ignore_keys, kind="ignore_keys key")
        a, e, dl = T.model_instances.alias("a"), T.edges, self._dl
        b = self._node_kinds(sc, ignore, "b")
        links = sa.func.count().label("links")
        stmt = (
            sa.select(
                a.c.model_class.label("from_class"),
                e.c.type.label("rel_type"),
                b.c.model_class.label("to_class"),
                links,
                sa.func.count().filter(b.c.kind != "real").label("to_empty"),
                sa.func.count(a.c.uid.distinct()).filter(b.c.kind != "real").label("from_to_empty"),
            )
            .select_from(e.join(a, a.c.uid == e.c.src_key).join(b, b.c.uid == e.c.dst_key))
            .where(
                e.c.src_label == "ModelInstance",
                e.c.dst_label == "ModelInstance",
                a.c.model_class.is_not(None),
                *self._scope(a, sc, "array"),
            )
            .group_by(a.c.model_class, e.c.type, b.c.model_class)
            .order_by(
                links.desc(),
                dl.order_text(a.c.model_class),
                dl.order_text(e.c.type),
                dl.order_text(b.c.model_class),
            )
        )
        rows = await self._read(stmt if include_entities else self._limit(stmt, limit))
        out = [ModelLinkSummary(**r) for r in rows]
        if not include_entities:
            return out
        out += await self._entity_links(sc)
        out.sort(
            key=lambda s: (-s.links, s.from_class, s.rel_type, s.to_class, s.field_name or "")
        )
        return cap(out, limit)

    async def _entity_links(self, sc: Scope) -> list[ModelLinkSummary]:
        """``(origin class, field_name, label)`` rows of the ``REFERENCES`` edges to labeled
        entities, with ``shared`` = entities of the row referenced by 2+ origin classes."""
        e, a, le, dl = T.edges, T.model_instances.alias("a"), T.labeled_entities, self._dl

        def referenced() -> Any:
            return (
                e.join(a, a.c.uid == e.c.src_key).join(le, le.c.uid == e.c.dst_key),
                [
                    e.c.type == _REFERENCES,
                    e.c.src_label == "ModelInstance",
                    e.c.dst_label == "LabeledEntity",
                    a.c.model_class.is_not(None),
                    *self._scope(a, sc, "array"),
                    *self._scope(le, sc, "array", tenant=False),
                ],
            )

        source, conditions = referenced()
        origins = (
            sa.select(
                e.c.dst_key.label("uid"),
                sa.func.count(a.c.model_class.distinct()).label("classes"),
            )
            .select_from(source)
            .where(*conditions)
            .group_by(e.c.dst_key)
            .subquery("entity_origins")
        )
        source, conditions = referenced()
        field_name = dl.json_text(e.c.props, "field_name")
        links = sa.func.count().label("links")
        stmt = (
            sa.select(
                a.c.model_class.label("from_class"),
                field_name.label("field_name"),
                le.c.label.label("to_class"),
                links,
                sa.func.count(le.c.uid.distinct()).filter(origins.c.classes >= 2).label("shared"),
            )
            .select_from(source.join(origins, origins.c.uid == le.c.uid))
            .where(*conditions)
            .group_by(a.c.model_class, field_name, le.c.label)
            .order_by(
                links.desc(),
                dl.order_text(a.c.model_class),
                dl.order_text(field_name),
                dl.order_text(le.c.label),
            )
        )
        return [
            ModelLinkSummary(
                from_class=r["from_class"],
                rel_type=_REFERENCES,
                to_class=r["to_class"],
                to_kind="entity",
                field_name=r["field_name"],
                links=r["links"],
                to_empty=0,
                from_to_empty=0,
                shared=r["shared"],
            )
            for r in await self._read(stmt)
            if r["to_class"] is not None
        ]

    async def summarize_sources(
        self,
        *,
        ignore_keys: Sequence[str] = (),
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[SourceSummary]:
        """The latest version of each source document and the records it brought."""
        sc = make_scope(tenant_id, include_public, created_by_user_id, job_id)
        ignore = safe_keys(ignore_keys, kind="ignore_keys key")
        doc, latest = T.documents, T.documents.alias("latest")
        latest_rows = await self._read(
            sa.select(latest).where(
                latest.c.latest == sa.true(),
                sa.or_(latest.c.is_folder.is_(None), latest.c.is_folder == sa.false()),
                *self._scope(latest, sc, "scalar"),
            )
        )
        if not latest_rows:
            return []
        paths = sorted({r["path"] for r in latest_rows})
        versions: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in await self._read(sa.select(doc).where(doc.c.path.in_(paths))):
            versions.setdefault((row["tenant_id"], row["path"]), []).append(
                self._node("documents", row)
            )

        k = self._node_kinds(sc, ignore, "k")
        mi = T.model_instances
        grouped = (
            sa.select(mi.c.job_ids, k.c.model_class, sa.func.count().label("records"))
            .select_from(k.join(mi, mi.c.uid == k.c.uid))
            .where(k.c.kind == "real", mi.c.job_ids.is_not(None))
            .group_by(mi.c.job_ids, k.c.model_class)
        )
        groups = {
            (tuple(r["job_ids"]), r["model_class"]): r["records"]
            for r in await self._read(grouped)
            if r["job_ids"]
        }
        latest_nodes = [self._node("documents", row) for row in latest_rows]
        return build_sources_from_groups(latest_nodes, versions, groups, limit)

    async def memory_fingerprint(
        self,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> MemoryFingerprint:
        """Counts and maxima over the documents and the records of the scope (no node loaded)."""
        sc = make_scope(tenant_id, include_public, created_by_user_id, job_id)
        doc, mi, dl = T.documents, T.model_instances, self._dl
        docs = await self._read_one(
            sa.select(
                sa.func.count().filter(doc.c.latest == sa.true()).label("documents"),
                sa.func.count().label("versions"),
                sa.func.max(dl.json_text(doc.c.props, "load_date")).label("last_load_date"),
                sa.func.count().filter(doc.c.frozen == sa.true()).label("frozen"),
                sa.func.max(dl.json_text(doc.c.props, "frozen_at")).label("last_frozen_at"),
            ).where(*self._scope(doc, sc, "scalar"))
        )
        count = await self._read_one(
            sa.select(sa.func.count().label("records")).where(
                mi.c.model_class.is_not(None), *self._scope(mi, sc, "array")
            )
        )
        return MemoryFingerprint(
            documents=(docs or {}).get("documents", 0),
            versions=(docs or {}).get("versions", 0),
            last_load_date=(docs or {}).get("last_load_date"),
            frozen=(docs or {}).get("frozen", 0),
            last_frozen_at=(docs or {}).get("last_frozen_at"),
            records=(count or {}).get("records", 0),
        )
