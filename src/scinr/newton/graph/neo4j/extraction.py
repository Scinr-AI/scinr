"""
graph/neo4j/extraction.py — Entity extraction over Neo4j.

:class:`Neo4jExtractionOps` (``store.extraction``) reads the extraction targets,
marks the information units as extracted and opens the extraction sink.
:class:`Neo4jExtractionSink` is the Cypher side of the subgraph writers: the
traversal of the Pydantic instance (uids, timestamp, which fields are written)
lives in :mod:`scinr.newton.entity_extraction.graph_mapper` and calls the sink
once per statement, in the order the statements were always emitted.

The sink uses **one session** for a whole write, with autocommit statements, and
keeps the retries that wrapped the same statements before the split. The tabular
writer asks for a shared transaction instead: one explicit transaction per row,
repeated whole on a transient error. Semaphores are the callers' business.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

from scinr.newton.config import get_config
from scinr.newton.entity_extraction.state import ExtractionTarget
from scinr.newton.graph._catalog_guard import checked_data_link
from scinr.newton.graph.base import ExtractionOps
from scinr.newton.graph.neo4j import driver as _driver
from scinr.newton.graph.neo4j._shared import (
    delete_stale_extraction_result,
    provenance_changed_condition,
    provenance_set_clause,
)
from scinr.newton.graph.neo4j.errors import neo4j_errors
from scinr.newton.graph.neo4j.retry import TABULAR_RETRY_BUDGET, with_neo4j_retry
from scinr.newton.graph.types import Provenance, RawProvenance
from scinr.newton.utils.tenancy import tenant_key

if TYPE_CHECKING:
    from scinr.newton.graph.sinks import ExtractionSink

log = logging.getLogger(__name__)

# Interpolated into the Cypher: a closed set, never caller-controlled text.
_PARENT_LABELS = frozenset({"ExtractionResult", "ModelInstance"})


def _check_label(label: str) -> None:
    """Reject any parent label other than the two a model subgraph can hang from."""
    if label not in _PARENT_LABELS:
        raise ValueError(f"parent label must be one of {sorted(_PARENT_LABELS)}, got {label!r}")


def _prov_params(prov: Provenance) -> dict[str, Any]:
    """The three provenance parameters every merge/create statement binds."""
    return dict(
        tenant_id=prov.tenant_id,
        created_by_user_id=prov.created_by_user_id,
        job_id=prov.job_id,
    )


class Neo4jExtractionSink:
    """:class:`~scinr.newton.graph.sinks.ExtractionSink` over one async Neo4j session.

    Each method is one autocommit statement with the Cypher the extraction
    writers always ran; the ones that were retried on transient errors still
    are. Built by :meth:`Neo4jExtractionOps.sink`.

    With *shared_transaction* the runner is an explicit transaction that the caller
    opened (``_open_extraction_sink`` does): nothing commits until the caller's block
    ends, and a failure rolls back the whole block. A statement cannot be retried
    alone then (a deadlock has already terminated the transaction on the server), so
    no method retries and the retry belongs to the caller, which repeats the whole
    block (``write_extraction_subgraph`` through
    :meth:`Neo4jExtractionOps.retry_shared_transaction`).

    A shared transaction keeps every lock until it commits, so in that mode the sink avoids
    the locks other rows would queue on (the rows of a sheet share their CatalogModel and,
    often, the same normalized organisations and substances):

    * a relationship from a node this transaction created (its ExtractionResult, a keyless
      ModelInstance) is created after checking it does not exist, not MERGEd: MERGE locks
      both ends until commit, and nobody else can see those nodes before it anyway;
    * a node that is matched is only SET when the values would change (a SET locks it).

    Autocommit statements keep the Cypher they always had.
    """

    def __init__(self, runner, *, shared_transaction: bool = False) -> None:
        # An AsyncSession (autocommit statements) or an AsyncTransaction (shared transaction)
        self._runner = runner
        self._shared = shared_transaction
        # Data tenant of each ExtractionResult this sink created, to check its catalog links
        self._result_tenants: dict[str, str] = {}
        # uids of the nodes created by this sink (ExtractionResult, keyless ModelInstances)
        self._created: set[str] = set()

    async def _retried(self, work: Callable[[], Awaitable[Any]]) -> Any:
        """Run one statement, retried on transient errors unless it is inside a shared transaction."""
        if self._shared:
            return await work()
        return await with_neo4j_retry(work)

    def _owns(self, uid: str) -> bool:
        """Whether *uid* is a node created inside this sink's shared transaction (no one else
        can see it until the commit)."""
        return self._shared and uid in self._created

    def _link(self, src: str, rel: str, tgt: str, *, owned: bool) -> str:
        """The clause that links *src* to *tgt* by *rel* (a pattern such as ``[:`R`]``).

        MERGE, or, when *src* is owned by this transaction, a CREATE guarded by a check that the
        relationship is not there yet: the same result without the MERGE lock on *tgt*.
        """
        if not owned:
            return f"MERGE ({src})-{rel}->({tgt})"
        return (
            f"WITH {src}, {tgt} WHERE NOT EXISTS {{ ({src})-{rel}->({tgt}) }}\n"
            f"CREATE ({src})-{rel}->({tgt})"
        )

    def _on_match_set(self, carry: str, set_clause: str, changed: str) -> str:
        """The ``ON MATCH SET`` of a MERGE, which in a shared transaction writes only when
        *changed* (a Cypher condition) holds. *carry* lists the variables the rest of the
        statement uses."""
        if not self._shared:
            return f"ON MATCH  SET {set_clause}"
        return (
            f"WITH {carry}\n"
            f"FOREACH (_ IN CASE WHEN {changed} THEN [1] ELSE [] END | SET {set_clause})"
        )

    # ── Shared ────────────────────────────────────────────────────────────

    @neo4j_errors()
    async def read_node_provenance(self, node_full_id: str) -> RawProvenance | None:
        result = await self._runner.run(
            "MATCH (n:StructureNode {id: $nid}) "
            "RETURN count(n) AS cnt, n.tenant_id AS tenant_id, "
            "n.created_by_user_id AS created_by_user_id, n.job_id AS job_id",
            nid=node_full_id,
        )
        rec = await result.single()
        cnt = rec["cnt"] if rec else 0
        if cnt == 0:
            return None
        return RawProvenance(
            tenant_id=rec["tenant_id"],
            created_by_user_id=rec["created_by_user_id"],
            job_id=rec["job_id"],
        )

    # ── write_extraction_subgraph ─────────────────────────────────────────

    @neo4j_errors()
    async def delete_stale_extraction_result(self, node_full_id: str) -> None:
        await delete_stale_extraction_result(self._runner, node_full_id)

    @neo4j_errors()
    async def create_extraction_result(
        self,
        node_full_id: str,
        uid: str,
        document_name: str,
        model_class: str,
        timestamp: str,
        prov: Provenance,
        *,
        theme_path: str | None = None,
        theme_version: int | None = None,
        spec_hash: str | None = None,
    ) -> None:
        # The trace of a specification model: which version of which theme it came from
        trace = {}
        if theme_path is not None:
            trace = {
                "theme_path": theme_path,
                "theme_version": theme_version,
                "spec_hash": spec_hash,
            }
        trace_props = "".join(f",\n                {key}: ${key}" for key in trace)
        await self._runner.run(
            f"""
            MATCH (n:StructureNode {{id: $nid}})
            CREATE (er:ExtractionResult {{
                uid:           $uid,
                node_full_id:  $nid,
                document_name: $doc_name,
                model_class:   $model_class,
                timestamp:     $timestamp,
                tenant_id:            $tenant_id,
                created_by_user_id:   $created_by_user_id,
                job_id:               $job_id{trace_props}
            }})
            CREATE (n)-[:HAS_EXTRACTION]->(er)
            """,
            nid=node_full_id,
            uid=uid,
            doc_name=document_name,
            model_class=model_class,
            timestamp=timestamp,
            **_prov_params(prov),
            **trace,
        )
        self._result_tenants[uid] = prov.tenant_id
        self._created.add(uid)

    @neo4j_errors()
    async def link_catalog_model(
        self, er_uid: str, catalog_tenant_id: str, name: str, *, primary: bool
    ) -> None:
        data_tenant = self._result_tenants.get(er_uid)
        if data_tenant is None:
            result = await self._runner.run(
                "MATCH (er:ExtractionResult {uid: $uid}) RETURN er.tenant_id AS tenant_id",
                uid=er_uid,
            )
            record = await result.single()
            if record is None:
                raise RuntimeError(f"link_catalog_model: ExtractionResult {er_uid!r} not found")
            data_tenant = self._result_tenants[er_uid] = record["tenant_id"]
        checked_data_link(catalog_tenant_id, data_tenant)
        params = dict(uid=er_uid, name=name, catalog_tenant=catalog_tenant_id)
        if self._owns(er_uid):
            # Every row links the same CatalogModel: a MERGE would make them take turns
            rel = "[:USES_PRIMARY_MODEL]" if primary else "[:USES_COMPLEMENTARY_MODEL]"
            query = f"""
            MATCH (er:ExtractionResult {{uid: $uid}})
            MERGE (cm:CatalogModel {{tenant_id: $catalog_tenant, name: $name}})
            {self._link("er", rel, "cm", owned=True)}
            """
        elif primary:
            query = """
            MATCH (er:ExtractionResult {uid: $uid})
            MERGE (cm:CatalogModel {tenant_id: $catalog_tenant, name: $name})
            MERGE (er)-[:USES_PRIMARY_MODEL]->(cm)
            """
        else:
            query = """
                MATCH (er:ExtractionResult {uid: $uid})
                MERGE (cm:CatalogModel {tenant_id: $catalog_tenant, name: $name})
                MERGE (er)-[:USES_COMPLEMENTARY_MODEL]->(cm)
                """
        await self._retried(lambda: self._runner.run(query, **params))

    @neo4j_errors()
    async def merge_keyed_instance(
        self,
        parent_label: str,
        parent_uid: str,
        rel_name: str,
        child_uid: str,
        model_class: str,
        key_fields: dict[str, str],
        prov: Provenance,
        list_index: int | None,
    ) -> None:
        _check_label(parent_label)
        key_props_set = ", ".join(f"child.`{k}` = ${k}" for k in key_fields)
        prov_set = provenance_set_clause("child")
        if list_index is None:
            rel = f"[:`{rel_name}`]"
            extra: dict[str, Any] = {}
        else:
            rel = f"[:`{rel_name}` {{index: $idx}}]"
            extra = {"idx": list_index}
        # The key is folded into the uid, so a matched node already has it (the raw value a
        # later set_instance_properties writes over it is no change): only provenance counts
        changed = provenance_changed_condition("child")
        on_match = self._on_match_set("parent, child", f"{key_props_set}, {prov_set}", changed)
        link = self._link("parent", rel, "child", owned=self._owns(parent_uid))
        await self._runner.run(
            f"""
                    MATCH (parent:{parent_label} {{uid: $parent_uid}})
                    MERGE (child:ModelInstance {{uid: $child_uid}})
                    ON CREATE SET child.model_class = $model_class, {key_props_set}, {prov_set}
                    {on_match}
                    {link}
                    """,
            parent_uid=parent_uid,
            child_uid=child_uid,
            model_class=model_class,
            **extra,
            **_prov_params(prov),
            **key_fields,
        )

    @neo4j_errors()
    async def create_instance(
        self,
        parent_label: str,
        parent_uid: str,
        rel_name: str,
        child_uid: str,
        model_class: str,
        prov: Provenance,
        list_index: int | None,
    ) -> None:
        _check_label(parent_label)
        if list_index is None:
            rel = f"[:`{rel_name}`]"
            extra: dict[str, Any] = {}
        else:
            rel = f"[:`{rel_name}` {{index: $idx}}]"
            extra = {"idx": list_index}
        await self._runner.run(
            f"""
                    MATCH (parent:{parent_label} {{uid: $parent_uid}})
                    CREATE (child:ModelInstance {{
                        uid:         $child_uid,
                        model_class: $model_class,
                        tenant_id:   $tenant_id,
                        created_by_user_ids: CASE WHEN $created_by_user_id IS NULL THEN [] ELSE [$created_by_user_id] END,
                        job_ids:             CASE WHEN $job_id IS NULL THEN [] ELSE [$job_id] END
                    }})
                    CREATE (parent)-{rel}->(child)
                    """,
            parent_uid=parent_uid,
            child_uid=child_uid,
            model_class=model_class,
            **extra,
            **_prov_params(prov),
        )
        self._created.add(child_uid)

    @neo4j_errors()
    async def merge_labeled_entity(
        self, uid: str, label: str, value: str, normalized_value: str, prov: Provenance
    ) -> None:
        prov_set = provenance_set_clause("le")
        params = dict(
            label=label,
            normalized_value=normalized_value,
            uid=uid,
            value=value,
            **_prov_params(prov),
        )
        await self._retried(
            lambda: self._runner.run(
                f"""
        MERGE (le:LabeledEntity {{uid: $uid}})
        ON CREATE SET le.label = $label, le.normalized_value = $normalized_value,
                      le.value = $value, {prov_set}
        {self._on_match_set("le", prov_set, provenance_changed_condition("le"))}
        """,
                **params,
            )
        )

    @neo4j_errors()
    async def link_reference(
        self,
        parent_label: str,
        parent_uid: str,
        le_uid: str,
        field_name: str,
        list_index: int | None,
    ) -> None:
        _check_label(parent_label)
        if self._owns(parent_uid):
            props = (
                "{field_name: $field_name}"
                if list_index is None
                else ("{field_name: $field_name, list_index: $idx}")
            )
            await self._runner.run(
                f"""
                MATCH (parent:{parent_label} {{uid: $parent_uid}})
                MATCH (le:LabeledEntity {{uid: $le_uid}})
                {self._link("parent", f"[:REFERENCES {props}]", "le", owned=True)}
                """,
                parent_uid=parent_uid,
                le_uid=le_uid,
                field_name=field_name,
                **({} if list_index is None else {"idx": list_index}),
            )
        elif list_index is None:
            await self._runner.run(
                f"""
                MATCH (parent:{parent_label} {{uid: $parent_uid}})
                MATCH (le:LabeledEntity {{uid: $le_uid}})
                MERGE (parent)-[:REFERENCES {{field_name: $field_name}}]->(le)
                """,
                parent_uid=parent_uid,
                le_uid=le_uid,
                field_name=field_name,
            )
        else:
            await self._runner.run(
                f"""
                            MATCH (parent:{parent_label} {{uid: $parent_uid}})
                            MATCH (le:LabeledEntity {{uid: $le_uid}})
                            MERGE (parent)-[:REFERENCES {{field_name: $field_name, list_index: $idx}}]->(le)
                            """,
                parent_uid=parent_uid,
                le_uid=le_uid,
                field_name=field_name,
                idx=list_index,
            )

    @neo4j_errors()
    async def merge_instance_shell(
        self, tgt_uid: str, model_class: str, key_fields: dict[str, str], prov: Provenance
    ) -> None:
        key_set = ", ".join(f"tgt.`{k}` = ${k}" for k in key_fields)
        prov_set = provenance_set_clause("tgt")
        # As in merge_keyed_instance: the key is in the uid, only provenance counts
        on_match = self._on_match_set(
            "tgt", f"{key_set}, {prov_set}", provenance_changed_condition("tgt")
        )
        params: dict[str, Any] = {
            "tgt_uid": tgt_uid,
            "model_class": model_class,
            **_prov_params(prov),
            **key_fields,
        }
        await self._retried(
            lambda: self._runner.run(
                f"""
                    MERGE (tgt:ModelInstance {{uid: $tgt_uid}})
                    ON CREATE SET tgt.model_class = $model_class, {key_set}, {prov_set}
                    {on_match}
                    """,
                **params,
            )
        )

    @neo4j_errors()
    async def link_instance_relationship(
        self, src_label: str, src_uid: str, tgt_uid: str, rel_type: str
    ) -> None:
        _check_label(src_label)
        params = {"src_uid": src_uid, "tgt_uid": tgt_uid}
        await self._retried(
            lambda: self._runner.run(
                f"""
                    MATCH (src:{src_label} {{uid: $src_uid}})
                    MATCH (tgt:ModelInstance {{uid: $tgt_uid}})
                    {self._link("src", f"[:`{rel_type}`]", "tgt", owned=self._owns(src_uid))}
                    """,
                **params,
            )
        )

    @neo4j_errors()
    async def set_instance_properties(
        self, parent_label: str, parent_uid: str, props: dict[str, Any]
    ) -> None:
        _check_label(parent_label)
        set_clause = ", ".join(f"parent.`{k}` = ${k}" for k in props)
        where = ""
        if self._shared:
            # A node shared with other rows is SET only when a value would change
            where = (
                "WHERE "
                + " OR ".join(f"NOT coalesce(parent.`{k}` = ${k}, false)" for k in props)
                + " "
            )
        await self._runner.run(
            f"MATCH (parent:{parent_label} {{uid: $parent_uid}}) {where}SET {set_clause}",
            parent_uid=parent_uid,
            **props,
        )

    @neo4j_errors()
    async def link_field_relationship(self, src_uid: str, tgt_uid: str, rel_type: str) -> None:
        await self._runner.run(
            f"""
                            MATCH (src:LabeledEntity {{uid: $src_uid}})
                            MATCH (tgt:LabeledEntity {{uid: $tgt_uid}})
                            MERGE (src)-[:`{rel_type}`]->(tgt)
                            """,
            src_uid=src_uid,
            tgt_uid=tgt_uid,
        )

    # ── write_triple_subgraph ─────────────────────────────────────────────

    @neo4j_errors()
    async def delete_triple_extraction_result(self, node_full_id: str) -> None:
        # DETACH DELETE removes HAS_EXTRACTION and HAS_ENTITY relationships
        # but leaves :Entity nodes intact (they are deduplicated within a tenant).
        await self._runner.run(
            """
            MATCH (n:StructureNode {id: $nid})-[:HAS_EXTRACTION]->(er:ExtractionResult)
            DETACH DELETE er
            """,
            nid=node_full_id,
        )

    @neo4j_errors()
    async def create_triple_extraction_result(
        self, node_full_id: str, uid: str, document_name: str, timestamp: str, prov: Provenance
    ) -> None:
        await self._runner.run(
            """
            MATCH (n:StructureNode {id: $nid})
            CREATE (er:ExtractionResult {
                uid:           $uid,
                node_full_id:  $nid,
                document_name: $doc_name,
                model_class:   'Triple',
                timestamp:     $timestamp,
                tenant_id:            $tenant_id,
                created_by_user_id:   $created_by_user_id,
                job_id:               $job_id
            })
            CREATE (n)-[:HAS_EXTRACTION]->(er)
            """,
            nid=node_full_id,
            uid=uid,
            doc_name=document_name,
            timestamp=timestamp,
            **_prov_params(prov),
        )

    @neo4j_errors()
    async def merge_entity(
        self, uid: str, value: str, normalized_value: str, prov: Provenance
    ) -> None:
        entity_prov_set = provenance_set_clause("e")
        params = dict(
            normalized_value=normalized_value,
            uid=uid,
            value=value,
            **_prov_params(prov),
        )
        await self._retried(
            lambda: self._runner.run(
                f"""
                MERGE (e:Entity {{uid: $uid}})
                ON CREATE SET e.normalized_value = $normalized_value,
                              e.value = $value, {entity_prov_set}
                ON MATCH  SET {entity_prov_set}
                """,
                **params,
            )
        )

    @neo4j_errors()
    async def link_triple_entity(
        self, er_uid: str, entity_uid: str, role: Literal["subject", "object"]
    ) -> None:
        if role == "subject":
            await self._runner.run(
                """
                MATCH (er:ExtractionResult {uid: $er_uid})
                MATCH (subj:Entity {uid: $subj_uid})
                MERGE (er)-[:HAS_ENTITY {role: 'subject'}]->(subj)
                """,
                er_uid=er_uid,
                subj_uid=entity_uid,
            )
        elif role == "object":
            await self._runner.run(
                """
                MATCH (er:ExtractionResult {uid: $er_uid})
                MATCH (obj:Entity {uid: $obj_uid})
                MERGE (er)-[:HAS_ENTITY {role: 'object'}]->(obj)
                """,
                er_uid=er_uid,
                obj_uid=entity_uid,
            )
        else:
            raise ValueError(f"role must be 'subject' or 'object', got {role!r}")

    @neo4j_errors()
    async def merge_predicate(
        self, subj_uid: str, obj_uid: str, rel_type: str, predicate_raw: str
    ) -> None:
        await self._runner.run(
            f"""
                MATCH (subj:Entity {{uid: $subj_uid}})
                MATCH (obj:Entity {{uid: $obj_uid}})
                MERGE (subj)-[r:`{rel_type}`]->(obj)
                ON CREATE SET r.predicate_raw = $predicate_raw
                """,
            subj_uid=subj_uid,
            obj_uid=obj_uid,
            predicate_raw=predicate_raw,
        )


@asynccontextmanager
async def _open_extraction_sink(
    shared_transaction: bool = False,
) -> AsyncIterator[Neo4jExtractionSink]:
    """One session on the shared async driver, closed when the block ends.

    With *shared_transaction* every statement runs in one explicit transaction, committed
    when the block ends and rolled back if it raises. Driver errors raised while acquiring
    or closing the session, or while committing, are translated.
    """
    cfg = get_config()
    with neo4j_errors():
        driver = _driver.get_async_driver()
        async with driver.session(database=cfg.neo4j_database) as session:
            if not shared_transaction:
                yield Neo4jExtractionSink(session)
                return
            # The transaction's context manager commits on a clean exit and rolls back otherwise
            async with await session.begin_transaction() as tx:
                yield Neo4jExtractionSink(tx, shared_transaction=True)


class Neo4jExtractionOps(ExtractionOps):
    """Extraction operations over Neo4j (asynchronous, shared async driver)."""

    supports_shared_transaction = True
    prewrites_shared_nodes = True

    def sink(
        self, *, shared_transaction: bool = False
    ) -> AbstractAsyncContextManager[ExtractionSink]:
        """Open the extraction sink: one session on the shared async driver.

        Each call is an autocommit statement, or, with *shared_transaction*, all of them are
        one explicit transaction committed when the block ends.
        """
        return _open_extraction_sink(shared_transaction)

    async def retry_shared_transaction(self, work: Callable[[], Awaitable[Any]]) -> Any:
        """Repeat *work* on a transient Neo4j error (a deadlock), within ``TABULAR_RETRY_BUDGET``."""
        return await with_neo4j_retry(work, max_elapsed=TABULAR_RETRY_BUDGET)

    @neo4j_errors()
    async def fetch_targets(
        self,
        *,
        tenant_id: str | None,
        doc_path: str,
        only_unextracted: bool = False,
    ) -> list[ExtractionTarget]:
        """
        Fetch all StructureNodes that:
          - belong to *tenant_id*'s (``None`` = public) latest document at
            *doc_path* (never selected by name, which is not unique)
          - have a ModelDecision (matched or unmatched)
          - have at least one InfoUnit

        When *only_unextracted* is True, nodes that already have a
        :HAS_EXTRACTION->(:ExtractionResult) relationship are excluded.

        Nodes with matched_model_class IS NULL will have model_class=None in the
        returned target, signalling the pipeline to use the default Triple extraction.

        Returns targets ordered by StructureNode.appearance_order with their
        InfoUnits ordered by iu.order (ascending). Re-running always re-fetches
        all nodes regardless of prior extraction status.
        """
        extra_filter = "AND NOT EXISTS { MATCH (n)-[:HAS_EXTRACTION]->(:ExtractionResult {source: 'tabular_raw'}) }"
        if only_unextracted:
            extra_filter += "\nAND NOT EXISTS { MATCH (n)-[:HAS_EXTRACTION]->(:ExtractionResult) }"

        query = f"""
        MATCH (d:Document {{tenant_id: $tenant_id, path: $doc_path, latest: true}})
              -[:HAS_STRUCTURE|HAS_CHILD*1..]->(n:StructureNode)
        MATCH (n)-[:HAS_MODEL_DECISION]->(md:ModelDecision)
        WHERE EXISTS {{
          MATCH (n)-[:HAS_INFO_UNIT]->(iu:InfoUnit)
        }}
        {extra_filter}
        OPTIONAL MATCH (md)-[:HAS_COMPLEMENTARY_MATCH]->(cm:ComplementaryMatch)
        OPTIONAL MATCH (md)-[:HAS_SUPPLEMENTARY_FIELD]->(sf:SupplementaryField)
        WITH n, md,
             collect(DISTINCT CASE WHEN cm IS NOT NULL
                     THEN {{model_class: cm.model_class, coverage_note: cm.coverage_note}}
                     ELSE null END) AS complementary_raw,
             collect(DISTINCT CASE WHEN sf IS NOT NULL
                     THEN {{field_name: sf.field_name, field_type: sf.field_type,
                           description: sf.description, required: sf.required}}
                     ELSE null END) AS supplementary_raw
        MATCH (n)-[:HAS_INFO_UNIT]->(iu:InfoUnit)
        WITH n, md,
             [c IN complementary_raw WHERE c IS NOT NULL] AS complementary,
             [s IN supplementary_raw WHERE s IS NOT NULL] AS supplementary,
             collect(iu {{.uid, .title, .description, .order}}) AS info_units_unsorted
        WITH n, md, complementary, supplementary,
             apoc.coll.sortMaps(info_units_unsorted, '^order') AS info_units_sorted
        RETURN n.id          AS node_full_id,
               n.node_id     AS node_id,
               n.title       AS node_title,
               n.role        AS role,
               md.matched_model_class AS model_class,
               complementary,
               supplementary,
               info_units_sorted AS info_units
        ORDER BY n.appearance_order
        """
        # Fallback query without apoc if needed
        fallback_query = f"""
        MATCH (d:Document {{tenant_id: $tenant_id, path: $doc_path, latest: true}})
              -[:HAS_STRUCTURE|HAS_CHILD*1..]->(n:StructureNode)
        MATCH (n)-[:HAS_MODEL_DECISION]->(md:ModelDecision)
        WHERE EXISTS {{
          MATCH (n)-[:HAS_INFO_UNIT]->(iu:InfoUnit)
        }}
        {extra_filter}
        OPTIONAL MATCH (md)-[:HAS_COMPLEMENTARY_MATCH]->(cm:ComplementaryMatch)
        OPTIONAL MATCH (md)-[:HAS_SUPPLEMENTARY_FIELD]->(sf:SupplementaryField)
        WITH n, md,
             collect(DISTINCT CASE WHEN cm IS NOT NULL
                     THEN {{model_class: cm.model_class, coverage_note: cm.coverage_note}}
                     ELSE null END) AS complementary_raw,
             collect(DISTINCT CASE WHEN sf IS NOT NULL
                     THEN {{field_name: sf.field_name, field_type: sf.field_type,
                           description: sf.description, required: sf.required}}
                     ELSE null END) AS supplementary_raw
        MATCH (n)-[:HAS_INFO_UNIT]->(iu:InfoUnit)
        WITH n, md,
             [c IN complementary_raw WHERE c IS NOT NULL] AS complementary,
             [s IN supplementary_raw WHERE s IS NOT NULL] AS supplementary,
             collect(iu {{.uid, .title, .description, .order}}) AS info_units
        RETURN n.id          AS node_full_id,
               n.node_id     AS node_id,
               n.title       AS node_title,
               n.role        AS role,
               md.matched_model_class AS model_class,
               complementary,
               supplementary,
               info_units
        ORDER BY n.appearance_order
        """
        params = {"tenant_id": tenant_key(tenant_id), "doc_path": doc_path}
        cfg = get_config()
        driver = _driver.get_async_driver()
        async with driver.session(database=cfg.neo4j_database) as session:
            try:
                result = await session.run(query, **params)
                rows = await result.data()
            except Exception:
                log.warning(
                    "fetch_targets: apoc.coll.sortMaps unavailable, falling back to unsorted query"
                )
                result = await session.run(fallback_query, **params)
                rows = await result.data()

            targets: list[ExtractionTarget] = []
            for row in rows:
                # Sort info_units by order in Python as a reliable fallback
                ius = list(row.get("info_units") or [])
                ius.sort(key=lambda x: x.get("order") or 0)
                targets.append(
                    ExtractionTarget(
                        node_full_id=row["node_full_id"],
                        node_id=row.get("node_id"),
                        node_title=row.get("node_title"),
                        role=row.get("role"),
                        model_class=row["model_class"],
                        complementary_models=list(row.get("complementary") or []),
                        supplementary_fields=list(row.get("supplementary") or []),
                        info_units=ius,
                    )
                )

        log.info(
            "fetch_targets: found %d targets for document %r (tenant=%r)",
            len(targets),
            doc_path,
            tenant_id,
        )
        return targets

    @neo4j_errors()
    async def mark_info_units_extracted(self, node_full_id: str) -> None:
        """Set ``extracted`` timestamp on all unextracted InfoUnits of the given StructureNode.

        Idempotent: only updates
        InfoUnits where ``extracted IS NULL``.
        """
        timestamp = datetime.now(UTC).isoformat()
        cfg = get_config()
        driver = _driver.get_async_driver()
        async with driver.session(database=cfg.neo4j_database) as session:
            result = await session.run(
                """
                MATCH (n:StructureNode {id: $nid})-[:HAS_INFO_UNIT]->(iu:InfoUnit)
                WHERE iu.extracted IS NULL
                SET iu.extracted = $timestamp
                RETURN count(iu) AS updated
                """,
                nid=node_full_id,
                timestamp=timestamp,
            )
            record = await result.single()
            updated = record["updated"] if record else 0
        log.info(
            "mark_info_units_extracted: marked %d InfoUnits as extracted for node %r",
            updated,
            node_full_id,
        )
