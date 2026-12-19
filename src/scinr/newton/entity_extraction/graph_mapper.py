"""
entity_extraction/graph_mapper.py — domain side of the extraction subgraph: no Cypher.

This module holds the traversal of the populated Pydantic instance
(:func:`write_extraction_subgraph` / :func:`write_triple_subgraph`): timestamp,
every uid, the entity registry, which fields are written. It emits one
:class:`~scinr.newton.graph.sinks.ExtractionSink` call per statement, in the
order the statements are executed; the Cypher is in ``graph/neo4j/extraction.py``
(``store.extraction.sink()``). It also keeps the Pydantic helpers the traversal
uses (field metadata, instance keys, relationship-type normalization).

Converts a populated Pydantic instance (ExtractionModel or CompositeSchema) into
a Neo4j subgraph using three relationship mechanisms:

  Level 1 — Entity labeling:
    Fields with json_schema_extra={"entity_label": "X"} become MERGE'd
    (:X {label, value, normalized_value}) nodes. Same tenant + same label +
    same normalized_value always resolves to the same node across all
    extractions of that tenant (tenant_id is folded into the uid, so entities
    are never shared between tenants).

  Level 2 — Field relationships:
    Fields with json_schema_extra={"field_relationships": [{"to_field": "...", "rel_type": "..."}]}
    trigger MERGE relationships between the source entity node and the
    target entity node (target must also have entity_label).

  Level 3 — Instance Key Relationships:
    Fields with json_schema_extra={"instance_key": True} define a composite
    key that makes ModelInstance nodes deduplicatable within a tenant (UID =
    make_instance_uid(model_class, {sorted key_fields}, tenant_id)). Analogous
    to LabeledEntity deduplication by (tenant_id, label, normalized_value).

  Provenance: every node written here carries a scalar ``tenant_id`` read
  back from the owning StructureNode — the *stored* tenant key (the tenant, or
  ``"__public__"`` for a public document; see ``utils/tenancy.py``), which is
  also the value hashed into every tenant-scoped uid. Merge-deduplicated nodes (ModelInstance
  with instance_key, LabeledEntity, Entity) also accumulate
  ``created_by_user_ids`` / ``job_ids`` arrays. Key-less ModelInstance nodes
  (never merged) get the same array properties with a single element, so every
  ModelInstance is filtered uniformly; ExtractionResult keeps them as scalars.

    Fields with json_schema_extra={"instance_relationships": [...]} trigger,
    for each item in a list[str] field, MERGE of a target ModelInstance shell
    (identified by its composite key) and MERGE of the typed relationship
    (src_mi)-[:REL_TYPE]->(tgt_mi). Enables forward references across
    StructureNode boundaries.

Graph produced per ExtractionResult:
  (:StructureNode)-[:HAS_EXTRACTION]->(:ExtractionResult)
  (:ExtractionResult)-[:USES_PRIMARY_MODEL]->(:CatalogModel)
  (:ExtractionResult)-[:USES_COMPLEMENTARY_MODEL]->(:CatalogModel)  [0..*]
  (:ExtractionResult)-[:HAS_<FIELDNAME> {index}]->(:ModelInstance)  [for nested models]
  (:ModelInstance | :ExtractionResult)-[:REFERENCES {field_name}]->(:LabeledEntity)
  (:LabeledEntity)-[:REL_TYPE]->(:LabeledEntity)                    [field_relationships]
  (:ModelInstance)-[:REL_TYPE]->(:ModelInstance)                    [instance_relationships, Level 3]

For Triple (fallback) extractions:
  (:StructureNode)-[:HAS_EXTRACTION]->(:ExtractionResult {model_class: "Triple"})
  (:ExtractionResult)-[:HAS_ENTITY {role}]->(:Entity)
  (:Entity)-[:NORMALIZED_PREDICATE {predicate_raw}]->(:Entity)
"""

from __future__ import annotations

import logging
import re
import typing
import unicodedata
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from scinr.newton.entity_extraction.model_resolver import _extract_model_classes
from scinr.newton.graph import get_graph_store
from scinr.newton.graph.types import Provenance, RawProvenance
from scinr.newton.losses import SUBMODELS_STRINGIFIED, LossCounter, collecting, record_loss
from scinr.newton.utils.tenancy import require_stored_tenant
from scinr.newton.utils.uid import make_instance_uid as _make_instance_uid
from scinr.newton.utils.uid import make_uid as _make_uid
from scinr.newton.utils.uid import normalize_key as _normalize

if TYPE_CHECKING:
    from scinr.newton.graph.sinks import ExtractionSink

log = logging.getLogger(__name__)

_MAX_DEPTH = 10

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# ``_normalize`` (lower-case, strip accents, collapse whitespace) is the shared
# ``scinr.newton.utils.uid.normalize_key`` — the navigation layer reuses the
# exact same transform to rebuild ModelInstance UIDs from raw key values.


def _to_rel_name(field_name: str) -> str:
    """
    Convert a Python field name to a safe Neo4j relationship type.
    Replaces any character that is not alphanumeric or underscore with underscore.
    """
    safe = re.sub(r"[^A-Z0-9_]", "_", field_name.upper())
    if not safe or safe[0].isdigit():
        safe = f"HAS_{safe}"
    return safe or "HAS_VALUE"


def _get_entity_label(field_info) -> str | None:
    extra = getattr(field_info, "json_schema_extra", None) or {}
    if isinstance(extra, dict):
        return extra.get("entity_label")
    return None


def _get_field_relationships(field_info) -> list[dict]:
    extra = getattr(field_info, "json_schema_extra", None) or {}
    if isinstance(extra, dict):
        return extra.get("field_relationships", [])
    return []


def _get_instance_key(field_info) -> bool:
    """Return True if the field is marked as an instance_key component."""
    extra = getattr(field_info, "json_schema_extra", None) or {}
    if isinstance(extra, dict):
        return bool(extra.get("instance_key", False))
    return False


def _get_instance_relationships(field_info) -> list[dict]:
    """Return the instance_relationships list from json_schema_extra, or []."""
    extra = getattr(field_info, "json_schema_extra", None) or {}
    if isinstance(extra, dict):
        return extra.get("instance_relationships", [])
    return []


def _stringify_if_dict(value: Any) -> Any:
    """
    Last-resort defensive coercion for values headed for a Neo4j scalar
    property. Neo4j only supports primitive types or arrays of primitives —
    a raw ``dict`` can never be written as a property value.

    This is an independent third layer of defense (in addition to the
    field-type sanitization and the ``mode="before"`` validator in
    schema_composer.py): it protects against ANY future dict-typed value
    that slips through by another path (a different theme, a future
    annotation mechanism, a misdeclared custom model) so that a single bad
    property never aborts the write of the entire extraction subgraph.

    Parameters
    ----------
    value:
        Candidate value for a Neo4j scalar property.

    Returns
    -------
    Any
        *value* unchanged if it is not a dict; otherwise a human-readable
        "key: value; key2: value2" string representation of it.
    """
    if isinstance(value, dict):
        return "; ".join(f"{k}: {v}" for k, v in value.items())
    return value


def _count_stringified_submodel(field_info: Any) -> None:
    """Count (``submodels_stringified``) a ``dict`` stored as text in a field that declares a submodel.

    That ``dict`` is a submodel nobody converted; the tabular write collects the count
    (``losses.collecting``), any other caller ignores it.
    """
    if _extract_model_classes(getattr(field_info, "annotation", None)):
        record_loss(SUBMODELS_STRINGIFIED)


def _get_instance_key_fields(instance: BaseModel) -> dict[str, str] | None:
    """
    If the instance has ≥1 field marked with instance_key=True, return a dict
    {field_name: normalized_value} for those fields. Otherwise return None.

    The normalized values are produced by _normalize() so they are ready to
    pass directly to make_instance_uid() without further processing.
    """
    key_fields: dict[str, str] = {}
    for field_name, field_info in instance.model_fields.items():
        if _get_instance_key(field_info):
            value = getattr(instance, field_name, None)
            if value is not None:
                key_fields[field_name] = _normalize(str(value))
    return key_fields if key_fields else None


_PARENT_LABELS = frozenset({"ExtractionResult", "ModelInstance"})


def _check_parent_label(label: str) -> None:
    """Reject any label other than the two a model subgraph can hang from."""
    if label not in _PARENT_LABELS:
        raise ValueError(f"parent label must be one of {sorted(_PARENT_LABELS)}, got {label!r}")


# ---------------------------------------------------------------------------
# Triple (fallback) predicates
# ---------------------------------------------------------------------------


def _normalize_rel_type(predicate: str) -> str:
    """
    Normalize a free-text predicate to a valid Neo4j relationship type in UPPER_SNAKE_CASE.

    Steps:
    1. Lowercase and strip leading/trailing whitespace.
    2. Strip unicode accents (NFKD normalization).
    3. Replace any character that is not alphanumeric or whitespace with a single underscore.
    4. Replace all whitespace sequences with a single underscore.
    5. Collapse consecutive underscores into one.
    6. Strip leading and trailing underscores.
    7. Uppercase the result.
    8. If the result is empty after normalization, return "RELATED_TO" as a safe default.

    Examples:
        "is manufactured by"      → "IS_MANUFACTURED_BY"
        "contains active ingredient" → "CONTAINS_ACTIVE_INGREDIENT"
        "has (primary) use"       → "HAS_PRIMARY_USE"
        "α-helix forms"           → "HELIX_FORMS"   (accent stripped, leading _ removed)
    """
    # Step 1: lowercase + strip
    text = predicate.strip().lower()
    # Step 2: strip accents
    nfkd = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in nfkd if not unicodedata.combining(c))
    # Step 3: non-alphanumeric, non-whitespace → underscore
    text = re.sub(r"[^a-z0-9\s]", "_", text)
    # Step 4: whitespace → underscore
    text = re.sub(r"\s+", "_", text)
    # Step 5: collapse consecutive underscores
    text = re.sub(r"_+", "_", text)
    # Step 6: strip edge underscores
    text = text.strip("_")
    # Step 7: uppercase
    text = text.upper()
    # Step 8: safe default
    return text if text else "RELATED_TO"


# ---------------------------------------------------------------------------
# Traversal: Pydantic instance -> ExtractionSink calls
# ---------------------------------------------------------------------------


def _provenance(raw: RawProvenance, node_full_id: str) -> Provenance:
    """Validate the stored tenant of a StructureNode and keep its provenance."""
    return Provenance(
        tenant_id=require_stored_tenant(raw.tenant_id, node_full_id),
        created_by_user_id=raw.created_by_user_id,
        job_id=raw.job_id,
    )


async def _write_model_fields(
    sink: ExtractionSink,
    instance: BaseModel,
    parent_uid: str,
    parent_label: str,
    field_path_prefix: str,
    entity_nodes: dict[str, str],
    depth: int,
    prov: Provenance,
) -> None:
    """
    Recursively write all fields of *instance* under the parent node identified by *parent_uid*.

    - Scalar fields with entity_label → MERGE LabeledEntity + REFERENCES relationship
    - Scalar fields without entity_label → stored as properties on the parent ModelInstance
    - Nested ExtractionModel fields → create ModelInstance child node, recurse
    - list[ExtractionModel] fields → create multiple ModelInstance child nodes
    - list[scalar] with entity_label → create multiple LabeledEntity nodes

    Parameters
    ----------
    sink:
        Open extraction sink.
    instance:
        Pydantic model instance to process.
    parent_uid:
        uid of the parent node.
    parent_label:
        Label of the parent node: ``"ExtractionResult"`` at the root,
        ``"ModelInstance"`` below. Every lookup of the parent uses it, so the
        lookup is a seek on the label's uid constraint instead of a scan of
        every node in the graph.
    field_path_prefix:
        Dot-separated prefix for entity_nodes registry keys.
    entity_nodes:
        Accumulator: maps "field_path" → labeled_entity_uid for Level 2 resolution.
    depth:
        Current recursion depth (safety cap at 10).
    prov:
        Provenance stamped on every node written.
    """
    _check_parent_label(parent_label)

    if depth > _MAX_DEPTH:
        log.warning("_write_model_fields: max depth reached, stopping recursion")
        return

    if not hasattr(instance, "model_fields"):
        return

    # Collect scalar properties to batch-SET on parent node
    scalar_props: dict[str, Any] = {}

    for field_name, field_info in instance.model_fields.items():
        value = getattr(instance, field_name, None)
        field_path = f"{field_path_prefix}.{field_name}" if field_path_prefix else field_name

        if value is None:
            continue

        entity_label = _get_entity_label(field_info)

        # ── Case: nested BaseModel ────────────────────────────────────────
        if isinstance(value, BaseModel):
            key_fields = _get_instance_key_fields(value)
            rel_name = f"HAS_{_to_rel_name(field_name)}"
            if key_fields:
                # ModelInstance con clave compuesta: UID determinístico (incluye
                # tenant_id), MERGE — nunca se comparte entre tenants distintos.
                child_uid = _make_instance_uid(type(value).__name__, key_fields, prov.tenant_id)
                await sink.merge_keyed_instance(
                    parent_label,
                    parent_uid,
                    rel_name,
                    child_uid,
                    type(value).__name__,
                    key_fields,
                    prov,
                    None,
                )
            else:
                # ModelInstance sin clave: UID posicional, CREATE (comportamiento original)
                child_uid = uuid.uuid4().hex[:16]
                await sink.create_instance(
                    parent_label,
                    parent_uid,
                    rel_name,
                    child_uid,
                    type(value).__name__,
                    prov,
                    None,
                )
            await _write_model_fields(
                sink=sink,
                instance=value,
                parent_uid=child_uid,
                parent_label="ModelInstance",
                field_path_prefix=field_path,
                entity_nodes=entity_nodes,
                depth=depth + 1,
                prov=prov,
            )
            continue

        # ── Case: list ────────────────────────────────────────────────────
        if isinstance(value, list):
            scalarValues = []
            for i, item in enumerate(value):
                if item is None:
                    continue
                item_path = f"{field_path}[{i}]"

                if isinstance(item, BaseModel):
                    key_fields = _get_instance_key_fields(item)
                    rel_name = f"HAS_{_to_rel_name(field_name)}"
                    if key_fields:
                        child_uid = _make_instance_uid(
                            type(item).__name__, key_fields, prov.tenant_id
                        )
                        await sink.merge_keyed_instance(
                            parent_label,
                            parent_uid,
                            rel_name,
                            child_uid,
                            type(item).__name__,
                            key_fields,
                            prov,
                            i,
                        )
                    else:
                        child_uid = uuid.uuid4().hex[:16]
                        await sink.create_instance(
                            parent_label,
                            parent_uid,
                            rel_name,
                            child_uid,
                            type(item).__name__,
                            prov,
                            i,
                        )
                    await _write_model_fields(
                        sink=sink,
                        instance=item,
                        parent_uid=child_uid,
                        parent_label="ModelInstance",
                        field_path_prefix=item_path,
                        entity_nodes=entity_nodes,
                        depth=depth + 1,
                        prov=prov,
                    )
                else:
                    if isinstance(item, str) and entity_label:
                        # list[str] with entity_label
                        le_uid = await _merge_labeled_entity(sink, entity_label, str(item), prov)
                        await sink.link_reference(parent_label, parent_uid, le_uid, field_name, i)
                        entity_nodes[item_path] = le_uid
                    if isinstance(item, dict):
                        _count_stringified_submodel(field_info)
                        log.warning(
                            "_write_model_fields: flattening unexpected dict item at "
                            "field_path=%r to a string (Neo4j cannot store nested Maps)",
                            item_path,
                        )
                    scalarValues.append(
                        _stringify_if_dict(item)
                    )  # Siempre se insertan lo propiedades en las instancias, aunque se haga referencia a ellas en la labels (casos del if)
            if scalarValues:
                scalar_props[field_name] = scalarValues
            continue

        # ── Case: scalar with entity_label ────────────────────────────────
        # Se guarda tanto como referencia y como propiedad si tiene label.
        if entity_label and isinstance(value, (str, int, float, bool)):
            le_uid = await _merge_labeled_entity(sink, entity_label, str(value), prov)
            await sink.link_reference(parent_label, parent_uid, le_uid, field_name, None)
            entity_nodes[field_path] = le_uid

        # ── Case: scalar -> accumulate as property ────
        if isinstance(value, (str, int, float, bool)):
            scalar_props[field_name] = value
        elif isinstance(value, dict):
            _count_stringified_submodel(field_info)
            log.warning(
                "_write_model_fields: flattening unexpected dict value at "
                "field_path=%r to a string (Neo4j cannot store nested Maps)",
                field_path,
            )
            scalar_props[field_name] = _stringify_if_dict(value)

    # ── Level 3: instance_relationships ──────────────────────────────────
    await _apply_instance_relationships(
        sink=sink,
        instance=instance,
        src_mi_uid=parent_uid,
        src_label=parent_label,
        prov=prov,
    )

    # Batch-SET all scalar properties on the parent node
    if scalar_props:
        await sink.set_instance_properties(parent_label, parent_uid, scalar_props)


async def _merge_labeled_entity(
    sink: ExtractionSink, label: str, value: str, prov: Provenance
) -> str:
    """
    MERGE a :LabeledEntity node with the given label and value; returns its uid.

    The tenant is folded into the ``uid`` (see :func:`make_instance_uid` for
    the rationale) so entities never merge across tenants; the node's
    ``(label, normalized_value)`` uniqueness is therefore only enforced
    *within* a tenant.
    """
    normalized = _normalize(value)
    uid = _make_uid("le", prov.tenant_id, label, normalized)
    await sink.merge_labeled_entity(uid, label, value, normalized, prov)
    return uid


async def _apply_field_relationships(
    sink: ExtractionSink,
    instance: BaseModel,
    entity_nodes: dict[str, str],
    field_path_prefix: str,
) -> None:
    """
    Apply Level 2 field_relationships: for each field that declares field_relationships,
    MERGE the specified relationships between the source LabeledEntity and the target
    LabeledEntity (if both are present in entity_nodes).

    Recurses into nested models.
    """
    if not hasattr(instance, "model_fields"):
        return

    for field_name, field_info in instance.model_fields.items():
        value = getattr(instance, field_name, None)
        if value is None:
            continue

        field_path = f"{field_path_prefix}.{field_name}" if field_path_prefix else field_name
        relationships = _get_field_relationships(field_info)

        if relationships:
            src_uid = entity_nodes.get(field_path)
            if src_uid:
                for rel_def in relationships:
                    to_field = rel_def.get("to_field", "")
                    rel_type = rel_def.get("rel_type", "RELATED_TO")
                    # Build target field path (sibling field, same prefix)
                    if field_path_prefix:
                        target_path = f"{field_path_prefix}.{to_field}"
                    else:
                        target_path = to_field
                    tgt_uid = entity_nodes.get(target_path)
                    if tgt_uid:
                        await sink.link_field_relationship(src_uid, tgt_uid, rel_type)
                        log.debug(
                            "_apply_field_relationships: %s -[%s]-> %s",
                            field_path,
                            rel_type,
                            target_path,
                        )
                    else:
                        log.debug(
                            "_apply_field_relationships: target field %r not in entity_nodes, "
                            "skipping relationship %s",
                            target_path,
                            rel_type,
                        )

        # Recurse into nested models
        if isinstance(value, BaseModel):
            await _apply_field_relationships(sink, value, entity_nodes, field_path)
        elif isinstance(value, list):
            for i, item in enumerate(value):
                if isinstance(item, BaseModel):
                    await _apply_field_relationships(sink, item, entity_nodes, f"{field_path}[{i}]")


async def _apply_instance_relationships(
    sink: ExtractionSink,
    instance: BaseModel,
    src_mi_uid: str,
    *,
    src_label: str = "ModelInstance",
    prov: Provenance,
) -> None:
    """
    Level 3 — Instance Key Relationships.

    For each field in *instance* that declares ``instance_relationships``,
    MERGE the target ModelInstance node (identified by its composite key)
    and MERGE the typed relationship (src_mi)-[:REL_TYPE]->(tgt_mi).

    This enables cross-StructureNode references: when VariationCodeModel lists
    condition_ids=['1','2'], two ConditionModel shell nodes are created/merged
    here with deterministic UIDs.  When ConditionModel is later extracted in a
    child section, its _write_model_fields call will MERGE the same node and
    populate the remaining fields (description, etc.).

    Parameters
    ----------
    sink:
        Open extraction sink.
    instance:
        Pydantic model instance whose fields are inspected for instance_relationships.
    src_mi_uid:
        UID of the ModelInstance (or ExtractionResult) node that *owns* this
        instance — it becomes the source of the typed relationship.
    src_label:
        Label of that node (``"ModelInstance"`` or ``"ExtractionResult"``).
    prov:
        Provenance stamped on the target shells.
    """
    _check_parent_label(src_label)
    if not hasattr(instance, "model_fields"):
        return

    for field_name, field_info in instance.model_fields.items():
        rel_defs = _get_instance_relationships(field_info)
        if not rel_defs:
            continue

        value = getattr(instance, field_name, None)
        if value is None:
            continue

        for rel_def in rel_defs:
            target_model: str = rel_def.get("target_model", "")
            join_via: dict[str, str] = rel_def.get("join_via", {})
            rel_type: str = rel_def.get("rel_type", "RELATED_TO")

            if not target_model or not join_via:
                log.warning(
                    "_apply_instance_relationships: campo %r tiene rel_def incompleto: %r",
                    field_name,
                    rel_def,
                )
                continue

            # ── Separar join_via en campo fan-out (la lista anotada) y campos fijos ──
            fixed_key_fields: dict[str, str] = {}
            fanout_remote_field: str | None = None

            empty_join_key = False
            for local_field, remote_field in join_via.items():
                if local_field == field_name:
                    # El campo anotado es la lista → fan-out
                    fanout_remote_field = remote_field
                else:
                    # Campo escalar fijo de la misma instancia
                    fixed_val = getattr(instance, local_field, None)
                    if (
                        fixed_val is None or str(fixed_val).strip() == ""
                    ):  # Si es empty string o none
                        log.warning(
                            "_apply_instance_relationships: campo fijo %r es None, "
                            "no se crearán relaciones para %r → %r",
                            local_field,
                            field_name,
                            rel_def,
                        )
                        empty_join_key = True
                        break
                    else:
                        fixed_key_fields[remote_field] = _normalize(str(fixed_val))
            if empty_join_key:
                continue
            if fanout_remote_field is None:
                log.warning(
                    "_apply_instance_relationships: join_via de campo %r no incluye "
                    "el propio campo como clave fan-out; skipping rel_def %r",
                    field_name,
                    rel_def,
                )
                continue

            # ── Fan-out: un ModelInstance target por cada item de la lista ──
            items = value if isinstance(value, list) else [value]
            for item in items:
                if item is None:
                    continue

                tgt_key_fields: dict[str, str] = {
                    **fixed_key_fields,
                    fanout_remote_field: _normalize(str(item)),
                }
                tgt_uid = _make_instance_uid(target_model, tgt_key_fields, prov.tenant_id)

                # MERGE del nodo target (shell con solo las keys si es nuevo)
                await sink.merge_instance_shell(tgt_uid, target_model, tgt_key_fields, prov)
                # MERGE de la relación (src)-[:REL_TYPE]->(tgt)
                await sink.link_instance_relationship(src_label, src_mi_uid, tgt_uid, rel_type)
                log.debug(
                    "_apply_instance_relationships: %s -[%s]-> %s(%r)",
                    src_mi_uid[:8],
                    rel_type,
                    target_model,
                    tgt_key_fields,
                )


async def write_extraction_subgraph(
    node_full_id: str,
    composite_instance: BaseModel,
    primary_model_class: str,
    complementary_model_classes: list[str],
    document_name: str,
    extraction_uid: str,
    *,
    shared_transaction: bool = False,
) -> None:
    """
    Write the complete extraction subgraph for one StructureNode.

    Creates:
      (:StructureNode)-[:HAS_EXTRACTION]->(:ExtractionResult)
      + all entity nodes and relationships derived from the composite instance.

    Idempotent: uses MERGE for all entity nodes. ExtractionResult is re-created
    fresh (existing one for this node is deleted first). One sink = one engine
    session for the whole write.

    Parameters
    ----------
    node_full_id:
        The StructureNode.id composite key.
    composite_instance:
        Populated instance of the composite Pydantic schema.
    primary_model_class:
        Name of the primary CatalogModel.
    complementary_model_classes:
        Names of complementary CatalogModel classes.
    document_name:
        Document.name for provenance.
    extraction_uid:
        Deterministic UID for the ExtractionResult node.
    shared_transaction:
        Write the whole subgraph in ONE transaction (the tabular writer does): either all of it
        is written or none, and a transient engine error (a deadlock with another row over a
        shared node) repeats the whole subgraph (``store.extraction.retry_shared_transaction``,
        within the tabular budget). The failed attempt rolled back entirely, so the repeat finds
        no ExtractionResult of its own to delete. Only for a store that supports it (SQL, Neo4j);
        any other store writes as usual.

    Raises
    ------
    RuntimeError
        If the StructureNode does not exist or has no tenant.
    GraphError
        If the engine fails.
    """
    extraction = get_graph_store().extraction
    if not (shared_transaction and getattr(extraction, "supports_shared_transaction", False)):
        await _write_extraction_subgraph_once(
            node_full_id,
            composite_instance,
            primary_model_class,
            complementary_model_classes,
            document_name,
            extraction_uid,
            shared_transaction=False,
        )
        return

    # Each attempt counts its losses apart: only those of the attempt that commits count
    # (a repeated row is not lost twice, and a row that is never written loses nothing more)
    attempt_losses = LossCounter()

    async def attempt() -> None:
        nonlocal attempt_losses
        attempt_losses = LossCounter()
        with collecting(attempt_losses):
            await _write_extraction_subgraph_once(
                node_full_id,
                composite_instance,
                primary_model_class,
                complementary_model_classes,
                document_name,
                extraction_uid,
                shared_transaction=True,
            )

    await extraction.retry_shared_transaction(attempt)
    for key, count in attempt_losses.items():
        record_loss(key, count)


async def _write_extraction_subgraph_once(
    node_full_id: str,
    composite_instance: BaseModel,
    primary_model_class: str,
    complementary_model_classes: list[str],
    document_name: str,
    extraction_uid: str,
    *,
    shared_transaction: bool,
) -> None:
    """One attempt of :func:`write_extraction_subgraph`."""
    timestamp = datetime.now(UTC).isoformat()
    sink_kwargs = {"shared_transaction": True} if shared_transaction else {}
    async with get_graph_store().extraction.sink(**sink_kwargs) as sink:
        # ── Guard: verify StructureNode exists, read its provenance ───────
        # tenant_id / created_by_user_id / job_id are stamped on the
        # StructureNode at Stage-2 ingestion time (see ingest/nodes.py) — read
        # them back here rather than threading them through the whole
        # extraction call stack. This is the single source of truth for "which
        # tenant does this extraction belong to".
        raw = await sink.read_node_provenance(node_full_id)
        if raw is None:
            raise RuntimeError(
                f"write_extraction_subgraph: StructureNode not found: {node_full_id!r}"
            )
        prov = _provenance(raw, node_full_id)

        # ── Idempotency: delete stale ExtractionResult subgraph ───────────
        await sink.delete_stale_extraction_result(node_full_id)

        # ── Create ExtractionResult node ──────────────────────────────────
        # A model from a specification theme records which theme and version produced it
        # (traceability); a built-in or path-loaded model has none.
        from scinr.newton.utils.theme_registry import get_theme_registry

        registry = get_theme_registry()
        theme = registry.theme_for_class(primary_model_class)
        trace = (
            {
                "theme_path": theme.path,
                "theme_version": registry.theme_version(theme.path),
                "spec_hash": theme.spec_hash,
            }
            if theme is not None and theme.spec_hash is not None
            else {}
        )
        await sink.create_extraction_result(
            node_full_id,
            extraction_uid,
            document_name,
            primary_model_class,
            timestamp,
            prov,
            **trace,
        )

        # ── Link primary CatalogModel ─────────────────────────────────────
        await sink.link_catalog_model(
            extraction_uid,
            registry.catalog_tenant_for_class(primary_model_class),
            primary_model_class,
            primary=True,
        )

        # ── Link complementary CatalogModels that were actually extracted ─
        # Only write USES_COMPLEMENTARY_MODEL for Optional[BaseModel] fields
        # where the LLM actually returned a non-None value. Required (primary)
        # fields are skipped because type(None) is not among their Union args.
        for field_name, field_info in composite_instance.model_fields.items():
            ann = field_info.annotation
            args = typing.get_args(ann)
            if type(None) not in args:
                continue  # required field — not a complementary model slot
            model_arg = next(
                (
                    a
                    for a in args
                    if a is not type(None) and isinstance(a, type) and hasattr(a, "model_fields")
                ),
                None,
            )
            if model_arg is None:
                continue  # not a BaseModel field
            value = getattr(composite_instance, field_name, None)
            if value is None:
                continue  # LLM returned None — do not write the relationship
            # Actually extracted — write the relationship
            await sink.link_catalog_model(
                extraction_uid,
                registry.catalog_tenant_for_class(model_arg.__name__),
                model_arg.__name__,
                primary=False,
            )

        # ── Collect all entity nodes for Level 2 relationship resolution ──
        entity_nodes: dict[str, str] = {}  # field_path → labeled_entity_uid

        # ── Write fields from the composite instance ──────────────────────
        await _write_model_fields(
            sink=sink,
            instance=composite_instance,
            parent_uid=extraction_uid,
            parent_label="ExtractionResult",
            field_path_prefix="",
            entity_nodes=entity_nodes,
            depth=0,
            prov=prov,
        )

        # ── Level 2: resolve field_relationships ──────────────────────────
        await _apply_field_relationships(
            sink=sink,
            instance=composite_instance,
            entity_nodes=entity_nodes,
            field_path_prefix="",
        )

    log.info(
        "write_extraction_subgraph: wrote ExtractionResult %s for node %r (%d entity nodes)",
        extraction_uid,
        node_full_id,
        len(entity_nodes),
    )


# ---------------------------------------------------------------------------
# Shared nodes of a batch of rows, written once before the rows
# ---------------------------------------------------------------------------

#: Calls of one prewrite transaction (the rest go in the next one), to bound its size.
PREWRITE_CALLS_PER_TRANSACTION = 1000

#: Sink calls that MERGE a node other rows can reach too, and the argument naming that node.
_SHARED_NODE_ARG = {
    "merge_keyed_instance": "child_uid",
    "merge_instance_shell": "tgt_uid",
    "merge_labeled_entity": "uid",
}
#: Sink calls that write on, or link from, an existing node: (argument naming the node it
#: starts from, argument naming the node it links to or ``None``).
_FROM_NODE_ARGS = {
    "link_reference": ("parent_uid", "le_uid"),
    "link_instance_relationship": ("src_uid", "tgt_uid"),
    "set_instance_properties": ("parent_uid", None),
    "link_field_relationship": ("src_uid", "tgt_uid"),
}


class _RecordingSink:
    """An extraction sink that writes nothing and keeps every call a traversal makes."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __getattr__(self, name: str) -> Any:
        import inspect

        from scinr.newton.graph.sinks import ExtractionSink

        signature = inspect.signature(getattr(ExtractionSink, name))

        async def record(*args: Any, **kwargs: Any) -> None:
            bound = signature.bind(None, *args, **kwargs)
            bound.apply_defaults()
            arguments = dict(bound.arguments)
            arguments.pop("self", None)
            self.calls.append((name, arguments))

        return record


async def prewrite_shared_nodes(rows: list[tuple[str, BaseModel]]) -> int:
    """Write, once and before the rows themselves, the nodes two or more *rows* share.

    The tabular writer writes each row in its own transaction and several rows at once. A
    row keeps its locks until it commits, so rows that MERGE the same node (the organisation
    or substance a whole sheet repeats) and append their job to its provenance would take
    turns on it, or deadlock. Written here first, those nodes already carry this job's
    provenance, properties and links when the rows write: a row's MERGE only matches them and
    its conditional SET writes nothing, so the rows no longer wait on each other.

    Only writes that two or more rows make: each of those rows writes them again in its own
    transaction (idempotently), so the prewrite adds nothing a successful row would not
    write. A write can outlive its rows only when every row that makes it fails (for
    example all the rows of the batch); then no ``ExtractionResult`` reaches its nodes and
    ``collect_orphans()`` removes them. A write left out here, or a prewrite that fails,
    costs contention, not data. Only for a store with ``prewrites_shared_nodes`` (Neo4j).

    Args:
        rows: ``(StructureNode id, composite instance)`` of each row with a model, in order.
            The provenance of the first row is used for all of them (the rows of one sheet
            come from the same job).

    Returns:
        Number of sink calls written (0 when nothing is shared, or the store does not
        prewrite).

    Raises:
        GraphError: If the engine fails (after the store's retries).
    """
    extraction = get_graph_store().extraction
    if len(rows) < 2 or not getattr(extraction, "prewrites_shared_nodes", False):
        return 0
    async with extraction.sink() as sink:
        raw = await sink.read_node_provenance(rows[0][0])
    if raw is None:
        return 0  # the rows fail on their own, with the error of a missing StructureNode
    prov = _provenance(raw, rows[0][0])

    # 1. Record what each row would write (no losses are counted outside the writer's collector)
    per_row: list[list[tuple[str, dict[str, Any]]]] = []
    for _, composite in rows:
        recorder = _RecordingSink()
        entity_nodes: dict[str, str] = {}
        await _write_model_fields(
            sink=recorder,  # type: ignore[arg-type]
            instance=composite,
            parent_uid="",
            parent_label="ExtractionResult",
            field_path_prefix="",
            entity_nodes=entity_nodes,
            depth=0,
            prov=prov,
        )
        await _apply_field_relationships(
            sink=recorder,  # type: ignore[arg-type]
            instance=composite,
            entity_nodes=entity_nodes,
            field_path_prefix="",
        )
        per_row.append(recorder.calls)

    # 2. The nodes two or more rows reach
    rows_per_node: dict[str, int] = {}
    for calls in per_row:
        for uid in {
            args[_SHARED_NODE_ARG[name]] for name, args in calls if name in _SHARED_NODE_ARG
        }:
            rows_per_node[uid] = rows_per_node.get(uid, 0) + 1
    shared = {uid for uid, count in rows_per_node.items() if count >= 2}
    if not shared:
        return 0

    # 3. The calls that write those nodes, their properties and the links between them, as
    #    each row would make them (a shared child of the row's own node becomes a shell)
    def candidates(calls: list[tuple[str, dict[str, Any]]]) -> list[tuple[str, dict[str, Any]]]:
        out: list[tuple[str, dict[str, Any]]] = []
        for name, args in calls:
            if name == "merge_keyed_instance":
                if args["parent_uid"] in shared:
                    out.append((name, args))  # links the shared parent to its child
                elif args["child_uid"] in shared:
                    # The parent is the row's own node: only the shared child is written here
                    shell = {k: args[k] for k in ("model_class", "key_fields", "prov")}
                    out.append(("merge_instance_shell", {"tgt_uid": args["child_uid"], **shell}))
            elif name in ("merge_instance_shell", "merge_labeled_entity"):
                if args[_SHARED_NODE_ARG[name]] in shared:
                    out.append((name, args))
            elif name in _FROM_NODE_ARGS and args[_FROM_NODE_ARGS[name][0]] in shared:
                out.append((name, args))
        return out

    def call_key(name: str, args: dict[str, Any]) -> str:
        return repr((name, sorted(args.items())))

    per_row_candidates = [candidates(calls) for calls in per_row]
    # 4. Only the calls two or more rows make: a call of a single row stays in that row, so a
    #    row that fails leaves nothing of its own behind
    rows_per_call: dict[str, int] = {}
    for row_calls in per_row_candidates:
        for key in {call_key(name, args) for name, args in row_calls}:
            rows_per_call[key] = rows_per_call.get(key, 0) + 1
    # A link needs the node it points to: the call that merges that node goes first (a link
    # to a node that is not there matches nothing). The rows that make the link merge it too.
    creating: dict[str, tuple[str, dict[str, Any]]] = {}
    for calls in per_row:
        for name, args in calls:
            if name in ("merge_instance_shell", "merge_labeled_entity"):
                creating.setdefault(args[_SHARED_NODE_ARG[name]], (name, args))
    selected: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()

    def add(name: str, args: dict[str, Any]) -> None:
        key = call_key(name, args)
        if key not in seen:
            seen.add(key)
            selected.append((name, args))

    for row_calls in per_row_candidates:
        for name, args in row_calls:
            if rows_per_call[call_key(name, args)] < 2:
                continue
            target_arg = _FROM_NODE_ARGS.get(name, (None, None))[1]
            target = args[target_arg] if target_arg else None
            if target is not None and target in creating:
                add(*creating[target])
            add(name, args)

    # 5. Written in transactions of bounded size, each one repeated whole on a transient error
    for start in range(0, len(selected), PREWRITE_CALLS_PER_TRANSACTION):
        chunk = selected[start : start + PREWRITE_CALLS_PER_TRANSACTION]

        async def write_chunk(chunk: list[tuple[str, dict[str, Any]]] = chunk) -> None:
            async with extraction.sink(shared_transaction=True) as tx_sink:
                for name, args in chunk:
                    await getattr(tx_sink, name)(**args)

        await extraction.retry_shared_transaction(write_chunk)
    log.info(
        "prewrite_shared_nodes: %d node(s) shared by two or more of %d rows, %d call(s) written",
        len(shared),
        len(rows),
        len(selected),
    )
    return len(selected)


async def write_triple_subgraph(
    node_full_id: str,
    triple_instance: BaseModel,
    document_name: str,
    extraction_uid: str,
) -> None:
    """
    Write the Triple extraction subgraph for one StructureNode.

    Used for nodes where ModelDecision.matched_model_class IS NULL (no specific
    domain model matched). Extracts all subject-predicate-object statements and
    represents them as a graph of :Entity nodes.

    Graph produced:
      (:StructureNode)-[:HAS_EXTRACTION]->(:ExtractionResult {model_class: "Triple"})
      (:ExtractionResult)-[:HAS_ENTITY]->(:Entity {value, normalized_value, uid})
      (:Entity {subject})-[:NORMALIZED_PRED {predicate_raw}]->(:Entity {object})

    Entity nodes are per-tenant singletons (MERGEd by uid = hash of tenant_id +
    normalized_value) — they are reused across extractions of the same tenant
    for the same canonical value, never across tenants. The ExtractionResult
    and its HAS_ENTITY relationships are re-created fresh on each run (idempotent
    via DELETE of the old ExtractionResult).

    Parameters
    ----------
    node_full_id:
        The StructureNode.id composite key.
    triple_instance:
        Populated instance of the Triple Pydantic model (has a `triples` field
        which is a list of TripleItem objects, each with subject/predicate/object).
    document_name:
        Document.name for provenance.
    extraction_uid:
        Deterministic UID for the ExtractionResult node.

    Raises
    ------
    RuntimeError
        If the StructureNode does not exist or has no tenant.
    GraphError
        If the engine fails.
    """
    timestamp = datetime.now(UTC).isoformat()

    # Collect all TripleItem instances from the `triples` field
    triple_items = getattr(triple_instance, "triples", None) or []
    async with get_graph_store().extraction.sink() as sink:
        # ── Guard: verify StructureNode exists, read its provenance ───────
        # (see write_extraction_subgraph for why provenance is read back here)
        raw = await sink.read_node_provenance(node_full_id)
        if raw is None:
            raise RuntimeError(f"write_triple_subgraph: StructureNode not found: {node_full_id!r}")
        prov = _provenance(raw, node_full_id)

        # ── Idempotency: delete stale ExtractionResult ────────────────────
        await sink.delete_triple_extraction_result(node_full_id)

        # ── Create new ExtractionResult node ──────────────────────────────
        await sink.create_triple_extraction_result(
            node_full_id, extraction_uid, document_name, timestamp, prov
        )

        # ── Process each TripleItem ────────────────────────────────────────
        for item in triple_items:
            subject_val = getattr(item, "subject", None)
            predicate_val = getattr(item, "predicate", None)
            object_val = getattr(item, "object", None)

            if not subject_val or not predicate_val or not object_val:
                log.warning(
                    "write_triple_subgraph: skipping incomplete triple "
                    "(subject=%r, predicate=%r, object=%r) for node %r",
                    subject_val,
                    predicate_val,
                    object_val,
                    node_full_id,
                )
                continue

            # Normalize and build UIDs (tenant folded in — see make_instance_uid)
            subj_norm = _normalize(subject_val)
            obj_norm = _normalize(object_val)
            subj_uid = _make_uid("entity", prov.tenant_id, subj_norm)
            obj_uid = _make_uid("entity", prov.tenant_id, obj_norm)
            rel_type = _normalize_rel_type(predicate_val)

            await sink.merge_entity(subj_uid, subject_val, subj_norm, prov)
            await sink.merge_entity(obj_uid, object_val, obj_norm, prov)

            # Link subject and object to ExtractionResult via HAS_ENTITY
            await sink.link_triple_entity(extraction_uid, subj_uid, "subject")
            await sink.link_triple_entity(extraction_uid, obj_uid, "object")

            # MERGE the predicate relationship between subject and object entities
            await sink.merge_predicate(subj_uid, obj_uid, rel_type, predicate_val)

    log.info(
        "write_triple_subgraph: wrote ExtractionResult %s for node %r (%d triples)",
        extraction_uid,
        node_full_id,
        len(triple_items),
    )
