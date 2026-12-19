"""
tabular/graph_writer.py — domain side of the tabular subgraph: no Cypher.

This module holds the traversal of a sheet (:func:`write_tabular_subgraph`): ids,
batches of rows, the normalization passes, the composite instantiation and the
per-row extraction. It emits one :class:`~scinr.newton.graph.sinks.TabularSink`
call per statement, in the order the statements are executed; the Cypher is in
``graph/neo4j/tabular.py`` (``store.tabular.sink()``). The Cypher-free row logic
(routing, normalization keys, composite instantiation) is in
:mod:`scinr.newton.tabular.rows`.

Memory: at most one batch of ``_ROW_BATCH_SIZE`` rows is alive at a time (plus
O(unique normalization keys) on the normalization path); the sink never
accumulates rows. The row writes run with at most ``tabular_row_writers`` (configuration)
concurrent tasks per sheet.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from scinr.newton.config import get_config
from scinr.newton.entity_extraction.graph_mapper import (
    prewrite_shared_nodes,
    write_extraction_subgraph,
)
from scinr.newton.exceptions import ConfigurationError
from scinr.newton.graph import get_graph_store
from scinr.newton.graph.sinks import link_raw_column_values, replace_raw_extraction_results
from scinr.newton.graph.types import RawColumnLink, RawExtractionRow, RowData, TableNode
from scinr.newton.ingest.nodes import make_structure_node_id
from scinr.newton.losses import UNMAPPED_COLUMNS, LossCounter, collecting
from scinr.newton.tabular.normalization.detector import (
    get_normalization_specs,
    instance_has_normalizable_fields,
)
from scinr.newton.tabular.normalization.models import NormalizationEntry
from scinr.newton.tabular.reader import preamble_text, row_to_markdown
from scinr.newton.tabular.rows import (
    _ROW_BATCH_SIZE,
    RowBatchFactory,
    RowSchema,
    _build_normalization_dedup_map,
    _build_row_dict,
    _instantiate_composite_plain,
    _instantiate_composite_with_normalization,
    _sanitize_rel_type,
    compute_row_normalization_keys,
    resolve_row_schema,
)
from scinr.newton.utils.theme_registry import catalog_tenants_for
from scinr.newton.utils.uid import make_uid

if TYPE_CHECKING:
    from scinr.newton.annotation.models import AnnotationDecision
    from scinr.newton.graph.sinks import TabularSink
    from scinr.newton.tabular.models import ColumnMapping
    from scinr.newton.tabular.normalization.engine import NormalizationEngine
    from scinr.newton.tabular.state import TabularFileData

logger = logging.getLogger(__name__)

_RAW_VALUE_MAX_CHARS = 500


@dataclass
class SheetWriteOutcome:
    """What a sheet write could not write: counts and error types, never row content.

    ``write_tabular_subgraph`` fills it (``outcome=``) while it writes; the caller reads it
    afterwards. A row counts once in ``rows_failed`` however many of its columns failed;
    ``columns_failed`` counts the raw-path columns that were not written.

    ``losses`` accumulates what the write could not keep without failing a row (normalization
    keys without an answer, submodels stored as text...; see ``scinr.newton.losses``). The
    normalization engine, the row helpers and (through ``losses.collecting``) the graph mapper
    increment it.
    """

    rows_failed: int = 0
    columns_failed: int = 0
    error_types: Counter[str] = field(default_factory=Counter)
    losses: LossCounter = field(default_factory=LossCounter)

    def row_failed(self, error_type: str) -> None:
        self.rows_failed += 1
        self.error_types[error_type] += 1

    def column_failed(self, error_type: str) -> None:
        self.columns_failed += 1
        self.error_types[error_type] += 1


def _unmapped_columns(headers: list[str], mapping: ColumnMapping) -> list[str]:
    """Headers that no model field takes: only ``__extra__`` / low-confidence entries, or none.

    Same rule as the row router (``rows._route_row_values``): those columns do not reach the
    model, only the row description.
    """
    used = {
        m.column_name
        for m in mapping.mappings
        if m.model_field_name != "__extra__" and m.confidence != "low"
    }
    return [h for h in headers if h not in used]


def _column_mapping_properties(mapping: ColumnMapping, unmapped: list[str]) -> dict[str, Any]:
    """``ModelDecision`` properties that record the column -> field assignment.

    ``column_mapping`` is JSON ``{column: [{field, target_model, confidence}]}``;
    ``unmapped_columns`` the columns that no model field takes.
    """
    by_column: dict[str, list[dict[str, str]]] = {}
    for m in mapping.mappings:
        by_column.setdefault(m.column_name, []).append(
            {
                "field": m.model_field_name,
                "target_model": m.target_model,
                "confidence": m.confidence,
            }
        )
    return {
        "column_mapping": json.dumps(by_column, ensure_ascii=False),
        "unmapped_columns": unmapped,
    }


async def write_tabular_subgraph(
    doc_path: str,
    document_name: str,
    resolved_version: int,
    sheet: TabularFileData,
    row_batches: RowBatchFactory,
    sheet_index: int,
    decision: AnnotationDecision,
    mapping: ColumnMapping,
    update_mode: bool = False,
    theme: str = "default",
    sheet_page_id: str = "",
    *,
    tenant_id: str,
    outcome: SheetWriteOutcome | None = None,
    tried_themes: list[str] | None = None,
) -> str:
    """Write the complete Table + Row subgraph for one sheet.

    Parameters
    ----------
    tenant_id : Stored tenant key of the owning :Document (``utils.tenancy``
        normalization already applied). Selects the :Document and prefixes the
        Table id, so every Row / InfoUnit / ExtractionResult id derived from it
        is tenant-scoped.
    row_batches : Factory of streaming passes over the sheet's data rows (see
        :data:`RowBatchFactory`). The rows are never held all at once: memory
        is O(one batch of ``_ROW_BATCH_SIZE`` rows), plus O(unique normalization
        keys) on the normalization path. The underlying file must not change
        while this runs.
    theme : The detected thematic domain path for this sheet (e.g.
        "pharmaceutical_quality"). Written to the Table node and all Row nodes
        as the ``theme`` property. Defaults to "default".
    sheet_page_id : Document-store page_id for this sheet, or "" when no storage backend.
    tried_themes : The themes whose models the decision was offered, in order (the last is
        *theme*); stored on the ``ModelDecision`` node as ``tried_themes``. ``None`` = not stored.
    outcome : Filled with the rows and columns that could not be written (a failed row
        is logged and the sheet goes on, so the return value alone does not tell).
        ``None`` = not reported.

    Steps:
    1. Compute composite IDs for Table and Rows.
    2. (update_mode) delete existing Table + Row subgraph.
    3. Create the Table StructureNode under the tenant's Document (``sink.create_table``).
    4. write_annotation() for the Table (creates ModelDecision + full subgraph).
    5. Compute ModelDecision UID (for linking Row nodes to same MD node).
    6. Resolve model class for extraction (if decision.matched_model_class is not None).
    7. Process rows in batches of _ROW_BATCH_SIZE:
       a. ``sink.write_row_batch``: create Row nodes + InfoUnits + HAS_MODEL_DECISION links.
       b. write_extraction_subgraph() per row (or the raw row extraction if no model).

    Returns table_composite_id.

    Raises:
        RuntimeError: If the owning Document does not exist.
        GraphError: If the engine fails.
    """
    store = get_graph_store()
    table_node_id = f"table_{sheet_index + 1}"
    table_composite_id = make_structure_node_id(
        tenant_id, doc_path, resolved_version, table_node_id
    )
    headers = sheet["headers"]
    if outcome is None:
        outcome = SheetWriteOutcome()
    # What the reader could not keep of the sheet (preamble rows, ragged rows, formulas...).
    outcome.losses.merge(sheet.get("losses"))

    # Step 2: delete existing subgraph if update_mode
    if update_mode:
        await store.tabular.delete_tabular_subgraph(
            doc_path, resolved_version, sheet_index, tenant_id=tenant_id
        )

    async with store.tabular.sink() as sink:
        # Step 3: create Table StructureNode and link to Document.
        await sink.create_table(
            TableNode(
                id=table_composite_id,
                node_id=table_node_id,
                title=sheet["sheet_name"],
                order=sheet_index + 1,
                theme=theme,
                col_count=len(headers),
                row_count=sheet["total_rows"],
                doc_key=(tenant_id, doc_path, resolved_version),
                page_id=sheet_page_id,
                preamble=preamble_text(sheet.get("preamble")) or None,
                hidden=bool(sheet.get("hidden")),
            )
        )
        logger.info("write_tabular_subgraph: Table node created: %s", table_composite_id)

        # Step 4: write ModelDecision on the Table (full subgraph via write_annotation)
        classes = [decision.matched_model_class] if decision.matched_model_class else []
        classes += [cm.model_class for cm in decision.complementary_models]
        decision_properties: dict[str, Any] = {}
        if tried_themes:
            decision_properties["tried_themes"] = list(tried_themes)
        if decision.matched_model_class is not None:
            # With no model every column goes to the raw path: nothing is "unmapped" then.
            unmapped = _unmapped_columns(headers, mapping)
            outcome.losses.add(UNMAPPED_COLUMNS, len(unmapped))
            decision_properties.update(_column_mapping_properties(mapping, unmapped))
        await store.annotation.write_annotation(
            table_composite_id,
            decision,
            document_name,
            catalog_tenants=catalog_tenants_for(classes),
            decision_properties=decision_properties,
        )

        # Step 5: compute ModelDecision UID for linking Row nodes
        decision_uid = make_uid(
            "model_decision",
            table_composite_id,
            decision.matched_model_class if decision.matched_model_class is not None else "null",
        )

        # Step 6: resolve model class and build composite schema (once, reused for all rows)
        schema = resolve_row_schema(decision)
        primary_cls = schema.primary_cls if schema is not None else None
        composite_cls = schema.composite_cls if schema is not None else None
        primary_field_name = schema.primary_field_name if schema is not None else None
        comp_class_names: list[str] = schema.comp_class_names if schema is not None else []
        comp_cls_map: dict[str, type] = schema.comp_cls_map if schema is not None else {}

        # Step 7: process rows — bifurcate based on normalization
        cfg = get_config()
        has_normalization = uses_tabular_normalization(schema, cfg)

        write_kwargs = dict(
            sink=sink,
            table_composite_id=table_composite_id,
            headers=headers,
            row_batches=row_batches,
            decision_uid=decision_uid,
            decision=decision,
            mapping=mapping,
            primary_cls=primary_cls,
            composite_cls=composite_cls,
            primary_field_name=primary_field_name,
            comp_class_names=comp_class_names,
            comp_cls_map=comp_cls_map,
            document_name=document_name,
            theme=theme,
            sheet_page_id=sheet_page_id,
            outcome=outcome,
        )
        if has_normalization:
            logger.info(
                "tabular: using normalization-first write path for '%s' sheet '%s' (%d rows)",
                doc_path,
                sheet["sheet_name"],
                sheet["total_rows"],
            )
            total_rows = await _write_tabular_with_normalization(**write_kwargs)
        else:
            total_rows = await _write_rows_in_batches(**write_kwargs)

    logger.info(
        "write_tabular_subgraph: complete for '%s' sheet '%s' (%d rows)",
        doc_path,
        sheet["sheet_name"],
        total_rows,
    )
    return table_composite_id


# ── Batch row writer ──────────────────────────────────────────────────────────


async def _write_rows_in_batches(
    sink: TabularSink,
    table_composite_id: str,
    headers: list[str],
    row_batches: RowBatchFactory,
    decision_uid: str,
    decision: AnnotationDecision,
    mapping: ColumnMapping,
    primary_cls,
    composite_cls,
    primary_field_name: str | None,
    comp_class_names: list[str],
    comp_cls_map: dict[str, type],
    document_name: str,
    theme: str,
    sheet_page_id: str,
    outcome: SheetWriteOutcome | None = None,
) -> int:
    """Standard write path: stream the rows in batches of ``_ROW_BATCH_SIZE``.

    Returns the number of rows written.
    """
    batch_start = 0
    for batch in row_batches(_ROW_BATCH_SIZE):
        await _write_row_batch(
            sink=sink,
            table_composite_id=table_composite_id,
            headers=headers,
            rows_batch=batch,
            batch_start_index=batch_start,
            decision_uid=decision_uid,
            decision=decision,
            mapping=mapping,
            primary_cls=primary_cls,
            composite_cls=composite_cls,
            primary_field_name=primary_field_name,
            comp_class_names=comp_class_names,
            comp_cls_map=comp_cls_map,
            document_name=document_name,
            theme=theme,
            sheet_page_id=sheet_page_id,
            outcome=outcome,
        )
        logger.debug(
            "tabular: wrote batch rows %d-%d",
            batch_start + 1,
            batch_start + len(batch),
        )
        batch_start += len(batch)
    return batch_start


async def _run_bounded(
    items: Iterable[Any],
    worker: Callable[[Any], Awaitable[None]],
    limit: int,
) -> None:
    """Run ``worker(item)`` for every item with at most *limit* tasks alive at once.

    Unlike ``asyncio.gather(*[create_task(...) for item in items])`` the tasks are
    created lazily, so the number of live task objects (and of coroutine frames
    holding their arguments) does not grow with the number of items. The first
    failure is raised and the tasks still running are cancelled.
    """

    def _raise_first_error(done: set[asyncio.Task]) -> None:
        # Retrieve every exception (avoids "never retrieved" warnings), raise the first.
        errors = [t.exception() for t in done if not t.cancelled() and t.exception() is not None]
        if errors:
            raise errors[0]

    pending: set[asyncio.Task] = set()
    try:
        for item in items:
            if len(pending) >= limit:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                _raise_first_error(done)
            pending.add(asyncio.create_task(worker(item)))
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            _raise_first_error(done)
    except BaseException:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        raise


def uses_tabular_normalization(schema: RowSchema | None, cfg: Any) -> bool:
    """Whether a sheet takes the normalization-first write path.

    Only when the rows have a model (*schema*), ``cfg.normalization_enabled`` is set and the
    primary or a resolved complementary class has a field with ``normalization_model: True``.
    """
    return (
        schema is not None
        and cfg.normalization_enabled
        and (
            instance_has_normalizable_fields(schema.primary_cls)
            or any(
                instance_has_normalizable_fields(schema.comp_cls_map[cn])
                for cn in schema.comp_class_names
                if schema.comp_cls_map.get(cn) is not None
            )
        )
    )


def tabular_normalization_llm(cfg: Any) -> Any:
    """The LLM of the tabular normalization: ``normalization_llm``, else ``llm``.

    Raises:
        ConfigurationError: Neither is configured.
    """
    norm_llm = cfg.normalization_llm or cfg.llm
    if norm_llm is None:
        raise ConfigurationError(
            "Tabular normalization requires an LLM, but none is configured. "
            "Pass llm=... to configure() or set MODEL_ID."
        )
    return norm_llm


async def normalize_unique_keys(
    dedup_map: dict[str, NormalizationEntry],
    cfg: Any,
    llm: Any,
    losses: LossCounter | None = None,
) -> NormalizationEngine:
    """Normalize the unique keys of *dedup_map* with *llm*; the results land in ``result_cache``.

    The keys are grouped by target type and list-ness (the LLM needs homogeneous batches) and
    sent in batches of ``cfg.normalization_batch_size``, each under the global
    ``get_llm_semaphore()``, with at most ``cfg.llm_concurrency`` batch tasks alive. A key
    that gets no answer (after the one-by-one retry) stays out of the cache and is counted in
    *losses* (``normalization_unanswered``).
    """
    from scinr.newton.tabular.normalization.engine import NormalizationEngine

    # Create engine (persists across all key batches)
    engine = NormalizationEngine(
        llm=llm,
        batch_size=cfg.normalization_batch_size,
        losses=losses,
    )

    # Group unique keys by (target_type, is_list): the LLM needs homogeneous batches
    keys_by_type: dict[tuple[type, bool], list[NormalizationEntry]] = {}
    for entry in dedup_map.values():
        keys_by_type.setdefault((entry.target_type, entry.is_list), []).append(entry)

    # Collect all key batches (lists of references to entries already in dedup_map)
    all_key_batches: list[tuple[list[NormalizationEntry], str]] = []
    for (target_type, is_list), type_entries in keys_by_type.items():
        type_name = f"{target_type.__name__}[]" if is_list else target_type.__name__
        for key_batch_start in range(0, len(type_entries), cfg.normalization_batch_size):
            key_batch = type_entries[
                key_batch_start : key_batch_start + cfg.normalization_batch_size
            ]
            all_key_batches.append((key_batch, type_name))

    # LLM normalization of the unique keys. Each batch takes the global
    # get_llm_semaphore() (not a local one) so that normalization calls share the
    # same bounded concurrency pool as every other Bedrock caller in the pipeline
    # (extraction, entity extraction, annotation), avoiding overshooting the botocore
    # connection pool when multiple documents/tables are processed in parallel.
    # The tasks themselves are created lazily (at most `llm_concurrency` alive: more
    # would only sit blocked on the semaphore), instead of one task per key batch up front.
    from scinr.newton.config import get_llm_semaphore

    async def _extract_key_batch(item: tuple[list[NormalizationEntry], str]) -> None:
        key_batch, type_name = item
        async with get_llm_semaphore():
            logger.info(
                "tabular: normalizing batch of %d keys (type: %s)",
                len(key_batch),
                type_name,
            )
            results = await engine.process_key_batch(key_batch)
            logger.info("tabular: normalization batch returned %d results", len(results))

    await _run_bounded(all_key_batches, _extract_key_batch, max(1, cfg.llm_concurrency))
    return engine


async def _write_tabular_with_normalization(
    sink: TabularSink,
    table_composite_id: str,
    headers: list[str],
    row_batches: RowBatchFactory,
    decision_uid: str,
    decision: AnnotationDecision,
    mapping: ColumnMapping,
    primary_cls: type,
    composite_cls: type,
    primary_field_name: str,
    comp_class_names: list[str],
    comp_cls_map: dict[str, type],
    document_name: str,
    theme: str,
    sheet_page_id: str,
    outcome: SheetWriteOutcome | None = None,
) -> int:
    """Write all rows using normalization-first batching, streaming the rows.

    Three sequential passes over the sheet, none of which keeps more than one
    batch of rows (memory is O(batch + unique normalization keys)):

    B. Scan: for every row compute its normalization keys
       (:func:`compute_row_normalization_keys`) and fill the global dedup map
       ``unique_key -> NormalizationEntry`` (no row indices are kept).
    -. Normalize: the LLM normalizes the unique keys, grouped by target type and
       batched; the results land in ``engine.result_cache``.
    C. Write: for every batch, recompute each row's keys (same function as in B,
       so the cache lookups match), apply the cached results and write the batch.
       Rows with no key are instantiated plain.

    Returns the number of rows written.
    """
    cfg = get_config()
    norm_llm = tabular_normalization_llm(cfg)
    if outcome is None:
        outcome = SheetWriteOutcome()

    standard_write_kwargs = dict(
        sink=sink,
        table_composite_id=table_composite_id,
        headers=headers,
        row_batches=row_batches,
        decision_uid=decision_uid,
        decision=decision,
        mapping=mapping,
        primary_cls=primary_cls,
        composite_cls=composite_cls,
        primary_field_name=primary_field_name,
        comp_class_names=comp_class_names,
        comp_cls_map=comp_cls_map,
        document_name=document_name,
        theme=theme,
        sheet_page_id=sheet_page_id,
        outcome=outcome,
    )

    # Pass B: scan all rows -> dedup map
    logger.info("tabular: building normalization dedup map (streaming)")
    # Cache normalization specs by class (called O(rows) times otherwise)
    _specs_cache: dict[type, list] = {}

    def _get_specs_cached(cls: type) -> list:
        if cls not in _specs_cache:
            _specs_cache[cls] = get_normalization_specs(cls)
        return _specs_cache[cls]

    dedup_map, scanned_rows = _build_normalization_dedup_map(
        headers=headers,
        row_batches=row_batches(_ROW_BATCH_SIZE),
        primary_cls=primary_cls,
        comp_cls_map=comp_cls_map,
        comp_class_names=comp_class_names,
        mapping=mapping,
        get_specs_fn=_get_specs_cached,
    )
    logger.info(
        "tabular: dedup map has %d unique keys across %d rows",
        len(dedup_map),
        scanned_rows,
    )

    if not dedup_map:
        # No normalizable fields found — fall back to standard path
        logger.info("tabular: no normalizable fields, using standard write path")
        return await _write_rows_in_batches(**standard_write_kwargs)

    # Normalize the unique keys (results land in engine.result_cache)
    engine = await normalize_unique_keys(dedup_map, cfg, norm_llm, losses=outcome.losses)

    # Pass C: stream the rows again, apply the cached normalization and write.
    # Each row's keys are recomputed with the SAME function used in pass B, so
    # the unique keys match those stored in engine.result_cache. Rows without
    # normalizable values are instantiated plain; a key without a cached result
    # (normalization LLM failed) leaves that field as-is (logged in
    # _instantiate_composite_with_normalization).
    rows_written = 0
    for batch in row_batches(_ROW_BATCH_SIZE):
        batch_start = rows_written
        composites = []
        for offset, row_values in enumerate(batch):
            row_index = batch_start + offset
            row_keys = compute_row_normalization_keys(
                headers=headers,
                row_values=row_values,
                mapping=mapping,
                primary_cls=primary_cls,
                comp_cls_map=comp_cls_map,
                comp_class_names=comp_class_names,
                get_specs_fn=_get_specs_cached,
            )
            if row_keys:
                _, _, composite_instance, extraction_uid = (
                    _instantiate_composite_with_normalization(
                        table_composite_id=table_composite_id,
                        row_index=row_index,
                        headers=headers,
                        row_values=row_values,
                        mapping=mapping,
                        decision=decision,
                        primary_cls=primary_cls,
                        composite_cls=composite_cls,
                        primary_field_name=primary_field_name,
                        comp_cls_map=comp_cls_map,
                        comp_class_names=comp_class_names,
                        engine=engine,
                        row_keys=row_keys,
                    )
                )
            else:
                _, _, composite_instance, extraction_uid = _instantiate_composite_plain(
                    table_composite_id=table_composite_id,
                    row_index=row_index,
                    headers=headers,
                    row_values=row_values,
                    mapping=mapping,
                    decision=decision,
                    primary_cls=primary_cls,
                    composite_cls=composite_cls,
                    primary_field_name=primary_field_name,
                    comp_cls_map=comp_cls_map,
                )
            # Offsets from the batch start: _write_row_batch adds batch_start_index back.
            composites.append((offset, row_values, composite_instance, extraction_uid))

        await _write_row_batch(
            sink=sink,
            table_composite_id=table_composite_id,
            headers=headers,
            rows_batch=batch,
            batch_start_index=batch_start,
            decision_uid=decision_uid,
            decision=decision,
            mapping=mapping,
            primary_cls=primary_cls,
            composite_cls=composite_cls,
            primary_field_name=primary_field_name,
            comp_class_names=comp_class_names,
            comp_cls_map=comp_cls_map,
            document_name=document_name,
            theme=theme,
            sheet_page_id=sheet_page_id,
            composite_results=composites,
            row_indices=list(range(batch_start, batch_start + len(batch))),
            outcome=outcome,
        )
        rows_written += len(batch)
        logger.debug("tabular: wrote rows %d-%d with normalization", batch_start + 1, rows_written)

    return rows_written


async def _write_row_batch(
    sink: TabularSink,
    table_composite_id: str,
    headers: list[str],
    rows_batch: list[list[str]],
    batch_start_index: int,
    decision_uid: str,
    decision: AnnotationDecision,
    mapping: ColumnMapping,
    primary_cls,
    composite_cls,
    primary_field_name: str | None,
    comp_class_names: list[str],
    comp_cls_map: dict[str, type],
    document_name: str,
    theme: str = "default",
    sheet_page_id: str = "",
    composite_results: list[tuple[int, list[str], BaseModel | None, str]] | None = None,
    row_indices: list[int] | None = None,
    outcome: SheetWriteOutcome | None = None,
) -> None:
    """Write a batch of Row nodes + InfoUnits + HAS_MODEL_DECISION links through
    ``sink.write_row_batch``, then write the ExtractionResult per row.

    A row whose extraction cannot be written is logged and counted in *outcome*
    (``None`` = not reported); the other rows of the batch are still written.
    """
    if outcome is None:
        outcome = SheetWriteOutcome()
    # Prepare row data for the sink
    rows_data: list[RowData] = []
    indices = (
        row_indices
        if row_indices is not None
        # Standard path: indices follow from the batch start
        else range(batch_start_index, batch_start_index + len(rows_batch))
    )
    for idx, row_values in zip(indices, rows_batch):  # noqa: B905
        row_composite_id = f"{table_composite_id}/row_{idx + 1}"
        rows_data.append(
            RowData(
                id=row_composite_id,
                node_id=f"row_{idx + 1}",
                row_index=idx,
                appearance_order=idx + 1,
                info_uid=make_uid(row_composite_id, "row_data"),
                description=row_to_markdown(headers, row_values),
                source_row=getattr(row_values, "source_row", None),
            )
        )

    # One transaction: create Row nodes + InfoUnits + HAS_MODEL_DECISION links
    await sink.write_row_batch(table_composite_id, rows_data, decision_uid, theme, sheet_page_id)

    # ── Phase 1: Use pre-built composites, or instantiate them without normalization ──────
    # (normalization-first rows arrive pre-built; this path has no normalizable value:
    # ``uses_tabular_normalization`` sends every sheet that has one to the other path.)
    if composite_results is None:
        composite_results = []
        for i, row_values in enumerate(rows_batch):
            row_index = batch_start_index + i
            if (
                composite_cls is not None
                and primary_cls is not None
                and primary_field_name is not None
            ):
                _, _, composite_instance, extraction_uid = _instantiate_composite_plain(
                    table_composite_id=table_composite_id,
                    row_index=row_index,
                    headers=headers,
                    row_values=row_values,
                    mapping=mapping,
                    decision=decision,
                    primary_cls=primary_cls,
                    composite_cls=composite_cls,
                    primary_field_name=primary_field_name,
                    comp_cls_map=comp_cls_map,
                    losses=outcome.losses,
                )
            else:
                composite_instance = None
                extraction_uid = make_uid(
                    "tabular_extraction",
                    f"{table_composite_id}/row_{row_index + 1}",
                    decision.matched_model_class or "raw",
                )
            composite_results.append((i, row_values, composite_instance, extraction_uid))

    # ── Phase 2: Write to the graph ───────────────────────────────────────────
    # Rows with a model are written one by one (in parallel); the rows without one go to the
    # sink together, as one batch.
    sem = asyncio.Semaphore(get_config().tabular_row_writers)

    async def _write_single_row(
        i: int,
        composite_instance: BaseModel,
        extraction_uid: str,
    ) -> None:
        async with sem:
            row_composite_id = f"{table_composite_id}/row_{batch_start_index + i + 1}"
            try:
                await write_extraction_subgraph(
                    node_full_id=row_composite_id,
                    composite_instance=composite_instance,
                    primary_model_class=decision.matched_model_class,
                    complementary_model_classes=comp_class_names,
                    document_name=document_name,
                    extraction_uid=extraction_uid,
                    shared_transaction=True,
                )
            except Exception as exc:
                outcome.row_failed(type(exc).__name__)
                logger.warning(
                    "tabular: write_extraction_subgraph failed for %s: %s",
                    row_composite_id,
                    exc,
                )

    # The nodes several rows share (a repeated organisation or substance) are written once
    # first: the rows then find them up to date and do not take turns on their locks.
    shared_rows = [
        (f"{table_composite_id}/row_{batch_start_index + i + 1}", composite_instance)
        for i, _, composite_instance, _ in composite_results
        if composite_instance is not None
    ]
    try:
        await prewrite_shared_nodes(shared_rows)
    except Exception as exc:  # an optimisation only: every row still writes its whole subgraph
        logger.warning("tabular: prewrite of shared nodes failed, rows write them: %s", exc)

    raw_rows: list[tuple[str, dict[str, str], str]] = []
    model_writes = []
    for i, row_values, composite_instance, extraction_uid in composite_results:
        if composite_instance is not None:
            model_writes.append(_write_single_row(i, composite_instance, extraction_uid))
        else:
            row_composite_id = f"{table_composite_id}/row_{batch_start_index + i + 1}"
            raw_rows.append(
                (row_composite_id, _build_row_dict(headers, row_values), extraction_uid)
            )

    # The graph mapper counts, through the collector, the submodels it has to store as text.
    with collecting(outcome.losses):
        await asyncio.gather(*model_writes, _write_raw_rows(sink, raw_rows, document_name, outcome))


async def _write_raw_rows(
    sink: TabularSink,
    raw_rows: list[tuple[str, dict[str, str], str]],
    document_name: str,
    outcome: SheetWriteOutcome,
) -> None:
    """Write the raw ExtractionResults of rows where no model matched, as one batch.

    Each column value is written as a per-tenant :Entity singleton (MERGEd by
    uid = hash of tenant_id + normalized_value), linked via a dynamic
    HAS_{COLUMN_NAME} relationship — mirroring the triple extraction pipeline
    so that tabular values can cross-reference with Entity nodes from other
    documents of the same tenant (never across tenants).

    model_class = 'GenericTabularRow', source = 'tabular_raw'.

    *raw_rows* are ``(row id, row values by column, ExtractionResult uid)``. A sink with batch
    methods writes the rows and then the links in one transaction each; a failure of the
    whole call counts every row of it as lost. A row, or a column, that cannot be written is
    logged and counted in *outcome* (a row counts once however many of its columns failed);
    the other rows and columns are still written.
    """
    if not raw_rows:
        return
    concurrency = get_config().tabular_row_writers
    timestamp = datetime.now(UTC).isoformat()
    try:
        replaced = await replace_raw_extraction_results(
            sink,
            [
                RawExtractionRow(row_id, uid, document_name, timestamp)
                for row_id, _, uid in raw_rows
            ],
            concurrency=concurrency,
        )
    except Exception as exc:
        for row_id, _, _ in raw_rows:
            outcome.row_failed(type(exc).__name__)
            logger.warning("tabular: _write_raw_row_extraction failed for %s: %s", row_id, exc)
        return

    links: list[RawColumnLink] = []
    link_owners: list[tuple[str, str]] = []  # (row id, column name) of each link
    for (row_id, row_dict, extraction_uid), provenance in zip(raw_rows, replaced, strict=True):
        if isinstance(provenance, Exception):
            outcome.row_failed(type(provenance).__name__)
            logger.warning(
                "tabular: _write_raw_row_extraction failed for %s: %s", row_id, provenance
            )
            continue
        if provenance is None:
            logger.warning("_write_raw_row_extraction: Row StructureNode not found: %r", row_id)
            outcome.row_failed("RowNotFound")
            continue
        # One :Entity per column value (deduplicated within a tenant), linked via
        # dynamic HAS_{COL} rel. Empty values are skipped and long strings truncated.
        for col_name, col_value in row_dict.items():
            if not col_name or not col_value:
                continue
            if len(col_value) > _RAW_VALUE_MAX_CHARS:
                col_value = col_value[:_RAW_VALUE_MAX_CHARS]
            normalized = col_value.strip().lower()
            links.append(
                RawColumnLink(
                    er_uid=extraction_uid,
                    rel_type=_sanitize_rel_type(col_name),
                    # UID mirrors triple pipeline, with tenant folded in (see make_instance_uid)
                    entity_uid=make_uid("entity", provenance.tenant_id, normalized),
                    value=col_value,
                    normalized_value=normalized,
                    provenance=provenance,
                )
            )
            link_owners.append((row_id, col_name))
    if not links:
        return
    try:
        errors = await link_raw_column_values(sink, links, concurrency=concurrency)
    except Exception as exc:
        errors = [exc] * len(links)

    failed_rows: set[str] = set()
    for (row_id, col_name), error in zip(link_owners, errors, strict=True):
        if error is None:
            continue
        failed_rows.add(row_id)
        outcome.column_failed(type(error).__name__)
        logger.warning(
            "_write_raw_row_extraction: failed to write column '%s' for %s: %s",
            col_name,
            row_id,
            error,
        )
    outcome.rows_failed += len(failed_rows)
