"""
graph/sinks.py — Protocols of the use-case sinks (work package 8).

A sink is the write side of one traversal that lives in the domain code: the
domain walks the Pydantic model (or the rows) and calls one sink method per
statement it emits today. The three sinks are::

    ExtractionSink   entity extraction and triples (``entity_extraction/graph_mapper.py``)
    TabularSink      tabular subgraphs (``tabular/graph_writer.py``)
    CatalogSink      catalog models and themes (``annotation/catalog.py``)

Work package 8 fills the protocols one at a time (one method per query of
today, in the order of emission). ``CatalogSink`` is done and returned by
``store.annotation.catalog_sink()``; ``ExtractionSink`` is done and returned by
``store.extraction.sink()``; ``TabularSink`` is done and returned by
``store.tabular.sink()``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Collection, Sequence
from typing import Any, Literal, Protocol

from scinr.newton.graph.types import (
    Provenance,
    RawColumnLink,
    RawExtractionRow,
    RawProvenance,
    RowData,
    TableNode,
)

__all__ = [
    "BatchedTabularSink",
    "CatalogSink",
    "ExtractionSink",
    "TabularSink",
    "link_raw_column_values",
    "replace_raw_extraction_results",
]


class ExtractionSink(Protocol):
    """Write side of ``write_extraction_subgraph`` / ``write_triple_subgraph``.

    One sink is one engine session; every call is one autocommit statement of
    the writers of today. The domain (``entity_extraction/graph_mapper.py``)
    emits, for a model extraction: ``read_node_provenance``,
    ``delete_stale_extraction_result``, ``create_extraction_result``,
    ``link_catalog_model`` (primary, then one per complementary model), then
    the fields of each instance (``merge_keyed_instance`` / ``create_instance``
    for sub-models, ``merge_labeled_entity`` + ``link_reference`` for entity
    fields, at the end of each instance ``merge_instance_shell`` +
    ``link_instance_relationship`` per target and ``set_instance_properties``)
    and, last, ``link_field_relationship``. For a triple extraction:
    ``read_node_provenance``, ``delete_triple_extraction_result``,
    ``create_triple_extraction_result`` and, per complete triple,
    ``merge_entity`` (subject, object), ``link_triple_entity`` (subject,
    object) and ``merge_predicate``.

    ``parent_label`` is ``"ExtractionResult"`` or ``"ModelInstance"`` (checked
    again by the backend). ``list_index`` is ``None`` outside lists and picks
    the variant of the statement with the index. Relationship types are already
    validated by the domain. Engine failures leave as
    :class:`~scinr.newton.exceptions.GraphError`.
    """

    async def read_node_provenance(self, node_full_id: str) -> RawProvenance | None:
        """Provenance stored on the StructureNode, or ``None`` if it does not exist."""

    async def delete_stale_extraction_result(self, node_full_id: str) -> None:
        """Delete the node's ExtractionResult with every ModelInstance reachable from it."""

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
        """Create the ExtractionResult of a model extraction and link it to the node.

        ``theme_path``, ``theme_version`` and ``spec_hash`` say which version of which
        specification theme the model came from (``None`` for a model that is not from one).
        """

    async def link_catalog_model(
        self, er_uid: str, catalog_tenant_id: str, name: str, *, primary: bool
    ) -> None:
        """Link the ExtractionResult to a CatalogModel (primary or complementary).

        *catalog_tenant_id* is the tenant of the catalog node (``'__global__'`` or the tenant
        of the ExtractionResult), not the tenant of the data. Retried on transient errors.

        Raises:
            GraphError: *catalog_tenant_id* is neither global nor the ExtractionResult's tenant.
        """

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
        """Merge the ModelInstance identified by its key and link it to its parent."""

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
        """Create a keyless ModelInstance and link it to its parent."""

    async def merge_labeled_entity(
        self, uid: str, label: str, value: str, normalized_value: str, prov: Provenance
    ) -> None:
        """Merge a LabeledEntity. Retried on transient errors."""

    async def link_reference(
        self,
        parent_label: str,
        parent_uid: str,
        le_uid: str,
        field_name: str,
        list_index: int | None,
    ) -> None:
        """Link a parent to a LabeledEntity through the field that holds the value."""

    async def merge_instance_shell(
        self, tgt_uid: str, model_class: str, key_fields: dict[str, str], prov: Provenance
    ) -> None:
        """Merge the target ModelInstance of an instance relationship. Retried on transient errors."""

    async def link_instance_relationship(
        self, src_label: str, src_uid: str, tgt_uid: str, rel_type: str
    ) -> None:
        """Link two ModelInstance nodes. Retried on transient errors."""

    async def set_instance_properties(
        self, parent_label: str, parent_uid: str, props: dict[str, Any]
    ) -> None:
        """Set the scalar properties of a parent node, in the order of *props*."""

    async def link_field_relationship(self, src_uid: str, tgt_uid: str, rel_type: str) -> None:
        """Link two LabeledEntity nodes through a declared field relationship."""

    async def delete_triple_extraction_result(self, node_full_id: str) -> None:
        """Delete the node's ExtractionResult (the ModelInstance nodes are not purged)."""

    async def create_triple_extraction_result(
        self, node_full_id: str, uid: str, document_name: str, timestamp: str, prov: Provenance
    ) -> None:
        """Create the ExtractionResult of a triple extraction and link it to the node."""

    async def merge_entity(
        self, uid: str, value: str, normalized_value: str, prov: Provenance
    ) -> None:
        """Merge an Entity. Retried on transient errors."""

    async def link_triple_entity(
        self, er_uid: str, entity_uid: str, role: Literal["subject", "object"]
    ) -> None:
        """Link the ExtractionResult to an Entity with the given role."""

    async def merge_predicate(
        self, subj_uid: str, obj_uid: str, rel_type: str, predicate_raw: str
    ) -> None:
        """Link the subject and object Entity nodes with the predicate relationship."""


class TabularSink(Protocol):
    """Write side of ``write_tabular_subgraph`` (``tabular/graph_writer.py``).

    Unlike the other sinks it holds no session: each method opens the session
    (and transaction) the writer of today used for the same statement. The
    domain emits, per sheet: ``create_table``; per batch of rows
    ``write_row_batch`` (the batch is written and dropped: the sink keeps
    nothing between calls); then, per row of the batch and under a local
    concurrency bound, either the extraction-subgraph writer of the domain
    (rows with a model) or ``replace_raw_extraction_result`` followed by one
    ``link_raw_column_value`` per non-empty column (rows without a model).
    Relationship types are already sanitized by the domain. Engine failures
    leave as :class:`~scinr.newton.exceptions.GraphError`.
    """

    async def create_table(self, table: TableNode) -> None:
        """Create the Table node under the tenant's Document (explicit transaction).

        ``table.doc_key`` is ``(tenant_id, path, version)`` of the owning
        Document.

        Raises:
            RuntimeError: If the Document does not exist (the transaction is
                rolled back).
        """

    async def write_row_batch(
        self, table_id: str, rows: list[RowData], md_uid: str, theme: str, page_id: str
    ) -> None:
        """Create the Row nodes, their InfoUnit and their link to the ModelDecision.

        One explicit transaction in its own session.
        """

    async def replace_raw_extraction_result(
        self, row_id: str, extraction_uid: str, document_name: str, timestamp: str
    ) -> Provenance | None:
        """Replace the Row's ExtractionResult by a fresh ``GenericTabularRow`` one.

        Autocommit, one session for its two statements. Returns the Row's
        validated provenance, or ``None`` (nothing created) if the Row does not
        exist.
        """

    async def link_raw_column_value(
        self,
        er_uid: str,
        rel_type: str,
        entity_uid: str,
        value: str,
        normalized_value: str,
        provenance: Provenance,
    ) -> None:
        """Merge the Entity of a column value and link the ExtractionResult to it.

        Autocommit, own session; retried on transient errors.
        """


class BatchedTabularSink(Protocol):
    """Optional batch methods of a :class:`TabularSink` (rows without a model).

    A sink that has them writes a whole batch of rows in one transaction; one that does not
    (the Neo4j sink) gets the loop over the per-row methods of :class:`TabularSink`, see
    :func:`replace_raw_extraction_results` and :func:`link_raw_column_values`. Both give the
    same graph. A failure that affects the whole batch is raised; a failure of one row or
    link is returned in its position, as the exception.
    """

    async def replace_raw_extraction_results_many(
        self, rows: Sequence[RawExtractionRow]
    ) -> list[Provenance | Exception | None]:
        """:meth:`TabularSink.replace_raw_extraction_result` for every row, in one transaction.

        Returns, per row and in order, its validated provenance, ``None`` when the Row does
        not exist (nothing is created for it), or the exception of a row that cannot be written.
        """

    async def link_raw_column_values_many(
        self, links: Sequence[RawColumnLink]
    ) -> list[Exception | None]:
        """:meth:`TabularSink.link_raw_column_value` for every link, in one transaction.

        Returns, per link and in order, ``None`` or the exception of a link that cannot be written.
        """


async def replace_raw_extraction_results(
    sink: TabularSink, rows: Sequence[RawExtractionRow], *, concurrency: int
) -> list[Provenance | Exception | None]:
    """Replace the ExtractionResult of every raw Row: the sink's batch method, or else the loop.

    The loop (the default, used by sinks without ``replace_raw_extraction_results_many``)
    calls ``replace_raw_extraction_result`` per row, at most *concurrency* at a time, and
    returns the exception of a row that fails in its position.
    """
    if getattr(type(sink), "replace_raw_extraction_results_many", None) is not None:
        return await sink.replace_raw_extraction_results_many(rows)  # type: ignore[attr-defined]
    semaphore = asyncio.Semaphore(concurrency)

    async def one(row: RawExtractionRow) -> Provenance | Exception | None:
        async with semaphore:
            try:
                return await sink.replace_raw_extraction_result(
                    row.row_id, row.extraction_uid, row.document_name, row.timestamp
                )
            except Exception as exc:
                return exc

    return list(await asyncio.gather(*(one(row) for row in rows)))


async def link_raw_column_values(
    sink: TabularSink, links: Sequence[RawColumnLink], *, concurrency: int
) -> list[Exception | None]:
    """Link every raw column value: the sink's batch method, or else the loop.

    The loop (the default) calls ``link_raw_column_value`` per link: the links of one
    ExtractionResult one after the other, at most *concurrency* ExtractionResults at a time
    (the order and bound of the per-row writer), and returns the exception of a link that
    fails in its position.
    """
    if getattr(type(sink), "link_raw_column_values_many", None) is not None:
        return await sink.link_raw_column_values_many(links)  # type: ignore[attr-defined]
    results: list[Exception | None] = [None] * len(links)
    by_row: dict[str, list[int]] = {}
    for position, link in enumerate(links):
        by_row.setdefault(link.er_uid, []).append(position)
    semaphore = asyncio.Semaphore(concurrency)

    async def one_row(positions: list[int]) -> None:
        async with semaphore:
            for position in positions:
                link = links[position]
                try:
                    await sink.link_raw_column_value(
                        link.er_uid,
                        link.rel_type,
                        link.entity_uid,
                        link.value,
                        link.normalized_value,
                        link.provenance,
                    )
                except Exception as exc:
                    results[position] = exc

    await asyncio.gather(*(one_row(positions) for positions in by_row.values()))
    return results


class CatalogSink(Protocol):
    """Write side of the catalog and theme setup (``annotation/catalog.py``).

    One sink is one engine session: every call is written on its own (autocommit)
    and the sink keeps nothing between calls. The domain emits in this order
    (each loop walks the models and their fields in the same order as before):

    * catalog: ``merge_catalog_model`` per model, ``merge_model_field`` per
      field, ``merge_aggregates`` per model reference, ``set_field_metadata``
      per annotated field, one ``ensure_instance_key_indexes``,
      ``link_produces_entity``, ``merge_field_relationship`` and
      ``merge_instance_relationship``;
    * then ``deactivate_missing`` per specification theme;
    * themes: ``merge_theme`` per theme, ``link_subtopic`` per nested theme,
      ``link_model_to_theme`` per model of each theme.

    ``read_theme_version`` is read before writing a specification theme: a catalog holding a
    higher version is not overwritten.

    ``tenant_id`` is always the tenant of the **catalog** (``'__global__'`` or a tenant), is
    the first argument and has no default: forgetting it is a ``TypeError``, never a silent
    global write. A relationship between two catalog nodes takes the tenant of its end that
    is not global, never joins two tenants, and a global node never points at a tenant's.

    Relationship types reaching ``merge_field_relationship`` and
    ``merge_instance_relationship`` are already validated by the domain
    (``[A-Z][A-Z0-9_]*``). Engine failures leave as
    :class:`~scinr.newton.exceptions.GraphError`, except
    ``ensure_instance_key_indexes``, which is best effort.
    """

    async def merge_catalog_model(
        self,
        tenant_id: str,
        name: str,
        description: str,
        selectable: bool,
        *,
        theme_path: str | None = None,
        theme_version: int | None = None,
        spec_hash: str | None = None,
    ) -> None:
        """Create or update the ``CatalogModel`` called *name* of *tenant_id*.

        With ``theme_path`` (a specification theme) the node also records the theme, its
        version and hash, and is marked ``active``.
        """

    async def merge_model_field(
        self,
        tenant_id: str,
        model_name: str,
        field_name: str,
        field_type: str,
        description: str,
        required: bool,
        *,
        theme_path: str | None = None,
        theme_version: int | None = None,
        spec_hash: str | None = None,
    ) -> None:
        """Create the ``ModelField`` and link it to its model (``HAS_FIELD``)."""

    async def merge_aggregates(
        self,
        src_tenant_id: str,
        src_name: str,
        tgt_tenant_id: str,
        tgt_name: str,
        field_name: str,
        is_list: bool,
        required: bool,
    ) -> None:
        """Link two ``CatalogModel`` nodes where a field of *src_name* references *tgt_name*.

        Raises:
            ValueError: The ends belong to two different tenants, or a global model
                references a tenant's.
        """

    async def set_field_metadata(
        self,
        tenant_id: str,
        model_name: str,
        field_name: str,
        is_instance_key: bool,
        entity_label: str | None,
    ) -> None:
        """Record on the ``ModelField`` whether it is an instance key and its entity label."""

    async def ensure_instance_key_indexes(self, props: Collection[str]) -> None:
        """Create one ``(tenant_id, <prop>)`` index per property, in alphabetical order.

        Best effort: a failed index is logged and does not raise.
        """

    async def link_produces_entity(
        self, tenant_id: str, model_name: str, field_name: str, entity_label: str
    ) -> None:
        """Link the model to the ``EntityLabel`` its field produces (of the same tenant)."""

    async def merge_field_relationship(
        self,
        tenant_id: str,
        rel_type: str,
        source_label: str,
        target_label: str,
        via_model: str,
        from_field: str,
        to_field: str,
    ) -> None:
        """Link two ``EntityLabel`` nodes of *tenant_id* with a relationship of type *rel_type*."""

    async def merge_instance_relationship(
        self,
        src_tenant_id: str,
        rel_type: str,
        src_name: str,
        tgt_tenant_id: str,
        tgt_name: str,
        via_field: str,
        join_via_json: str,
        is_composite: bool,
    ) -> None:
        """Link two ``CatalogModel`` nodes with a relationship of type *rel_type*.

        Raises:
            ValueError: As :meth:`merge_aggregates`.
        """

    async def merge_theme(
        self,
        tenant_id: str,
        path: str,
        name: str,
        *,
        theme_version: int | None = None,
        spec_hash: str | None = None,
    ) -> None:
        """Create or update the ``Theme`` at *path* of *tenant_id*."""

    async def link_subtopic(self, tenant_id: str, parent_path: str, child_path: str) -> None:
        """Link a theme to its nested theme (``HAS_SUBTOPIC``), both of *tenant_id*."""

    async def link_model_to_theme(self, tenant_id: str, model_name: str, path: str) -> None:
        """Link a ``CatalogModel`` to its theme (``BELONGS_TO_THEME``), both of *tenant_id*."""

    async def read_theme_version(self, tenant_id: str, path: str) -> int | None:
        """The ``theme_version`` stored on the ``Theme`` at *path* of *tenant_id*, if any."""

    async def deactivate_missing(
        self,
        tenant_id: str,
        theme_path: str,
        keep_models: set[str],
        keep_fields: set[tuple[str, str]],
    ) -> None:
        """Mark ``active = false`` the models and fields of the theme that are not in the keep sets.

        ``keep_fields`` are ``(model_name, field_name)`` pairs. Nothing is deleted.
        """
