"""
ingest/snapshots.py — Deleting the freeze snapshots no :Document references.

A freeze snapshot is only needed while a :Document points at it: a frozen stub
(``frozen_blob_id``) or a Document whose restore has not finished
(``restore_pending_blob_id``). Three callers delete the ones that are no longer
referenced: ``restore_document()``, ``delete_document(delete_snapshots=True)``
and :func:`collect_orphan_snapshots`, the maintenance sweep for what the other
two left behind.

Only snapshot *metadata* is read here, never the snapshot itself.

Public API
----------
    result = await collect_orphan_snapshots(tenant_id="acme", dry_run=True)
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta

from scinr.newton.freeze import FreezeRepository, SnapshotRecord, get_freeze_storage
from scinr.newton.freeze.base import as_utc
from scinr.newton.graph import GraphStore, get_graph_store
from scinr.newton.results import DeletedSnapshot, OrphanSnapshotsResult
from scinr.newton.utils.tenancy import tenant_key

logger = logging.getLogger(__name__)

__all__ = ["collect_orphan_snapshots"]

# The only snapshots that are deleted: backups and exports are history.
FREEZE_MODE = "freeze"
DEFAULT_MIN_AGE = timedelta(hours=24)
# The reference count looks snapshots up by these; a graph ingested before they
# existed gets them from the sweep.
_BLOB_REFERENCE_INDEXES = (
    "idx_document_tenant_frozen_blob_id",
    "idx_document_tenant_restore_pending_blob_id",
)


async def snapshot_record(
    repository: FreezeRepository, frozen_blob_id: str, *, tenant: str
) -> SnapshotRecord | None:
    """The metadata of a snapshot, or ``None`` when it cannot be read.

    Best effort: a custom repository may not be able to look snapshots up, and
    a failure here must not fail an operation that already changed the graph.
    """
    try:
        return await repository.get_snapshot(frozen_blob_id, tenant_id=tenant)
    except Exception as exc:  # noqa: BLE001 - only informative metadata
        logger.warning(
            "Could not read the metadata of snapshot %s of tenant %r: %s",
            frozen_blob_id,
            tenant,
            exc,
        )
        return None


async def count_references(store: GraphStore, tenant: str, frozen_blob_id: str) -> int:
    """How many :Document nodes of the tenant point at the snapshot."""
    return await asyncio.to_thread(store.restore.count_blob_references, tenant, frozen_blob_id)


async def delete_stored_snapshot(
    repository: FreezeRepository,
    frozen_blob_id: str,
    *,
    tenant: str,
    record: SnapshotRecord | None,
) -> DeletedSnapshot:
    """Delete one snapshot; *record* is its metadata, read before it goes."""
    await repository.delete_snapshot(frozen_blob_id, tenant_id=tenant)
    return DeletedSnapshot(
        frozen_blob_id=frozen_blob_id,
        size_bytes=record.size_bytes if record is not None else None,
    )


async def collect_orphan_snapshots(
    *,
    tenant_id: str | None,
    min_age: timedelta = DEFAULT_MIN_AGE,
    dry_run: bool = False,
) -> OrphanSnapshotsResult:
    """Delete the freeze snapshots of one tenant that no :Document references.

    A snapshot is left unreferenced when its deletion failed
    (``snapshots_not_deleted`` of a restore or a delete) or when its documents
    were deleted without ``delete_snapshots=True``.

    **This removes the possibility of restoring a deleted document**: the
    snapshot of a frozen document deleted with ``delete_snapshots=False`` is an
    orphan too, and ``restore_document()`` can no longer rebuild it afterwards.
    Run it with ``dry_run=True`` first if that matters. "Unreferenced" is
    decided against the configured graph, so the graph and freeze backends must
    be the ones the snapshots were taken with: pointed at another graph database,
    every snapshot looks orphaned.

    Only snapshots of mode ``"freeze"`` are considered; backups and exports are
    never deleted. ``freeze_document()`` stores the snapshot **before** it marks
    the :Document nodes, so a freeze in progress has a snapshot nobody
    references yet. For that reason only snapshots stored more than *min_age*
    ago are considered, and a snapshot without a ``stored_at`` (a custom
    repository that does not report it) is never deleted.

    Parameters
    ----------
    tenant_id:
        Keyword-only and mandatory; ``None`` and ``"__public__"`` both mean the
        public documents.
    min_age:
        Minimum age of a snapshot to be considered (24 hours by default). It
        cannot be negative. Keep it longer than the longest freeze can take.
    dry_run:
        List what would be deleted, with the same filters, and delete nothing.

    Returns
    -------
    OrphanSnapshotsResult

    Raises
    ------
    TypeError
        If *tenant_id* is not passed.
    ValueError
        If *tenant_id* is empty or *min_age* is negative.
    ConfigurationError
        If no freeze backend is configured.
    FreezeError
        If the freeze backend cannot list snapshots (a custom repository
        without ``find_snapshots``).
    GraphError
        If the graph engine fails.
    """
    tenant = tenant_key(tenant_id)
    if min_age < timedelta(0):
        raise ValueError(f"min_age cannot be negative (got {min_age!r}).")

    repository = get_freeze_storage()
    cutoff = datetime.now(UTC) - min_age
    candidates = [
        record
        for record in await repository.find_snapshots(tenant_id=tenant)
        if record.mode == FREEZE_MODE
        and record.stored_at is not None
        and as_utc(record.stored_at) < cutoff
    ]

    deleted: list[DeletedSnapshot] = []
    not_deleted: list[str] = []
    store = get_graph_store()
    with store.sync_scope():
        if candidates and not dry_run:
            await asyncio.to_thread(store.schema.ensure_indexes, _BLOB_REFERENCE_INDEXES)
        for record in candidates:
            blob_id = record.frozen_blob_id
            if await count_references(store, tenant, blob_id):
                continue
            if dry_run:
                deleted.append(
                    DeletedSnapshot(frozen_blob_id=blob_id, size_bytes=record.size_bytes)
                )
                continue
            try:
                deleted.append(
                    await delete_stored_snapshot(repository, blob_id, tenant=tenant, record=record)
                )
            except Exception:  # noqa: BLE001 - reported; the sweep goes on
                logger.warning(
                    "collect_orphan_snapshots: could not delete snapshot %s of tenant %r.",
                    blob_id,
                    tenant,
                    exc_info=True,
                )
                not_deleted.append(blob_id)

    logger.info(
        "collect_orphan_snapshots: tenant %r, checked=%d %s=%d not_deleted=%d (min_age=%s)",
        tenant,
        len(candidates),
        "orphaned" if dry_run else "deleted",
        len(deleted),
        len(not_deleted),
        min_age,
    )
    return OrphanSnapshotsResult(
        tenant_id=tenant_id,
        checked=len(candidates),
        deleted_snapshots=deleted,
        snapshots_not_deleted=not_deleted,
        dry_run=dry_run,
    )
