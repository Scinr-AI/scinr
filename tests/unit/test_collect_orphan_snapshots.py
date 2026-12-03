"""
tests/unit/test_collect_orphan_snapshots.py -- The sweep of unreferenced freeze snapshots.

The graph store and the freeze repository are stand-ins; the real ones are covered by
``tests/contract/test_freeze_restore.py``.
"""

from __future__ import annotations

from contextlib import nullcontext
from datetime import UTC, datetime, timedelta

import pytest

from scinr.newton import OrphanSnapshotsResult, collect_orphan_snapshots
from scinr.newton.exceptions import FreezeError, StorageError
from scinr.newton.freeze import FreezeRepository, SnapshotRecord
from scinr.newton.ingest import snapshots
from scinr.newton.results import DeletedSnapshot


def _record(blob_id: str, *, age_hours: float | None = 48, mode: str | None = "freeze", size=10):
    stored_at = None if age_hours is None else datetime.now(UTC) - timedelta(hours=age_hours)
    return SnapshotRecord(
        frozen_blob_id=blob_id,
        mode=mode,
        frozen_at="2026-01-01T00:00:00+00:00",
        size_bytes=size,
        stored_at=stored_at,
    )


class _Repo(FreezeRepository):
    def __init__(self, records, failing=()):
        self.records = list(records)
        self.failing = set(failing)
        self.deleted: list[tuple[str, str]] = []

    async def store_snapshot(
        self, path, *, tenant_id, created_by_user_id=None, job_id=None, metadata
    ):
        raise AssertionError("not used")

    async def read_snapshot_to_file(self, frozen_blob_id, dest_path, *, tenant_id):
        raise AssertionError("the sweep never reads a snapshot")

    async def delete_snapshot(self, frozen_blob_id, *, tenant_id):
        if frozen_blob_id in self.failing:
            raise StorageError("boom")
        self.deleted.append((frozen_blob_id, tenant_id))

    async def find_snapshots(self, *, tenant_id, **filters):
        assert not filters
        return self.records


class _Store:
    def __init__(self, references: dict[str, int]):
        self.references = references
        self.asked: list[tuple[str, str]] = []
        self.restore = self
        self.schema = self
        self.ensured: list[tuple[str, ...]] = []

    def ensure_indexes(self, names):
        self.ensured.append(tuple(names))
        return 0

    def sync_scope(self):
        return nullcontext()

    def count_blob_references(self, tenant, blob_id):
        self.asked.append((tenant, blob_id))
        return self.references.get(blob_id, 0)


@pytest.fixture
def wire(monkeypatch):
    def _wire(records, references=None, failing=()):
        repo = _Repo(records, failing)
        store = _Store(references or {})
        monkeypatch.setattr(snapshots, "get_freeze_storage", lambda: repo)
        monkeypatch.setattr(snapshots, "get_graph_store", lambda: store)
        return repo, store

    return _wire


async def test_deletes_only_unreferenced_freeze_snapshots(wire):
    repo, store = wire(
        [
            _record("orphan", size=7),
            _record("used"),
            _record("backup", mode="backup"),
            _record("export", mode="export"),
            _record("unknown-mode", mode=None),
        ],
        references={"used": 2},
    )

    result = await collect_orphan_snapshots(tenant_id="acme")

    assert result == OrphanSnapshotsResult(
        tenant_id="acme",
        checked=2,
        deleted_snapshots=[DeletedSnapshot("orphan", 7)],
        snapshots_not_deleted=[],
        dry_run=False,
    )
    assert repo.deleted == [("orphan", "acme")]
    assert store.asked == [("acme", "orphan"), ("acme", "used")]


@pytest.mark.parametrize("dry_run", [False, True])
async def test_recent_and_undated_snapshots_are_never_touched(wire, dry_run):
    repo, store = wire([_record("recent", age_hours=1), _record("undated", age_hours=None)])

    result = await collect_orphan_snapshots(tenant_id="acme", dry_run=dry_run)

    assert result.checked == 0 and result.deleted_snapshots == []
    assert repo.deleted == [] and store.asked == []


async def test_min_age_is_configurable(wire):
    repo, _ = wire([_record("recent", age_hours=1), _record("undated", age_hours=None)])

    result = await collect_orphan_snapshots(tenant_id=None, min_age=timedelta(0))

    assert [s.frozen_blob_id for s in result.deleted_snapshots] == ["recent"]
    assert repo.deleted == [("recent", "__public__")]
    assert result.tenant_id is None


async def test_naive_stored_at_is_taken_as_utc(wire):
    naive = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=48)
    repo, _ = wire([SnapshotRecord("naive", "freeze", None, stored_at=naive)])

    await collect_orphan_snapshots(tenant_id="acme")

    assert repo.deleted == [("naive", "acme")]


async def test_dry_run_lists_and_deletes_nothing(wire):
    repo, _ = wire([_record("orphan", size=3)])

    result = await collect_orphan_snapshots(tenant_id="acme", dry_run=True)

    assert result.dry_run is True
    assert result.deleted_snapshots == [DeletedSnapshot("orphan", 3)]
    assert repo.deleted == []


async def test_a_failed_deletion_is_reported_and_the_sweep_goes_on(wire):
    repo, _ = wire([_record("bad"), _record("good")], failing={"bad"})

    result = await collect_orphan_snapshots(tenant_id="acme")

    assert result.snapshots_not_deleted == ["bad"]
    assert [s.frozen_blob_id for s in result.deleted_snapshots] == ["good"]


async def test_negative_min_age_is_rejected(wire):
    wire([])
    with pytest.raises(ValueError, match="min_age"):
        await collect_orphan_snapshots(tenant_id="acme", min_age=timedelta(seconds=-1))


async def test_tenant_is_mandatory(wire):
    wire([])
    with pytest.raises(TypeError):
        await collect_orphan_snapshots()  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        await collect_orphan_snapshots(tenant_id="")


async def test_repository_without_lookup_raises(monkeypatch, wire):
    wire([])

    class _NoLookup(_Repo):
        find_snapshots = FreezeRepository.find_snapshots

    monkeypatch.setattr(snapshots, "get_freeze_storage", lambda: _NoLookup([]))
    with pytest.raises(FreezeError):
        await collect_orphan_snapshots(tenant_id="acme")


@pytest.mark.parametrize("dry_run", [False, True])
async def test_the_sweep_ensures_the_lookup_indexes_unless_it_is_a_dry_run(wire, dry_run):
    _, store = wire([_record("old")])

    await collect_orphan_snapshots(tenant_id="acme", dry_run=dry_run)

    expected = [] if dry_run else [snapshots._BLOB_REFERENCE_INDEXES]
    assert store.ensured == expected
