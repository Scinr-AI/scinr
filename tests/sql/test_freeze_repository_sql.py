"""
tests/sql/test_freeze_repository_sql.py -- Size and age of the snapshots of
``SqlFreezeRepository`` (Postgres and SQLite).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from scinr.newton.freeze import StoredSnapshot, get_freeze_storage

_PAYLOAD = b'{"schema_version": 1, "documents": []}' * 100


async def _store(tmp_path, tenant: str | None = "acme", mode: str = "freeze") -> StoredSnapshot:
    source = tmp_path / "snapshot.json"
    source.write_bytes(_PAYLOAD)
    return await get_freeze_storage().store_snapshot(
        source,
        tenant_id=tenant,
        metadata={
            "schema_version": 1,
            "mode": mode,
            "frozen_at": "2026-01-01T00:00:00+00:00",
            "documents": [{"path": "a.pdf", "version": 1}],
        },
    )


async def test_store_returns_the_id_with_its_size(sql_backend, tmp_path) -> None:
    blob_id = await _store(tmp_path)

    assert isinstance(blob_id, str)
    assert blob_id.size_bytes == len(_PAYLOAD)
    dest = tmp_path / "out.json"
    assert await get_freeze_storage().read_snapshot_to_file(blob_id, dest, tenant_id="acme")
    assert dest.read_bytes() == _PAYLOAD


async def test_find_and_get_report_size_and_age(sql_backend, tmp_path) -> None:
    before = datetime.now(UTC)
    blob_id = await _store(tmp_path)
    repository = get_freeze_storage()

    [record] = await repository.find_snapshots(tenant_id="acme")

    assert record.frozen_blob_id == blob_id
    assert record.size_bytes == len(_PAYLOAD)
    assert record.stored_at.utcoffset() == timedelta(0)
    assert before - timedelta(seconds=5) <= record.stored_at <= datetime.now(UTC)
    assert await repository.get_snapshot(str(blob_id), tenant_id="acme") == record


async def test_get_snapshot_is_tenant_scoped(sql_backend, tmp_path) -> None:
    blob_id = await _store(tmp_path, tenant=None)
    repository = get_freeze_storage()

    assert await repository.get_snapshot(str(blob_id), tenant_id="acme") is None
    assert await repository.get_snapshot("nope", tenant_id="__public__") is None
    record = await repository.get_snapshot(str(blob_id), tenant_id="__public__")
    assert record.size_bytes == len(_PAYLOAD)
