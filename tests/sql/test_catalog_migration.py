"""
tests/sql/test_catalog_migration.py -- The catalog migration (Postgres 0003, SQLite 0002).

A schema at the version before the catalog had a tenant is filled with old-format rows (bare
names, ``["field","model"]`` keys) and migrated: every row becomes global, its ``_key`` is the
one :func:`~scinr.newton.sql.keys.encode_key` computes (also for quotes, backslashes, non-ASCII
text and control characters), the relationships follow, and the tenant can no longer change.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import sqlalchemy as sa

from scinr.newton.sql.dialect import get_dialect
from scinr.newton.sql.keys import encode_key
from scinr.newton.sql.migrations import runner

GLOBAL = "__global__"
#: Last version before the catalog has a tenant, by dialect.
_BEFORE = {"postgres": 2, "sqlite": 1}
#: Text that exercises the JSON escaping of the two engines.
AWKWARD = ['Dr"ug', "back\\slash", "ünï-çödé", "line\nbreak", "tab\there", "ctl\x01x", "[bracket"]
NAMES = ["Drug", *AWKWARD[:-1]]


def _engine(sql_backend):
    dialect = get_dialect(sql_backend.url)
    return dialect, sa.create_engine(dialect.sync_url(sql_backend.url))


def _qualified(sql_backend, table: str) -> str:
    return f"{sql_backend.schema}.{table}" if sql_backend.backend == "postgres" else table


def _migrate(sql_backend, connection, dialect, *, up_to: int | None, tmp_path: Path) -> int:
    directory = runner.migrations_dir(dialect.name)
    if up_to is not None:
        directory = tmp_path / f"upto{up_to}"
        directory.mkdir(exist_ok=True)
        for number, path in runner.list_migrations(runner.migrations_dir(dialect.name)):
            if number <= up_to:
                shutil.copy(path, directory / path.name)
    return runner.apply_migrations(
        connection,
        dialect,
        schema=sql_backend.schema,
        fulltext_config="simple",
        directory=directory,
    )


def _old_key(fields: list[str]) -> str:
    return json.dumps(fields, ensure_ascii=False, separators=(",", ":"))


@pytest.fixture
def old_database(sql_backend, tmp_path):
    """A migrated-to-the-previous-version schema holding old-format catalog rows."""
    dialect, engine = _engine(sql_backend)
    q = lambda table: _qualified(sql_backend, table)  # noqa: E731
    with engine.begin() as connection:
        assert (
            _migrate(
                sql_backend, connection, dialect, up_to=_BEFORE[dialect.name], tmp_path=tmp_path
            )
            == _BEFORE[dialect.name]
        )
        for name in NAMES:
            connection.execute(
                sa.text(f"INSERT INTO {q('catalog_models')} (name) VALUES (:n)"), {"n": name}
            )
            connection.execute(
                sa.text(
                    f"INSERT INTO {q('model_fields')} (_key, name, model) VALUES (:k, 'code', :m)"
                ),
                {"k": _old_key(["code", name]), "m": name},
            )
            connection.execute(
                sa.text(
                    f"INSERT INTO {q('catalog_edges')} (type, src_label, src_key, dst_label, dst_key) "
                    "VALUES ('HAS_FIELD', 'CatalogModel', :s, 'ModelField', :d)"
                ),
                {"s": name, "d": _old_key(["code", name])},
            )
        for label in ("Code", "Name"):
            connection.execute(
                sa.text(f"INSERT INTO {q('entity_labels')} (label) VALUES (:n)"), {"n": label}
            )
        connection.execute(sa.text(f"INSERT INTO {q('themes')} (path) VALUES ('t/default')"))
        connection.execute(
            sa.text(
                f"INSERT INTO {q('catalog_edges')} (type, src_label, src_key, dst_label, dst_key, _ident) "
                "VALUES ('PRODUCES_ENTITY', 'CatalogModel', 'Drug', 'EntityLabel', 'Code', 'x'), "
                "('BELONGS_TO_THEME', 'CatalogModel', 'Drug', 'Theme', 't/default', '')"
            )
        )
        connection.execute(
            sa.text(
                f"INSERT INTO {q('edges')} (tenant_id, type, src_label, src_key, dst_label, dst_key) "
                "VALUES ('acme', 'MATCHED_MODEL', 'ModelDecision', 'd1', 'CatalogModel', 'Drug')"
            )
        )
    try:
        yield sql_backend, dialect, engine, q, tmp_path
    finally:
        engine.dispose()


def _upgrade(old_database) -> None:
    sql_backend, dialect, engine, _, tmp_path = old_database
    with engine.begin() as connection:
        _migrate(sql_backend, connection, dialect, up_to=None, tmp_path=tmp_path)


def _rows(engine, query: str, **params) -> list[tuple]:
    with engine.connect() as connection:
        return [tuple(row) for row in connection.execute(sa.text(query), params)]


def test_every_existing_row_becomes_global_with_the_python_key(old_database) -> None:
    _, _, engine, q, _ = old_database
    _upgrade(old_database)

    models = _rows(engine, f"SELECT _key, tenant_id, name FROM {q('catalog_models')}")
    assert sorted(models) == sorted(
        (encode_key("CatalogModel", {"tenant_id": GLOBAL, "name": n}), GLOBAL, n) for n in NAMES
    )
    fields = _rows(engine, f"SELECT _key, tenant_id, name, model FROM {q('model_fields')}")
    assert sorted(fields) == sorted(
        (
            encode_key("ModelField", {"tenant_id": GLOBAL, "name": "code", "model": n}),
            GLOBAL,
            "code",
            n,
        )
        for n in NAMES
    )
    labels = _rows(engine, f"SELECT _key, tenant_id FROM {q('entity_labels')}")
    assert sorted(labels) == sorted(
        (encode_key("EntityLabel", {"tenant_id": GLOBAL, "label": n}), GLOBAL)
        for n in ("Code", "Name")
    )
    themes = _rows(engine, f"SELECT _key, tenant_id FROM {q('themes')}")
    assert themes == [(encode_key("Theme", {"tenant_id": GLOBAL, "path": "t/default"}), GLOBAL)]


def test_the_relationships_follow_the_keys(old_database) -> None:
    _, _, engine, q, _ = old_database
    _upgrade(old_database)

    edges = _rows(
        engine,
        f"SELECT type, tenant_id, src_key, dst_key FROM {q('catalog_edges')} WHERE type = 'HAS_FIELD'",
    )
    assert sorted(edges) == sorted(
        (
            "HAS_FIELD",
            GLOBAL,
            encode_key("CatalogModel", {"tenant_id": GLOBAL, "name": n}),
            encode_key("ModelField", {"tenant_id": GLOBAL, "name": "code", "model": n}),
        )
        for n in NAMES
    )
    others = _rows(
        engine,
        f"SELECT type, dst_key FROM {q('catalog_edges')} WHERE type <> 'HAS_FIELD' ORDER BY type",
    )
    assert others == [
        ("BELONGS_TO_THEME", encode_key("Theme", {"tenant_id": GLOBAL, "path": "t/default"})),
        ("PRODUCES_ENTITY", encode_key("EntityLabel", {"tenant_id": GLOBAL, "label": "Code"})),
    ]
    [data] = _rows(engine, f"SELECT tenant_id, dst_key FROM {q('edges')}")
    assert data == ("acme", encode_key("CatalogModel", {"tenant_id": GLOBAL, "name": "Drug"}))


def test_all_edges_carries_the_catalog_tenant(old_database) -> None:
    _, _, engine, q, _ = old_database
    _upgrade(old_database)

    tenants = _rows(engine, f"SELECT DISTINCT tenant_id FROM {q('all_edges')}")
    assert sorted(tenants) == [("__global__",), ("acme",)]


def test_a_tenant_may_reuse_a_global_name_but_not_repeat_its_own(old_database) -> None:
    sql_backend, _, engine, q, _ = old_database
    _upgrade(old_database)
    insert = f"INSERT INTO {q('catalog_models')} (_key, tenant_id, name) VALUES (:k, :t, 'Drug')"

    with engine.begin() as connection:
        connection.execute(sa.text(insert), {"k": '["acme","Drug"]', "t": "acme"})
    with pytest.raises(sa.exc.IntegrityError), engine.begin() as connection:
        connection.execute(sa.text(insert), {"k": '["acme","Drug2"]', "t": "acme"})
    with pytest.raises(sa.exc.IntegrityError), engine.begin() as connection:
        connection.execute(sa.text(insert), {"k": '["__global__","Drug"]', "t": GLOBAL})


@pytest.mark.parametrize(
    ("table", "key"),
    [
        ("catalog_models", "name"),
        ("model_fields", "name"),
        ("entity_labels", "label"),
        ("themes", "path"),
    ],
)
def test_the_tenant_of_a_catalog_row_cannot_change(old_database, table, key) -> None:
    _, _, engine, q, _ = old_database
    _upgrade(old_database)

    with pytest.raises(sa.exc.DBAPIError), engine.begin() as connection:
        connection.execute(sa.text(f"UPDATE {q(table)} SET tenant_id = 'acme'"))
    with engine.begin() as connection:  # writing the same tenant is not a change
        connection.execute(sa.text(f"UPDATE {q(table)} SET tenant_id = tenant_id"))


def test_the_tenant_of_a_catalog_edge_cannot_change(old_database) -> None:
    _, _, engine, q, _ = old_database
    _upgrade(old_database)

    with pytest.raises(sa.exc.DBAPIError), engine.begin() as connection:
        connection.execute(sa.text(f"UPDATE {q('catalog_edges')} SET tenant_id = 'acme'"))


def test_migrating_twice_changes_nothing(old_database) -> None:
    _, _, engine, q, _ = old_database
    _upgrade(old_database)
    before = _rows(engine, f"SELECT _key FROM {q('catalog_models')} ORDER BY _key")
    _upgrade(old_database)
    assert _rows(engine, f"SELECT _key FROM {q('catalog_models')} ORDER BY _key") == before
