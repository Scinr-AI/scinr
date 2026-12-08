"""
tests/sql_rls/test_catalog_rls.py -- The catalog under Row-Level Security.

The schema is owned by a role that is neither ``SUPERUSER`` nor ``BYPASSRLS`` (as the
administrator of a real deployment is), so ``FORCE ROW LEVEL SECURITY`` also binds the owner and
the views it owns. Covers: the global catalog is shared and a tenant's is not, nobody deletes
catalog rows nor moves them between tenants, ``all_edges`` hides what the role cannot see, and
the catalog migration (``0003``) rewrites the keys of an RLS schema that already has rows.
"""

from __future__ import annotations

import shutil
import uuid
from contextlib import contextmanager
from pathlib import Path

import psycopg
import pytest
import sqlalchemy as sa
from psycopg import sql

from scinr.newton import grant_tenant_access, setup_sql_schema
from scinr.newton.sql.dialect import get_dialect
from scinr.newton.sql.keys import encode_key
from scinr.newton.sql.migrations import runner
from tests.contract._helpers import make_document
from tests.sql.conftest import WIPE_SCHEMA_PREFIX, _skip_unless_pg_wipeable, drop_pg_schema

from ._support import create_owner, create_role, drop_role, with_credentials

pytestmark = pytest.mark.sql_rls

GLOBAL = "__global__"


@pytest.fixture
def rls_db(rls_db_owned):
    """Every test of this module runs on a schema owned by a role that is not a superuser."""
    return rls_db_owned


def _as(db, role):
    return psycopg.connect(db.url_for(role), autocommit=True)


def _count(db, role, statement: str, *params) -> int:
    with _as(db, role) as connection:
        return connection.execute(
            sql.SQL(statement).format(sql.Identifier(db.schema)), params
        ).fetchone()[0]


def _grant(db, role, tenant, *, write=True) -> None:
    grant_tenant_access(db.admin_url, role.name, tenant, write=write, schema=db.schema)


def test_the_owner_is_a_plain_role(rls_db) -> None:
    owner = rls_db.admin_url.split("//")[1].split(":")[0]
    with psycopg.connect(rls_db.superuser_url) as connection:
        row = connection.execute(
            "SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = %s", (owner,)
        ).fetchone()
    assert row == (False, False)


async def test_the_global_catalog_needs_no_grant_to_read_or_write(rls_db, store_as) -> None:
    async with store_as(rls_db.role_a).annotation.catalog_sink() as sink:
        await sink.merge_catalog_model(GLOBAL, "Shared", "d", True)
        await sink.merge_model_field(GLOBAL, "Shared", "code", "str", "", True)

    seen = _count(rls_db, rls_db.role_b, "SELECT count(*) FROM {}.catalog_models")
    edges = _count(rls_db, rls_db.role_b, "SELECT count(*) FROM {}.catalog_edges")
    assert (seen, edges) == (1, 1)


async def test_a_tenants_catalog_follows_its_grant(rls_db, store_as) -> None:
    _grant(rls_db, rls_db.role_a, "a")
    _grant(rls_db, rls_db.role_b, "b")
    async with store_as(rls_db.role_a).annotation.catalog_sink() as sink:
        await sink.merge_catalog_model(GLOBAL, "Shared", "d", True)
        await sink.merge_catalog_model("a", "Mine", "d", True)
        await sink.merge_model_field("a", "Mine", "code", "str", "", True)

    query = "SELECT count(*) FROM {}.catalog_models WHERE tenant_id = 'a'"
    assert _count(rls_db, rls_db.role_a, query) == 1
    assert _count(rls_db, rls_db.role_b, query) == 0
    assert _count(rls_db, rls_db.role_b, "SELECT count(*) FROM {}.model_fields") == 0
    assert _count(rls_db, rls_db.role_b, "SELECT count(*) FROM {}.catalog_edges") == 0
    assert _count(rls_db, rls_db.role_a, "SELECT count(*) FROM {}.catalog_edges") == 1


async def test_a_role_cannot_write_the_catalog_of_a_tenant_it_lacks(rls_db, store_as) -> None:
    _grant(rls_db, rls_db.role_a, "a")
    store_as(rls_db.role_a)
    with pytest.raises(psycopg.errors.InsufficientPrivilege), _as(rls_db, rls_db.role_b) as c:
        c.execute(
            sql.SQL(
                "INSERT INTO {}.catalog_models (_key, tenant_id, name) VALUES (%s, 'a', 'X')"
            ).format(sql.Identifier(rls_db.schema)),
            (encode_key("CatalogModel", {"tenant_id": "a", "name": "X"}),),
        )


async def test_nobody_deletes_catalog_rows(rls_db, store_as) -> None:
    _grant(rls_db, rls_db.role_a, "a")
    async with store_as(rls_db.role_a).annotation.catalog_sink() as sink:
        await sink.merge_catalog_model(GLOBAL, "Shared", "d", True)
        await sink.merge_catalog_model("a", "Mine", "d", True)

    with _as(rls_db, rls_db.role_a) as connection:
        for tenant in (GLOBAL, "a"):
            cursor = connection.execute(
                sql.SQL("DELETE FROM {}.catalog_models WHERE tenant_id = %s").format(
                    sql.Identifier(rls_db.schema)
                ),
                (tenant,),
            )
            assert cursor.rowcount == 0
    assert _count(rls_db, rls_db.role_a, "SELECT count(*) FROM {}.catalog_models") == 2


async def test_a_global_row_cannot_be_moved_into_a_tenant(rls_db, store_as) -> None:
    _grant(rls_db, rls_db.role_a, "a")
    async with store_as(rls_db.role_a).annotation.catalog_sink() as sink:
        await sink.merge_catalog_model(GLOBAL, "Shared", "d", True)

    with pytest.raises(psycopg.Error), _as(rls_db, rls_db.role_a) as connection:
        connection.execute(
            sql.SQL("UPDATE {}.catalog_models SET tenant_id = 'a'").format(
                sql.Identifier(rls_db.schema)
            )
        )
    query = "SELECT count(*) FROM {}.catalog_models WHERE tenant_id = 'a'"
    assert _count(rls_db, rls_db.role_a, query) == 0


async def test_all_edges_shows_a_role_only_what_the_policies_allow(rls_db, store_as) -> None:
    """The view is owned by a role subject to the policies, and the role that queries it is
    the one the policies see: B sees neither the data edges nor the catalog edges of A."""
    _grant(rls_db, rls_db.role_a, "a")
    _grant(rls_db, rls_db.role_b, "b")
    store = store_as(rls_db.role_a)
    store.documents.insert_document_graph(make_document("a.txt", tenant="a"), 1, False)
    async with store.annotation.catalog_sink() as sink:
        await sink.merge_catalog_model(GLOBAL, "Shared", "d", True)
        await sink.merge_model_field(GLOBAL, "Shared", "code", "str", "", True)
        await sink.merge_catalog_model("a", "Mine", "d", True)
        await sink.merge_model_field("a", "Mine", "code", "str", "", True)

    def tenants(role) -> set[str]:
        with _as(rls_db, role) as connection:
            rows = connection.execute(
                sql.SQL("SELECT DISTINCT tenant_id FROM {}.all_edges").format(
                    sql.Identifier(rls_db.schema)
                )
            ).fetchall()
        return {row[0] for row in rows}

    assert tenants(rls_db.role_a) == {"a", GLOBAL}
    assert tenants(rls_db.role_b) == {GLOBAL}


# ── The catalog migration of a schema that is already in RLS mode ────────────


def _upto(source: Path, target: Path, version: int) -> Path:
    target.mkdir(parents=True, exist_ok=True)
    for number, path in runner.list_migrations(source):
        if number <= version:
            shutil.copy(path, target / path.name)
    return target


@contextmanager
def _old_rls_schema(tmp_path: Path, *, owner_has_access: bool):
    """An RLS schema at the version before the catalog had a tenant, owned by a plain role,
    holding a data edge to a catalog model and a catalog edge. Yields what the test needs."""
    superuser_url = _skip_unless_pg_wipeable()
    token = uuid.uuid4().hex[:8]
    schema = f"{WIPE_SCHEMA_PREFIX}rls_{token}"
    owner = create_owner(superuser_url, f"newton_rt_{token}_o")
    runtime = create_role(superuser_url, f"newton_rt_{token}_a")
    owner_url = with_credentials(superuser_url, owner.name, owner.password)
    dialect = get_dialect(owner_url)
    engine = sa.create_engine(dialect.sync_url(owner_url))
    migrations = runner.migrations_dir("postgres")
    try:
        with engine.begin() as connection:
            runner.apply_migrations(
                connection,
                dialect,
                schema=schema,
                fulltext_config="simple",
                directory=_upto(migrations, tmp_path / "normal", 2),
            )
            runner.apply_rls_migrations(
                connection,
                dialect,
                schema=schema,
                directory=_upto(migrations / runner.RLS_FOLDER, tmp_path / "rls", 1),
            )
            if owner_has_access:
                connection.execute(
                    sa.text(
                        f"INSERT INTO {schema}.newton_tenant_access (role_name, tenant_id, can_write)"
                        " VALUES (:r, 'acme', true)"
                    ),
                    {"r": owner.name},
                )
                connection.execute(
                    sa.text(
                        f"INSERT INTO {schema}.edges (tenant_id, type, src_label, src_key,"
                        " dst_label, dst_key) VALUES ('acme', 'MATCHED_MODEL', 'ModelDecision',"
                        " 'd1', 'CatalogModel', 'Drug')"
                    )
                )
            connection.execute(
                sa.text(f"INSERT INTO {schema}.catalog_models (name) VALUES ('Drug')")
            )
        yield owner_url, schema, runtime, engine
    finally:
        engine.dispose()
        drop_pg_schema(superuser_url, schema)
        with psycopg.connect(superuser_url, autocommit=True) as connection:
            database = connection.execute("SELECT current_database()").fetchone()[0]
            connection.execute(
                sql.SQL("REVOKE ALL ON DATABASE {} FROM {}").format(
                    sql.Identifier(database), sql.Identifier(owner.name)
                )
            )
        drop_role(superuser_url, owner.name)
        drop_role(superuser_url, runtime.name)


def test_the_migration_rewrites_the_edges_of_an_rls_schema(tmp_path) -> None:
    with _old_rls_schema(tmp_path, owner_has_access=True) as (url, schema, runtime, engine):
        status = setup_sql_schema(url, enable_rls=True, runtime_role=runtime.name, schema=schema)

        assert status.version == runner.latest_version("postgres") and status.rls_version == 2
        with engine.connect() as connection:
            [dst] = connection.execute(sa.text(f"SELECT dst_key FROM {schema}.edges")).scalars()
            forced = dict(
                connection.execute(
                    sa.text(
                        "SELECT relname, relforcerowsecurity FROM pg_class "
                        "WHERE relnamespace = CAST(:s AS regnamespace) AND relkind = 'r'"
                    ),
                    {"s": schema},
                ).all()
            )
        assert dst == encode_key("CatalogModel", {"tenant_id": GLOBAL, "name": "Drug"})
        assert forced["edges"] and forced["documents"]  # FORCE is back where it was
        assert forced["catalog_models"] and forced["catalog_edges"]  # and on the new tables


def test_the_migration_fails_when_the_policies_hide_the_rows(tmp_path) -> None:
    """Without the ``NO FORCE`` step the owner would see no edge and rewrite nothing, silently:
    the check at the end of the migration turns that into an error."""
    with _old_rls_schema(tmp_path, owner_has_access=False) as (url, schema, runtime, engine):
        # An edge the owner cannot see: put there by the superuser, outside the policies.
        with psycopg.connect(
            with_credentials(url, *_superuser_credentials()), autocommit=True
        ) as connection:
            connection.execute(
                sql.SQL(
                    "INSERT INTO {}.edges (tenant_id, type, src_label, src_key, dst_label, dst_key)"
                    " VALUES ('acme', 'MATCHED_MODEL', 'ModelDecision', 'd1', 'CatalogModel', 'Drug')"
                ).format(sql.Identifier(schema))
            )
        source = runner.migrations_dir("postgres")
        patched = tmp_path / "patched"
        _upto(source, patched, 2)
        script = (source / "0003_catalog_tenant.sql").read_text(encoding="utf-8")
        assert "NO FORCE ROW LEVEL SECURITY" in script
        (patched / "0003_catalog_tenant.sql").write_text(
            script.replace("ALTER TABLE {schema}.edges NO FORCE ROW LEVEL SECURITY", "SELECT 1"),
            encoding="utf-8",
        )
        dialect = get_dialect(url)
        with pytest.raises(sa.exc.DBAPIError, match="rows were hidden"), engine.begin() as c:
            runner.apply_migrations(
                c, dialect, schema=schema, fulltext_config="simple", directory=patched
            )


def _superuser_credentials() -> tuple[str, str]:
    from urllib.parse import urlsplit

    parts = urlsplit(_skip_unless_pg_wipeable())
    return parts.username or "", parts.password or ""
