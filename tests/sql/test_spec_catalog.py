"""A theme built from a specification reaches the SQL catalog."""

import sqlalchemy as sa

from scinr.newton import configure
from scinr.newton.annotation.catalog import ensure_catalog_models
from scinr.newton.graph import get_graph_store
from scinr.newton.sql import tables
from scinr.newton.sql.engine import get_sync_engine
from scinr.newton.sql.schema import ensure_schema
from scinr.newton.utils.theme_registry import get_theme_registry

SPEC = {
    "spec_version": 1,
    "theme": {"path": "stability", "description": "Stability"},
    "models": {
        "StabilitySection": {
            "base": "plain",
            "doc": "A section",
            "fields": {"title": {"type": "str", "default": None, "description": "Title"}},
        }
    },
    "selectable": ["StabilitySection"],
}


async def test_catalog_models_and_fields_of_a_spec_theme(sql_backend):
    configure(
        graph_backend=sql_backend.backend,
        storage_backend=sql_backend.backend,
        freeze_backend=sql_backend.backend,
        sql_url=sql_backend.url,
        sql_schema=sql_backend.schema,
        user_theme_specs=[SPEC],
        spec_namespace="org_test",
        spec_tenant_id="tenant_test",
    )
    ensure_schema()
    async with get_graph_store().annotation.catalog_sink() as sink:
        await ensure_catalog_models(get_theme_registry(), sink)
    with get_sync_engine().connect() as connection:
        models = {row.name for row in connection.execute(sa.select(tables.catalog_models.c.name))}
        fields = {
            (row.model, row.name)
            for row in connection.execute(
                sa.select(tables.model_fields.c.model, tables.model_fields.c.name)
            )
        }
    assert "StabilitySection" in models
    assert ("StabilitySection", "title") in fields
