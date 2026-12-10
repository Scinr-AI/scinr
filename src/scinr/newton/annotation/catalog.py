"""
annotation/catalog.py — Domain side of the model catalog: no Cypher, no engine.

Introspection of the Pydantic models (which models a registry reaches, how a
field type reads, which fields reference other models, which relationship
types are safe), the traversal that produces the catalog and the theme
structure (:func:`ensure_catalog_models`, :func:`ensure_theme_structure`) and
the process-level memoization of both. The traversal calls a
:class:`~scinr.newton.graph.sinks.CatalogSink` once per statement; the sink is
what ``store.annotation.catalog_sink()`` opens (see :mod:`scinr.newton.graph.base`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re as _re
import typing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from scinr.newton.config import get_config
from scinr.newton.graph import get_graph_store
from scinr.newton.graph.identity import GLOBAL_CATALOG_TENANT

if TYPE_CHECKING:
    from scinr.newton.graph.sinks import CatalogSink
    from scinr.newton.utils.theme_registry import ThemeRegistry

log = logging.getLogger(__name__)


def _field_type_str(annotation: object) -> str:
    """Convert a type annotation to a readable string for storage."""
    if annotation is None:
        return "Any"
    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        args = typing.get_args(annotation)
        return _field_type_str(args[0]) if args else "Any"
    if origin is not None:
        return str(annotation).replace("typing.", "")
    return getattr(annotation, "__name__", str(annotation))


def _extract_model_refs(annotation: object) -> list[tuple[type, bool]]:
    """
    Extract all Pydantic BaseModel subclass references from a type annotation.

    Returns a list of (model_class, is_list) tuples.
    Handles: Model | None, list[Model], Annotated[Union[A, B], ...], direct references.
    Does NOT recurse into list[list[X]].
    """
    import types as _builtin_types

    from pydantic import BaseModel

    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)

    # Annotated[X, ...] — unwrap to first arg
    if origin is typing.Annotated:
        return _extract_model_refs(args[0]) if args else []

    # list[X] — mark results as is_list=True
    if origin is list:
        if not args:
            return []
        return [(cls, True) for cls, _ in _extract_model_refs(args[0])]

    # typing.Union[X, Y] (covers Optional[X]) OR Python 3.10+ X | Y syntax
    is_union = origin is typing.Union
    if not is_union and hasattr(_builtin_types, "UnionType"):
        is_union = isinstance(annotation, _builtin_types.UnionType)
    if is_union:
        results: list[tuple[type, bool]] = []
        for arg in args:
            if arg is type(None):
                continue
            results.extend(_extract_model_refs(arg))
        return results

    # Direct Pydantic model class reference
    try:
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            return [(annotation, False)]
    except TypeError:
        pass

    return []


def _warn_homonyms(first: type, second: type) -> None:
    """Log two different classes that share a name: the catalog keeps one node per name."""
    log.warning(
        "ensure_catalog_models: homonymous model classes %r (%s.%s) and %r (%s.%s) share the "
        "name %r; the catalog holds one node per name, so only one of them is written. "
        "Rename one of them.",
        first.__name__,
        first.__module__,
        first.__qualname__,
        second.__name__,
        second.__module__,
        second.__qualname__,
        first.__name__,
    )


def _collect_all_model_classes(seed_classes: dict[str, type]) -> dict[str, type]:
    """
    BFS discovery of all Pydantic BaseModel subclasses reachable from seed_classes
    via their model fields. Returns the complete set including seeds.

    Two different classes with one name are reported in the log (behaviour unchanged).
    """
    all_models: dict[str, type] = dict(seed_classes)
    queue: list[type] = list(seed_classes.values())

    while queue:
        cls = queue.pop()
        if not hasattr(cls, "model_fields"):
            continue
        for field_info in cls.model_fields.values():
            for ref_cls, _ in _extract_model_refs(field_info.annotation):
                name = ref_cls.__name__
                if name not in all_models:
                    all_models[name] = ref_cls
                    queue.append(ref_cls)
                elif all_models[name] is not ref_cls:
                    _warn_homonyms(all_models[name], ref_cls)

    return all_models


_VALID_REL_TYPE_RE = _re.compile(r"^[A-Z][A-Z0-9_]*$")


def _validate_rel_type(rel_type: str, context: str) -> bool:
    """Return True if rel_type is a valid graph relationship type identifier.

    Valid: SCREAMING_SNAKE_CASE starting with a letter (e.g. HAS_PROCEDURE_TYPE).
    Logs a warning and returns False if invalid, preventing unsafe Cypher interpolation.
    """
    if _VALID_REL_TYPE_RE.match(rel_type):
        return True
    log.warning(
        "ensure_catalog_models: invalid rel_type %r in %s — must match [A-Z][A-Z0-9_]*, skipping",
        rel_type,
        context,
    )
    return False


@dataclass(frozen=True)
class _Owner:
    """Where a class is written in the catalog: its tenant and, for a specification theme, which one."""

    tenant_id: str
    theme_path: str | None = None
    theme_version: int | None = None
    spec_hash: str | None = None

    @property
    def versioned(self) -> bool:
        """``True`` for a specification theme (the theme fields are written, models can go inactive)."""
        return self.theme_path is not None

    def theme_kwargs(self) -> dict[str, Any]:
        """The ``theme_*`` keyword arguments of the sink methods (none for the global catalog)."""
        if not self.versioned:
            return {}
        return {
            "theme_path": self.theme_path,
            "theme_version": self.theme_version,
            "spec_hash": self.spec_hash,
        }


_GLOBAL_OWNER = _Owner(GLOBAL_CATALOG_TENANT)


def _owner_of(registry: ThemeRegistry, class_name: str) -> _Owner:
    """The catalog tenant of *class_name* and, for a specification theme, its theme and version."""
    node = registry.theme_for_class(class_name)
    if node is None:
        return _GLOBAL_OWNER
    tenant = registry.theme_tenant(node.path)
    if tenant is None:
        return _GLOBAL_OWNER
    return _Owner(tenant, node.path, registry.theme_version(node.path), node.spec_hash)


async def _stale_themes(
    registry: ThemeRegistry, sink: CatalogSink, owners: dict[str, _Owner]
) -> set[tuple[str, str]]:
    """The specification themes whose catalog already holds a higher version than the one configured.

    Their models are not written (nor deactivated): a process configured with version 1 that
    starts after version 2 was written must not overwrite it. Themes without a version always
    write; the last configuration wins.
    """
    stale: set[tuple[str, str]] = set()
    seen: set[tuple[str, str]] = set()
    for owner in owners.values():
        if owner.theme_version is None:
            continue
        key = (owner.tenant_id, owner.theme_path)
        if key in seen:
            continue
        seen.add(key)
        stored = await sink.read_theme_version(owner.tenant_id, owner.theme_path)
        if stored is not None and owner.theme_version < stored:
            log.info(
                "Catalog of theme '%s' (tenant %s) already holds version %d; "
                "not overwriting it with version %d",
                owner.theme_path,
                owner.tenant_id,
                stored,
                owner.theme_version,
            )
            stale.add(key)
    return stale


async def _deactivate_missing(
    registry: ThemeRegistry,
    sink: CatalogSink,
    all_models: dict[str, type],
    owners: dict[str, _Owner],
) -> None:
    """Mark inactive the models and fields of each offered specification theme that it dropped.

    Only themes in ``registry._themes`` (the ones offered): a theme loaded just so others
    resolve it has only the models reached from other themes written, which says nothing
    about what it dropped.
    """
    for path, node in registry._themes.items():
        tenant = registry.theme_tenant(path)
        if tenant is None or node.source != "spec":
            continue
        if not any(o.theme_path == path and o.tenant_id == tenant for o in owners.values()):
            continue  # a stale version: left as it is
        keep_models: set[str] = set()
        keep_fields: set[tuple[str, str]] = set()
        for name, owner in owners.items():
            if owner.theme_path != path or owner.tenant_id != tenant:
                continue
            keep_models.add(name)
            keep_fields.update((name, f) for f in getattr(all_models[name], "model_fields", {}))
        await sink.deactivate_missing(tenant, path, keep_models, keep_fields)


async def ensure_catalog_models(registry: ThemeRegistry, sink: CatalogSink) -> None:
    """
    Write a (:CatalogModel) singleton for every Pydantic model reachable from the
    registered themes and the pharmaceutical model hierarchy.

    Writes, through *sink*:
      (:CatalogModel {name, description, selectable})  — one per unique model class
      (:CatalogModel)-[:HAS_FIELD]->(:ModelField)       — one per Pydantic field
      (:CatalogModel)-[:AGGREGATES {field_name, is_list, required}]->(:CatalogModel)
                                                        — when a field references another model

    selectable=True  : model appears in a theme's SELECTABLE_MODELS list (valid annotation target)
    selectable=False : sub-model or aggregator, not directly selectable for annotation

    The instance-key indexes are requested in the same pass (best effort: the
    sink logs a failed index and does not raise).

    Idempotent. Call once at agent startup (see :func:`ensure_catalog_models_once`).

    Parameters
    ----------
    registry:
        The theme registry whose models seed the catalog.
    sink:
        Open catalog sink; every statement is emitted as the traversal reaches it.
    """
    from scinr.newton.utils.theme_registry import ThemeRegistry

    # ── 1. Collect selectable model names and seed set from all themes ────────
    selectable_names: set[str] = set()
    seed_classes: dict[str, type] = {}
    for theme_node in registry._themes.values():
        for cls in theme_node.models:
            selectable_names.add(cls.__name__)
            if cls.__name__ in seed_classes and seed_classes[cls.__name__] is not cls:
                _warn_homonyms(seed_classes[cls.__name__], cls)
            seed_classes[cls.__name__] = cls

    # ── 2. Recursively discover every referenced Pydantic model via BFS ───────
    all_models = _collect_all_model_classes(seed_classes)

    # ── 3. Where each class is written: its tenant (and theme and version) ────
    # Classes of a stale version of a specification theme are left out of every pass
    # below: what is already in the catalog is newer.
    all_owners = {name: _owner_of(registry, name) for name in all_models}
    stale = await _stale_themes(registry, sink, all_owners)
    owners = {
        name: owner
        for name, owner in all_owners.items()
        if (owner.tenant_id, owner.theme_path) not in stale
    }
    known_models = all_models  # references to a model of a stale theme still resolve
    all_models = {name: cls for name, cls in all_models.items() if name in owners}

    field_count = 0
    agg_count = 0

    # ── 4. Create / update CatalogModel nodes ─────────────────────────────────
    for model_name, cls in all_models.items():
        description = ThemeRegistry._get_docstring_description(
            cls, full_docstring=get_config().full_docstring
        )
        selectable = model_name in selectable_names
        owner = owners[model_name]
        await sink.merge_catalog_model(
            owner.tenant_id, model_name, description, selectable, **owner.theme_kwargs()
        )

    # ── 5. Create HAS_FIELD relationships ─────────────────────────────────────
    for model_name, cls in all_models.items():
        if not hasattr(cls, "model_fields"):
            continue
        owner = owners[model_name]
        for field_name, field_info in cls.model_fields.items():
            field_type = _field_type_str(field_info.annotation)
            field_description = field_info.description or ""
            field_required = field_info.is_required()
            await sink.merge_model_field(
                owner.tenant_id,
                model_name,
                field_name,
                field_type,
                field_description,
                field_required,
                **owner.theme_kwargs(),
            )
            field_count += 1

    # ── 6. Create AGGREGATES relationships between CatalogModel nodes ──────────
    for model_name, cls in all_models.items():
        if not hasattr(cls, "model_fields"):
            continue
        for field_name, field_info in cls.model_fields.items():
            refs = _extract_model_refs(field_info.annotation)
            if not refs:
                continue
            required = field_info.is_required()
            for ref_cls, is_list in refs:
                ref_name = ref_cls.__name__
                if ref_name not in known_models:
                    continue  # Target not in the known model graph
                await sink.merge_aggregates(
                    owners[model_name].tenant_id,
                    model_name,
                    all_owners[ref_name].tenant_id,
                    ref_name,
                    field_name,
                    is_list,
                    required,
                )
                agg_count += 1

    # Pass A: Enrich ModelField nodes with json_schema_extra metadata
    entity_label_count = 0
    instance_key_count = 0
    instance_key_props: set[str] = set()
    for model_name, cls in all_models.items():
        if not hasattr(cls, "model_fields"):
            continue
        for field_name, field_info in cls.model_fields.items():
            extra = field_info.json_schema_extra or {}
            if not isinstance(extra, dict):
                continue
            is_instance_key = bool(extra.get("instance_key", False))
            entity_label = extra.get("entity_label")  # str or None
            if not is_instance_key and entity_label is None:
                continue  # Nothing to enrich
            await sink.set_field_metadata(
                owners[model_name].tenant_id, model_name, field_name, is_instance_key, entity_label
            )
            if is_instance_key:
                instance_key_count += 1
                instance_key_props.add(field_name)
            if entity_label is not None:
                entity_label_count += 1

    # Pass A': one (tenant_id, <key>) index per distinct instance_key property
    await sink.ensure_instance_key_indexes(instance_key_props)

    # Pass B: Create EntityLabel schema nodes and PRODUCES_ENTITY relationships
    produces_entity_count = 0
    for model_name, cls in all_models.items():
        if not hasattr(cls, "model_fields"):
            continue
        for field_name, field_info in cls.model_fields.items():
            extra = field_info.json_schema_extra or {}
            if not isinstance(extra, dict):
                continue
            entity_label = extra.get("entity_label")
            if entity_label is None:
                continue
            await sink.link_produces_entity(
                owners[model_name].tenant_id, model_name, field_name, entity_label
            )
            produces_entity_count += 1

    # Pass C: Create schema-level EntityLabel→EntityLabel edges from field_relationships
    field_rel_count = 0
    for model_name, cls in all_models.items():
        if not hasattr(cls, "model_fields"):
            continue
        for field_name, field_info in cls.model_fields.items():
            extra = field_info.json_schema_extra or {}
            if not isinstance(extra, dict):
                continue
            field_rels = extra.get("field_relationships")
            if not field_rels:
                continue
            source_entity_label = extra.get("entity_label")
            if source_entity_label is None:
                continue  # source field must have entity_label
            for rel in field_rels:
                to_field_name = rel.get("to_field")
                rel_type = rel.get("rel_type")
                if not to_field_name or not rel_type:
                    continue
                # Resolve entity_label of the to_field on the same model
                to_field_info = cls.model_fields.get(to_field_name)
                if to_field_info is None:
                    continue
                to_extra = to_field_info.json_schema_extra or {}
                if not isinstance(to_extra, dict):
                    continue
                target_entity_label = to_extra.get("entity_label")
                if target_entity_label is None:
                    continue  # to_field must also have entity_label
                if not _validate_rel_type(
                    rel_type, f"{model_name}.{field_name}.field_relationships"
                ):
                    continue
                await sink.merge_field_relationship(
                    owners[model_name].tenant_id,
                    rel_type,
                    source_entity_label,
                    target_entity_label,
                    model_name,
                    field_name,
                    to_field_name,
                )
                field_rel_count += 1

    # Pass D: Create schema-level CatalogModel→CatalogModel edges from instance_relationships
    instance_rel_count = 0
    for model_name, cls in all_models.items():
        if not hasattr(cls, "model_fields"):
            continue
        for field_name, field_info in cls.model_fields.items():
            extra = field_info.json_schema_extra or {}
            if not isinstance(extra, dict):
                continue
            instance_rels = extra.get("instance_relationships")
            if not instance_rels:
                continue
            for rel in instance_rels:
                target_model = rel.get("target_model")
                join_via = rel.get("join_via", {})
                rel_type = rel.get("rel_type")
                if not target_model or not rel_type:
                    continue
                if target_model not in known_models:
                    log.warning(
                        "ensure_catalog_models: instance_relationship on "
                        "%s.%s references unknown target_model=%r — skipping",
                        model_name,
                        field_name,
                        target_model,
                    )
                    continue
                is_composite = len(join_via) > 1
                join_via_json = json.dumps(join_via, sort_keys=True)
                if not _validate_rel_type(
                    rel_type, f"{model_name}.{field_name}.instance_relationships"
                ):
                    continue
                await sink.merge_instance_relationship(
                    owners[model_name].tenant_id,
                    rel_type,
                    model_name,
                    all_owners[target_model].tenant_id,
                    target_model,
                    field_name,
                    join_via_json,
                    is_composite,
                )
                instance_rel_count += 1

    # What a specification theme no longer defines stays in the graph, marked inactive
    await _deactivate_missing(registry, sink, all_models, owners)

    log.info(
        "ensure_catalog_models: %d CatalogModel nodes (%d selectable), "
        "%d HAS_FIELD, %d AGGREGATES, %d PRODUCES_ENTITY relationships, "
        "%d ModelField nodes with entity_label, %d instance_key fields, "
        "%d field_relationship edges, %d instance_relationship edges",
        len(all_models),
        len(selectable_names),
        field_count,
        agg_count,
        produces_entity_count,
        entity_label_count,
        instance_key_count,
        field_rel_count,
        instance_rel_count,
    )


async def ensure_theme_structure(registry: ThemeRegistry, sink: CatalogSink) -> None:
    """
    Write the (:Theme) nodes mirroring the models/ folder hierarchy, through *sink*.

    Writes:
      - (:Theme {path, name}) for each discovered theme folder
      - (:Theme)-[:HAS_SUBTOPIC]->(:Theme) for nested theme relationships
      - (:CatalogModel)-[:BELONGS_TO_THEME]->(:Theme) for each model-to-theme mapping

    Idempotent. Call once at agent startup alongside :func:`ensure_catalog_models`
    (see :func:`ensure_theme_structure_once`).
    """
    structure = registry.get_neo4j_theme_structure()

    # A specification theme whose version is lower than the one already stored is left alone
    stale: set[str] = set()
    for item in structure:
        version = item["theme_version"]
        if version is None:
            continue
        stored = await sink.read_theme_version(item["tenant_id"], item["path"])
        if stored is not None and version < stored:
            log.info(
                "Theme '%s' (tenant %s) already holds version %d; not overwriting it with version %d",
                item["path"],
                item["tenant_id"],
                stored,
                version,
            )
            stale.add(item["path"])
    structure = [item for item in structure if item["path"] not in stale]
    tenants = {item["path"]: item["tenant_id"] for item in structure}

    # Create all Theme nodes
    for item in structure:
        extra: dict[str, Any] = {}
        if item["spec_hash"] is not None:
            extra = {"theme_version": item["theme_version"], "spec_hash": item["spec_hash"]}
        await sink.merge_theme(item["tenant_id"], item["path"], item["name"], **extra)

    # Create HAS_SUBTOPIC relationships between nested themes (never across tenants: a
    # tenant's theme under a global parent would show the tenant's path to everybody)
    for item in structure:
        parent = item["parent_path"]
        if parent and tenants.get(parent) == item["tenant_id"]:
            await sink.link_subtopic(item["tenant_id"], parent, item["path"])

    # Create BELONGS_TO_THEME relationships from CatalogModel to Theme
    for item in structure:
        for model_name in item["model_names"]:
            await sink.link_model_to_theme(item["tenant_id"], model_name, item["path"])

    log.info(
        "ensure_theme_structure: %d Theme nodes and their relationships merged",
        len(structure),
    )


# ---------------------------------------------------------------------------
# Process-level memoization guards
#
# ensure_catalog_models()/ensure_theme_structure() are idempotent in the graph (they
# use MERGE), but not idempotent at the Python-process level: if called N
# times concurrently (e.g. once per document/task), they perform N redundant
# round-trips to the graph database. These "_once" wrappers ensure the underlying function
# runs exactly once per process, even under concurrent asyncio callers, using
# a check-lock-check pattern (a plain bool is not safe here: two tasks could
# both read False before the first finishes writing).
# ---------------------------------------------------------------------------

_catalog_models_ensured: bool = False
_catalog_models_lock = None

_theme_structure_ensured: bool = False
_theme_structure_lock = None


def _get_catalog_models_lock():
    """Return (creating if needed) the lock guarding ensure_catalog_models_once."""
    global _catalog_models_lock
    if _catalog_models_lock is None:
        _catalog_models_lock = asyncio.Lock()
    return _catalog_models_lock


def _get_theme_structure_lock():
    """Return (creating if needed) the lock guarding ensure_theme_structure_once."""
    global _theme_structure_lock
    if _theme_structure_lock is None:
        _theme_structure_lock = asyncio.Lock()
    return _theme_structure_lock


async def ensure_catalog_models_once(registry: ThemeRegistry) -> None:
    """
    Process-memoized wrapper around :func:`ensure_catalog_models`.

    Runs the real (idempotent in the graph) setup exactly once per process, even if
    called concurrently from multiple tasks. Subsequent calls are a no-op.
    Use reset_catalog_memoization() to force a re-run (e.g. in tests or after
    configure() changes the underlying registry/driver).
    """
    global _catalog_models_ensured
    if _catalog_models_ensured:
        return
    async with _get_catalog_models_lock():
        if _catalog_models_ensured:
            return
        async with get_graph_store().annotation.catalog_sink() as sink:
            await ensure_catalog_models(registry, sink)
        _catalog_models_ensured = True


async def ensure_theme_structure_once(registry: ThemeRegistry) -> None:
    """
    Process-memoized wrapper around :func:`ensure_theme_structure`.

    Runs the real (idempotent in the graph) setup exactly once per process, even if
    called concurrently from multiple tasks. Subsequent calls are a no-op.
    Use reset_catalog_memoization() to force a re-run (e.g. in tests or after
    configure() changes the underlying registry/driver).
    """
    global _theme_structure_ensured
    if _theme_structure_ensured:
        return
    async with _get_theme_structure_lock():
        if _theme_structure_ensured:
            return
        async with get_graph_store().annotation.catalog_sink() as sink:
            await ensure_theme_structure(registry, sink)
        _theme_structure_ensured = True


def reset_catalog_memoization() -> None:
    """
    Reset the process-level memoization guards for ensure_catalog_models_once
    and ensure_theme_structure_once.

    Call this after configure() so the next pipeline run re-executes the
    Graph schema setup (e.g. after the theme registry or driver changed).
    Also drops the cached locks, since an asyncio.Lock created under a
    now-closed event loop should not be reused by a later run.
    """
    global _catalog_models_ensured, _catalog_models_lock
    global _theme_structure_ensured, _theme_structure_lock
    _catalog_models_ensured = False
    _catalog_models_lock = None
    _theme_structure_ensured = False
    _theme_structure_lock = None
