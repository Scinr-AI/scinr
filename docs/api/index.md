# API Reference Overview

Welcome to the `scinr.newton` API reference. All API documentation is auto-generated from Python docstrings using mkdocstrings.

## Core Modules

- [Pipeline](pipeline.md): ``run_pipeline()`` orchestrator.
- [Progress](progress.md): live progress of ``run_pipeline()`` — ``ProgressEvent`` (one per stage boundary of each document), the ``ProgressCallback`` / ``AsyncProgressCallback`` base classes, and the built-in ``ProgressTracker`` with ``snapshot()``.
- [Configuration](config.md): ``configure()``, ``get_config()``, ``ScinrConfig``.
- [Stages](stages.md): Individual stage runner functions (Stages 0-5).
- [Normalization](normalization.md): ``NormalizationEngine`` and normalization utilities.
- [Results](results.md): ``PipelineResult``, ``StageResult``, ``DocumentResult``, ``DeletionResult``, ``OrphanCollectionResult``, ``FreezeResult``, ``RestoreResult``.
- [Exceptions](exceptions.md): ``ScinrError`` hierarchy.
- [Deletion](deletion.md): ``delete_document()`` — permanent document removal with cascade and garbage collection, always scoped to one tenant (``tenant_id`` is mandatory; ``None`` / ``"__public__"`` = public documents); ``collect_orphans()`` — maintenance sweep of every orphaned extraction node of a tenant.
- [Freezing](freezing.md): ``freeze_document()``, ``restore_document()``, ``export_document_snapshot()`` — archive a document's subtree to a snapshot, reduce it to a stub and rebuild it later; same tenant-scoped selector as ``delete_document()``.
- [Converters](converters.md): Document format converters, including images, audio, video and the embedded-image enrichment.
- [Media](media.md): ``Transcriber`` interface, ready-made transcribers (``OpenAICompatibleTranscriber``, ``FasterWhisperTranscriber``), ``ffmpeg`` helpers and ``FileMetadata``.
- [Storage](storage.md): Storage backends (MongoDB, PostgreSQL, SQLite, none).
- [Graph Store](graph-store.md): The `GraphStore` interface the pipeline writes through, and its Neo4j and SQL implementations.
- [SQL Administration](sql-admin.md): `setup_sql_schema()`, `grant_tenant_access()`, `revoke_tenant_access()`, `list_tenant_access()` — schema setup and per-tenant access for PostgreSQL.
- [Navigation](navigation.md): Read-only, engine-abstracted graph traversal (Neo4j, PostgreSQL, SQLite) — documents, structure nodes, model instances, entities.
- [Theme Specs](theme-specs.md): ``ThemeSpec``, ``validate_theme_spec()``, ``build_theme_from_spec()``, base profiles, normalization functions (``post``), translators, ``dry_run_extraction()`` and ``dry_run_tabular()``.
- [Utilities](utilities.md): Theme registry, LLM factory, and utilities.

## User Guides

For tutorials and how-to guides, see the [User Guides](../user-guides/quick-start.md) section.
