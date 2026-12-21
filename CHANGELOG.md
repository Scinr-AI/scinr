# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Navigation: `include_descendants`.** `list_model_classes_in_use(document=...)`, `get_extraction_links`,
  `list_extraction_field_keys` and `get_model_instances_in_documents` accept `include_descendants=True` to also
  cover the `latest` documents below the given one(s) through `IS_COMPOSED_OF` (any depth), resolved in the
  database on both backends. A folder can be passed instead of listing its leaf documents; a record reachable
  from several documents is counted once. The default (`False`) keeps the previous behaviour.

## [0.8.0] - 2026-12-15

Faithful ingestion: ingestion no longer discards content silently; what cannot be kept is counted in
`DocumentResult.losses`. See `plans/ingesta-fiel/`.

### Breaking

- **Formats removed.** `.html`, `.htm`, `.pptx`, `.txt` and `.md` are no longer converted: ingestion skips them with
  the reason `unsupported format in this version: .ext`. `get_converter` raises `DisabledFormatError` (subclass of
  `UnsupportedFormatError`) and `list_supported_extensions` no longer lists them. `convert_api` (API JSON/XML) always
  raises `DisabledFormatError`. The converter classes stay in the package, unregistered, and can be re-enabled with
  `extra_converters`. Supported: PDF, DOCX, CSV, XLSX, plus image, audio and video. `.xls` is still rejected.
- **Normalization.** `list[X]` fields now receive a list with one item per element (before: one loose, unvalidated
  object). A result the field rejects is no longer assigned bypassing validation: it is counted as
  `normalization_rejected`. The unique key of a list field is `X[]:md5`. The LLM identifies entries by number
  (`--- Entry N ---`); custom prompts or fake LLMs that parsed the long key must adapt (answers by full key still
  match). Unanswered entries are retried one by one. `process_key_batch` no longer takes `retry_count` and splits
  mixed target types; `_call_llm_batch` and `_apply_to_instance` are removed.
- Tabular rows are revalidated after normalization (child keys derived by the parent appear, `dict` submodels become
  instances, pydantic coercions apply).
- `DocumentResult.losses` is new; `has_omissions` and `PipelineResult.documents_with_omissions` take it into
  account (tabular documents are included now). `IntermediateDocument` gains `losses` and `result_fields()`.
- **Tabular reader.** `SheetScan` has new fields; `iter_sheet_batches` signature is
  `(path, sheet, batch_size=500, delimiter=None, *, header_row=None, header_rows=None, layout=None)`. Rows are no
  longer trimmed to the header width (extra columns are `col_N` / the column letter; empty headers too). A title or
  report line above the table is now preamble, not the header, so such files produce different rows when re-ingested.
  Each `Row` has `source_row`; `row_n` ids do not change. Row descriptions escape `|` and turn line breaks into
  `<br>`. `_merge_values` removes only identical values. XLSX values are read as displayed (ISO dates, `7.5%`,
  `00123`); formulas, comments, links, hidden cells and merged ranges are annotated. CSV: detected encoding with
  strict decoding (UTF-16 is read), delimiter chosen by field-count stability. `run_pipeline` /
  `run_tabular_pipeline` accept `tabular_header_row` and `tabular_header_rows`. `ModelDecision` stores
  `column_mapping`, `unmapped_columns` and `tried_themes`. The SQL upsert of `Row` now overwrites `props`.
- **DOCX.** The converter no longer discards content: page headers/footers, automatic numbering, hyperlinks, content
  controls, revisions, fields, equations, text boxes, nested tables, notes, comments, `~~deleted~~` and `<hidden>`
  text are emitted with source tags. Merged cells no longer repeat text; a page break inside a paragraph no longer
  drops its text; images without vision description are written as `<image index="N" alt="..."/>`. More text per
  page means more tokens in structure extraction.
- `losses["row_revalidation_failed"]` counts only rows where the fallback plan leaves a submodel unconverted or
  drops items.
- **Prompts.** Structure prompts no longer discard the cover page or metadata lines: a document identification block
  is extracted as a `field_group` wherever it appears. Revision history, index and bibliography are still dropped.
  Entity extraction adds `<document_context>` (document name and identification, up to 2000 characters) to every
  section. `ExtractionStore.fetch_targets` returns `role`; `process_single_extraction_target` and
  `_extract_entities` accept `document_context`.

### Added

- Common source-tag vocabulary in `converters/base.py`; automatic numbering resolver (`converters/docx_numbering.py`).
- Loss counters (`scinr.newton.losses`): `normalization_unanswered`, `normalization_rejected`,
  `row_revalidation_failed`, `submodel_items_dropped`, `submodels_stringified`, `unmapped_columns`, `extra_columns`,
  `ragged_rows`, `preamble_rows`, `formulas_without_value`, `docx_unknown_elements`, `docx_numbering_unresolved`.
- Alternative themes in the tabular graph: `classify_theme` proposes up to 2 `alternative_themes`; if `decide_model`
  finds no model, `next_theme` retries with the next one.
- `charset-normalizer` is a direct dependency.
- `ModelClassSummary.extracted` (records an `ExtractionResult` points at) and `kind`; `ModelLinkSummary.to_kind`,
  `field_name` and `shared`. Defaults keep the previous values.
- `include_entities=True` on `summarize_model_classes` and `summarize_model_instance_links`: labeled entities as extra
  rows, and how many are shared by two or more classes.
- `memory_fingerprint()` and `MemoryFingerprint`: a cheap read that changes when documents are ingested, deleted,
  frozen or restored (for caches). Neo4j and SQL backends.

### Changed

- `summarize_model_classes`, `summarize_model_instance_links` and the records part of `summarize_sources` are now
  aggregated in the database (Cypher / SQL) instead of loading every node and edge. Same results; the Python
  functions in `navigation/_records.py` stay as the reference for the parity tests.

### Fixed

- **Neo4j: tabular rows half written by deadlocks.** Rows of a sheet written in parallel deadlocked on the nodes they
  share (`Neo.TransientError.Transaction.DeadlockDetected`), and the statements that hit it were not retried. Each
  statement committed on its own, so the row kept its `ExtractionResult` and only part of its subgraph, looked like a
  complete row, and was reported as lost (`N row(s) ... lost`) although it was in the graph. Now each row with a model
  is one Neo4j transaction, as on the SQL backends: it is written whole or not at all, and a deadlock rewrites the
  whole row (`with_neo4j_retry`, 300 s budget, `TABULAR_RETRY_BUDGET` in `graph/neo4j/retry.py`). So that rows do not
  take turns on the locks a transaction keeps until it commits:
  - before the rows of a batch, `prewrite_shared_nodes()` writes once the nodes two or more rows share (with this
    job's provenance, their properties and the links between them), but only the writes two or more rows make: a
    value or link of a single row stays in that row's transaction, so a row that fails leaves nothing of its own
    behind. Only on Neo4j (`ExtractionOps.prewrites_shared_nodes`): the SQL stores update a matched row anyway;
  - inside a row, a matched node is only `SET` when its provenance or properties change, and a link from one of the
    row's own new nodes is created after checking it does not exist instead of `MERGE`d (the `MERGE` locked the
    `CatalogModel` every row links).

  Measured on a throwaway Neo4j 2026.09 with 40 rows over shared organisations and 20 ms per statement: before, 4–13
  of the rows were left truncated per run; now none, in 4.4–4.8 s instead of 3.1 s (the prewrite is serial, once per
  batch of 500 rows). Documents keep writing statement by statement, with the same Cypher.
  Only a transient error repeats the row: a `GraphConnectionError` (server unreachable), an authentication error or a
  `GraphResourceError` (`MemoryPoolOutOfMemoryError`) fails it at once, so an outage does not hold every row for
  300 s. A repeated row counts its losses (`DocumentResult.losses`) once, and a row that is never written counts none.
  New API: `ExtractionOps.retry_shared_transaction(work)` (the SQL stores keep `with_sql_retry`),
  `ExtractionOps.prewrites_shared_nodes`, `Neo4jExtractionOps.supports_shared_transaction = True`, and
  `with_neo4j_retry(..., max_elapsed=)`, which also retries a `TransientGraphError` (and no other translated error).

## [0.7.3] - 2026-12-14

### Changed

- Tabular pipeline guide, §7: rows are built with `model_construct`, so they are not validated (no type conversion,
  no validators, no `post` functions); the guide said they were. It also links the tabular dry run. Documentation
  only: the behaviour is that of 0.7.2.
- Tabular rows without a model are written in batches (`replace_raw_extraction_results_many`,
  `link_raw_column_values_many`): one transaction replaces the `ExtractionResults` of a batch and another links its
  column values, instead of about `2 + columns` transactions per row. Repeated values of a batch are deduplicated
  before the `INSERT` and keep the provenance of every row. The graph written is the same. Neo4j keeps writing row by
  row (a default loop over the per-row methods). The raw sink gets the optional `BatchedTabularSink` protocol and the
  `RawExtractionRow` / `RawColumnLink` types.
- Tabular rows with a model are written in one atomic transaction per row on PostgreSQL and SQLite
  (`ExtractionOps.sink(shared_transaction=True)`, `supports_shared_transaction`,
  `write_extraction_subgraph(..., shared_transaction=True)`): a row that fails halfway no longer leaves a partial
  `ExtractionResult`, and a transient error rewrites the whole row. Longer transactions on common `Entity` rows can
  raise `40P01` deadlocks, which are retried.
- `with_sql_retry` and `with_sql_retry_sync` also treat a `TransientGraphError` as transient (what a sink method
  raises once the driver error is translated).

### Added

- `tabular_row_writers` (default `10`, env `TABULAR_ROW_WRITERS`) and `tabular_parallel_files` (default `None`: the
  `parallel_docs` of the call, env `TABULAR_PARALLEL_FILES`), both `>= 1` or `ConfigurationError`. The number of
  concurrent writes of the tabular pipeline is their product; `graph_concurrency` and `graph_sync_concurrency` never
  bounded it. The row writers used to be the fixed constant `_PARALLEL_ROW_WRITES = 10`.
- `max_elapsed` (optional, seconds in total, waits included) in `with_sql_retry` and `with_sql_retry_sync`; `None`
  keeps the old behaviour. `TABULAR_RETRY_BUDGET` (300 s) is what the tabular writers and `SqlExtractionSink` use.

### Fixed

- The tabular pipeline no longer blocks the event loop: `create_tabular_document` and `store.schema.setup()` run with
  `asyncio.to_thread`. While one file waited for a connection, the whole process (and the transactions of the other
  files) stopped.
- Tabular files and rows that are not written count as failed. `DocumentResult.nodes_failed` includes the lost rows,
  and `StageResult.errors` gets one summary per file with losses (position, counts and exception types, never file
  names or content), so `StageResult.success` is `False`. Before, a row that failed was logged as a warning
  ("after retries", though nothing was retried) and the file reported success.
- PgBouncer's `query_wait_timeout` (SQLSTATE `08P01` with that text in the message) is classified as transient and
  retried with the existing back-off instead of failing at once. Any other `08P01` stays a connection error.
  `create_tabular_document` is idempotent and is now retried (`retry=True`, 300 s budget).

## [0.7.2] - 2026-12-12

Spreadsheets can now be tested before ingesting them: `dry_run_tabular` runs the tabular pipeline on the first rows
of a CSV / XLSX with a fixed theme and writes nothing. The tabular ingest behaves as before.

### Added

- Dry run of tabular files: `dry_run_tabular(theme_path, path, *, sheet_from, sheet_to, rows_per_sheet, model,
  delimiter, max_sheets, max_rows_per_sheet, max_total_rows)` runs the tabular pipeline on the first rows of some
  sheets of a CSV / XLSX with the theme fixed, and writes nothing (no graph, no storage, no `classify_theme`). It
  reuses the pipeline's scan and preview, `decide_model`, `map_columns`, row routing, composite instantiation and
  `normalization_model` normalization. The result (`DryRunTabularResult`, `DryRunSheetResult`, `DryRunRowResult`,
  `DryRunRowNormalization`, `DryRunColumn`, `DryRunColumnTarget`, `DryRunFieldWithoutColumn`) gives, per sheet, the
  model and its rationale, the column mapping and what the rows really use of it (`analyze_mapping`), the fields
  without column, each row's instance and normalizations, `post_steps_skipped` and `warnings`
  (`replacement_characters`, `duplicate_headers`). Limits: 10 sheets, 50 rows per sheet (20 by default), 200 rows
  in total.
- `TabularFileError`: a tabular file that `dry_run_tabular` cannot read (binary CSV, broken XLSX, `.xls`).
- Tabular reader: `list_tabular_sheets()` and `list_tabular_sheet_headers()` (non-empty sheets in file order, each
  read only up to its header) and `scan_tabular_file(..., sheet_names=...)` (scans only those sheets).
- Tabular write path helpers, shared with the dry run: `rows.resolve_row_schema()` / `RowSchema`,
  `graph_writer.uses_tabular_normalization()`, `tabular_normalization_llm()` and `normalize_unique_keys()`. The
  ingest calls them in the same order as before: its behaviour does not change.

### Changed

- The guide no longer says that `post` functions run on tabular ingestion: rows are built with `model_construct`,
  so neither `post` nor the type conversion applies to them (unchanged behaviour, now documented).

## [0.7.1] - 2026-12-10

A whole ontology can now be uploaded as several themes. Shared models live in **support themes** (loaded only for
the themes that use them), a theme can select models of its dependencies, several themes travel together in a
**bundle** document, and a tolerant translator turns a Python package with nested themes into a bundle without
running it. Existing specs, hashes and the single-theme functions keep working as before.

### Added

- Generic normalization functions. The `post` of a **model** now holds *record steps*, which run in a
  `model_validator(mode="before")` named `scinr_post_before` (`post_record_validator`, `record_steps_of`) before the
  fields are validated: `derive` (a key or id made from other fields, with `join`, `prefix`, `steps`, `when` and
  `default`), `clear_values`, `split_fields` and `slug_fields`. A child model runs the steps of its parent first.
  New field functions: `enum`, `key`, `slug`, `unique`, `first`, `label_key` (a step of `derive`), and `min`/`max` for
  `number`. A function in the wrong `post` gives the new issue `post_wrong_level`; the old `post_not_supported` no
  longer exists. `compare_model_behaviour(a, b, samples)` compares what two classes do with the same inputs. The
  `spec_hash` of specs without `post` in their models does not change.
- Support themes: a theme spec can declare `theme.role: support` (`ThemeRole`, `ThemeInfo.role`, `ThemeNode.role`).
  A support theme holds models and enums shared by other themes and has no selectable models: validation accepts
  it without `selectable` (new code `support_has_selectable`), it is loaded only for the themes that depend on it,
  and `ThemeRegistry.support_theme_paths()` lists them. The role is written to a document only when it is `support`,
  so the `spec_hash` of existing specs does not change.
- Theme bundles: `ThemeBundle` (`bundle_version`, `description`, `themes`: a list of whole `ThemeSpec`, each with the
  same `spec_hash` as when it is read alone) with `load_theme_bundle`, `dump_theme_bundle`, `theme_bundle_json_schema`
  and `SUPPORTED_BUNDLE_VERSIONS`. `validate_theme_bundle` validates the themes together, dependencies first, so they
  see each other (re-exports, name clashes); it adds `unknown_bundle_version`, `bundle_duplicate_path`,
  `bundle_path_taken` and `bundle_dependency_cycle` (`bundle_order`, `BundleLimits`, `BundleValidation`).
  `available_theme_from_spec` describes a spec that is not loaded for the themes that depend on it.
- A theme can list in `selectable` the models of the themes in its `depends_on` (re-exported models). A name that
  belongs to a theme that is not in `depends_on` gives the new issue `reference_not_in_depends_on`.
- Python themes: `catalog.py` can set `THEME_ROLE = "support"` and can import models of its dependencies in
  `SELECTABLE_MODELS`; `translate_python_theme`, `render_theme_python` and `export_theme_spec` handle both.
- Bundle translator: `translate_python_bundle_zip` and `translate_python_bundle` turn a Python package with nested
  themes, shared modules and base classes with code into a `ThemeBundle` without running anything. Every folder with
  a `catalog.py` is a theme; the shared modules of each folder become support themes; imports between themes become
  `depends_on` and re-exported selectables (`BundleTranslationResult`, `BundleThemeTranslation`). Shared modules that
  only re-export their sub-themes are dropped, and cycles made only of shared modules are merged into one support
  theme. The zip is read with `ArchiveLimits` (size, files, compression ratio, unsafe paths and links) before any
  content is read.
- Lenient translation: `translate_python_theme` and `translate_python_zip` accept `profiles` (qualified name to base
  profile) and `mode="lenient"`, which keeps a model that has methods, validators or `model_config` and reports what
  it dropped as warnings (`code_dropped`, `model_config_dropped`, `module_code_dropped`, `field_value_approximated`,
  `field_template_approximated`, `graph_key_dropped`, `metadata_dropped`). The default stays `"strict"`.

- Multiple inheritance in specs: `extends` accepts a list of models (`extends: [A, B]`) and a list can be combined
  with `base` (the profile goes last in the class). A single name is still written and hashed as before, so the
  `spec_hash` of existing specs does not change. Validation reports `unknown_extends` at `extends[i]` and the new
  code `invalid_mro` when the order of the parents cannot be linearised; build, render, export and the translators
  handle several parents (`ModelSpec.parents()`).
- Bundle translator: classes with the same name in different themes are renamed by appending the PascalCase theme
  name (`KeyDateLawAndJustice`; the shared unit nearest the root keeps its name) with the warning
  `class_renamed_for_uniqueness` (`class_rename_conflict` if the new name is taken). `target_model` of graph
  relationships written as strings adds the owner theme to `depends_on` with the warning `depends_on_inferred`.
- `ensure_catalog_models` and the catalog traversal log a warning when two different classes share a name
  (the last one is still the one that is written).

### Changed

- Bundle translator: a graph relationship whose `target_model` is defined by another theme adds that theme to
  `depends_on` (`depends_on_inferred`), unless the dependency would close a cycle that includes a selectable theme;
  then the relationship is kept without the dependency and resolved by name (warning `graph_reference_by_name`).
  It is dropped with the warning `graph_reference_dropped` only when its target is ambiguous (a class name that
  several themes define), when the theme of its target could not be translated, or when it is kept by name and
  `join_via` names a field the target does not have. Re-importing an ontology may bring back relationships that
  were dropped before. In lenient mode an enum member that is not a text literal is dropped with
  `enum_member_dropped`.
- Validation: a graph relationship (`instance_relationships`) may target a model of a visible theme that is not in
  `depends_on`: it is resolved by name at ingestion and gives the warning `graph_reference_by_name` instead of the
  error `reference_not_in_depends_on`; a `join_via` field missing in that target is a warning too. Types, `extends`,
  `one_of` and `selectable` still need `depends_on`.
- Validation: the fields a base profile (other than `plain`) brings are not visible to the validator, so the source
  fields of a normalization (`normalization_source_fields`, `join_via` targets) are not judged for a model that has one.
- Lenient translation keeps a field whose `description` or `json_schema_extra` cannot be evaluated and drops only
  that part (`field_description_dropped`, `field_extra_dropped`); several base profiles keep the first one
  (`base_profile_dropped`); a `NamedTuple` is left out (`named_tuple_dropped`). Strict mode is unchanged.
- Spec themes with role `support` are loaded for resolution only: they are not in `get_theme_list_for_prompt`
  or `get_all_theme_paths`, they cannot be enabled (`enabled_user_themes` ignores them with a warning), and
  `dry_run_extraction` rejects them.

### Fixed

- A theme built from a specification can use an enum that its dependency defines even if no model of that dependency
  uses it. `ThemeNode.enums` keeps the enums a built theme defines, and building and validating the themes that depend
  on it look there (before, the enum was only found through the fields of the dependency's models and the dependent
  failed with `unknown_type_reference`).
- Bundle translator: a parent theme that only offered the models of its sub-themes (its `SELECTABLE_MODELS` lists them,
  or joins the lists imported from their catalogs with `_A + _B`, `[*_A]`) no longer ends with no selectable model
  (`selectable_empty`, and its sub-themes could not be built). The listed models are dropped
  (`descendant_selectable_dropped`) and the theme becomes a support theme that keeps its own models
  (`theme_demoted_to_support`). Any other computed `SELECTABLE_MODELS` is still `non_literal_value`.

## [0.7.0] - 2026-12-08

Extraction themes can now be described as data. A **theme spec** is a YAML or JSON document with the enums,
models, fields, graph options and cleaning rules of a theme; scinr validates it and builds the classes itself,
so a theme can come from a user or an editor without shipping code. The release also adds the functions that
go with it (validation, translators between Python themes and specs, a dry run on a few pages) and gives the
graph catalog a tenant and versions, so several organizations can have models with the same names. Python
themes keep working as before. See the new [Theme Specs](docs/user-guides/theme-specs.md) guide.

### Added

- Declarative theme specs: `ThemeSpec` and its parts, `load_theme_spec`, `dump_theme_spec`, `spec_hash`,
  `theme_spec_json_schema`, `SUPPORTED_SPEC_VERSIONS`, `SpecError` and `SpecFormatError`.
- Base profiles of spec models: `register_model_base`, `get_model_base`, `list_model_bases`, `ModelBaseInfo`,
  the built-in `plain` and `strict` profiles and the entry point group `scinr.newton.model_bases`.
- Field normalization functions (`post`): `trim`, `case`, `replace`, `extract`, `map`, `null_if`, `number`,
  `round`, `date`, `boolean`, `split`, `join`, `pad` and `clear_if_empty`, with `list_post_functions`,
  `post_validator`, `post_model_validator`, `post_steps_of` and `trace_post_changes` for Python themes.
- `validate_theme_spec` with stable issue codes, `SpecIssue`, `AvailableTheme`, `SpecLimits`, `has_errors` and
  `available_themes_from_classes`.
- `build_theme_from_spec` and `SpecValidationError`; `configure(user_theme_specs=..., spec_namespace=...)` registers
  spec themes as user themes.
- Translators: `export_theme_spec`, `translate_python_theme`, `translate_python_zip`, `render_theme_python`,
  `TranslationResult` and `compare_model_classes`.
- `dry_run_extraction` and `convert_file_to_pages` (no graph or storage writes), with `DryRunResult`,
  `DryRunPageResult` and `PostChange`.
- `configure(spec_tenant_id=..., user_theme_versions=...)`: the tenant that owns the catalog of the spec themes and
  their versions. `GLOBAL_CATALOG_TENANT` (`"__global__"`) and `SchemaOps.ensure_catalog_tenant`.
- `tenant_id` and `active` in `CatalogModelRef`, `ModelFieldRef` and `ThemeRef`; `include_inactive` (default
  `False`) in `list_catalog_models`, `get_catalog_graph` and `list_themes`.
- `ExtractionResult` of a spec model records `theme_path`, `theme_version` and `spec_hash`.
- `ThemeNode.all_models`, `source`, `package` and `spec_hash`; `ThemeRegistry.get_resolution_classes`,
  `theme_tenant`, `theme_version`, `theme_for_class` and `catalog_tenant_for_class`.
- New guide [Theme Specs](docs/user-guides/theme-specs.md) and its API page.
- An enum of a theme spec can keep its description: `enums: {Name: {doc: "...", values: [...]}}` besides the list form
  (`EnumSpec`). The list form is still valid, an enum without description is written back as a list (the `spec_hash` of
  existing specs does not change), and `build_theme_from_spec`, `export_theme_spec`, `translate_python_theme` and
  `render_theme_python` carry the docstring of the enum, so the JSON Schema that the LLM reads is the same as the original's.

### Changed

- Spec validation: `invalid_rel_type` is now a warning when Newton would only normalize the `rel_type` (the message
  gives the value it will write); it stays an error when the value has no letters or digits.
- The catalog (`CatalogModel`, `ModelField`, `EntityLabel`, `Theme` and their relationships) now has a `tenant_id`;
  the identity of every catalog node is `(tenant_id, ...)`, also in the global catalog (`"__global__"`), and a tenant
  may have a model with the name of a global one. Catalog reads with a tenant filter return the global catalog plus
  the tenant's, and the tenant's model hides the global one with the same name. Reads of data without the tenant
  (old keys, old snapshots, rows without `tenant_id`) are treated as global.
- **Migration:** PostgreSQL migration `0003` (SQLite: `0002`) adds the catalog tenant and rewrites the catalog keys in
  `edges` and `catalog_edges`; `rls/0002_catalog_rls.sql` puts row-level security on the catalog tables. SQL databases
  need these migrations (`sql-multitenant-upgrade.sh` in Cloud) before the new version runs. The migration takes
  `FORCE ROW LEVEL SECURITY` off `edges` while it runs and restores it: the role that runs it must not be a
  superuser or have `BYPASSRLS`.
- Neo4j: `store.schema.setup()` fills `tenant_id` of existing catalog nodes with `"__global__"` and replaces the
  uniqueness constraints of `ModelField` and `EntityLabel` by ones that include `tenant_id`.
- Frozen snapshots are written with `SNAPSHOT_SCHEMA_VERSION = 2`; version 1 is still accepted and its catalog
  references are read as global.
- `enabled_user_themes=[]` now means "no user themes" instead of raising a `ConfigurationError`. Use `None` for all.
- `extra_models_paths=[]` now means no extra paths (it used to fall back to `SCINR_EXTRA_MODELS_PATHS`).
- The model resolver is seeded with every class of every loaded theme, not only the selectable ones.
- `regex` is now a direct dependency.

### Fixed

- Nested themes from `extra_models_paths` and entry points are registered once, by full path, as user themes.
- No false "overrides a built-in theme" warning.
- Entry-point themes load their own `catalog.py`.
- `export_theme_spec` no longer fails with "methods are not supported" on a subclass of a registered base profile that has
  validators (pydantic rebinds the inherited validators to the subclass), and reads annotations that pydantic left as text
  (`"list[Model]"`, a model defined later in the module). It also exports the classes defined in the same files as the
  theme models even if the catalog does not reach them, as `translate_python_theme` does.
- A theme that aggregates sub-themes (its selectable models live in the packages of its sub-themes) is exported as one
  specification that declares those classes again, instead of failing with `unknown_selectable`. A theme `a/b` may use
  the names of its ancestor `a` without `model_name_conflict` (a sibling still conflicts).
- `translate_python_theme` accepts `Field(...)` and `= ...` (a required field), a member of an enum of the upload as a
  default (`default=Level.HIGH`), and the registered base profile defined in the theme files: that class and the imports
  only it uses (`Any`, `model_validator`...) are not checked, because the host provides it.

## [0.6.1] - 2026-12-03

PostgreSQL and SQLite join Neo4j (graph and navigation) and MongoDB (storage and
snapshots) as backends, so the whole pipeline can run without either of them.
Neo4j stays the default and behaves exactly as before; its Python driver becomes
an optional extra. See the new [SQL Graph Backends](docs/user-guides/sql-graph.md)
guide and the [Graph backends](docs/architecture.md#8e-graph-backends-neo4j-and-sql)
section of the architecture.

### Licence metadata

- The package metadata now declares `GPL-3.0-or-later`, matching `LICENSE` (it said
  `Apache-2.0`).

### Breaking changes

- **`neo4j` is now an optional extra.** `pip install scinr` no longer installs the
  Neo4j driver; install `pip install "scinr[neo4j]"` to keep using
  `graph_backend="neo4j"` (the default, unchanged). Without it, `import scinr.newton`
  still works, and the first use of the Neo4j backend (`get_graph_store()`,
  `get_graph_navigator()`) raises `GraphConnectionError` with the text
  `pip install 'scinr[neo4j]'`. Add the extra to your requirements, Dockerfiles and CI.
- **Re-exports.** Nothing exported from `scinr.newton` was removed or made lazy:
  `scinr.newton.__all__` only grows. Importing the modules of the Neo4j packages
  (`scinr.newton.graph.neo4j.*`, `scinr.newton.navigation.neo4j.*`) needs the `neo4j` extra,
  because they import the driver. Outside them, no module imports `neo4j`.
- **Internal functions that exposed the driver** (`get_driver`, `get_async_driver`,
  `setup_schema(driver)`, the `driver` / `session` / `tx` arguments) were already changed in
  0.6.0 (see *Internal modules and functions* there, with the replacement of each:
  `get_graph_store()` and its sub-interfaces). This release changes no further signature.
- The default `graph_backend` is still `"neo4j"`. Making a SQL engine the default is a possible
  future change, not part of this release.

### Added

- **PostgreSQL (14 or later, no extension required) and SQLite backends** for the graph write
  path (`GraphStore`), the read-only navigation API (`GraphNavigator`), the storage
  repositories (`RawFileRepository`, `PageRepository`, including page images) and the freeze
  repository (`FreezeRepository`). One implementation with a `Dialect` per engine; SQLAlchemy
  Core, no ORM. Install with `pip install "scinr[postgres]"` or `pip install "scinr[sqlite]"`.
  - New values: `graph_backend` accepts `"postgres"` and `"sqlite"`; `storage_backend` and
    `freeze_backend` accept `"postgres"` and `"sqlite"`. All the SQL axes share one `sql_url`
    and must use the same engine. The Neo4j credentials are required only when
    `graph_backend="neo4j"`.
  - New settings (`configure()` argument / environment variable / default):
    `sql_url` / `SQL_URL` / `""`, `sql_schema` / `SQL_SCHEMA` / `"newton"`,
    `sql_pool_size` / `SQL_POOL_SIZE` / `10`, `sql_fulltext_config` / `SQL_FULLTEXT_CONFIG` /
    `"simple"`, `sqlite_files_dir` / `SQLITE_FILES_DIR` / `""` (the `.files/` folder next to
    the `.db`). `sql_url` is redacted in logs and in `repr(config)`.
  - `execute_cypher` limits (SQL backends): `cypher_max_enumeration_hops` /
    `CYPHER_MAX_ENUMERATION_HOPS` / `12` (1-64) and `cypher_max_union_branches` /
    `CYPHER_MAX_UNION_BRANCHES` / `96` (1-256), and `cypher_max_shortest_pairs` /
    `CYPHER_MAX_SHORTEST_PAIRS` / `1000` (1-100000: the end pairs a `SHORTEST` pattern may
    search, one breadth-first search per pair). A query that exceeds one is rejected with
    `CypherUnsupportedError(reason="limits")`. `cypher_default_timeout_seconds` /
    `CYPHER_DEFAULT_TIMEOUT_SECONDS` / `60` (a finite number `>= 0`; `0` disables it): the
    deadline of an `execute_cypher` call that passes no `timeout_seconds`
    (`QueryTimeoutError`). See `execute_cypher` below.
  - **Simple mode** (default): newton creates the schema on first use and migrates it when it
    is behind. Migrations are numbered `.sql` files per dialect with the `newton_schema`
    control table (no Alembic).
  - **Row-Level Security mode** (Postgres): `setup_sql_schema(admin_url, enable_rls=True,
    runtime_role=...)` creates the schema with policies, and the restricted runtime role only
    reads and writes the tenants granted to it. New administration API, exported from
    `scinr.newton`: `setup_sql_schema`, `grant_tenant_access`, `revoke_tenant_access`,
    `list_tenant_access`, with the dataclasses `SchemaStatus` and `TenantAccess`. These are
    synchronous (one-off administration calls). In RLS mode an upgrade requires running
    `setup_sql_schema` again with the administrator.
  - `TenantAccessError` (a `GraphError` and a `StorageError`): the database refused the
    operation for the tenant. In RLS mode a read of a tenant that was not granted returns
    nothing (no exception), a read without `tenant_id` sees only the granted tenants, and
    `delete_document` of a document the role cannot write raises it.
  - `execute_raw` accepts read-only SQL (`dialect="postgres"` or `"sqlite"`), enforced by the
    engine (`READ ONLY` transaction, `PRAGMA query_only`).
  - SQLite keeps raw files, images and snapshots as files next to the `.db`;
    `scinr.newton.storage.sql.blobs.find_inconsistencies()` reports files without a row and
    rows without a file after a crash. Postgres keeps them in chunks inside the database.
  - Freeze snapshots are portable across backends (`SNAPSHOT_SCHEMA_VERSION = 1`): a snapshot
    made on Neo4j can be restored on Postgres or SQLite and the other way round.
- Test suites `tests/storage_contract/` (repositories), `tests/equivalence/` (Neo4j against
  SQL, same scenarios and calls) and `tests/sql_rls/` (restricted Postgres roles, marker
  `sql_rls`); the `GraphStore` contract in `tests/contract/` now also runs on SQLite and
  Postgres.
- Developer guide [Adding a SQL engine](docs/architecture.md#adding-a-sql-engine).
- **One LLM per stage.** New `configure(llm_stage_configuration=...)` parameter and
  `StageLLMConfig` dataclass (exported from `scinr.newton`) to give the `extraction`,
  `annotation`, `entity_extraction` and `tabular` stages their own `llm`, `prompt_family` and
  `prompt_caching_enabled`. Each field left as `None` takes the global value, so without the
  new parameter nothing changes. `get_llm()`, `get_prompt_family()` and `make_system_message()`
  accept a keyword-only `stage`, and `get_stage_config()` returns the resolved settings. The
  entity extraction system message now goes through `make_system_message()`, so Bedrock prompt
  caching applies to it as to the other stages. See
  [LLM por etapa](docs/configuration.md#llm-por-etapa-per-stage-llm).
- **Paragraph anchors in Stage 1.** The current pages of each extraction prompt carry a `[[n]]`
  marker before every paragraph (numbered continuously over the whole document, in both the
  normal and the `fast_extraction` branch), and the LLM cites the paragraphs of each node in a
  new `paragraph_ranges` field instead of `source_page_ids`. After extraction the pipeline
  validates the ranges, derives `source_page_ids` from them and fills three new
  `StructureNode` properties, written by Neo4j, SQLite and Postgres: `source_paragraphs`
  (informative `"<page>:<from>-<to>"` spans), `paragraph_segmenter_version` and
  `info_units_mode`. In the SQL schema they are three new columns of `structure_nodes`
  (added to `0001_init.sql`; no migration, there is no SQL database created yet). Graphs
  already ingested lack them: read their absence as `info_units_mode = "summary"` and no
  `source_paragraphs`.
- **`run_pipeline(info_units_mode="auto" | "summary" | "verbatim")`.** `"auto"` (default): the
  LLM cites the paragraphs of each node and decides, node by node, between `"verbatim"` (the
  InfoUnits copy the source text) and `"summary"` (a second LLM call per node writes the
  InfoUnits from the original paragraphs; its text per call is bounded by
  `auto_info_units_max_input_chars`, and it uses the `extraction` stage LLM). A failed second
  call falls back to `verbatim` for that node. `"auto"` without `"extraction"` in `stages` does
  not raise. `"summary"` keeps the
  LLM-written InfoUnits. `"verbatim"` makes the LLM return only the structure plus the
  paragraph ranges of each node, and the pipeline builds one InfoUnit per cited paragraph with
  the original text, which cuts the Stage 1 output tokens. Independent of `fast_extraction`
  (all four combinations are valid). `"summary"` or `"verbatim"` without `"extraction"` in `stages` raises
  `ValueError`. See [Running the Pipeline](docs/user-guides/running-pipeline.md#info_units_mode--infounits-of-stage-1).
- **`auto_info_units_max_input_chars`** (`configure()` / `AUTO_INFO_UNITS_MAX_INPUT_CHARS`,
  default `10000`, minimum `1000`): maximum characters of paragraph text per second-call
  request of `info_units_mode="auto"`.
- **`verbatim_info_unit_max_chars`** (`configure()` / `VERBATIM_INFO_UNIT_MAX_CHARS`, default
  `4000`, minimum `100`): paragraphs longer than this are split into several InfoUnits in
  `verbatim` mode.

- **Several configurations in one process.** `build_config(**kwargs)` builds a `ScinrConfig`
  with the same arguments, environment variables and validation as `configure()`, but changes
  nothing global: no side effects, no cache reset, and `extra_converters` is not applied.
  `use_config(cfg)` (context manager, both exported from `scinr.newton`) makes `get_config()`
  return *cfg* in the current context (task or thread copy) instead of the global
  configuration. `graph_navigator(config=cfg)` runs the whole block (connect, calls, close)
  inside `use_config(cfg)`. The engines, Neo4j drivers, MongoDB clients and `GraphStore`
  instances are cached **per connection parameters**, so each configuration gets its own and
  none is shared by mistake. The asynchronous SQL engines and Neo4j drivers are also keyed by
  the running event loop. See
  [Several configurations in one process](docs/user-guides/sql-graph.md#several-configurations-in-one-process).
- **`sql_max_engines`** (`configure()` / `build_config()` argument, `SQL_MAX_ENGINES`,
  default `64`, minimum `1`): maximum number of SQL engines kept in cache (synchronous and asynchronous ones are counted separately). The least recently
  used one is disposed when the limit is exceeded. Each engine has its own pool
  (`sql_pool_size`), so the connections a process can open grow with
  `sql_pool_size x number of configurations`.
- **`execute_cypher`: read-only Cypher on every graph backend**
  (`GraphNavigator.execute_cypher(query, params, *, timeout_seconds, max_rows)`, also
  `execute_raw(query, dialect="cypher")` on the SQL backends). On Neo4j the query runs as
  written; on PostgreSQL and SQLite it is **translated to SQL** (`scinr.newton.cypher`: ANTLR
  parser of the Cypher 25 grammar of `neo4j/cypher-language-support`, validator, binder and a
  SQLAlchemy Core compiler), run in a read-only transaction and its nodes, relationships and
  paths are rebuilt in the same transaction. Every backend returns a `CypherResult` (`columns`,
  `rows`, `missing`, `data()` like `neo4j.Record.data()`) whose entities are `CypherNode`,
  `CypherRelationship` and `CypherPath`. Scoped navigators refuse it, like `execute_raw`.
  - A construct the translator cannot run faithfully is rejected, never approximated:
    `CypherSyntaxError` (`reason="syntax"`) and `CypherUnsupportedError` with `reason`
    `"write"`, `"unsupported"`, `"phase_b"` (planned) or `"limits"` (new exceptions in
    `scinr.newton.exceptions`, both `NavigationError`s). Not translated: writes and
    administration, procedures, `SEARCH`, dynamic labels, `ALL SHORTEST`, `SHORTEST k` with
    k > 1, `percentileCont`, `percentileDisc`, `stdev`, `stdevP`, among others (the guide lists
    them, generated from the code).
  - SQLite needs 3.38 or newer for `execute_cypher` (`UnsupportedOperationError` below), 3.44
    for `collect()` after `ORDER BY` and ordered `COLLECT { }`, and 3.46 for `reduce()`. On
    SQLite, an `OPTIONAL MATCH` or `CALL (x) { }` that depends on variables outside its own
    pattern (no `LATERAL` there) is rejected with `reason="unsupported"` unless it is a pure
    aggregate.
  - `timeout_seconds` is one deadline for the whole call (the `SHORTEST` search included;
    PostgreSQL `statement_timeout`, SQLite progress handler, Neo4j transaction timeout).
    Without it, the SQL backends apply a default deadline, `cypher_default_timeout_seconds` /
    `CYPHER_DEFAULT_TIMEOUT_SECONDS` (`60` seconds; `0` disables it); Neo4j applies no client
    deadline (the server's `db.transaction.timeout`). On SQLite, `=~` refuses a pattern
    longer than 1000 characters and one it cannot evaluate in bounded time
    (`reason="limits"`).
  - Variable-length patterns are enumerated (one row per path, like Neo4j) whenever the rows
    count, also over the document-tree relationship types, so the result stays Neo4j's even on
    data that is not a tree; a cheaper reachability search is used only when the result
    cannot see the multiplicity (`DISTINCT`, `EXISTS`). An enumeration whose first node is
    already bound starts from the bound nodes only.
  - Tenant isolation stays with the caller (`graphApi` rewrites the query before calling
    newton); newton enforces read-only execution, bound parameters, and per-execution tokens on
    the entity references so stored data cannot forge one.
  - Differences from Neo4j (ten accepted ones, e.g. `replace(s, '', r)`, `toString` of large
    floats, `round(x, p)` on SQLite, order of lists and maps in dynamic positions, regex syntax
    of the engine) and the full tables of supported and rejected constructs are in the new
    [Cypher on SQL Backends](docs/user-guides/cypher-sql.md) guide. Licence and attribution of
    the grammar in `src/scinr/newton/cypher/NOTICE.md` (Apache-2.0, Neo4j; Apache AGE was only
    a source of ideas).
  - `antlr4-python3-runtime==4.13.2` is added to the `postgres` and `sqlite` extras.
- **`execute_raw` / `execute_raw_one` accept `timeout_seconds=` and `max_rows=`**
  (keyword-only, both default `None` = no limit). `timeout_seconds` aborts the query with the
  new `QueryTimeoutError`: Postgres uses `statement_timeout` of the read-only transaction,
  Neo4j the transaction timeout, and SQLite (which has no server-side timeout) a progress
  handler that interrupts the statement at the deadline. On SQLite the `REGEXP` operator
  (`regexp()`, Python `re.search` syntax) is bounded too: it uses `re` while the worst case
  of the pattern for the value is small and a linear-time automaton otherwise, stops at the
  deadline, and refuses a pattern whose cost cannot be bounded (backreferences or lookaround
  over a long value) with a `NavigationError`; results of ordinary patterns are unchanged.
  `max_rows` caps the result at **at most `max_rows + 1`** rows, so a caller knows the result
  was truncated when it receives more than `max_rows`.
- **`QueryTimeoutError`** (a `NavigationError`, exported from `scinr.newton` and
  `scinr.newton.navigation`): raised when `execute_raw` exceeds `timeout_seconds`.
- **Node browsing in the navigation API** (Neo4j, PostgreSQL and SQLite). `GraphNode` gains
  `label` and `key`: the portable identity of a node (primary label plus the business key
  encoded as text; composite keys such as `Document` or `ModelField` are a compact JSON
  array), `None` when the node has no identity. New neutral module `scinr.newton.graph.identity`
  (`node_identity`, `encode_key`, `decode_key`, `PRIMARY_LABELS`); the old import paths
  (`ingest.freeze`, `sql.keys`) keep working. New models `GraphEdge`, `RelationshipCount`,
  `NodeExpansion` and `NodeMatch`, and four read methods on `GraphNavigator` (all with the
  scope arguments, so `ScopedNavigator` covers them): `get_node(label, key)`,
  `count_node_relationships(label, key)`, `expand_node(label, key, direction, edge_types,
  neighbor_labels, skip, limit)` (paginated, stable order, `total` of distinct neighbours) and
  `search_nodes(text, labels, limit, skip)` (case-insensitive substring over fixed fields per
  label, exact key matches first, minimum 2 characters). Catalogue nodes are visible to every
  scope; their neighbours are filtered by it. Custom `GraphNavigator` subclasses must implement
  the four new abstract methods. See
  [Browsing nodes](docs/user-guides/graph-navigation.md#browsing-nodes).
- **`NavigationError.code`**: the engine's own error code (the Postgres `SQLSTATE`, the Neo4j
  `code`) when the error comes from the database, else `None`.
- **Nine navigation methods** for the memory and explore views, on every backend (Neo4j,
  PostgreSQL, SQLite), with the new models `ModelClassSummary`, `ModelLinkSummary`,
  `SourceContribution`, `SourceSummary`, `ModelInstanceLink`, `ExtractionLink` and
  `ModelInstanceMatch`:
  - `summarize_model_classes()`: records of each `model_class`, split into real, empty and
    placeholder records.
  - `summarize_model_instance_links()`: relationships between `model_class` pairs by
    relationship type.
  - `summarize_sources()`: the latest version of each source document and what it contributed.
  - `get_model_instance_links(uids)`: direct relationships between records that touch any of
    the given uids.
  - `get_extraction_links(document_paths=, field_contains=)`: relationships from extraction
    results to records below some documents.
  - `list_extraction_field_keys(document_paths=)`: property keys of those extraction results
    and records.
  - `get_model_instances_in_documents(model_class, document_paths=, where=)`: records of a
    class extracted from some documents, plus their direct neighbours.
  - `search_model_instances(text)`: records whose `uid` equals the text or whose field text
    contains it (scans every record of the scope).
  - `list_model_instance_field_keys(model_class, sample_limit=)`: field keys that have a value
    in the first records of a class.
  - `get_node_property_keys(label)`: property keys of the nodes with a label (role labels such
    as `Section` and catalogue labels are accepted).
  All take the usual scope arguments (`tenant_id`, `include_public`, `created_by_user_id`,
  `job_id`).

- **Frozen state in navigation.** `DocumentRef` (and so `DocumentTree`) has `frozen`,
  `frozen_at` and `frozen_cleanup_pending`; `list_root_documents`, `count_root_documents` and
  `get_documents` take `frozen: bool | None = None` (`False` includes documents without the
  property).
- **What freeze and restore touched.** `FreezeResult.documents` (`FrozenDocument`: `path`,
  `version`, `is_folder`), `RestoreResult.documents` (`RestoredDocument`, also `recreated`) and
  `DeletedDocument.frozen` / `frozen_blob_id`.
- **Snapshot sizes.** `FreezeResult.snapshot_bytes`; `SnapshotRecord.size_bytes` and
  `stored_at`, filled by the MongoDB and SQL repositories; `RestoreResult.deleted_snapshots`
  (`DeletedSnapshot`: `frozen_blob_id`, `size_bytes`). A custom repository may return
  `StoredSnapshot(frozen_blob_id, size_bytes)` from `store_snapshot`, or keep returning the id,
  and may override the new `FreezeRepository.get_snapshot`.
- **`delete_document(delete_snapshots=True)`** also deletes the freeze snapshots of the deleted
  frozen documents that no `:Document` references any more (`DeletionResult.deleted_snapshots`,
  `snapshots_not_deleted`). Default `False`: the snapshot is kept, as before. A snapshot whose
  metadata cannot be read is kept and listed in `snapshots_not_deleted`.
- **Snapshot reference indexes (Neo4j).** `:Document(tenant_id, frozen_blob_id)` and
  `:Document(tenant_id, restore_pending_blob_id)`, created with the other indexes and, for graphs
  ingested earlier, by `restore_document()` and `collect_orphan_snapshots()`.
- **`collect_orphan_snapshots()`** (with `OrphanSnapshotsResult`) deletes the freeze snapshots
  of a tenant that no `:Document` references and that are older than `min_age` (24 hours by
  default); `dry_run=True` only lists them. It removes the possibility of restoring a document
  deleted without `delete_snapshots=True`. See
  [Document Freezing](docs/user-guides/document-freezing.md#deleting-orphan-snapshots).

### Changed

- **Behaviour change: `run_pipeline()` now defaults to `info_units_mode="auto"`** (before, it
  always behaved as `"summary"`). Pass `info_units_mode="summary"` to keep the previous
  behaviour. `run_extraction()`, `extract_one_intermediate()`, `extract_one_file()` and
  `extract_chunk()` keep `"summary"` as their default.
- **`extract-*.json` files written by this version cannot be read by earlier versions.** The
  models use `extra="forbid"` and the files now contain `paragraph_ranges`, `source_paragraphs`,
  `paragraph_segmenter_version` and `info_units_mode`. Older files are read by this version
  (empty ranges, `info_units_mode = "summary"`).
- The Stage 1 prompt of the `summary` mode now carries the `[[n]]` markers and the
  `paragraph_ranges` output field, so its output may vary slightly from earlier versions.
  The golden baseline was regenerated because `StructureNode` writes three new properties.
- `configure()` validates the three backend axes against the new values and checks `sql_url`
  (present, matching scheme, no mixing of Postgres and SQLite).
- `execute_raw` on PostgreSQL and SQLite now raises `NavigationError` (with `code` set to the
  SQLSTATE) when the engine rejects a query (syntax error, a write in a read-only
  transaction); connection, authentication and transient errors keep their own classes. On
  Neo4j, `Neo.ClientError.*` errors are also raised as `NavigationError(code=...)` instead of
  the raw driver exception.
- Internal helpers shared by every engine moved out of the Neo4j packages and are re-exported
  from their old place: `navigation.neo4j._map` and `navigation.neo4j._safe` re-export
  `navigation._map` / `navigation._safe`; the batch sizes and GC bounds (`DELETE_BATCH_ROWS`,
  `DOCUMENTS_PER_QUERY`, `GC_REACHABILITY_MAX_HOPS`, `GC_FLUSH_CANDIDATES`) are now defined in
  `graph/types.py`.

- **Performance, SQL graph traversal:** `shortest_path` is now a bidirectional
  level-synchronous BFS (on SQLite, from seconds or minutes to single-digit milliseconds on a
  ~20k-node corpus). Variable-length walks (`neighbors`, `subgraph`) search an index per edge
  table and direction instead of scanning the relationships (SQLite `neighbors` at depth 4
  from ~17 s to ~50 ms on a 20k-node graph). Results are unchanged.

### Fixed

- **A restore that stops half-way no longer leaves its snapshot looking orphaned.** A
  `:Document` that `restore_document()` recreates carries `restore_pending_blob_id` until the
  restore finishes; it counts as a reference to the snapshot, so neither
  `collect_orphan_snapshots()` nor `delete_document(delete_snapshots=True)` deletes the only
  complete copy. It is never exported into a snapshot.
- **Deleting a frozen document leaves nothing in the graph.** `delete_document()` on a stub
  frozen with `keep_structure_nodes=False` left the kept annotations and extraction results,
  linked to the deleted `:Document`, and their entities. They are now deleted and the orphans
  collected.
- **`restore_document()` no longer fails when only the deletion of the snapshot fails.** The
  documents were already restored, and calling it again answered that there was nothing to
  restore. The failure is logged and the snapshot listed in
  `RestoreResult.snapshots_not_deleted`.

### Security

- **SQL `execute_raw` runs exactly one statement and cannot leave its read-only
  transaction.** Without bound parameters psycopg sent the text with the simple query
  protocol, which runs every statement of a script: `COMMIT; BEGIN READ WRITE; INSERT ...`
  ended the `READ ONLY` transaction and wrote with the connection's role (under RLS, into
  the tenants the role may write). Now:
  - Postgres sends every `execute_raw` text with the extended protocol (the text carries one
    typed bound parameter in a trailing comment, `-- :_newton_single_statement`), which the
    server only accepts as one statement: a script raises `NavigationError(code="42601")`
    before anything runs. SQLite already refused a second statement (`sqlite3`); now tested.
  - Statements that act on the transaction or the session are refused before being sent
    (`NavigationError`, `code=None`): Postgres `BEGIN`, `START`, `COMMIT`, `END`, `ROLLBACK`,
    `ABORT`, `SAVEPOINT`, `RELEASE`, `PREPARE`, `SET`, `RESET`, `DISCARD`, `DEALLOCATE`,
    `EXECUTE`, `LISTEN`, `UNLISTEN`, `LOAD`, `DO`, `CALL`, `COPY`, `LOCK`, `DECLARE`, `FETCH`,
    `MOVE`, `CLOSE`; SQLite `BEGIN`, `COMMIT`, `END`, `ROLLBACK`, `SAVEPOINT`, `RELEASE`,
    `PRAGMA` (which worked under `query_only` and changed the pooled connection or the file:
    `query_only = OFF`, `journal_mode`), `ATTACH` (it created files), `DETACH`, `VACUUM`.
    **Behaviour change:** read a SQLite pragma with its table-valued function
    (`SELECT * FROM pragma_table_info('documents')`).
  - A statement that still ended the transaction raises `NavigationError` instead of
    returning rows.
  - Unchanged: `timeout_seconds`, `max_rows`, and the error mapping (a write is still refused
    by the engine with its SQLSTATE, e.g. `25006`). New `Dialect` members:
    `single_statement`, `in_transaction`, `raw_refused_keywords`, `nested_comments`.

### Known differences

Between the SQL backends and Neo4j (full list in
[SQL Graph Backends](docs/user-guides/sql-graph.md#known-differences-from-neo4j)):

- **Full-text search** (`search_info_units`): Lucene syntax on Neo4j, `websearch_to_tsquery`
  on Postgres, FTS5 on SQLite (`-word` exclusions are dropped there). The **score** differs
  (`ts_rank` and `bm25` against Lucene): the set of results is comparable, the order by score
  is not.
- **Regular expressions** (`Regex` filter): Java on Neo4j, POSIX on Postgres, Python `re` on
  SQLite.
- **D1, restore:** the Neo4j restore creates a relationship unless one with all the same
  properties exists; SQL keeps one relationship per identity (type, ends and identity
  properties), so it does not create a second one with other properties. The pipeline never
  produces a snapshot like that.
- **`shortest_path` ties:** when several shortest paths have the same length, both SQL engines
  pick the one that sorts first by code-point order (on Postgres this replaced a
  collation-dependent order); Neo4j picks any of them. The SQL engines compute it with a
  bidirectional BFS.
- `execute_raw` takes read-only SQL on the SQL backends; for Cypher use `execute_cypher` or
  `execute_raw(dialect="cypher")` (translated to SQL, see the differences in
  [Cypher on SQL Backends](docs/user-guides/cypher-sql.md#differences-from-neo4j)).
- `get_graph_summary` filtered by `created_by_user_id` or `job_id` fails on Neo4j with a
  `CypherSyntaxError`; the SQL backends answer it.
- On SQLite tenant isolation is the software filter only (no RLS) and writes are serialized.

## [0.6.0] - 2026-11-16

The pipeline no longer talks to Neo4j directly: every write to the graph (and
the internal reads that go with it) goes through a `GraphStore` interface with
one implementation, `Neo4jGraphStore`, that runs the same Cypher as before.
Engine errors now leave as a neutral exception hierarchy. The exported API of
`scinr.newton` keeps its signatures; it only gains the new exceptions. See the
new [Graph Store](docs/api/graph-store.md) reference and the
[Graph layer](docs/architecture.md#8d-graph-layer-graphstore) section of the
architecture.

### Breaking changes

#### Exceptions

New hierarchy (`scinr.newton.exceptions`, all exported from `scinr.newton`):
`GraphError` and its subclasses `GraphConnectionError`, `GraphAuthenticationError`,
`TransientGraphError`, `GraphResourceError`, `GraphConstraintError`,
`DocumentVersionConflict` and `GraphQueryError`, plus `GraphConfigurationError`
(a `ConfigurationError`). Each class has a single parent. The driver's own
exceptions never leave the library: the message is kept and the original is in
`__cause__`. What to catch now:

| Before | Now | `except` to write |
|---|---|---|
| Version conflict on ingestion: `IngestionError` | `DocumentVersionConflict` (no longer an `IngestionError`) | `except DocumentVersionConflict` (or `GraphConstraintError` / `GraphError`) |
| Missing Neo4j credentials: `ValueError` | `configure()` raises `ConfigurationError`; the driver raises `GraphConfigurationError` (a `ConfigurationError`) when it is built without them. Neither is a `ValueError`, same message | `except ConfigurationError` (covers both) |
| `GraphConnectionError` was a `NavigationError` | It is a `GraphError` | `except (NavigationError, GraphConnectionError)` where the connection failure was expected as a `NavigationError`; or `except GraphError` |
| `neo4j.exceptions.*` from any write path | The `GraphError` classes: `GraphAuthenticationError`, `GraphConnectionError` (service unavailable, session expired), `GraphResourceError` (out of memory: shrink the batch), `TransientGraphError` (retries exhausted), `GraphConstraintError`, `GraphQueryError` | `except GraphError` (or the subclass) instead of `except neo4j.exceptions.Neo4jError` / `DriverError` |

`GraphNavigator` keeps its translation (`ServiceUnavailable` to
`GraphConnectionError`, anything else to `NavigationError`).

#### Internal modules and functions

None of these is part of `scinr.newton.__all__`, except where noted.

- **Modules moved**: `scinr.newton.ingest.config` (`get_driver`, `get_async_driver`) is now
  `scinr.newton.graph.neo4j.driver`, and `scinr.newton.utils.neo4j_retry` is now
  `scinr.newton.graph.neo4j.retry`. The old modules are gone (no re-export). If you
  patch these in tests, patch the new module where it is looked up.
- **Internal functions that took a Neo4j `driver` no longer do** (the graph is
  reached through `get_graph_store()`; synchronous code shares one connection per
  `store.sync_scope()`, otherwise each call opens and closes its own). Exported
  ones first:
  - `scinr.newton.stages.preflight_check_replaces(replaces_name, *, tenant_id=None)`
    and `scinr.newton.stages.apply_replacement(replaces_name, new_root_doc_names, *,
    tenant_id=None, replaced_path=None)` lost their leading `driver` argument.
  - `ingest.loader`: `load_file`, `load_files`, `load_documents`, `load_folder`,
    `ingest_one` and `ingest_one_from_path` lost `driver`; `resolve_batch_version_sync(driver, ...)`
    and `_resolve_batch_version(session, ...)` are gone (use
    `get_graph_store().documents.resolve_batch_version(paths, tenants, update_mode)`).
  - `utils.document_resolver`: `resolve_leaf_documents` and `resolve_leaf_documents_async`
    lost `driver`; `latest_document_pattern` is gone (build a
    `graph.types.DocumentSelector(latest=True, ...)`).
  - `tabular.agent`: `run_tabular_agent` and `run_tabular_agent_sync` lost `driver`.
  - `pipeline._process_document_unit` lost `sync_driver`.
  - Moved: `ingest.schema` (`setup_schema`, `ensure_indexes`, the DDL lists) is now
    `graph.neo4j.schema` (`get_graph_store().schema.setup()` / `.ensure_indexes(names)`);
    the Cypher of `ingest.nodes` (`insert_document_graph`, `insert_document`,
    `get_next_version`, ...) is now `graph.neo4j.documents`. `ingest.nodes` keeps
    `make_structure_node_id`, `ROLE_TO_LABEL` and `_make_uid`. `LeafDocument` lives in
    `graph.types` (still importable from `utils.document_resolver`).
  - `annotation.neo4j_ops` is gone. The Cypher (`fetch_nodes_to_annotate`,
    `fetch_node_context`, `fetch_document_context_instructions`, `write_annotation`,
    `write_manual_annotation`, `ensure_catalog_models`, `ensure_theme_structure`,
    `instance_key_index_name`) is now `graph.neo4j.annotation.Neo4jAnnotationOps`
    (`get_graph_store().annotation`), and those methods lost their leading `driver`
    argument. The catalog and theme setup is split: the traversal of the models
    (`ensure_catalog_models(registry, sink)` and `ensure_theme_structure(registry, sink)`)
    lives in `annotation.catalog` and writes through a `graph.sinks.CatalogSink`
    (eleven methods, one per statement), which `get_graph_store().annotation.catalog_sink()`
    opens as an async context manager over one session. The model introspection
    helpers (`_field_type_str`, `_extract_model_refs`, `_collect_all_model_classes`,
    `_validate_rel_type`) and `reset_catalog_memoization` moved to
    `annotation.catalog`; `ensure_catalog_models_once` and `ensure_theme_structure_once`
    live there too and now take the theme registry instead of a driver.
  - `delete_stale_model_decision` and `delete_stale_extraction_result` are now in
    `graph.neo4j._shared` (they still take the caller's session or transaction).
  - `entity_extraction.neo4j_ops` is gone: `fetch_extraction_targets(driver, ...)` and
    `mark_info_units_extracted_async(driver, ...)` are now
    `get_graph_store().extraction.fetch_targets(...)` and `.mark_info_units_extracted(node_full_id)`
    (`graph.neo4j.extraction.Neo4jExtractionOps`). `write_extraction_subgraph` and
    `write_triple_subgraph` (in `entity_extraction.graph_mapper`) lost their leading
    `driver` argument and are Cypher-free: they walk the extracted instance (timestamp,
    uids, entity registry) and write through a `graph.sinks.ExtractionSink` (seventeen
    methods, one per statement, in the same order and with the same retries), which
    `get_graph_store().extraction.sink()` opens as an async context manager over one
    session (`graph.neo4j.extraction.Neo4jExtractionSink`). `store.extraction` exposes
    `sink()`, `fetch_targets()` and `mark_info_units_extracted()`. The Cypher helpers
    moved with the writers (`_provenance_set_clause` is now
    `graph.neo4j._shared.provenance_set_clause`, `_require_stored_tenant` is now
    `utils.tenancy.require_stored_tenant`). `graph_mapper` also keeps the Cypher-free
    Pydantic helpers. `entity_extraction.nodes._write_entities` and `_mark_extracted`
    lost `driver`.
  - `ingest._cascade` and `ingest._gc` are gone. The Cypher of `ingest.deletion`
    (the `MATCH` of the selection, the existence, raw-file and `deletion_pending`
    queries) and of `_cascade` (`subtree_steps`, `run_subtree_steps`,
    `delete_documents`, the subtree queries) is now `graph.neo4j.deletion`
    (`Neo4jDeletionOps`, `get_graph_store().deletion`: `fetch_document_keys(selector)`,
    `fetch_existing_versions(selector)`, `fetch_raw_file_ids(selector)`,
    `mark_deletion_pending(tenant, keys)`, `cascade_delete(tenant, keys, collector, *, caller)`
    and `delete_documents(tenant, keys)`); `OrphanCollector`, `sweep_tenant` and
    `run_gc_pass` are now `graph.neo4j.gc` (`Neo4jGcOps`, `get_graph_store().gc`:
    `collector(tenant, caller)`, `sweep_tenant(tenant_id, caller)`,
    `run_pass(kind, tenant_id, caller)`). `run_count_query`, `DOCS_BY_KEY`,
    `DELETE_BATCH_ROWS` and `DOCUMENTS_PER_QUERY` are in `graph.neo4j._shared`, and
    `GC_MAX_PASSES` in `graph.types` (still importable from `ingest.deletion`).
    `_build_doc_match(filters)` is split: `ingest.deletion` validates the filters
    and builds a `graph.types.DocumentSelector`; `graph.neo4j.deletion.doc_match(selector)`
    builds the `MATCH`. `delete_document()` and `collect_orphans()` open a
    `store.sync_scope()` instead of their own driver.
  - Freeze and restore: the Cypher of `ingest.freeze` (document-set query, export reads,
    `frozen` / backup marks, reduction to stubs) is now `graph.neo4j.freeze.Neo4jFreezeOps`
    (`get_graph_store().freeze`: `fetch_document_set(selector)`,
    `export_snapshot(docs, tenant, attempt)`, `mark_frozen(...)`, `mark_backup(...)`,
    `reduce_to_stubs(tenant, docs, keep_flags, collector, *, caller)` and
    `clear_cleanup_pending(tenant, docs)`), and that of `ingest.restore` (`_BatchWriter`,
    the batch executors, the finishing queries) is `graph.neo4j.restore.Neo4jRestoreOps`
    (`get_graph_store().restore`: `batch_writer(concurrency)`, `existing_documents`,
    `frozen_stubs_of_blob`, `finish_restore`, `count_blob_references`,
    `has_stale_extraction_results`). `ingest.freeze.fetch_document_set(filters)` lost its
    `driver` / `database` arguments; `DocumentInfo` and `KeepFlags` live in `graph.types`
    (still importable from `ingest.freeze`); `cypher_identifier` is split into
    `ingest.freeze.validate_identifier` (validation) and `graph.neo4j.restore.cypher_identifier`
    (quoting). `freeze_document()`, `export_document_snapshot()` and `restore_document()`
    open a `store.sync_scope()` instead of their own driver. The snapshot format
    (`SNAPSHOT_SCHEMA_VERSION = 1`) is unchanged.
  - `tabular.neo4j_ops` is gone. `delete_tabular_subgraph(driver, ...)` is now
    `get_graph_store().tabular.delete_tabular_subgraph(...)`
    (`graph.neo4j.tabular.Neo4jTabularOps`) without the `driver` argument.
    `write_tabular_subgraph(driver, ...)` is no longer a store method: it is the Cypher-free
    domain function `tabular.graph_writer.write_tabular_subgraph(...)` (no `driver`
    argument; it also holds the normalization passes, the row batches and the bounded
    row writes), which writes through a `graph.sinks.TabularSink` (four methods:
    `create_table`, `write_row_batch`, `replace_raw_extraction_result` and
    `link_raw_column_value`, with the same transactions, sessions and retries as before)
    that `get_graph_store().tabular.sink()` opens as an async context manager
    (`graph.neo4j.tabular.Neo4jTabularSink`). `TableNode.doc_key` is the
    `(tenant_id, path, version)` of the owning document. The
    Cypher-free row logic (`_route_row_values`, `compute_row_normalization_keys`,
    `RowNormalizationKey`, `_build_normalization_dedup_map`, the composite
    instantiators, `_sanitize_rel_type`, `_ROW_BATCH_SIZE`, `RowBatchFactory`...) is in
    `tabular.rows`. `tabular.nodes.write_tabular` no longer opens a driver.

### Changed
- **`neo4j_concurrency` / `neo4j_sync_concurrency` renamed to `graph_concurrency` /
  `graph_sync_concurrency`** (env `GRAPH_CONCURRENCY` / `GRAPH_SYNC_CONCURRENCY`,
  `get_graph_semaphore` / `reset_graph_semaphore`, `get_graph_sync_semaphore` /
  `reset_graph_sync_semaphore`, `scinr.newton.utils.graph_concurrency`). The old names
  (arguments, environment variables, `ScinrConfig` attributes, semaphore functions and
  `utils.neo4j_concurrency`) keep working with a `DeprecationWarning` and will be removed in
  0.7.0. Passing both names with different values raises `ConfigurationError`. The values
  already limited every graph backend; only the names change.

### Fixed
- `graph_concurrency` and `graph_sync_concurrency` now require a value >= 1 (a `0` created a
  semaphore that blocked forever).
- **A mixed tabular + document run no longer splits shared folders across two
  versions.** `run_pipeline` resolved the tabular and the document batch
  versions separately, so an ancestor folder common to both (e.g. `A/` with
  `a.pdf` and `b.xlsx`) was written twice, as version *N* and *N + 1*, on every
  run. It now resolves one version over the union of all the run's paths and
  tenants. Graphs already ingested with split versions are not migrated: re-ingest
  or delete the surplus folder version.

### Added
- `scinr.newton.graph`: the `GraphStore` interface (`graph/base.py`), its domain
  types, `get_graph_store()` / `set_graph_store()` / `reset_graph_store()` and a
  `Neo4jGraphStore` with `sync_scope()` and every group of operations
  (`schema`, `documents`, `annotation`, `extraction`, `tabular`, `deletion`, `gc`,
  `freeze`, `restore`). `configure()` discards the
  process-wide store. See the new [Graph Store](docs/api/graph-store.md) reference.
- `run_tabular_pipeline(..., batch_version=None)`: batch version already resolved
  by the caller. When omitted it is resolved with `resolve_batch_version_sync`
  (the query that duplicated it in `stages/tabular.py` is gone).

## [0.5.0] - 2026-11-11

Multimodal ingestion: image files, audio and video are turned into text at
Stage 0 and follow the usual pipeline, and the images embedded in PDF, DOCX
and PPTX are described in place. Providers are configurable and based on open
interfaces (any LangChain chat model for vision, an OpenAI-compatible
transcription endpoint or a `Transcriber` of your own). Document names and
`doc_path` now keep the file extension. See the new
[Multimodal Ingestion](docs/user-guides/multimodal-ingestion.md) guide.

### Breaking
- **Document name and `doc_path` keep the source file extension.**
  `Modulo/informe.pdf` used to be `doc_path = "Modulo/informe"`, `name = "informe"`;
  it is now `"Modulo/informe.pdf"` / `"informe.pdf"` (case preserved), for every
  converter and the tabular pipeline. For upgraders:
  - Re-ingesting a file already ingested creates a new `:Document`
    (`informe.pdf`) instead of a new version of the existing one (`informe`).
  - `doc_path`s kept by the caller (deletion, freezing, navigation,
    `document_names`) still point to the old documents; the new ones carry the
    extension. `replaces=` and `document_names=` take document names: pass the
    name with its extension for documents ingested from 0.5.0 on.
  - Intermediate and extraction JSON files are written as `informe.pdf.json`
    and `extract-informe.pdf.json`. JSON files written by earlier versions are
    still ingestible and keep their extension-less name.
  - `ConvertedPageRecord.filename` (`converted_pages.filename`) carries the
    extension, and the tabular pipeline's page name becomes `ventas.xlsx_Hoja1`.
  - No migration of existing documents is included. `convert_api()` is
    unchanged (its name comes from the config file).
- **The PPTX intermediate JSON no longer carries the base64 of its images**
  when embedded-image description is off (nothing read it). With description
  on, images are described and released; no intermediate JSON carries image
  bytes.
- **A custom `PageRepository` must accept `start_ms` / `end_ms` / `transcript`**
  (keyword-only; `int | None` and `list[dict] | None`) in `store_page()` to
  ingest audio and video. They are passed only when a page has them, so a
  repository with the old signature keeps working for every other format.
- **`PageImage.base64` is no longer required** (default `""`): an image may be
  lazy or already released. Custom converters that read it must not assume it
  is set; use `PageImage.load_bytes()` / `has_content`.

### Changed
- **Image, audio and video files in a folder are no longer skipped.** They are
  converted or, without their requirement (`vision_llm`, `transcriber`,
  `ffmpeg`), they become failed documents (Stage 0, `stage_failed` /
  `document_finished(status="failed")`) whose error says what to configure.
  They count for `on_partial_failure`.
- `vision_llm` does **not** fall back to `llm`: vision needs a multimodal model
  configured on purpose.
- `ffmpeg` / `ffprobe` are system requirements for audio and video (not
  installed by pip).
- PDF OCR responses are parsed page by page from the raw body (`ijson`)
  instead of `response.json()`: the decoded text and the full parsed tree of a
  response are never built.
- **A document whose every part failed in best-effort mode now fails**, for
  every converter. Before, a PDF whose every chunk failed with
  `mistral_ocr_error_strategy="best_effort"` was converted with no pages: it
  counted as processed, no `:Document` was created, and nothing reported an
  error. Now the document fails at Stage 0, and the error lists the skipped
  ranges. The same applies to an audio, video or image-only document with
  `media_error_strategy="best_effort"`, for example after a wrong API key. A
  document that is merely empty, with no failure, is not affected.
- **Each video frame is described with the transcript of its segment as
  context**, the way an embedded image gets the text of its page. Still one
  image per call; without a transcript the frame is described without context.
- **A failed image write fails the document**, whatever `media_error_strategy`,
  like a failed page write. The images already stored for that upload are
  deleted first.
- `delete_document()` also deletes the stored images and frames of the deleted
  documents.

### Added
- **Image files** (`.jpg`, `.jpeg`, `.png`, `.webp`, `.tif`, `.tiff`, `.heic`,
  `.heif`, `ImageConverter`): one page with the visible text transcribed and a
  description, made by the `vision_llm`.
- **Audio** (`.mp3`, `.m4a`, `.wav`, `.ogg`, `.flac`, `AudioConverter`): one page
  per `media_segment_seconds` segment, with a `[HH:MM:SS – HH:MM:SS]` header.
- **Video** (`.mp4`, `.mov`, `.mkv`, `.webm`, `VideoConverter`): transcription
  plus frames sampled at `video_frames_per_minute` and described as
  `<image index="N" time="HH:MM:SS">` blocks. When ffmpeg cannot extract a
  segment's frames, `best_effort` records them in `missing_images` and keeps
  the rest of the video.
- **Embedded-image description** for PDF (Mistral OCR images), DOCX (pictures
  of body paragraphs) and PPTX (pictures, including those inside group
  shapes): an `<image index="N">…</image>` block replaces the image
  reference, or goes at the end of the page. Trivial (small), repeated and
  over-the-cap images are skipped. Images are read and decoded one at a time
  per event loop, whatever `llm_concurrency` and `parallel_docs` are. Only
  their downscaled copies wait for the model. Measured: 8 PNG of 3000×2000 on
  one page peak at 65 MiB RSS, against 632 MiB when decoded all at once.
  `image_decode_concurrency` (`IMAGE_DECODE_CONCURRENCY`, default `1`) raises
  the number of images decoded at once on machines with memory to spare. With
  a real model, 1 lane is as fast as 4: decoding overlaps the calls.
  Native Word / PowerPoint charts and images in DOCX table cells, headers and
  footers are not covered.
- **`Transcriber`** and **`TranscriptSegment`** (exported from `scinr.newton`),
  **`OpenAICompatibleTranscriber`** (any `/audio/transcriptions` endpoint,
  cloud or self-hosted, optional `api_key`, streamed multipart, falls back from
  `verbose_json` to `json` when timestamps are rejected) and
  **`FasterWhisperTranscriber`** (local, model loaded once per process; the
  audio is decoded with the configured `ffmpeg`, not with faster-whisper's
  PyAV decoder, which breaks with some PyAV releases), in
  `scinr.newton.media.transcribers`.
- **`start_ms` / `end_ms`** on `IntermediatePage`, `ConvertedPageRecord`
  (`converted_pages`, `null` for older pages) and `PageText`, to play a segment
  from `get_document_original()`.
- **`file_*` properties on the `:Document` node** (`FileMetadata`):
  `file_captured_at`, `file_device_make`, `file_device_model`,
  `file_gps_latitude`, `file_gps_longitude`, `file_width`, `file_height`,
  `file_duration_ms`, `file_container`, `file_audio_codec`, `file_video_codec`,
  `file_frame_rate`. All are written on every ingestion (`null` erases a stale
  value).
- **Described images and video frames are stored** in the document base,
  linked to their page: the original bytes of each embedded image that gets a
  description (the package blob for DOCX / PPTX, the Mistral OCR crop for PDF)
  and the JPEG of each described frame, with its `time_ms`. Skipped, unreadable,
  failed and undescribed images are not stored. MongoDB keeps them in the
  `page_images` collection and the `page_image_binaries` GridFS bucket
  (`mongodb_images_collection` / `MONGODB_IMAGES_COLLECTION`,
  `mongodb_images_gridfs_bucket` / `MONGODB_IMAGES_GRIDFS_BUCKET`), with a
  unique index on `(tenant_id, raw_file_id, page_index, image_index)`.
- Retrieval: `include_images=True` on `get_structure_nodes_source_pages()`,
  `get_info_unit_source_text()` and `get_document_source_text()` fills
  `PageText.images` (`PageImageRef`); `get_document_images()` lists a
  document's images; `get_page_image(image_id)` returns a `PageImageFile`
  (record plus stream), read with the call's full scope.
- `store_described_images` / `STORE_DESCRIBED_IMAGES` and `store_video_frames` /
  `STORE_VIDEO_FRAMES` (both `True`).
- `DeletionResult.page_images_deleted`.
- **Per-sentence transcript timestamps** are stored with each audio / video page
  as `TranscriptCue(start_ms, end_ms, text)` (absolute times; exported from
  `scinr.newton`): `ConvertedPageRecord.transcript`
  (`converted_pages.transcript`), `IntermediatePage.transcript`,
  `PageText.transcript` and `PageText.find_in_transcript()`, to jump from a
  quote to its exact second. Not written into the markdown. A transcriber
  without timestamps gives one cue per segment.
- Optional (not abstract) image methods on `RawFileRepository`:
  `stores_images`, `store_image()`, `store_image_file()`, `list_images()`,
  `open_image()`, `delete_images()`. A custom backend without them keeps
  working, stores no images and logs one warning per process.
  `ImageStorageError` (a `StorageError`) is exported from `scinr.newton`.
- `IntermediateDocument.file_metadata`, `missing_images` (`(page_index,
  image_index)`) and `missing_segments` (`[start_ms, end_ms)`).
- **Partial documents are reported at the end of the run.** The preprocess
  `DocumentResult` carries `missing_page_ranges`, `missing_segments` and
  `missing_images`, plus a `has_omissions` property.
  `PipelineResult.documents_with_omissions` lists the affected documents, and
  `run_pipeline` logs one closing warning per partial document. A partial
  document still counts as processed: `success` does not change.
- **Silence filters on by default.** `FasterWhisperTranscriber(vad_filter=True,
  vad_parameters=None)` runs faster-whisper's voice-activity detector, which
  faster-whisper itself leaves off by default.
  `OpenAICompatibleTranscriber(no_speech_threshold=0.6)` drops the segments
  the model marks as silence (Whisper's rule). Both keep Whisper from
  inventing text on silent or music-only audio.
- Extra **`scinr[media]`**: `faster-whisper`, `pillow-heif`.
- `configure()` parameters (argument / env / default):
  - `vision_llm` — multimodal `BaseChatModel` / — / `None`.
  - `transcriber` — `Transcriber` instance / — / `None`.
  - `describe_embedded_images` / `DESCRIBE_EMBEDDED_IMAGES` / `True`. **On by
    default, but it only acts with a `vision_llm`**; without one, nothing is
    requested from Mistral and no blob is read.
  - `media_error_strategy` / `MEDIA_ERROR_STRATEGY` / `"best_effort"`. **A
    failed embedded image, segment or frame is skipped without failing the
    document** and recorded in `missing_images` / `missing_segments`;
    `"fail_fast"` fails the document.
  - `strip_location` / `STRIP_LOCATION` / `True`. **The GPS of images is not
    read nor stored** unless set to `False`.
  - `image_max_side_px` / `IMAGE_MAX_SIDE_PX` / `1568`.
  - `image_min_side_px` / `IMAGE_MIN_SIDE_PX` / `64`.
  - `max_images_per_page` / `MAX_IMAGES_PER_PAGE` / `10`.
  - `media_segment_seconds` / `MEDIA_SEGMENT_SECONDS` / `300` (minimum `10`).
  - `media_min_segment_seconds` / `MEDIA_MIN_SEGMENT_SECONDS` / `10`: minimum
    length of the last segment. A shorter tail moves the previous cut earlier
    (300.05 s → 290 s + 10.05 s), so no medium ends in a segment of a few
    milliseconds, which providers reject. `0` disables it. It is at most half
    of `media_segment_seconds` (capped when not given).
  - `image_decode_concurrency` / `IMAGE_DECODE_CONCURRENCY` / `1` (see above).
  - `media_language` / `MEDIA_LANGUAGE` / `None` (auto-detect).
  - `max_media_duration_seconds` / `MAX_MEDIA_DURATION_SECONDS` / `14400`
    (`None` = no limit); longer media fail before anything is spent.
  - `video_frames_per_minute` / `VIDEO_FRAMES_PER_MINUTE` / `2.0` (`0` =
    transcription only).
  - `media_concurrency` / `MEDIA_CONCURRENCY` / `1`: audio and video files in
    conversion at once per event loop, whatever `parallel_docs` is.
  - `mistral_ocr_image_max_pages` / `MISTRAL_OCR_IMAGE_MAX_PAGES` / `50`: pages
    per OCR chunk when images are requested.
  - `ffmpeg_path`, `ffprobe_path` / `FFMPEG_PATH`, `FFPROBE_PATH` / `PATH` lookup.
- `scripts/memory_bench/bench_media.py` (tracemalloc, simulated providers).
  Measured peaks: 300-page PDF 1.9 MiB text only / 23.9 MiB with one image per
  page described (one 50-page response with images is 17 MiB); DOCX / PPTX
  with 20 → 100 images add +3.0 → +4.1 / +3.7 → +3.7 MiB over the libraries'
  own load; audio 30 min and 2 h 1.5 MiB; video 7.8 MB and 363 MB 5.2 / 5.7 MiB;
  8 audios with `parallel_docs=4` 1.4 MiB, one conversion in flight.
  Storing the described images adds +0.2 MiB (DOCX with 100 images, 300-page
  PDF) and +0.5 MiB (video): `*_stored` cases.
- **`DeletionResult.documents`**: the `:Document` nodes a `delete_document()`
  call deleted — the matched ones and every `IS_COMPOSED_OF*` descendant,
  descendants first — as `DeletedDocument(path, version, is_folder)`. A caller
  that keeps per-document counters outside the graph (quotas, usage) can
  adjust them without repeating the selection. Empty when nothing matched.
  `documents_deleted` is unchanged.
- **`discover_documents(input_raw, tabular_extensions=None)`**: what
  `run_pipeline()` will do with every file under a folder, without converting
  or reading anything — the same discovery `run_pipeline()` uses. Returns
  `DiscoveredDocuments` with the `doc_path` of each tabular and convertible
  file, the `skipped` files (`SkippedFile(path, reason)`) and `count`, an upper
  bound of the leaf `:Document` nodes the run can create. Lets a caller decide
  before ingesting whether a batch fits.

### Fixed
- The docstring of `PageImage.description`: it is filled by the embedded-image
  enrichment of Stage 0, not by Stage 1.

## [0.4.6] - 2026-10-29

PDF conversion through Mistral OCR no longer holds several copies of the PDF in
memory. A 45 MiB PDF peaked at ~300 MiB per request; it now needs ~13 MiB.

### Fixed
- **The OCR request body is streamed.** The JSON body (`document_url` with the
  PDF as a base64 data URL) is encoded block by block while it is sent, with an
  explicit `Content-Length`, instead of building the base64, the data URL and
  the serialised JSON in memory at once (~6x the PDF). The API receives the
  same request as before. A PDF within the limits is read from disk during the
  send, not loaded whole first.

### Added
- **`mistral_ocr_concurrency`** (`configure()`, env `MISTRAL_OCR_CONCURRENCY`,
  default `2`, `PdfConverter(concurrency=...)`): at most this many PDFs are in
  OCR conversion at the same time per event loop, whatever `parallel_docs` is.
  The semaphore is per event loop, so callers that run `asyncio.run()` per task
  (Celery workers) need no reset between runs.

## [0.4.5] - 2026-10-27

A catalogue model can now be present in a scope because documents were classified
with it, not only because data was extracted for it.

### Added
- **`presence` argument** (`"model_instances"`, `"annotated"`, `"both"`) on
  `GraphNavigator.list_model_classes_present()` and `get_catalog_graph_in_use()`,
  and the **`CatalogPresence`** type in `scinr.newton.navigation`. `"annotated"`
  counts a catalogue model when a `:ModelDecision` in the scope matched it, as
  primary model (`MATCHED_MODEL`) or complementary model, so pipelines that stop at
  annotation report the models they use. An unknown value raises `NavigationError`.
- `get_catalog_graph_in_use()` reports the `presence` used in `CatalogGraph.raw`.

### Changed
- **`list_model_classes_present()` and `get_catalog_graph_in_use()` default to
  `presence="both"`**: they now also return annotated models without extracted
  data. Pass `presence="model_instances"` for the 0.4.4 behaviour. Entity labels
  still come only from `:LabeledEntity`.

## [0.4.4] - 2026-10-27

The model catalogue can now be read for one tenant: only the models and entity
labels with data in the scope.

### Added
- **`GraphNavigator.list_model_classes_present()`**: the catalogue model names with
  data in the scope: at least one `:ModelInstance` or `:ExtractionResult` with that
  `model_class` (optionally only `model_classes`). An existence check per model,
  served by the `(tenant_id, model_class)` indexes: its cost depends on the size of
  the catalogue, not of the tenant. It does not count; `list_model_classes_in_use()`
  does.
- **`GraphNavigator.get_catalog_graph_in_use()`**: the `CatalogGraph` of
  `get_catalog_graph()` keeping only the models and entity labels with data in the
  scope and the declared relationships between them. Takes the scope filters, so a
  `nav.scoped(...)` view applies its tenant.
- **Index `idx_extraction_result_tenant_model_class`** on
  `ExtractionResult(tenant_id, model_class)`, created by `setup_schema()`. Neo4j
  builds it in the background on an existing graph.
- **`ModelClassStat.model_instances` / `ModelClassStat.extraction_results`**
  (optional): the breakdown of `count` returned by `list_model_classes_in_use()`.
  `None` in the annotation decision lists (`matched` / `complementary`).

### Changed
- **`list_model_classes_in_use()` also counts `:ExtractionResult` nodes.** A primary
  model whose fields are all scalars has no `:ModelInstance`, so it was missing
  (e.g. `Triple`). `count` is now `model_instances + extraction_results`, so it grows
  for models that have both; ties are ordered by `model_class`. Values without a
  `:CatalogModel` that only exist on `:ExtractionResult` (e.g. `GenericTabularRow`)
  now appear too.

`list_catalog_models()` and `get_catalog_graph()` do not change: they still read the
whole catalogue and take no scope.

## [0.4.3] - 2026-10-21

Progress tracking now covers every file under `input_raw`, tabular files
included, and tabular errors are no longer reported as success. Some observable
values change; see the notes below.

### Fixed
- **Each tabular file is a document in the progress events.** `run_tabular_pipeline()`
  emits `document_started` → `stage_started` → `stage_completed` / `stage_failed`
  → `document_finished` with `stage="tabular"` and a `document_index` for every
  file. The batch `stage_started` / `stage_completed` events (without
  `document_index`) and `ProgressSnapshot.tabular` are kept as they were.
- **`documents_discovered` counts every file and comes first.** With
  `input_raw`, it is emitted once, before the tabular batch, and
  `total_documents` includes tabular files, convertible documents and files the
  pipeline cannot interpret. A folder with only tabular files no longer reports
  `0`. Indices are shared: tabular files `0..T-1`, then convertible documents,
  then skipped files. On a `stages=["tabular"]` run, `documents_discovered` is
  now emitted too, with the number of tabular files.
- **Unsupported files are reported** as `document_finished(status="skipped",
  error="unsupported format: .xyz")` instead of only a log warning.
- **Tabular errors no longer count as success.** A file whose sheets failed
  used to give `DocumentResult(nodes_processed=1, nodes_failed=0)`. Now the
  counters are sheets: `nodes_processed` = tables written, `nodes_failed` =
  sheets with errors. A file is `"partial"` when some tables were written and
  `"failed"` when none was.
- **Unreadable or empty tabular files are skipped before anything is stored.**
  Each file is scanned first; a file that cannot be read (binary content such as
  an AppleDouble `__MACOSX/._name.csv`, a corrupt workbook, `.xls`) or has no
  data rows is `"skipped"`: no raw file in storage and no `:Document`. Before,
  both were created. There is no list of names or folders: files are judged by
  extension and content. A CSV whose first 8 KiB contain a NUL byte is now
  rejected by the reader as binary.
- **`tabular_delimiter` works.** It raised `TypeError` for every file (the
  agent did not accept it) and never reached the reader. It is now passed to
  `run_tabular_agent(delimiter=...)`, the scan and the batched write.

### Changed (observable values)
- `ProgressSnapshot.percent` and the document counters include tabular files
  and skipped files; `percent` no longer ignores the tabular batch.
- `documents_discovered.stages` includes `"tabular"` when there are tabular
  files.
- `StageResult.success` of the tabular stage is `False` when a file had sheet
  errors (before, it was `True`). With `on_partial_failure="abort"` on a mixed
  folder, a broken tabular file now stops the other documents.
- `run_tabular_pipeline()` gains keyword-only `files` and `emitter`;
  `run_tabular_agent()` gains `delimiter` and `scans`.

### Upgrading
- Consumers that keep their own list of stages should accept `"tabular"` as a
  document stage.

## [0.4.2] - 2026-10-20

Fixes to restoring (unfreezing) documents: two checks rejected valid snapshots.

### Fixed
- **Relationship types that start with a digit are accepted** when freezing and
  restoring. The extraction stage writes model-defined relationship types such
  as `5_YEAR_...`, and the identifier check rejected them, so those documents
  could not be restored. The name is always backquoted in the Cypher, so a
  leading digit is safe.
- **`IS_COMPOSED_OF` between `:StructureNode`s no longer counts as a folder
  link** in `scan_snapshot()`. Only `:Document` → `:Document` relationships are
  folder links now; before, the structure links inside a document's subtree were
  read as folder children, which broke the restore.

## [0.4.1] - 2026-10-19

Live progress reporting for `run_pipeline()` and tenant indexes on every label
that carries a `tenant_id`.

### Added
- **A tenant index on every label with a `tenant_id`**, so a tenant-scoped
  query that starts at any label (graphApi's tenant guard filters each node
  pattern by `tenant_id`) seeks its tenant instead of scanning the label across
  every tenant:
  - the decision nodes: `:ProposedModel`, `:ProposedField`,
    `:ComplementaryMatch`, `:SupplementaryField`;
  - the role labels of `:StructureNode` (`:Section`, `:Subsection`, `:Table`,
    `:FreeformBlock`, `:FieldGroup`, `:Appendix`, `:Row`), built from
    `ROLE_TO_LABEL` so a new role gets its index. `MATCH (n:Section)` cannot use
    the `:StructureNode(tenant_id)` index.
- **An index on `:Theme(path)`**: `ensure_theme_structure()` merges the theme
  nodes by path before annotation, and no longer scans every `:Theme`.

  `setup_schema()` creates these indexes at the next ingestion; on a graph with
  no new ingestions, call it once by hand after upgrading.
- **Progress reporting for `run_pipeline()`.** New optional `callbacks`
  parameter. The pipeline emits a `ProgressEvent` at every stage boundary of
  every document (`document_started`, `stage_started`, `stage_completed`,
  `stage_failed`, `document_finished`), plus `pipeline_started`,
  `documents_discovered` and a terminal `pipeline_completed` /
  `pipeline_failed`.
  - Base classes `ProgressCallback` (sync, run in a dedicated worker thread)
    and `AsyncProgressCallback` (async, awaited on the pipeline's event loop),
    with no-op `on_<kind>` methods to override.
  - `ProgressTracker`: built-in in-memory tracker with a thread-safe
    `snapshot()` (`ProgressSnapshot`, `DocumentProgress`: status, counters,
    documents per stage, `percent`).
  - Events are delivered in order without ever blocking the pipeline; the
    terminal event is delivered before `run_pipeline()` returns (30 s drain
    timeout). Callback errors are logged and ignored. Without `callbacks`
    nothing changes.

  See the "Progress Tracking" user guide and
  `plans/pipeline-progress-callbacks-plan.md`.

## [0.4.0] - 2026-09-30

Multi-tenancy and document freezing, both implemented and pushed.

The tenant is now part of every document's identity (see
`plans/multitenancy-document-identity-plan.md`), and every navigation function
and `delete_document()` filters on tenant, user and job (see
`plans/multitenancy-navigation-deletion-plan.md`). The document storage
(MongoDB / GridFS or a custom backend) now stores the tenant too and filters by
it (see `plans/multitenancy-document-storage-plan.md`). Both databases now have
the indexes those tenant-scoped reads need (see
`plans/multitenancy-indexes-plan.md`). The command-line interface is removed:
`scinr` is used as a library, through `configure()` and `run_pipeline()` /
`run_*()` (see `plans/remove-cli-plan.md`). A document's subgraph can now be
frozen to a snapshot in the document store and restored later (see
`plans/document-freezing.md` and `plans/document-freezing-implementation-plan.md`).

### Added
- **Document freezing.** `freeze_document()` exports the subgraph of a document
  to a snapshot in the freeze backend and reduces the document in Neo4j to a
  stub: the `:Document` stays (`frozen=true`, `frozen_blob_id`, `frozen_at`),
  its structure tree, InfoUnits, annotations and extraction results go.
  `restore_document()` rebuilds it from the snapshot, with no LLM calls. Both
  take the same tenant-scoped selector as `delete_document()` (`path` /
  `version` or `job_id`, mandatory `tenant_id`, optional `created_by_user_id`)
  and cascade downwards through `IS_COMPOSED_OF*`. See the new "Document
  Freezing" user guide.
  - `keep_structure_nodes`, `keep_annotations` and `keep_extraction_results`
    leave those node families in the graph; InfoUnits always go.
  - `delete_after_export=False` is a **backup**: only the snapshot is stored
    (`last_backup_blob_id` / `last_backup_at` on the `:Document`).
  - The snapshot is stored before anything is deleted, and the deletion runs in
    bounded transactions. An interrupted freeze leaves
    `frozen_cleanup_pending=true`; calling `freeze_document()` again finishes it
    without exporting again.
  - The restore validates the whole snapshot (schema version, tenant of every
    entry and node) before any write, reads it incrementally, and writes
    idempotent batches (`batch_size`, `concurrency`), so a failed restore can be
    called again. Changes made to a frozen document are discarded for the node
    families the freeze removed: the snapshot wins.
  - `restore_document()` also recreates a document that is no longer in the
    graph (deleted after a freeze or a backup) from its newest snapshot, or from
    the one passed as `frozen_blob_id`, re-linking it to its folder and version
    chain. A freeze snapshot is deleted once no `:Document` references it;
    backups and exports are kept. A document that exists unfrozen is refused.
    Raw files are not part of a snapshot: a recreated `:Document` keeps its
    `raw_file_id` and a warning is logged when the stored file is gone.
  - Garbage collection: the freeze collects the orphans it causes (see
    "Garbage collection is scoped to the operation" below). The restore only
    creates nodes, so it collects nothing, unless something was extracted onto
    the kept structure nodes of the frozen document; it then sweeps the tenant.
  - Both log the duration of each phase at `INFO` level (`timings: export=…
    upload=… mark=… delete=… gc=… clear_pending=…` for the freeze, `indexes=…
    download=… validate=… stale_delete=… rebuild=… finish=… gc=…` for the
    restore).
  - Transaction memory stays bounded whatever the size of the operation:
    measured on a folder of 732 documents (475,000 nodes), the peak is 13 MiB
    for the freeze and 8 MiB for the restore (2 MiB per rebuild transaction in
    flight).
  - Known limits: ingestion does not check `frozen` (`update_mode=True` on a
    frozen version rebuilds its structure under the stub), and
    `delete_document()` on a frozen document leaves its snapshot in the freeze
    backend. See "Caveats" in the guide.
- `export_document_snapshot()`: the same snapshot without touching the graph,
  as a `dict`, a file or a stored snapshot (`destination="dict" | "file" |
  "storage"`).
- **Freeze backend.** `configure(freeze_backend=...)` / `FREEZE_BACKEND`
  (`none`, `mongodb`, `custom`); unset, it inherits the resolved
  `storage_backend`. MongoDB stores the snapshot in GridFS
  (`mongodb_frozen_gridfs_bucket` / `MONGODB_FROZEN_GRIDFS_BUCKET`, default
  `frozen_snapshots`) and its metadata in `mongodb_frozen_collection` /
  `MONGODB_FROZEN_COLLECTION` (default `frozen_documents`), with the indexes
  `frozen_by_tenant_path_version`, `frozen_by_tenant_job`,
  `frozen_by_tenant_document` and `frozen_by_tenant_document_job`.
  `custom_freeze_storage` takes a `scinr.newton.freeze.base.FreezeRepository`
  (`store_snapshot`, `read_snapshot_to_file`, `delete_snapshot`, and optionally
  `find_snapshots`), every method tenant-scoped.
- `FreezeError`, `FreezeResult` and `RestoreResult`, exported from
  `scinr.newton`.
- `collect_orphans(tenant_id=...)`: sweeps every orphaned `:Entity` /
  `:ModelInstance` / `:LabeledEntity` of one tenant and returns an
  `OrphanCollectionResult`. For the orphans left by other write paths
  (`update_mode=True` re-ingestion, re-running the extraction on a node). Its
  cost grows with the tenant; do not run it while that tenant is being
  ingested.
- `:Document` properties written by these operations: `frozen`,
  `frozen_blob_id`, `frozen_at`, `frozen_keep_structure_nodes`,
  `frozen_keep_annotations`, `frozen_keep_extraction_results`,
  `frozen_cleanup_pending`, `last_backup_blob_id`, `last_backup_at` and
  `deletion_pending`.
- Documentation: new "Document Freezing" user guide and "Freezing" API page;
  the deletion guide documents the bounded transactions, the scoped garbage
  collection and `collect_orphans()`.
- Neo4j indexes on `uid` for `:ModelDecision`, `:ProposedModel`,
  `:ProposedField`, `:ComplementaryMatch` and `:SupplementaryField`, and on
  `:CatalogModel(name)`. `restore_document()` creates them if they are missing
  (`ingest.schema.ensure_indexes()`).
- `ijson>=3.2` as a base dependency (incremental parsing of snapshots).
- **Scope filters on every navigation method.** All `GraphNavigator` methods
  except the global-catalogue ones (`list_catalog_models`, `get_catalog_graph`,
  `list_themes`, `list_relationship_types`, `list_node_labels`) and `execute_raw`
  take keyword-only `tenant_id`, `include_public`, `created_by_user_id` and
  `job_id`. `tenant_id=None` means **no tenant filter**, `"__public__"` only
  public documents, `"acme"` only that tenant, and `include_public=True` adds the
  public ones to it. `created_by_user_id` / `job_id` accept one value or a list
  (any-of); an empty list raises `NavigationError`. See `navigation/scope.py`.
- `nav.scoped(tenant_id=..., include_public=..., created_by_user_id=..., job_id=...)`
  returns a navigator with the scope fixed once; it rejects any call that would
  widen it and refuses `execute_raw`. Recommended for multi-user APIs, since the
  unscoped default is "all tenants".
- Single-document methods (`get_one_document`, `get_latest_version`,
  `get_document_tree`, `get_document_parent`, `get_document_ancestors`,
  `get_document_stats`, `get_document_model_profile`, `get_annotation_coverage`)
  raise `NavigationError` when the path exists in several tenants of the scope;
  with `include_public=True` a tenant's document shadows the public one.
- `delete_document()` accepts one value or a list for `job_id` and
  `created_by_user_id` (`IN`); an empty list raises `ValueError`.
- Indexes `idx_info_unit_tenant_id` and `idx_model_decision_tenant_id`.
- **Storage is tenant-aware.** Every `raw_files` record, its GridFS metadata and
  every `converted_pages` record store `tenant_id` (`"__public__"` for public
  uploads, never `null`), `created_by_user_id` and `job_id`. `RawFileRecord` /
  `ConvertedPageRecord` expose them.
- `RawFileRepository.get()`, `open()` (async stream of the binary),
  `open_with_record()` (record + stream from a single lookup) and
  `list_raw_files()` (inventory), `PageRepository.get_pages_by_ids()` (only the
  given pages, e.g. a structure node's `source_page_ids`), and
  `get_document_original()` returning an
  `OriginalFile` (record + stream), so consumers no longer need to go to GridFS
  directly.
- **Source text on the navigator.** `GraphNavigator` gains concrete methods
  `get_structure_nodes_source_pages`, `get_info_unit_source_text`,
  `get_document_source_text` and `get_document_original` (delegating to
  `navigation.pages`, so graph backends need not implement them). They take the
  four scope filters and a `ScopedNavigator` applies its scope to them. The
  `navigation.pages` functions now accept the scope filters too.
- **Source pages of several structure nodes in one call.**
  `get_structure_nodes_source_pages(node_ids)` (navigator method and
  `navigation.pages` function) looks all the nodes up in one graph query and
  reads their pages with one `get_pages_by_ids()` per stored tenant of the
  nodes. It returns a `StructureNodesSourcePages`: each page once in `pages`
  (`page_id → PageText`), each node's `page_ids` (by page index) in a
  `StructureNodeSourcePages`, and status groups instead of errors —
  `not_found_structure_nodes` (missing or outside the scope),
  `structure_nodes_without_pages` and, per node, `not_found_page_ids` (missing
  or of another tenant).
- `GraphNavigator.get_structure_nodes_by_ids(node_ids)` (abstract): the
  structure nodes with these ids in one `n.id IN $ids` lookup, in request order,
  found only.
- `PageText` gains `raw_file_id`, `filename` and `folder_path`.
- Storage reads / deletes take the navigation scope (`tenant_id`,
  `include_public`, `created_by_user_id`, `job_id`) with identical semantics:
  `None` = all tenants (legacy records included). A record outside the scope
  behaves as missing. `storage.filters.mongo_scope_filter()` renders it for
  MongoDB.
- `ScopeError` (subclass of both `NavigationError` and `StorageError`) for an
  invalid scope. The scope moved to `utils/scope.py`; `navigation.scope`
  re-exports it.
- `run_preprocess()`, `convert_one()`, `convert_folder()` and
  `convert_single_file()` take keyword-only `tenant_id` / `created_by_user_id` /
  `job_id`, written on the stored raw file and pages and stamped on the
  `IntermediateDocument` (new fields, serialized in the intermediate JSON).
  `run_pipeline()` and `run_tabular_pipeline()` pass theirs.
- Extraction inherits the owner stamped on the intermediate document when the
  run passes none.
- MongoDB indexes are tenant-prefixed: `pages_by_tenant_raw_file_and_index`,
  `pages_by_tenant_filename_folder`, `raw_files_by_tenant_checksum`, plus
  `raw_files_by_tenant_user` / `raw_files_by_tenant_job`; `ensure_indexes()`
  drops the previous ones.
- **Composite tenant indexes in Neo4j:** `ModelInstance(tenant_id, model_class)`,
  `Document(tenant_id, latest)`, `Document(tenant_id, name)`,
  `StructureNode(tenant_id, role)` and `LabeledEntity(tenant_id, label)`. Neo4j
  uses one index per node, so "class X of tenant T" used to seek on one single
  index and filter every node of the tenant for the other property.
- **`instance_key` fields are indexed per tenant.** `ensure_catalog_models()`
  creates `idx_mi_key_<field>` on `ModelInstance(tenant_id, <field>)` for every
  distinct `instance_key` field name, so a search on part of a composite key is
  an index seek.
- `configure(mongodb_ensure_indexes=...)` / `MONGODB_ENSURE_INDEXES` (default
  `True`): set it to `False` when the MongoDB user lacks the `createIndex`
  privilege and operations manage the indexes.
- `scinr.newton.storage.mongodb.client.ensure_indexes_sync(cfg)`: the pymongo
  counterpart of `ensure_indexes()`, sharing one index definition.
- `tests/integration/test_index_usage.py`: checks with `EXPLAIN … USING INDEX`
  (Neo4j) and `explain()` (MongoDB) that the representative tenant-scoped
  queries can use their index; and a unit test that fails on any unlabelled
  `(var {prop: …})` node pattern in the library.

### Changed
- **`delete_document()` deletes in bounded transactions.** The cascade used to
  run in one transaction, which failed with `MemoryPoolOutOfMemoryError` on a
  folder of a few hundred documents (Neo4j caps the memory of all running
  transactions, a fixed size on Aura). The `:Document` nodes are now marked
  `deletion_pending`, processed 50 at a time, each delete commits every 1,000
  nodes, and the `:Document` nodes go last. The cascade is no longer atomic:
  if it fails half-way, calling `delete_document()` again with the same
  selector deletes what is left. When a query had to be retried, the
  `*_deleted` counters are a lower bound.
- **Garbage collection is scoped to the operation.** `delete_document()` (and
  `freeze_document()`) only check the `:Entity` / `:ModelInstance` /
  `:LabeledEntity` nodes the deleted `:ExtractionResult` nodes pointed at,
  within the deletion's tenant, instead of every such node of the graph (all
  tenants included), so the cost follows the size of the deletion. The
  `gc_*_deleted` counters of `DeletionResult` are the orphans
  this deletion caused, and `gc_*_passes` the rounds over its candidates (`0`
  when there was none). A call that finishes an interrupted delete or freeze
  sweeps the whole tenant instead. Orphans from other write paths are left to
  `collect_orphans()`. What makes a node an orphan has not changed (no
  `:ExtractionResult` within 7 hops; no incoming relationship for a
  `:LabeledEntity`), and the collection now follows a chain of orphans to its
  end instead of stopping after 7 passes.
- The idempotency deletes of the annotation and extraction writers are shared
  helpers: `annotation.neo4j_ops.delete_stale_model_decision()` and
  `entity_extraction.graph_mapper.delete_stale_extraction_result()`, used by
  `write_annotation()`, `write_manual_annotation()`,
  `write_extraction_subgraph()`, `delete_tabular_subgraph()` and
  `restore_document()`. They take one `StructureNode.id` or several. No change
  of behaviour.
- Neo4j write retries also cover `SessionExpired` and every error the driver
  declares retryable (`NotALeader`, `ForbiddenOnReadOnlyDatabase`,
  `AuthorizationExpired`), i.e. a leader change in a cluster.
- `get_gridfs_bucket()` takes an optional `bucket_name` (default: the raw-files
  bucket).
- **The library creates the MongoDB indexes itself.** The first `get_storage()`
  of the process (per MongoDB target) creates them; there is no longer anything
  to call at application startup. A failure (typically a missing `createIndex`
  privilege) is logged as a warning and does not block storage access.
- **The MongoDB connection is checked once per process.** `get_storage()` used to
  open a new `MongoClient` and ping the server on every call — i.e. on every
  source-text read. The ping (and the index bootstrap, on the same client) now
  runs once per MongoDB URI / database / collections, and again after
  `configure()`.
- **Faster source text for structure nodes and info units.**
  `get_structure_nodes_source_pages` / `get_info_unit_source_text` (and
  `describe_node(include_source_text=True)`) look the node up once and read only
  their `source_page_ids` with `get_pages_by_ids()`, filtered by the node's stored
  tenant. They no longer resolve the owning `:Document` (a variable-length
  traversal) nor load every page of the document to filter them in Python.
  - An info unit now costs one graph query instead of three, and
    `describe_node` reuses the node it has already resolved.
  - `get_document_original` reads the raw-file record once (`open_with_record`)
    instead of twice (`get` + `open`).
- **Breaking — storage repository contract.** `RawFileRepository.get`, `open`,
  `open_with_record` and `list_raw_files`, and `PageRepository.get_pages_by_ids`,
  are new abstract methods, and every method takes keyword-only
  owner arguments (writes: `tenant_id`, `created_by_user_id`, `job_id`) or scope
  arguments (reads / deletes). `custom` storage backends must be updated.
- **Breaking — ingestion verifies `raw_file_id`.** A document with a non-empty
  `raw_file_id` is only ingested if the stored raw file exists and belongs to the
  document's effective tenant (a tenant never claims a public file); otherwise
  the unit fails with `IngestionError` before any graph write. With
  `storage_backend="none"` a non-empty `raw_file_id` is rejected. Checked by
  `run_pipeline`, `run_ingestion`, `ingest_one` and `ingest_one_from_path` (the
  synchronous `load_*` primitives do not check).
- `delete_document()` deletes each stored original scoped to the tenant of the
  graph node carrying its `raw_file_id`, so a forged id no longer deletes another
  tenant's files. `navigation.pages.*` read pages filtered by the document's
  tenant.
- Storage records written before this release have no `tenant_id` and are only
  reachable with `tenant_id=None` (no backfill).
- Documented the tenant-isolation invariant of the navigation API: no data
  relationship crosses tenants (public included), so the tenant is checked on
  the starting node only. Trade-off: a tenant's content is never linked to
  public content (see "Why a traversal cannot leave the tenant" in the graph
  navigation guide).
- **Breaking — `"__public__"` is accepted as an input tenant** and means the same
  as `None` (public). Only `""` is rejected. `make_instance_uid()`,
  `delete_document()` and ingestion treat both identically. `tenant_from_key()`
  is removed.
- **Breaking — `*Ref.tenant_id` exposes the stored value**: a public document
  reports `"__public__"` instead of `None` (`None` is now reserved for "no
  filter" on reads).
- **Breaking — `get_model_instance_by_key(tenant_id=None)` raises
  `NavigationError`**: the instance `uid` embeds the tenant, so the lookup needs a
  concrete tenant or `"__public__"` (before, `None` rebuilt the public uid).
- `get_model_instances_by_class`, `get_document_model_instances`, … now accept
  lists for `created_by_user_id` / `job_id`; filtering on a real tenant no longer
  hides public data when `include_public=True`.
- `DeletionResult.job_id` / `created_by_user_id` echo what was passed (a string
  or a list).

- **Breaking — `:Document` key is `(tenant_id, path, version)`.** Two tenants
  ingesting the same path get fully independent documents, folders, versions,
  structure, annotations and extractions. `setup_schema()` drops
  `constraint_document_path_version` and creates
  `constraint_document_tenant_path_version`. Versions are numbered per tenant.
- **Breaking — public documents are stored with `tenant_id = "__public__"`**
  (`utils.tenancy.PUBLIC_TENANT`), never `null`. The public API still uses
  `None` (and `"__public__"`, see above); `""` as a tenant raises `ValueError`.
- **Breaking — `StructureNode.id` is `{tenant}::{doc_path}::{version}::{node_path}`**,
  so every uid derived from it (InfoUnit, ModelDecision, ExtractionResult, tabular
  rows) is tenant-scoped. `make_instance_uid()` and the `LabeledEntity` / `Entity`
  uids hash the stored tenant key (values differ from the previous formula).
- **Breaking — `delete_document()` requires `tenant_id`** (keyword-only, no
  default; `None` = public documents) and always filters on it.
- Annotation and entity extraction select documents by `(tenant_id, doc_path)`
  instead of by name: `run_annotation()`, `run_entity_extraction()` and their
  agents accept keyword-only `tenant_id` / `doc_path`. `resolve_leaf_document_names*`
  is replaced by `resolve_leaf_documents*`, returning `(name, path)` leaves of one
  tenant. `run_pipeline(document_names=...)`, `replaces`, `update_mode` and batch
  version resolution are tenant-scoped too.
- The tabular write path `MATCH`es its `:Document` instead of `MERGE`-ing it, so a
  failed document creation can no longer leave an empty `:Document` behind.
- **Breaking — `preflight_check_replaces()` raises `PreconditionError`** instead of
  `SystemExit` when the document to replace is missing or ambiguous, so
  `run_pipeline(replaces=...)` no longer exits the host process.

### Removed
- **Breaking — the command-line interface.** The `newton` command
  (`scinr.newton.cli` and its `[project.scripts]` entry) is gone, and so are the
  module-level entry points (`python converters/main.py`, `python -m
  ingest.loader`, and running `annotation/agent.py` / `entity_extraction/agent.py`
  as scripts). Use `run_pipeline()` or the `run_*()` stage functions: `stages=`,
  `input_raw=`, `update_mode=True`, `replaces=`, `parallel_docs=`,
  `context_instructions=`, plus `tenant_id` on every stage. The library functions
  of those modules (`convert_one`, `convert_folder`, `convert_single_file`,
  `convert_api`, `load_*`, `ingest_one*`) stay. The environment variables are
  still read by `configure()`.
- `scinr.newton.utils.file_archiver` and `scinr.newton.converters.config`
  (default folders and the `--dev` output directory), used only by the CLIs.
- `navigation.pages.get_node_source_text` and `get_node_source_page_ids`
  (without a deprecation period; the library has no external users yet).
  Structure nodes are read in batches only: use
  `get_structure_nodes_source_pages([node_id])` for the text, and
  `StructureNodeRef.source_page_ids` from `get_structure_nodes_by_ids()` /
  `get_structure_node()` for the page ids without storage. The interim names
  `get_structure_node_source_text` / `get_structure_node_source_page_ids` are
  not shipped either.

### Fixed
- **`graph_mapper` writes scanned the whole graph.** Eight statements in
  `entity_extraction/graph_mapper.py` located the parent node (or the source of an
  instance relationship) with `MATCH (parent {uid: $parent_uid})` — no label, so no
  index: every field and ModelInstance written scanned every node of every tenant.
  They now carry the label (`ExtractionResult` or `ModelInstance`) and seek on its
  uid constraint.
- `find_shell_model_instances` filtered the tenant and the model class after a
  `WITH`, where no index can apply; both `MATCH`es now filter in their own `WHERE`
  and seek on `(tenant_id, model_class)`. With `model_class` the average is also
  computed over that class only instead of every class in scope.
- `setup_schema()`'s Neo4j version check read `dbms.components()` with
  `.single()`; since Neo4j 2025.x the procedure also returns a `Cypher` row, which
  raised a "found multiple" warning. It now selects the `Neo4j Kernel` row.
- **Security: MongoDB credentials leaked through error messages.** When MongoDB
  was unreachable, `get_storage()` raised `StorageError("Cannot connect to
  MongoDB at '<MONGODB_URI>' …")` with the full URI, password included. That
  message reached the logs and, through `StageResult.errors` /
  `DocumentResult.errors`, any caller returning pipeline errors to a frontend
  (ingestion via `preprocess`, `tabular`, `delete_document()`, and
  `navigation.pages.*`). The Motor client also logged the full URI at DEBUG
  level. Now:
  - the URI is shown with its password masked (`mongodb://user:***@host`);
  - `DocumentResult`, `StageResult` and `UnitResult` scrub every error string
    they hold (URI passwords plus the configured Neo4j password, MongoDB
    password and Mistral API key), whatever stage produced it;
  - `ScinrConfig.__repr__` masks `neo4j_password`, `mistral_api_key` and the
    URI passwords (it ended up in tracebacks that capture locals);
  - `GraphConnectionError` messages, the API converters' `ConversionError`
    messages and their log lines are scrubbed too;
  - the log handlers installed by `setup_logging()` and `configure()` (only the
    one its `basicConfig` creates) use the new
    `RedactingFormatter`, which also masks exception tracebacks. Applications
    with their own logging setup should call
    `scinr.newton.utils.logging_config.redact_handlers()` once after it.
  New helpers: `scinr.newton.utils.redaction.redact_uri` / `redact_secrets`.
- `navigation.pages.get_document_source_text()` imported a helper removed with
  the navigation scope work and failed on every call; it now accepts a path or a
  `DocumentRef` (whose tenant pins the lookup).

## [0.3.10] - 2026-09-21

Memory optimization: the peak memory of each stage now depends on the size of one
unit of work (a PDF chunk of at most ~45 MB, a batch of 500 tabular rows, one node
in flight per LLM slot) rather than on the size of the file or the number of nodes
in the document.

### Changed
- **Large PDFs are converted one chunk at a time.** `PdfConverter` no longer reads
  the whole file nor materialises every chunk: it probes the size/page count, then
  generates chunks lazily from the file (`pdf_splitter.iter_pdf_chunks`), using a
  fresh `PdfReader` per window of pages. Live memory for a 938 MB PDF drops from
  ~4.3 GB to ~330 MB and no longer grows with the file. `split_pdf()` /
  `needs_splitting()` are unchanged. **Behavior change:** because chunks are now
  produced on demand, a `PdfSplitError` (a single page heavier than
  `mistral_ocr_safe_max_bytes`) can be detected *after* earlier chunks were already
  sent to Mistral OCR (previously it failed before sending anything). The document
  still always aborts, regardless of `mistral_ocr_error_strategy`. Chunk labels in
  log/error messages are now `chunk N` (the total is not known up front); the
  `[start, end)` page range and the `best_effort` hints are unchanged.
- **Raw files are streamed to GridFS** instead of being read fully into memory.
  `RawFileRepository` gains a non-abstract `store_file(path, filename, content_type,
  folder_path)`; the default implementation reads the file and delegates to
  `store()`, so custom backends keep working unchanged, and may override it to
  stream. The MongoDB backend hashes (SHA-256) and counts bytes on the fly.
- **`convert_one(output_dir=None)` writes nothing to disk** and returns
  `(entry, None, doc)`. The pipeline now uses it when `converter_output_dir` is not
  set, instead of serialising the whole document to a temporary directory that was
  deleted immediately. `_process_document_unit` also releases the intermediate and
  extracted documents as soon as their stage is done.
- **Tabular files are streamed.** Sheets are scanned once for headers, row count and
  a 5-row preview (`scan_tabular_file`); rows are then re-read in batches of 500
  (`iter_sheet_batches`) when written, so the LangGraph state (`TabularFileData`)
  no longer carries `all_rows` and the write path uses O(batch) memory. The
  normalization path is three streaming passes (scan → LLM on unique keys → write),
  with the row's normalization keys computed by a single function
  (`compute_row_normalization_keys`) in both scan and write passes, and the
  normalization LLM tasks are created lazily (at most `llm_concurrency` alive)
  instead of one per key batch up front.
  `NormalizationEntry.row_indices` is deprecated and no longer populated.
  The source file must not be modified while a sheet is being processed.
  `write_tabular_subgraph()` now takes a `row_batches` factory instead of reading
  `sheet["all_rows"]`.

### Added
- `pdf_splitter.probe_pdf(path)` and `pdf_splitter.iter_pdf_chunks(path, ...)`:
  path-based, lazy counterparts of `count_pdf_pages` / `split_pdf`.
- `RawFileRepository.store_file()` (optional override, see above).
- `tabular.reader.scan_tabular_file()` and `tabular.reader.iter_sheet_batches()`:
  streaming counterparts of `read_tabular_file()`, which is kept and still returns
  `all_rows`.
- `tabular.neo4j_ops.compute_row_normalization_keys()`: the single source of a row's
  normalization keys, shared by the scan and write passes.

### Fixed
- **Annotation (Stage 3) and entity extraction (Stage 4) no longer accumulate the
  context, prompt and schema of every node before the LLM semaphore.** The LLM slot
  is now taken first, so only `llm_concurrency` nodes hold that memory at once
  (10 000 nodes: +701 MB → +15 MB in the fan-out simulation).
- `read_csv` uses ~2.4× less memory (single streaming pass, no `StringIO` copy).
- `read_xlsx` closes the workbook even when reading a sheet fails.
- Raw files are no longer read into memory when `storage_backend="none"`.

## [0.3.9] - 2026-09-16

### Fixed
- **`delete_document()` no longer leaves folder-parent (and other
  structure-less) `:Document` nodes behind.** The cascade-delete Cypher query
  chained two `UNWIND` clauses, and `UNWIND` on an empty list silently drops
  the row — so any `:Document` with no `:StructureNode` of its own (every
  folder-parent Document created purely to model the path hierarchy, plus any
  leaf never fully processed) never reached the final `DETACH DELETE` and
  survived. Deleting by a folder `path` (or a `job_id`/selector whose cascade
  included folders) removed the real content documents underneath but left
  the folder nodes themselves — and any intermediate subfolders — orphaned
  in Neo4j. The query now guards the structure-node `UNWIND` with
  `CASE WHEN ... THEN [NULL] ELSE ...` so every matched `:Document` reaches
  `DETACH DELETE` regardless of whether it has structure of its own.

## [0.3.8] - 2026-09-08

### Changed
- **`llm` is now optional** in `configure()` / `ScinrConfig`. When no LLM is
  supplied (no `llm=` argument and no `MODEL_ID` env var), `configure()` succeeds
  with `cfg.llm = None` instead of raising `ConfigurationError: No LLM configured`,
  enabling **navigation-only** use of `scinr.newton.navigation` without any LLM
  setup — only Neo4j credentials (`NEO4J_USER`, `NEO4J_PASSWORD`,
  `NEO4J_DATABASE`) are required.
- The LLM requirement is now enforced **lazily**: `get_llm()` / `get_repair_llm()`
  raise a descriptive `ConfigurationError` only when an LLM-dependent stage
  (extraction, annotation, entity extraction, or tabular mapping/normalization)
  actually runs without a configured LLM, instead of failing at configure time.

### Added
- Navigation-only configuration examples in the **Configuration** reference and
  the **Graph Navigation** guide, showing `configure(neo4j_user=…, 
  neo4j_password=…, neo4j_database=…)` with no LLM.

### Fixed
- Inconsistency where `scinr.newton.navigation.__init__` advertised an LLM-less
  `configure()` call that `configure()` would reject at runtime.

## [0.3.7] - 2026-09-06

### Added
- **`scinr.newton.navigation` — read-only graph navigation API.** A new, fully
  `async`, engine-abstracted module for exploring the knowledge graph without
  writing Cypher by hand. `get_graph_navigator()` / the `graph_navigator()`
  async context manager return a `GraphNavigator` with ~90 typed methods:
  list root documents (no incoming `IS_COMPOSED_OF`), walk folder / structure
  trees to a given `depth`, pull the `StructureNode`s / `InfoUnit`s /
  `ModelInstance`s of a document or node, filter model instances by
  `model_class` and properties with classic operators (`Eq`, `Ne`, `Gt`, `Gte`,
  `Lt`, `Lte`, `In`, `NotIn`, `Contains`, `StartsWith`, `EndsWith`, `Regex`,
  `IsNull`, `IsNotNull`), jump from a model instance back to its owning
  `StructureNode`(s) / `Document`(s) / `ExtractionResult`(s), traverse annotation
  decisions (incl. a `get_document_model_profile` roll-up), entities and triples,
  introspect the catalogue (`get_catalog_graph`) and schema, and run generic
  `neighbors` / `shortest_path` / `subgraph` queries. Return types are
  engine-neutral Pydantic models. Nothing in the module mutates the graph.
- **Pluggable graph backend.** New `graph_backend` config field (env
  `GRAPH_BACKEND`, default `"neo4j"`), validated like `storage_backend`. The
  navigation layer is a `GraphNavigator` ABC plus a concrete
  `Neo4jGraphNavigator`; other engines can be added without touching call sites.
- **`GraphNavigator.execute_raw()` / `execute_raw_one()`** — an optional,
  non-portable escape hatch for engine-native read queries, with a `dialect=`
  fail-fast guard and a write-keyword rejection guard (`CREATE`, `MERGE`, `SET`,
  `DELETE`, `REMOVE`, `DROP`, `FOREACH`, `LOAD CSV`,
  `CALL { … } IN TRANSACTIONS`); the statement runs in a READ transaction. The
  base ABC raises `UnsupportedOperationError`.
- **`scinr.newton.navigation.pages`** — source-text bridge: resolves the verbatim
  converted markdown pages behind a structure node / info unit / document via the
  storage abstraction.
- New exceptions `NavigationError`, `GraphConnectionError`,
  `UnsupportedOperationError` (all under `ScinrError`), exported from
  `scinr.newton`.
- New `scinr.newton.utils.uid.normalize_key()` — the exact normalisation
  (`NFKD` → strip accents → lower-case → collapse whitespace) that ingestion
  applies to `instance_key` / entity values before hashing them into a UID;
  `entity_extraction.graph_mapper` now reuses it. `get_model_instance_by_key()`
  applies it so a raw key value resolves straight to the deterministic node UID.
- New docs: **Graph Navigation** user guide and **Navigation API** reference.

- **Provenance metadata on `:Document` nodes.** `run_pipeline()` accepts three new optional string parameters — `tenant_id`, `created_by_user_id`, and `job_id` — that are written verbatim onto every `:Document` node the run creates: leaf documents, ancestor folder-parent nodes, and tabular documents alike. Each property is always `SET` (stored as `null` when omitted), mirroring `context_instructions`. The values are also stamped onto the `Document` model, so they are serialized into any `extract-*.json` produced by the extraction stage; a value passed to a later ingestion-only `run_pipeline()` call overrides the baked-in one, while omitting it leaves the baked-in value untouched. Threaded through `run_extraction`-adjacent helpers (`extract_one_file`/`extract_one_intermediate`), the loader (`load_file`/`load_files`/`load_folder`/`load_documents`/`ingest_one`/`ingest_one_from_path`), `run_ingestion()`, and `run_tabular_pipeline()`/`run_tabular_agent()`. Not threaded through the standalone `preprocess` stage — supply the values on the `run_pipeline()` call that performs extraction and/or ingestion.
- New `:Document` indexes on `tenant_id`, `created_by_user_id`, and `job_id` (created by `setup_schema()`).
- `delete_document(job_id=...)` — bulk deletion selector. Exactly one of `path` or `job_id` must now be provided (`ValueError` otherwise). `job_id` deletes every `:Document` whose `job_id` matches, across all paths and versions of that ingestion run.
- `delete_document(..., tenant_id=..., created_by_user_id=...)` — optional extra AND-filters applied on top of either selector. A filter left as `None` means "do not filter on this property" (not "the property must be null"). `version` is still accepted as an extra filter in `job_id` mode. The selection `WHERE` clause is assembled at call time from only the filters actually supplied — a plain equality conjunction, so Neo4j uses the per-property `:Document` indexes (notably `idx_document_job_id`) instead of a full label scan.

### Changed
- `configure()` accepts a new `graph_backend=` parameter (default `"neo4j"`); the startup debug log line now reports it alongside `storage`.
- `DeletionResult` gained `job_id`, `tenant_id`, and `created_by_user_id` echo fields; `path` is now `str | None` (it is `None` for a `job_id`-selected deletion).

## [0.3.6] - 2026-09-04

### Fixed
- Removed redundant function-local `get_config` imports in `newton.tabular.neo4j_ops` that shadowed the module-level import and caused `UnboundLocalError` on every tabular sheet write (fixes CSV/XLSX ingestion writing zero rows).

## [0.3.5] - 2026-09-04

### Added
- **`fast_extraction` mode** (opt-in) in `run_pipeline()`: pass `fast_extraction=True` to run Stage 1 (extraction) chunks in parallel and defer cross-chunk hierarchy resolution to a single post-extraction consolidation LLM call instead of incremental per-chunk prefix matching. This can substantially reduce Stage 1 wall-clock time for multi-chunk documents. The flag is resolved once per call and passed explicitly down to Stage 1 — never read from global config — so concurrent `run_pipeline()` calls with different values never interfere. Default remains `False` (unchanged legacy behavior); raises `ValueError` if `True` while `"extraction"` is not in `stages`. (#14)
- Structure-consolidation machinery backing the fast mode: new `extraction/structure_consolidation.py` (`consolidate_structure()`), `models/consolidation.py`, and `prompts/consolidation_prompt.py`. In fast mode the structural tree is not built incrementally; it is recreated via LLM calls after all pages of a document are processed, using a sliding window (default batch ceiling 64k tokens). (#14)
- Consolidation configuration options on `ScinrConfig` / `configure()`, each with an env var:
  - `consolidation_token_safety_margin` (`CONSOLIDATION_TOKEN_SAFETY_MARGIN`, default `0.75`) — fraction of `max_tokens` used as the output-token ceiling for the consolidation LLM call when no explicit ceiling is set.
  - `consolidation_max_output_tokens` (`CONSOLIDATION_MAX_OUTPUT_TOKENS`, default `None` → derived as `max_tokens × safety margin`).
  - `consolidation_max_input_tokens` (`CONSOLIDATION_MAX_INPUT_TOKENS`, default `65536` / 64k) — governs the sliding-window batch size. (#14)
- `tiktoken>=0.13` dependency for token-count estimation in consolidation batching (o200k_base approximation). (#14)
- `neo4j_database` configuration option (`NEO4J_DATABASE`) to target a specific Neo4j database instead of the server default; all ingestion, document-resolution, annotation, and entity-extraction sessions now honor it. (#15)

### Changed
- Converter dispatch is now async-aware: sync (blocking) converters run in a worker thread via `asyncio.to_thread()`, while async converters are awaited directly on the event loop. This makes `parallel_docs > 1` produce real concurrent progress — previously a blocking in-coroutine call monopolised the event loop and silently negated the scheduled parallelism. (#12)
- New class attribute `BaseConverter.is_async: bool = False`; `PdfConverter` declares `is_async = True` (its `convert()` is a coroutine performing genuine network I/O against the Mistral OCR API). `convert_and_write()` now raises `ConversionError` for async converters. (#12)
- `mistral_ocr_max_retries` default raised from `3` to `15` (`MISTRAL_OCR_MAX_RETRIES`), retrying on HTTP 429/500/502/503/504 with exponential backoff (`mistral_ocr_retry_backoff_seconds`, default `2.0`s) to ride through API rate limits. (#12)
- Post-extraction normalization for tabular data is now **enabled by default** (`normalization_enabled` default flipped from `false` to `true`; env `NORMALIZATION_ENABLED`). (#15)

### Fixed
- `convert_single_file()` no-storage path now works for both sync and async converters, and it also injects `context_instructions` on that path (previously only the storage-aware branch did). (#12)
- The Neo4j minimum-version compatibility check in `setup_schema()` is now best-effort: it no longer breaks ingestion when the server reports a non-standard / unparseable version string (e.g. Neo4j Aura's `27-aura`) — such cases log a warning and skip the check. (#13, #15)
- Documentation and docstring corrections across the docs site and public API. (#15)

## [0.3.3] - 2026-08-12

### Added
- `RawFileRepository.delete(raw_file_id)` and `PageRepository.delete_pages(raw_file_id)` abstract methods on the storage interfaces (`storage/base.py`), implemented for `NullRawFileRepository`/`NullPageRepository` (no-op) and `MongoDBRawFileRepository`/`MongoDBPageRepository` (GridFS + `raw_files`/`converted_pages` collection cleanup). Both are idempotent — safe to call for an already-deleted or never-existing `raw_file_id`. (#9)
- Per-document pipeline orchestration: each document unit now runs all of its stages independently and concurrently, instead of processing an entire stage across every document before moving on. This prevents a single slow, large document from blocking the whole pipeline. New `neo4j_sync_concurrency` option (env `NEO4J_SYNC_CONCURRENCY`, default `8`) caps concurrent Stage 2 (sync-ingestion) dispatches to worker threads. (#8)
- Automatic PDF splitting for Mistral OCR: PDFs that exceed the safe size limits are now split into chunks before being sent to the API, with per-chunk retries and a configurable error strategy. New options — `mistral_ocr_safe_max_pages` (`MISTRAL_OCR_SAFE_MAX_PAGES`, default `900`), `mistral_ocr_safe_max_bytes` (`MISTRAL_OCR_SAFE_MAX_BYTES`, default `45 MiB`), `mistral_ocr_retry_backoff_seconds` (`MISTRAL_OCR_RETRY_BACKOFF_SECONDS`, default `2.0`s), `mistral_ocr_chunk_concurrency` (reserved for future chunk parallelism, default `1`), and `mistral_ocr_error_strategy` (`MISTRAL_OCR_ERROR_STRATEGY`, `'fail_fast'` | `'best_effort'`) — plus a new `pypdf>=5.0` dependency. (#8)
- `delete_document(path, version=None)` public API: completely removes a `:Document` node (a specific *version*, or all versions when `None`) together with its full cascade — structure nodes, info units, model decisions, proposed models/fields, and extraction results — then runs two garbage-collection passes to drop any orphaned entities it leaves behind. Returns detailed per-category counts in `DeletionResult`. (#8)
- `full_docstring` option (env `FULL_DOCSTRING`, default `True`): when `True` the LLM-facing model-catalog description (and the stored `CatalogModel.description`) uses the full class docstring; when `False` only its first non-empty line is used. (#11)

### Changed
- `delete_document()` (`scinr.newton.ingest.deletion`) is now `async` (previously sync) and now also deletes the corresponding documental storage records (raw binary + converted Markdown pages, keyed by each affected `:Document`'s `raw_file_id`) *before* running the Neo4j cascade delete. Storage cleanup is fail-fast: an unexpected exception there aborts the whole deletion before any Neo4j write happens. `DeletionResult` gained two new fields: `raw_files_deleted` and `converted_pages_deleted`. (#9)
- **Breaking change:** any `storage_backend="custom"` implementation must now also implement `delete()` on its `RawFileRepository` and `delete_pages()` on its `PageRepository`. (#9)
- Supplementary fields recommended by the LLM during annotation are now silently coerced from `dict` / `list[dict]` to `str` / `list[str]`, since richer structures are not fully supported downstream and would otherwise clutter the prompt. (#8)

### Fixed
- The pipeline can now progress from `annotation` to `entity_extraction` when some nodes fail: `on_partial_failure` is taken into account (default `warn` — it logs a warning and continues instead of aborting). (#8)
- Added a retry wrapper around the tabular normalization pipeline, with regression tests. (#8)
- Fixed value concatenation and deduplication when multiple tabular columns are mapped to the same model property. (#10)

## [0.1.0] - 2024-01-01

### Added
- `configure()` API for provider-agnostic LLM configuration (T-01)
- Exception hierarchy: `ScinrError`, `ConfigurationError`, `PreconditionError`, `ExtractionError`, `IngestionError`, `ModelError`, `StorageError`, `ConversionError` (T-02)
- `ThemeRegistry` with lazy loading, `enabled_base_themes` filtering, and external entry-point discovery (T-03)
- LLM decoupling: `make_llm()` abstraction replaces direct Bedrock coupling (T-04)
- `llm_retry` generalized for Bedrock, OpenAI, and Anthropic (T-05)
- Storage Null Object pattern: `NullRawFileRepository`, `NullPageRepository` (T-06)
- Stage preconditions with actionable error messages (T-08)
- CSV auto-detect separator, UTF-8-BOM support, duplicate header deduplication (T-14)
- MongoDB connection health check at startup (T-13)
- Custom storage backend registration via `configure(custom_storage=...)` (T-13)
- Custom converter registration via `configure(extra_converters=...)` (T-12)
- `ModelField` MERGE key fixed to composite `{name, model}` (T-18)
- `src/` package layout with `scinr.newton` namespace (T-11)

### Fixed
- Silent errors in storage initialization (T-09)
- PDF converter now shows actionable error when `MISTRAL_API_KEY` is missing (T-10)
- `.env.example` corrected with all required variables (T-07)
