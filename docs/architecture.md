# scinr.newton Architecture

`scinr.newton` is an **async-first Python library** for transforming life sciences documents and tabular data into structured, queryable knowledge stored in a graph (Neo4j, PostgreSQL or SQLite), with optional binary and auxiliary storage (MongoDB, PostgreSQL or SQLite).

The architecture provides **two independent ingestion pipelines** that write to the same knowledge graph:

* **Unstructured document pipeline** — A 5-stage pipeline (Stages 0–4) for supported document formats: PDF and DOCX, plus images, audio and video (turned into text at Stage 0, see [Multimodal Ingestion](user-guides/multimodal-ingestion.md)). It handles preprocessing, structural extraction, graph ingestion, annotation, and domain entity extraction.

* **Tabular data pipeline** — A dedicated pipeline for CSV and XLSX data. It bypasses the document pipeline and uses structural normalization, LLM-driven mapping, and entity extraction to write structured knowledge directly to the graph.

Both pipelines produce compatible entities and relationships in the **same knowledge graph**, sharing graph conventions, node labels, relationship types, and schema constraints.

Supported today: `.pdf`, `.docx`, `.xlsx`, `.csv`, and (since 0.5.0) images, audio and video. Since 0.8.0 `.pptx`, `.html`/`.htm`, `.txt`, `.md` and the JSON/XML API sources are blocked: their converters stay in the codebase but are not registered, and `convert_api()` always raises. `.xls` files are recognised but rejected with an explicit error (Excel 97-2003 is not supported; save them as `.xlsx`).

---


## Table of Contents

1. [Pipeline Architecture Diagram](#1-pipeline-architecture-diagram)
2. [Stage Details](#2-stage-details)
   - [Stage 0: Preprocess](#stage-0-preprocess-run_preprocess)
   - [Stage 1: Extraction](#stage-1-extraction-run_extraction)
   - [Stage 2: Ingestion](#stage-2-ingestion-run_ingestion)
   - [Stage 3: Annotation](#stage-3-annotation-run_annotation)
   - [Stage 4: Entity Extraction](#stage-4-entity-extraction-run_entity_extraction)
   - [Tabular Pipeline](#tabular-pipeline-run_tabular_pipeline)
3. [Async Architecture](#3-async-architecture)
   - [Progress Events](#progress-events)
4. [Configuration System](#4-configuration-system)
5. [Module Structure](#5-module-structure)
6. [Data Flow](#6-data-flow)
7. [Graph Schema](#7-graph-schema)
8. [Storage Backends](#8-storage-backends)
   - [Graph Layer (GraphStore)](#8d-graph-layer-graphstore)
   - [Graph Backends (Neo4j and SQL)](#8e-graph-backends-neo4j-and-sql)
     - [Adding a SQL engine](#adding-a-sql-engine)
   - [Document Lifecycle: Delete, Freeze, Restore](#8c-document-lifecycle-delete-freeze-restore)
9. [Prompt System](#9-prompt-system)
10. [Error Handling](#10-error-handling)
11. [Result Types](#11-result-types)

---

## 1. Pipeline Architecture Diagram

```
                    ┌──────────────────────────────────────────────────┐
                    │                  Raw Documents                   │
                    │  .pdf .docx .xlsx .xls .csv · images/audio/video │
                    └───────────────┬──────────────────────────────────┘
                                    │
          ┌─────────────────────────┼─────────────────────────┐
          ▼                         │                         ▼
┌──────────────────┐                │              ┌──────────────────┐
│ Stage 0:         │                │              │ Tabular Files    │
│ Preprocess       │                │              │ (.csv .xlsx .xls)│
│ Converters       │                │              │                  │
└───────┬──────────┘                │              └───────┬──────────┘
        ▼                           │                      ▼
┌──────────────────┐                │              ┌──────────────────┐
│ Stage 1:         │                │              │ Tabular Pipeline │
│ Extraction       │                │              │ Stage 5          │
│ LLM Chunking     │                │              │                  │
└───────┬──────────┘                │              └───────┬──────────┘
        ▼                           │                      │
┌──────────────────┐                │              ┌───────┴──────────┐
│ Stage 2:         │                │              │ Document +       │
│ Ingestion        │                │              │ Table + Row      │
│ Graph write      │                │              │ nodes (direct)   │
└───────┬──────────┘                │              └──────────────────┘
        ▼                           │
┌──────────────────┐                │
│ Stage 3:         │                │
│ Annotation       │                │
│ LLM classify     │                │
└───────┬──────────┘                │
        ▼                           │
┌──────────────────┐                │
│ Stage 4:         │                │
│ Entity Extract   │                │
│ Pydantic + graph │                │
└────────┬─────────┘                │
         │                          │
         └──────────┬───────────────┘
                    ▼
         ┌────────────────────────┐
         │   Knowledge            │
         │   Graph                │
         └────────────────────────┘
```

### Pipeline Entry Points

| Function | Module | Description |
|---|---|---|
| `run_pipeline()` | `pipeline.py` | Main orchestrator; chains stages 0–4 sequentially with tabular auto-detection |
| `run_preprocess()` | `stages/preprocess.py` | Standalone Stage 0 |
| `run_extraction()` | `stages/extraction.py` | Standalone Stage 1 |
| `run_ingestion()` | `stages/ingestion.py` | Standalone Stage 2 |
| `run_annotation()` | `stages/annotation.py` | Standalone Stage 3 |
| `run_entity_extraction()` | `stages/entity_extraction.py` | Standalone Stage 4 |
| `run_tabular_pipeline()` | `stages/tabular.py` | Standalone Stage 5 (tabular only) |

All stage functions are `async def` and return typed `StageResult` dataclasses.

---

## 2. Stage Details

### Stage 0: Preprocess (`run_preprocess`)

**Purpose:** Convert raw source files into a standardized intermediate JSON format.

**Input:** Directory of raw files. Supported: `.pdf`, `.docx`, `.xlsx`, `.csv`, image files, audio and video. (`.pptx`, `.html`, `.htm`, `.txt`, `.md` are blocked since 0.8.0: the file is skipped with the reason `unsupported format in this version: .ext`.) A document's name and `doc_path` keep the source file extension (`Modulo/informe.pdf`) since 0.5.0.

**Output:**
- `StageResult` with per-file success/failure counts
- List of `IntermediateDocument` objects (in-memory)
- Optional JSON files on disk (when `output_dir` is provided)

**Architecture:**

Each file format has a dedicated converter inheriting from `BaseConverter` (abstract class in `converters/base.py`):

| Converter | File | Supported Extensions | Dependencies | Status |
|---|---|---|---|---|
| `PdfConverter` | `converters/pdf.py` | `.pdf` | Mistral OCR API (`MISTRAL_API_KEY` required), `pypdf` for splitting | Supported |
| `DocxConverter` | `converters/docx.py` (numbering in `converters/docx_numbering.py`) | `.docx` | `python-docx`, `lxml` | Supported |
| `XlsxConverter` | `converters/xlsx.py` | `.xlsx` | `openpyxl`, `pandas` | Supported (tabular) |
| `CsvConverter` | `converters/csv.py` | `.csv` | `pandas` | Supported (tabular) |
| `PptxConverter` | `converters/pptx.py` | `.pptx` | `python-pptx` | Blocked in 0.8.0 (not registered) |
| `HtmlConverter` | `converters/html.py` | `.html`, `.htm` | — | Blocked in 0.8.0 (not registered) |
| `TextConverter` | `converters/text.py` | `.txt`, `.md` | — | Blocked in 0.8.0 (not registered) |
| `ImageConverter` | `converters/image.py` | `.jpg`, `.jpeg`, `.png`, `.webp`, `.tif`, `.tiff`, `.heic`, `.heif` | `vision_llm`; Pillow (`pillow-heif` for HEIC/HEIF, `scinr[media]`) | Supported |
| `AudioConverter` | `converters/audio.py` | `.mp3`, `.m4a`, `.wav`, `.ogg`, `.flac` | `transcriber`; `ffmpeg` / `ffprobe` system binaries | Supported |
| `VideoConverter` | `converters/video.py` | `.mp4`, `.mov`, `.mkv`, `.webm` | `ffmpeg` / `ffprobe`; `transcriber` (with audio); `vision_llm` (frames) | Supported |

The image, audio and video converters are always registered and import nothing heavy at load time: a missing requirement fails that document at conversion with a message that says how to configure it.

**Embedded-image enrichment:** right after conversion, before the pages are stored and the JSON is written, `converters/main.py` describes the embedded images of every page with the `vision_llm` (`converters/enrichment.py`) and writes the description into the markdown as an `<image index="N">…</image>` block. It only runs when `describe_embedded_images` is on **and** a `vision_llm` is configured. The PDF converter does it chunk by chunk (requesting the images from Mistral OCR, in chunks of `mistral_ocr_image_max_pages`); DOCX attaches lazy images that are read only while described. Audio and video pages carry `start_ms` / `end_ms`.

Converters are registered in `converters/registry.py` via a lazy-loaded extension-to-class map. Custom converters can be injected at runtime via `configure(extra_converters={...})` — the `apply_converter_overrides()` function handles both new extensions and built-in overrides.

**PDF Conversion Strategy:**

Every PDF is converted through the Mistral OCR API (`POST https://api.mistral.ai/v1/ocr`); there is no non-Mistral path, so `MISTRAL_API_KEY` (or `configure(mistral_api_key=...)`) is mandatory for any PDF. PDFs larger than `mistral_ocr_safe_max_pages` (default 900) or `mistral_ocr_safe_max_bytes` (default 45 MiB) are split into chunks by `pdf_splitter.py` (using `pypdf`); each chunk is sent to the OCR endpoint and the pages are reassembled.

Error strategy for Mistral OCR is configurable: `fail_fast` (default, aborts the entire document on any chunk failure) or `best_effort` (skips failed chunks and continues). With `best_effort` a document left with no text after skipping its failed parts fails anyway, for every converter (`converters/main.py::_require_content`).

**Intermediate Document Format:**

Every converter produces an `IntermediateDocument` (Pydantic model) with:
- `pages`: list of `IntermediatePage` objects, each containing `index`, `markdown` (text content), `images` (base64-encoded with MIME type), `dimensions`, `tables`, `hyperlinks`, `header`, `footer`, and `page_id`.
- `folder_path`: relative path of the source file's parent directory from the input root.
- `raw_file_id`: identifier of the stored raw file (an ObjectId on MongoDB; when a storage backend is configured).
- `context_instructions`: free-text user context passed via `run_pipeline(context_instructions=...)`.
- `document_name`: stem of the original source file.
- `losses`: counters of what the converter could not represent or wrote through a generic branch (`None` when there is nothing to count). The DOCX converter sets `docx_unknown_elements` and `docx_numbering_unresolved`.

**Concurrency:** Documents are processed with bounded parallelism via the `parallel_docs` parameter (default: `5` when driven through `run_pipeline()`; `1` for the standalone `run_preprocess()` / `run_tabular_pipeline()` entry points).

The actual per-file conversion is dispatched via `_run_convert()`: synchronous converters (docx, xlsx, csv, image, audio, video) run on `asyncio.to_thread()`, while async converters (`PdfConverter`, whose conversion is genuine network I/O against the Mistral OCR API) are awaited natively on the event loop — so the concurrency `parallel_docs` schedules translates into real parallel progress instead of blocking the loop.

**Storage Integration:**

When `storage_backend` is configured (not `"none"`), Stage 0 stores:
- Raw file binary via `RawFileRepository.store()` (GridFS on MongoDB)
- Each described embedded image and video frame, right after its description, via `RawFileRepository.store_image()` / `store_image_file()` (`converters/image_store.py`; `store_described_images` / `store_video_frames`, only with a backend whose `stores_images` is `True`). A failed image write fails the document and deletes the images already stored
- Converted pages via `PageRepository.store()` (a collection on MongoDB)

The storage layer is abstracted behind `storage/factory.py` and supports the backends `"none"`, `"mongodb"`, `"postgres"`, `"sqlite"` and `"custom"`.

---

### Stage 1: Extraction (`run_extraction`)

**Purpose:** Use an LLM to parse intermediate document pages into a hierarchical tree of `StructureNode` objects, producing `Document` objects.

**Input:** Either `IntermediateDocument` objects (from Stage 0 in-memory) or JSON files on disk (from `extraction_input_dir`).

**Output:**
- `StageResult` with per-document success/failure counts
- List of `Document` objects (in-memory)
- Optional `extract-*.json` files on disk (when `output_folder` is provided)

**Architecture:**

The extraction engine (`extraction/` module) processes documents in **sliding-window chunks** of configurable size (`extraction_batch_size`, default: 1 page per chunk). Each chunk:

1. Builds the **active hierarchy** — the current tree of `StructureNode` objects accumulated so far for this document.
2. Sends the previous page (for context), current pages, and active hierarchy to the LLM via `extract_chunk()`.
3. The LLM returns a `DocumentStructure` (Pydantic model) containing a list of `StructureNode` objects for the new content in the chunk.
4. `compact_extraction()` merges the new nodes into the existing document tree, handling:
   - Continuation of nodes that started on a previous chunk
   - Insertion of new top-level and nested nodes
   - Preservation of parent-child relationships via `parent_id` references
   - Deduplication of nodes that appear across chunk boundaries

**Document identification and source tags:**

The structure prompts (the three prompt families, in every `info_units_mode`) decide by **content**, not by position, what is a running header and what identifies the document. A single short line that only repeats a document code, title, page numbering, company name or confidentiality notice is a running header and is ignored. A block of labelled fields that identifies the document (document number, title, version, effective date, owner or department, approvals) is content and is extracted as a `field_group` node wherever it appears: cover, first page or `<page-header>`. A table of contents, a revision history and a bibliography are still discarded. The prompts also teach the converters' tag vocabulary: text inside `<page-header>` / `<page-footer>` appears once per section and gets the same criterion; `<comment>`, `~~struck text~~` and `<hidden>` are annotations of the source, not body text, and are not extracted unless the theme asks for them.

**Paragraph anchors and step F:**

Before the first chunk, `ParagraphIndex` (`extraction/paragraphs.py`) splits every page into paragraphs with a deterministic rule (`segment_page()`) and numbers them continuously over the whole document (also in the `fast_extraction` branch). The current pages of the prompt carry a `[[n]]` marker before each paragraph (the previous page does not). The LLM cites each node's paragraphs in `paragraph_ranges`; `extract_chunk()` validates them (invalid ranges are discarded with a warning), strips any copied markers, and the merge steps union the ranges of merged nodes. When the document is complete, step F (`finalize_paragraph_references()`) walks the tree: it overwrites `source_page_ids` from the valid ranges, writes `source_paragraphs` (`"<page>:<from>-<to>"`), `paragraph_segmenter_version` and `info_units_mode`, and, in `info_units_mode="verbatim"`, replaces the node's InfoUnits by one per cited paragraph (`build_verbatim_info_units()`). In `info_units_mode="auto"` the LLM also decides `summary` or `verbatim` per node; step F keeps that decision and then `resolve_auto_info_units()` (`extraction/info_unit_extraction.py`) builds the InfoUnits: `verbatim` nodes as above, `summary` nodes with one extra LLM call over the node's original paragraphs (falling back to `verbatim` if it fails). The index is released when the document finishes and is not passed to ingestion.

**StructureNode Model:**

Each `StructureNode` has:
- `node_id`: unique identifier (derived from heading number or appearance order + slug)
- `title`: exact heading text from the source document (never paraphrased)
- `role`: one of `section`, `subsection`, `table`, `appendix`, `field_group`, `freeform_block`, `row`
- `appearance_order`: 1-based position among siblings
- `parent_id`: reference to parent node's `node_id` (null for top-level)
- `theme`: theme path (default: `"default"`)
- `source_page_ids`: list of stored page IDs (set by pipeline, not LLM)
- `source_paragraphs`: informative `"<page>:<from>-<to>"` spans of the paragraphs the node cites (set by pipeline)
- `paragraph_segmenter_version`: version of the paragraph segmentation rule (set by pipeline)
- `info_units_mode`: `"summary"` or `"verbatim"`, how the node's InfoUnits were produced (set by pipeline; in `auto` Stage 1 it is the per-node decision actually applied)
- `info_units`: list of `InfoUnit` objects — the semantic content extracted from this node
- `children`: nested `StructureNode` objects

**InfoUnit Model:**

The smallest semantic unit, containing:
- `title`: short label (3–8 words)
- `order`: 0-based position within parent node
- `description`: self-contained technical note preserving all quantitative values, named entities, conditions, and qualifiers

InfoUnits are the **sole content representation** available to downstream agents (Stages 3 and 4). The LLM is instructed to make each description independently interpretable.

**LLM Bounded Concurrency:**

Each `extract_chunk()` call is bounded by the global `get_llm_semaphore()` (size: `llm_concurrency`, default: 4). This ensures that Stage 1 never exceeds the configured LLM provider rate limits, regardless of how many documents are processed concurrently.

**Output Persistence:**

When `output_folder` is provided, the extracted `Document` is written as `extract-{doc_name}.json` after each chunk (crash-safe incremental writes) and after final completion (final write). The subdirectory structure mirrors the input folder hierarchy.

---

### Stage 2: Ingestion (`run_ingestion`)

**Purpose:** Write `Document` objects and their `StructureNode` hierarchies into the graph.

**Input:** Either `Document` objects (from Stage 1 in-memory), `extract-*.json` files on disk (`output_folder` or explicit `files` list), or `extract-*.json` files from `ingestion_input_dir`.

**Output:** `StageResult` with per-document success/failure counts. Graph state updated.

**Architecture:**

The ingestion module (`ingest/`) provides:

- **`store.schema.setup()`** — Creates the graph's constraints and indexes idempotently. On Neo4j (`graph/neo4j/schema.py`, using `IF NOT EXISTS`) this includes:
  - 10 unique constraints (Document path+version, StructureNode id, InfoUnit uid, etc.)
  - 9 regular indexes (Document name/latest/path, StructureNode role, etc.)
  - 2 fulltext indexes (InfoUnit description and title for semantic search)
  - Best-effort version check (requires >= 4.4)

- **`load_documents(documents, update_mode)`** — In-memory ingestion of `Document` objects.
- **`load_files(files, driver, update_mode)`** — Ingestion from explicit file paths.
- **`load_folder(folder, driver, update_mode)`** — Ingestion from a directory of `extract-*.json` files.

**Graph Structure (unstructured pipeline):**

```
(:Document) -[:HAS_STRUCTURE]-> (:StructureNode)
(:StructureNode) -[:HAS_CHILD]-> (:StructureNode)
(:StructureNode) -[:HAS_INFO_UNIT]-> (:InfoUnit)
(:Document) -[:IS_COMPOSED_OF]-> (:Document)    [folder hierarchy]
(:Document) -[:HAS_NEWER_VERSION]-> (:Document) [versioning]
```

**Node Properties:**

- `:Document`: `tenant_id`, `name`, `path`, `version`, `latest`, `is_folder`, `raw_file_id`, `load_date`, `context_instructions`, `created_by_user_id`, `job_id` — keyed by `(tenant_id, path, version)`; `tenant_id` is `"__public__"` for public documents
- `:StructureNode`: `id` (composite key), `title`, `role`, `appearance_order`, `theme`, `source_page_ids`, `source_paragraphs`, `paragraph_segmenter_version`, `info_units_mode`, `row_index` (tabular only)
- `:InfoUnit`: `uid`, `title`, `order`, `description`

**Versioning:**

The ingestion loader resolves version numbers by querying existing `:Document` nodes with the same `path`. If `update_mode=True`, the existing version is reused (in-place update without creating a new version). Otherwise, a new version is created (`max_version + 1`). The `replaces` parameter links a newly ingested document to an existing one via `HAS_NEWER_VERSION` relationships.

**Update Mode:**

When `update_mode=True`, the ingestion process:
1. Finds the latest version of the document by `path`
2. Deletes all existing `StructureNode` and `InfoUnit` descendants
3. Re-inserts the new structure with the same version number
4. Does not create a new version entry

**Concurrency:**

Stage 2 uses `get_graph_sync_semaphore()` (size: `graph_sync_concurrency`, default: 8) to bound concurrent dispatches to `asyncio.to_thread()` for the synchronous graph-store operations, whatever the backend. On Neo4j these use the Neo4j Python driver's synchronous API (the async driver is reserved for Stages 3 and 4); on PostgreSQL and SQLite the synchronous engine is a thread-safe pool and `store.sync_scope()` is a no-op.

---

### Stage 3: Annotation (`run_annotation`)

**Purpose:** Classify each `StructureNode` against registered extraction models using an LLM, writing annotation decisions to the graph.

**Input:** Document name (must already exist in the graph from Stage 2).

**Output:** `StageResult` with per-node annotation counts and errors. Graph updated with annotation subgraph.

**Architecture:**

The annotation module (`annotation/`) provides a two-step LLM pipeline per node:

**Step 1 — Model Decision (`decide_model`):**

The LLM receives:
- The `StructureNode`'s `title` and `role`
- All `InfoUnit` descriptions within the node
- The **catalog of available extraction models** (loaded from themes)
- **Theme descriptions** (via `THEME_DESCRIPTION` in each theme's `catalog.py`)
- Optional user-provided `context_instructions`

The LLM returns a `ModelDecision` with:
- `matched_model_class`: CamelCase name of the best-matching Pydantic model (or `NULL` for no match)
- `confidence`: qualitative confidence level
- `reasoning`: brief justification

**Step 2 — Decision Formatting (`format_decision`):**

A second LLM call validates and formats the decision, ensuring the model class name exactly matches a registered class in the model catalog.

**Annotation Subgraph:**

```
(:StructureNode) -[:HAS_MODEL_DECISION]-> (:ModelDecision)
(:ModelDecision) -[:MATCHED_MODEL]-> (:CatalogModel)
(:CatalogModel)  -[:BELONGS_TO_THEME]-> (:Theme)
(:CatalogModel)  -[:HAS_FIELD]-> (:ModelField)
(:CatalogModel)  -[:PRODUCES_ENTITY]-> (:EntityLabel)
(:CatalogModel)  -[:AGGREGATES]-> (:CatalogModel)   [list-wrapper / aggregate models]
```

**Theme System:**

Themes organize extraction models into domain-specific groups. Each theme has:
- A path (e.g., `"pharma_operations/batch_manufacturing"`)
- A `catalog.py` file listing all model classes in the theme
- A `THEME_DESCRIPTION` string used by the annotation LLM for theme selection
- Model files defining Pydantic schemas with `json_schema_extra` annotations for entity labels, field relationships, and instance keys

Built-in themes are registered in `utils/theme_registry.py`. User themes are loaded from `extra_models_paths` at configure time. The `enabled_base_themes` and `enabled_user_themes` configuration parameters act as whitelists.

A theme can also be a **theme spec**, a YAML or JSON document instead of Python code (see [Theme Specs](user-guides/theme-specs.md)). `configure(user_theme_specs=[...])` hands the specs to the registry, which validates them, builds their classes with `build_theme_from_spec` (dependencies first, cached by namespace, theme path and `spec_hash`) and registers them as user themes with `source="spec"`. A spec theme that is filtered out of `enabled_user_themes` but needed by another one is still loaded so its models resolve, and the model resolver is seeded with every class of every loaded theme. A **support theme** (`theme.role: support`) is built the same way but kept for resolution only (`get_resolution_classes`, `theme_for_class`): it is not offered (`get_theme_list_for_prompt`, `get_all_theme_paths`) and is ignored, with a warning, if it arrives in `enabled_user_themes`. A theme can also select models of its dependencies in `selectable`; the class is the dependency's own. The classes live under the logical module `_scinr_spec.<namespace>.<theme path>` and are not added to `sys.modules`. The `post` of a model holds record steps (`derive`, `clear_values`, `split_fields`, `slug_fields`) that run in a `model_validator(mode="before")` named `scinr_post_before`, before the fields are validated (`spec/post.py`).

**Catalog and Theme Graph Setup:**

Before annotation begins, `ensure_catalog_models_once()` and `ensure_theme_structure_once()` (`annotation/catalog.py`) are called. They memoize per process and run the traversal of the models and themes (`ensure_catalog_models()` / `ensure_theme_structure()`, in the same module) against the sink opened by `store.annotation.catalog_sink()` (idempotent) to:
1. Create `:CatalogModel` and `:ModelField` nodes for all registered models
2. Create `:Theme` nodes and link them to their models
3. Create `:EntityLabel` nodes for all entity labels defined in model fields

Every catalog node carries a `tenant_id`: `"__global__"` for built-in and path-loaded models, and the tenant given as `spec_tenant_id` for models built from specification themes (`user_theme_specs`). The nodes of a specification theme also record the `theme_path`, the version from `user_theme_versions`, the `spec_hash` and `active`; when a newer version of a theme drops a model, it is marked `active = false`. The same model name may exist in the global catalog and in a tenant's; a tenant that reads the catalog sees its own. An `ExtractionResult` of a specification model records the `theme_path`, `theme_version` and `spec_hash` that produced it.

These operations run once per pipeline run and are memoized to avoid redundant graph queries.

**Modes:**

- **LLM Agent Mode** (default): Uses the two-step LLM pipeline for each node.
- **Manual Mode** (`manual=True`): Assigns a fixed `model_class` to all qualifying nodes without LLM calls. Requires `model_class` parameter. Useful for bulk annotation of homogeneous document sets.

**Resume Flags:**

- `only_unannotated=True`: Skips nodes that already have a `:HAS_MODEL_DECISION` relationship, enabling partial re-runs.

**Folder Documents:**

When `document_name` refers to a folder (a document with `IS_COMPOSED_OF` children), all leaf descendants are resolved and annotated. Up to `parallel_docs` leaves are processed concurrently. Failures on individual leaves are logged but do not stop processing of other leaves.

---

### Stage 4: Entity Extraction (`run_entity_extraction`)

**Purpose:** Extract typed domain entities from annotated `StructureNode` objects using Pydantic structured output, writing entity subgraphs to the graph.

**Input:** Document name (must have annotated nodes from Stage 3).

**Output:** `StageResult` with per-node extraction counts and errors. Graph updated with entity subgraph.

**Architecture:**

The entity extraction module (`entity_extraction/`) operates per annotated `StructureNode`:

**Step 1 — Schema Composition (`schema_composer.py`):**

For each target node, the system:
1. Reads the `ModelDecision.matched_model_class` from the graph
2. Resolves the Pydantic model class via `model_resolver.py` (consults the theme registry)
3. Builds a **composite schema** — a single Pydantic model that combines the primary model and any complementary models (optional nested models declared in the primary model's fields)
4. The composite schema is used for structured output via `llm.with_structured_output()`

**Step 2 — LLM Extraction:**

The LLM receives:
- The composite Pydantic schema as structured output target
- The `StructureNode`'s `InfoUnit` descriptions (the sole content representation)
- The node's `title` and `role` for context
- Model field descriptions from the Pydantic schema
- A `<document_context>` block with the document name and its identification: the InfoUnits (`title: description`, at most 2000 characters) of the `field_group` targets that come before the first `section` / `appendix` target of the document, read from `fetch_targets()` (which returns each target's `role`). Without such a sheet it holds only the name. The system prompt of every family tells the LLM to use it only to fill the identifying fields of the document (number, version, issuer) and never to extract entities from it. The targets that make up the sheet do not receive it. With `only_unextracted=True` the sheet is read from all the document's targets, so a resumed run keeps the context. A `field_group` after the first section (an annex with its own number) does not count

The LLM returns a populated instance of the composite schema.

**Step 3 — Graph Write (`write_extraction_subgraph()` in `entity_extraction/graph_mapper.py`, which walks the instance and writes through the sink opened by `store.extraction.sink()`, `graph/neo4j/extraction.py`):**

The populated Pydantic instance is converted into a subgraph with three levels of entity representation:

**Level 1 — Entity Labeling:**
- Fields with `json_schema_extra={"entity_label": "X"}` become `MERGE`d `:LabeledEntity {label, value, normalized_value}` nodes
- Same label + same normalized value always resolves to the same node across all extractions (global deduplication)
- Connected via `[:REFERENCES]` relationships

**Level 2 — Field Relationships:**
- Fields with `json_schema_extra={"field_relationships": [{"to_field": "...", "rel_type": "..."}]}` trigger `MERGE` relationships between source and target `:LabeledEntity` nodes

**Level 3 — Instance Key Relationships:**
- Fields with `json_schema_extra={"instance_key": True}` define a composite key for `:ModelInstance` deduplication
- Fields with `json_schema_extra={"instance_relationships": [...]}` trigger `MERGE` of target `:ModelInstance` shells and typed relationships between instances
- Enables forward references across `StructureNode` boundaries

**Entity Subgraph:**

```
(:StructureNode) -[:HAS_EXTRACTION]-> (:ExtractionResult)
(:ExtractionResult) -[:USES_PRIMARY_MODEL]-> (:CatalogModel)
(:ExtractionResult) -[:USES_COMPLEMENTARY_MODEL]-> (:CatalogModel)  [0..*]
(:ExtractionResult) -[:HAS_<FIELD>]-> (:ModelInstance)              [nested models]
(:ModelInstance | :ExtractionResult) -[:REFERENCES]-> (:LabeledEntity)
(:ModelInstance) -[:REL_TYPE]-> (:ModelInstance)                    [instance_relationships]
```

**Triple (Fallback) Extraction:**

For nodes where `ModelDecision.matched_model_class` is `NULL` (no specific domain model matched), a fallback `Triple` model extracts subject-predicate-object statements:

```
(:StructureNode) -[:HAS_EXTRACTION]-> (:ExtractionResult {model_class: "Triple"})
(:ExtractionResult) -[:HAS_ENTITY {role}]-> (:Entity)
(:Entity) -[:NORMALIZED_PREDICATE {predicate_raw}]-> (:Entity)
```

Entity nodes are global singletons (MERGE by normalized value), shared across all extractions.

**JSON Repair Loop:**

When the LLM returns malformed JSON, the `utils/llm_repair.py` module attempts repair via a secondary LLM call (using `repair_llm`, which defaults to the main `llm` if not configured separately). This is transparent to the calling code.

**Resume Flags:**

- `only_unextracted=True`: Skips nodes that already have a `:HAS_EXTRACTION` relationship, enabling partial re-runs.

---

### Tabular Pipeline (`run_tabular_pipeline`)

**Purpose:** Ingest CSV and XLSX files directly into the graph, bypassing Stages 0–4 entirely.

**Input:** Directory of raw tabular files (`.csv`, `.xlsx`, `.xls`).

**Output:** `StageResult` with per-file success/failure counts. Graph updated with Document, Table, and Row nodes.

**Architecture:**

The tabular pipeline (`tabular/`) uses a **LangGraph**-based state machine (`tabular/graph.py`) with the following nodes:

1. **`load_sheets`** — Reads the file (CSV via the `csv` module with detected encoding and delimiter, XLSX via openpyxl plus its sheet XML), detects the header (a title above it is kept as preamble), extracts headers and a 5-row preview, and stores per-sheet data in the `TabularState`.

2. **`prepare_sheet`** — Selects the next pending sheet and loads it as the current sheet (headers, preview, row count).

3. **`classify_theme`** — Makes one LLM call per sheet (`ThemeClassification`) to detect the sheet's thematic domain from its name, headers, and preview. Also proposes up to two alternative themes. Falls back to `"default"` if classification fails.

4. **`decide_model`** — Makes one LLM call per sheet to decide which extraction model to use. The LLM receives the sheet headers, preview rows, and the model catalog of the classified theme only (not the full catalog). Returns an `AnnotationDecision` with the `matched_model_class`, optional complementary models, and supplementary fields. When no model matches and alternative themes are left, the **`next_theme`** node switches to the next alternative theme and `decide_model` runs again (one more call per alternative tried; the themes tried are stored as `tried_themes` on the `ModelDecision`).

5. **`map_columns`** — Makes one LLM call per sheet to map column names to model fields. The LLM receives the sheet headers, the selected model's field definitions, and returns a column-to-field mapping. If no model matched, the LLM call is skipped and all columns are mapped to `__extra__`.

6. **`write_tabular`** — Writes the `Table` and `Row` `StructureNode` subgraph to the graph (`write_tabular_subgraph()` in `tabular/graph_writer.py`, through the sink opened by `store.tabular.sink()`). Each row becomes a `:StructureNode {role: "row"}` with `InfoUnit` children for each mapped cell value.

   The rows of a sheet are written in batches. With a model, each row is **one transaction** on every backend (on Neo4j since 0.8.0): the `ExtractionResult`, its instances, entities and relationships are all written or none are, and a transient failure (for example a deadlock) rewrites the whole row. On Neo4j, before the rows of a batch, `prewrite_shared_nodes()` writes once the nodes two or more of them share (a repeated organisation or substance, with this job's provenance), so the row transactions find them up to date and do not queue on their locks; it writes only what two or more rows write, so a failed row leaves nothing of its own. Without a model (`tabular_raw`), the rows of a batch are written together: one transaction replaces their `ExtractionResults` and another links their column values. At most `tabular_row_writers` rows of a sheet are in flight, and `tabular_parallel_files` files at once. A row or sheet that cannot be written is counted in `nodes_failed` and in `StageResult.errors` (counts and exception types only, never file names or content).

**Per-File Process:**

For each tabular file:
1. Create `:Document` node and folder hierarchy in the graph (single transaction, retried as a whole: it is idempotent). It runs in a worker thread (`asyncio.to_thread`), like `schema.setup()`, so waiting for a connection never blocks the event loop of the other files
2. Run the LangGraph state machine for each sheet
3. Store raw file binary in the storage backend (if one is configured)

**NormalizationEngine:**

When `normalization_enabled` is `True` (the default — set it to `False` to disable), the `NormalizationEngine` (in `tabular/`) performs post-extraction normalization for nested model fields marked `normalization_model: True`. It batches entries (configurable via `normalization_batch_size`, default: 5) and uses a dedicated LLM (`normalization_llm`, falls back to main `llm`) to normalize values into consistent formats.

**Tabular Graph Structure:**

```
(:Document) -[:HAS_STRUCTURE]-> (:StructureNode {role: "table"})
(:StructureNode {role: "table"}) -[:HAS_CHILD]-> (:StructureNode {role: "row"})
(:StructureNode {role: "row"}) -[:HAS_INFO_UNIT]-> (:InfoUnit)
```

Each row node has a `row_index` property (0-based position within the table).

**Auto-Detection in Mixed Folders:**

When `run_pipeline()` detects tabular files in `input_raw` alongside non-tabular files, it:
1. Runs the tabular pipeline first for all tabular files
2. Proceeds with the unstructured pipeline (Stages 0–4) for non-tabular files
3. Both tracks share the same graph and versioning system

**Tabular-Only Mode:**

When `stages=["tabular"]` is specified, only the tabular pipeline runs. This stage cannot be combined with other stages in the `stages` parameter.

---

## 3. Async Architecture

All pipeline stages are `async def`. The async architecture is built around three layers of concurrency control:

### Document-Level Concurrency

`run_pipeline()` uses a per-document `asyncio.Semaphore(parallel_docs)` to bound how many documents are processed concurrently across all stages. Each document is dispatched as an independent task via `asyncio.gather()` and runs through its applicable stages sequentially.

```python
document_semaphore = asyncio.Semaphore(parallel_docs)
unit_results = await asyncio.gather(
    *[
        _process_document_unit(u, document_semaphore=document_semaphore, ...)
        for u in units
    ],
    return_exceptions=True,
)
```

### LLM-Level Concurrency

The global `get_llm_semaphore()` (size: `llm_concurrency`, default: 4) bounds all LLM calls across all stages. Every `extract_chunk()`, annotation decision, entity extraction, and tabular mapping call acquires this semaphore before invoking the LLM. This prevents exceeding provider rate limits.

### Graph-Level Concurrency (Neo4j and SQL)

Two separate semaphores control graph access:

- **`get_graph_semaphore()`** (size: `graph_concurrency`, default: 10): Bounds concurrent graph async sessions (Neo4j sessions on Neo4j) during annotation (Stage 3) and entity extraction (Stage 4).
- **`get_graph_sync_semaphore()`** (size: `graph_sync_concurrency`, default: 8): Bounds concurrent dispatches to `asyncio.to_thread()` for Stage 2 (synchronous ingestion). Must be acquired/released on the event loop, never inside the worker thread.

The same semaphores are acquired by the stage code whatever the `graph_backend`, so `graph_concurrency` and `graph_sync_concurrency` also bound the runs on PostgreSQL and SQLite. The tabular pipeline is the exception: it does not take them, and its writes are bounded by `tabular_parallel_files x tabular_row_writers` instead. On the SQL backends the connections are governed by `sql_pool_size` (the pool of each SQL engine), and SQLite additionally serializes writers (`Dialect.max_concurrent_writes`).

### Per-Document Unit Processing

`_process_document_unit()` processes a single `DocumentUnit` through all applicable stages. It:
1. Acquires the document semaphore for its entire duration
2. Runs stages sequentially within the unit
3. Implements soft-abort semantics:
   - **Stage 0/1/2 failure**: Always stops the unit (no valid artifact for subsequent stages)
   - **Stage 3/4 partial failure** (`nodes_failed > 0`): Stops the unit only when `on_partial_failure="abort"`. With `"continue"` or `"warn"` (the default), the unit advances to its next stage despite partial failures.
4. Never propagates exceptions — returns a `UnitResult` with `fatal_error` set for uncaught exceptions

### Pre-Warming

Before dispatching document units, `run_pipeline()` pre-warms shared resources:
1. Opens the graph store's synchronous scope (the sync driver on Neo4j) and sets up the schema
2. Resolves batch version for all documents
3. Ensures catalog models and theme structure exist in the graph
4. Initializes storage backends

This reduces per-document startup latency.

### Progress Events

When `run_pipeline()` receives `callbacks`, it creates a `_ProgressDispatcher` (`progress.py`) for the call; without callbacks a no-op emitter is used and nothing else is created. `run_pipeline()` itself is a thin wrapper around `_run_pipeline_impl()` that emits `pipeline_started` first and, whatever happens (a returned result, a validation error, a cancellation), exactly one `pipeline_completed` / `pipeline_failed` last.

- `_run_pipeline_impl()` emits the tabular `stage_*` events and `documents_discovered`.
- `_process_document_unit()` emits `document_started` once it holds the document semaphore, a `stage_started` → `stage_completed` | `stage_failed` pair for every stage it reaches, and `document_finished` on every return path (including the catch-all).
- Every `emit()` happens on the event loop thread (never inside `asyncio.to_thread`). It updates any `ProgressTracker` inline, under a `threading.Lock`, and `put_nowait`s the event on an unbounded `asyncio.Queue`. It never blocks.
- One consumer task delivers the events in FIFO order: `AsyncProgressCallback`s are awaited on the loop, `ProgressCallback`s run in a `ThreadPoolExecutor(max_workers=1)` dedicated to the call (not the default executor used by ingestion). Callback exceptions are logged and ignored.
- Before returning, `run_pipeline()` drains the queue (30 s timeout), so the terminal event is delivered before the caller gets the result.

See [Progress Tracking](user-guides/progress-tracking.md).

---

## 4. Configuration System

### Singleton Pattern

Configuration is managed by the `ScinrConfig` dataclass in `config.py` via a module-level singleton (`_config`). The public API is:

- **`configure(...)`** — Sets global configuration. Must be called before any pipeline function.
- **`get_config()`** — Returns the current configuration. Raises `ConfigurationError` if not configured.

### Triple Resolution

All parameters follow a three-tier resolution order:

1. **Explicit argument** passed to `configure()`
2. **Environment variable** (via `os.getenv`)
3. **Hard-coded default** value

Example:
```python
resolved_neo4j_uri = neo4j_uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
```

### Key Configuration Parameters

| Parameter | Env Var | Default | Description |
|---|---|---|---|
| `llm` | — | None | LangChain `BaseChatModel` instance. **Optional** — only required for LLM-dependent stages, not navigation. |
| `repair_llm` | — | Falls back to `llm` | Secondary LLM for JSON repair |
| `neo4j_uri` | `NEO4J_URI` | `bolt://localhost:7687` | Neo4j connection URI |
| `neo4j_user` | `NEO4J_USER` | — | Neo4j username (required when `graph_backend="neo4j"`) |
| `neo4j_password` | `NEO4J_PASSWORD` | — | Neo4j password (required when `graph_backend="neo4j"`) |
| `neo4j_database` | `NEO4J_DATABASE` | — | Neo4j database name (required when `graph_backend="neo4j"`) |
| `storage_backend` | `STORAGE_BACKEND` | `"none"` | `"none"`, `"mongodb"`, `"postgres"`, `"sqlite"` or `"custom"` |
| `freeze_backend` | `FREEZE_BACKEND` | resolved `storage_backend` | Same values as `storage_backend` |
| `graph_backend` | `GRAPH_BACKEND` | `"neo4j"` | Backend for the graph: the pipeline's write path and the read-only navigation API (`"neo4j"`, `"postgres"`, `"sqlite"`) |
| `sql_url` | `SQL_URL` | `""` | Connection URL shared by every SQL axis (required when any axis is `"postgres"` or `"sqlite"`) |
| `sql_schema` | `SQL_SCHEMA` | `"newton"` | Postgres schema that holds the tables |
| `sql_pool_size` | `SQL_POOL_SIZE` | 10 | Connection pool size of each SQL engine |
| `sql_fulltext_config` | `SQL_FULLTEXT_CONFIG` | `"simple"` | Postgres text-search configuration |
| `sqlite_files_dir` | `SQLITE_FILES_DIR` | `""` | Folder for the binaries kept by the SQLite backend (default: next to the `.db`) |
| `llm_concurrency` | `LLM_CONCURRENCY` | 4 | Max concurrent LLM calls |
| `graph_concurrency` | `GRAPH_CONCURRENCY` | 10 | Max concurrent graph async sessions (deprecated aliases `neo4j_concurrency` / `NEO4J_CONCURRENCY`, removed in 0.7.0) |
| `graph_sync_concurrency` | `GRAPH_SYNC_CONCURRENCY` | 8 | Max concurrent sync ingestion dispatches (deprecated aliases `neo4j_sync_concurrency` / `NEO4J_SYNC_CONCURRENCY`, removed in 0.7.0) |
| `tabular_row_writers` | `TABULAR_ROW_WRITERS` | 10 | Row writes in flight per sheet (tabular pipeline) |
| `tabular_parallel_files` | `TABULAR_PARALLEL_FILES` | `parallel_docs` | Tabular files written at once |
| `extraction_batch_size` | `EXTRACTION_BATCH_SIZE` | 1 | Pages per extraction chunk |
| `prompt_family` | `PROMPT_FAMILY` | `"generic"` | Prompt variant family |
| `normalization_enabled` | `NORMALIZATION_ENABLED` | `True` | Enable tabular normalization (set `False` to disable) |
| `normalization_batch_size` | `NORMALIZATION_BATCH_SIZE` | 5 | Max entries per normalization batch |

### LLM Configuration

The caller always builds the model and passes it as `configure(llm=...)`. Any LangChain `BaseChatModel` that implements `with_structured_output()` works:
- `ChatBedrockConverse` (AWS Bedrock)
- `ChatOpenAI` (OpenAI)
- `ChatAnthropic` (Anthropic/Claude)
- `ChatOllama` (Ollama)
- Any other LangChain chat model with structured output support

The usual way is `configure(llm=...)`. As a shortcut for AWS Bedrock, when `llm` is not passed and the `MODEL_ID` environment variable is set, `configure()` builds a `ChatBedrockConverse` from `MODEL_ID`, `AWS_DEFAULT_REGION` and `MAX_TOKENS` (it requires `langchain-aws`). `configure()` does not require a model; the stages that call the LLM (1, 3, 4, and tabular normalization) do.

The LLM is optional: when no `llm` is passed and `MODEL_ID` is unset, scinr runs without an LLM (for example, graph navigation alone). LLM-dependent stages raise a `ConfigurationError` at use time if none is configured.

### Prompt Family

Three prompt families are supported via `PromptFamily` enum:

| Family | Description | Best For |
|---|---|---|
| `GENERIC` | Simplified, model-agnostic prompts | All LLM families (default) |
| `CLAUDE` | XML-structured instructions, multi-step protocols, internal checklists | Claude/Sonnet models |
| `GPT_REASONING` | Markdown section headers, goal-based language, no CoT elicitation | OpenAI reasoning models (o3, o4-mini, and similar) |

Each family has dedicated prompt files in `annotation/` and `entity_extraction/` modules (e.g., `prompts_claude.py`, `prompts_gpt_reasoning.py`, `prompts_generic.py`).

### Post-Configure Reset

`configure()` resets dependent lazy singletons after setting the config:
- Theme registry
- Async Neo4j driver singleton
- MongoDB client (when used)
- SQL engines and the schema-verification cache (`reset_engines()`)
- Catalog memoization
- LLM/Neo4j semaphores (manual reset required via `reset_*_semaphore()`)

---

## 5. Module Structure

```
scinr.newton/
├── __init__.py                 # Package exports
├── config.py                   # ScinrConfig, configure(), get_config(), semaphore helpers
├── pipeline.py                 # run_pipeline() orchestrator + _process_document_unit()
├── progress.py                 # ProgressEvent, ProgressCallback / AsyncProgressCallback, ProgressTracker,
│                               #   internal event dispatcher (queue + consumer task)
├── pipeline_units.py           # DocumentUnit discovery (raw_file, extraction_json, ingestion_json, pre_ingested)
├── results.py                  # PipelineResult, StageResult, DocumentResult, DeletionResult,
│                               #   OrphanCollectionResult, FreezeResult, RestoreResult dataclasses
├── exceptions.py               # ScinrError hierarchy
│
├── annotation/                 # Stage 3: LLM classification
│   ├── agent.py                # run_annotation_agent(), run_manual_annotation()
│   ├── models.py               # AnnotationDecision, ModelDecision Pydantic models
│   ├── catalog.py              # Model introspection for the catalog (no Cypher) + ensure_*_once() memoization
│   ├── nodes.py                # process_single_annotation_node() — per-node LLM pipeline
│   ├── prompts.py              # Prompt family dispatcher
│   ├── prompts_generic.py      # GENERIC family prompts
│   ├── prompts_claude.py       # CLAUDE family prompts
│   ├── prompts_gpt_reasoning.py # GPT_REASONING family prompts
│   └── state.py                # AnnotationState dataclass
│
├── converters/                 # File format converters
│   ├── base.py                 # BaseConverter ABC, IntermediateDocument, IntermediatePage
│   ├── registry.py             # Extension-to-converter map, apply_converter_overrides()
│   ├── main.py                 # convert_one() (output_dir=None → in-memory only), convert_folder() — parallel conversion
│   ├── pdf.py                  # PdfConverter (Mistral OCR API)
│   ├── pdf_splitter.py         # Structural PDF partitioning for OCR chunking (lazy, one chunk in memory at a time)
│   ├── docx.py                 # DocxConverter (python-docx + lxml walk)
│   ├── docx_numbering.py       # automatic numbering of DOCX paragraphs
│   ├── xlsx.py                 # XlsxConverter (openpyxl + pandas)
│   ├── csv.py                  # CsvConverter (pandas)
│   ├── image.py                # ImageConverter (vision_llm, EXIF metadata)
│   ├── audio.py                # AudioConverter (transcriber, one page per segment)
│   ├── video.py                # VideoConverter (transcription + described frames)
│   ├── media_common.py         # Segments, time headers, media_concurrency semaphore
│   ├── vision.py               # prepare_image(), describe_image() with the vision_llm
│   ├── vision_prompts.py       # embedded / standalone / frame prompts
│   ├── enrichment.py           # enrich_pages() — embedded-image descriptions in place
│   └── config.py               # Converter-specific configuration
│
├── media/                      # Speech-to-text and ffmpeg for audio / video
│   ├── transcriber.py          # Transcriber ABC, TranscriptSegment
│   ├── ffmpeg.py               # probe(), extract_audio_segment(), extract_frames()
│   └── transcribers/           # OpenAICompatibleTranscriber, FasterWhisperTranscriber
│
├── entity_extraction/          # Stage 4: entity extraction
│   ├── agent.py                # run_entity_extraction_agent()
│   ├── graph_mapper.py         # write_extraction_subgraph(), write_triple_subgraph(): traversal of the extracted instance (no Cypher; writes through store.extraction.sink())
│   ├── model_resolver.py       # resolve_model_class() — theme registry lookup
│   ├── nodes.py                # process_single_extraction_target() — per-node LLM pipeline
│   ├── prompts.py              # Prompt family dispatcher
│   ├── prompts_generic.py      # GENERIC family prompts
│   ├── prompts_claude.py       # CLAUDE family prompts
│   ├── prompts_gpt_reasoning.py # GPT_REASONING family prompts
│   ├── schema_composer.py      # Composite schema construction from primary + complementary models
│   └── state.py                # EntityExtractionState dataclass
│
├── extraction/                 # Stage 1: chunking
│   ├── extraction.py           # extract_chunk() — LLM call for one chunk
│   ├── compact_extraction.py   # compact_extraction() — merge chunk results into document tree
│   └── prompts/                # Extraction-specific prompt templates
│
├── freeze/                     # Freeze backend: where document snapshots are stored
│   ├── base.py                 # FreezeRepository ABC, SnapshotRecord
│   ├── factory.py              # get_freeze_storage() — backend factory
│   ├── mongodb/
│   │   └── repository.py       # MongoDBFreezeRepository (GridFS + metadata collection)
│   └── sql/
│       └── repository.py       # SqlFreezeRepository (Postgres / SQLite)
│
├── graph/                      # Write-path interface to the graph (GraphStore)
│   ├── base.py                 # GraphStore ABC and its sub-interfaces
│   ├── types.py                # Domain types that cross the interface
│   ├── sinks.py                # Sink protocols (extraction, tabular, catalog)
│   ├── factory.py              # Chooses the implementation for graph_backend
│   ├── neo4j/                  # Neo4j implementation
│       ├── store.py            # Neo4jGraphStore, sync_scope()
│       ├── schema.py           # Neo4jSchemaOps (store.schema): setup(), ensure_indexes() — constraints and indexes
│       ├── documents.py        # Neo4jDocumentOps (store.documents): versions, document load, replacement, leaf resolution
│       ├── annotation.py       # Neo4jAnnotationOps (store.annotation): catalog, themes, annotation readers and writers
│       ├── extraction.py       # Neo4jExtractionOps (store.extraction): sink(), fetch_targets(), mark_info_units_extracted(); Neo4jExtractionSink: the statements of the subgraph writers
│       ├── tabular.py          # Neo4jTabularOps (store.tabular): sink(), delete_tabular_subgraph(); Neo4jTabularSink: the statements of the sheet writer
│       ├── deletion.py         # Neo4jDeletionOps (store.deletion): document selection, deletion_pending mark, subtree deletion in bounded transactions (shared with freeze)
│       ├── gc.py               # Neo4jGcOps (store.gc): OrphanCollector (scoped) and sweep_tenant()
│       ├── freeze.py           # Neo4jFreezeOps (store.freeze): document set, streaming ExportReader (export_snapshot retries the whole attempt), frozen/backup marks, reduction to stubs
│       ├── restore.py          # Neo4jRestoreOps (store.restore): batch writer (lanes, bounded concurrency, drain/abort), finish queries, snapshot-reference count
│       ├── _shared.py          # run_count_query(), DOCS_BY_KEY, batch sizes, delete_stale_model_decision(), delete_stale_extraction_result(), provenance_set_clause() (take the caller's runner)
│       ├── driver.py           # get_driver(), get_async_driver() — Neo4j driver factories
│       ├── retry.py            # Neo4j operation retry with exponential backoff
│       └── errors.py           # neo4j.exceptions → GraphError hierarchy
│   └── sql/                    # PostgreSQL / SQLite implementation: SqlGraphStore (store.py) and one module per sub-interface
│
├── ingest/                     # Stage 2: Neo4j ingestion, and the document lifecycle
│   ├── loader.py               # load_documents(), load_files(), load_folder(), version resolution
│   ├── nodes.py                # make_structure_node_id(), ROLE_TO_LABEL (engine-independent; the Cypher is in graph/neo4j/documents.py)
│   ├── deletion.py             # delete_document(), collect_orphans() — filter validation and orchestration (the Cypher is in graph/neo4j/deletion.py and gc.py)
│   ├── freeze.py               # freeze_document(), export_document_snapshot() — snapshot format, node identity, export validation and orchestration (the Cypher is in graph/neo4j/freeze.py)
│   ├── restore.py              # restore_document() — snapshot scan/validation and the engine-independent _Rebuilder (the Cypher and the batch writer are in graph/neo4j/restore.py)
│   └── _json_stream.py         # Streaming JSON writer for snapshots
│
├── models/                     # Core Pydantic models
│   ├── document_structure.py   # Document, StructureNode, InfoUnit, DocumentStructure, NodeRole
│   └── base.py                 # StrictModel base class
│
├── navigation/                 # Read-only graph navigation API (pluggable backend)
│   ├── base.py                 # GraphNavigator ABC (~90 async read methods)
│   ├── factory.py              # get_graph_navigator(), graph_navigator() ctx manager
│   ├── models.py               # Engine-neutral Pydantic return types
│   ├── filters.py              # where= operator objects (Eq, In, Gte, Contains, …)
│   ├── pages.py                # Source-text bridge (uses the storage abstraction)
│   ├── neo4j/                  # Neo4j (Cypher) backend
│       ├── navigator.py        # Neo4jGraphNavigator (composed from Group mixins)
│       ├── _common.py          # _Neo4jRuntime — driver lifecycle + read helpers
│       ├── _translate.py       # where= operators → Cypher predicates
│       ├── _safe.py            # identifier validation, depth resolution, read-only guard
│       └── _documents/_structure/_instances/…  # one mixin per method group
│   └── sql/                    # PostgreSQL / SQLite backend: SqlGraphNavigator (navigator.py), one mixin per method group
│
├── prompts/                    # System prompt templates
│   ├── system_prompt.py        # Prompt family dispatcher
│   ├── system_prompt_generic.py  # GENERIC system prompts
│   ├── system_prompt_claude.py   # CLAUDE system prompts
│   └── system_prompt_gpt_reasoning.py # GPT_REASONING system prompts
│
├── sql/                        # Shared runtime of the SQL backends (the only code, with graph/sql, navigation/sql, storage/sql and freeze/sql, that imports SQLAlchemy)
│   ├── dialect.py              # Dialect ABC, PostgresDialect, SqliteDialect, get_dialect()
│   ├── engine.py               # Lazy sync / async engines (get_sync_engine, get_async_engine, reset_engines)
│   ├── tables.py, names.py, keys.py, rows.py  # Table objects, naming, business-key encoding, row <-> node mapping
│   ├── errors.py, retry.py     # Driver errors → GraphError / StorageError / TenantAccessError; retries
│   ├── schema.py               # ensure_schema(): create / migrate / verify (simple vs RLS mode)
│   ├── admin.py                # setup_sql_schema(), grant_tenant_access(), revoke_tenant_access(), list_tenant_access()
│   └── migrations/             # Own runner + numbered .sql files per dialect (postgres/, postgres/rls/, sqlite/)
│
├── stages/                     # Stage orchestrators
│   ├── __init__.py             # Re-exports all public stage functions
│   ├── preprocess.py           # run_preprocess()
│   ├── extraction.py           # run_extraction()
│   ├── ingestion.py            # run_ingestion(), apply_replacement(), preflight_check_replaces()
│   ├── annotation.py           # run_annotation()
│   ├── entity_extraction.py    # run_entity_extraction()
│   └── tabular.py              # run_tabular_pipeline()
│
├── storage/                    # Storage backends
│   ├── base.py                 # RawFileRepository, PageRepository ABCs
│   ├── factory.py              # get_storage() — backend factory
│   ├── filters.py              # scope_to_mongo() — shared read scope rendered for MongoDB
│   ├── null.py                 # NullRawFileRepository, NullPageRepository (no-op)
│   ├── config.py               # Storage configuration
│   ├── models.py               # RawFileRecord, PageRecord Pydantic models
│   ├── mongodb/                # MongoDB implementation
│   │   ├── client.py           # Motor async client singleton
│   │   ├── raw_files.py        # MongoDBRawFileRepository (GridFS)
│   │   └── pages.py            # MongoDBPageRepository (collection)
│   └── sql/                    # PostgreSQL / SQLite implementation
│       ├── raw_files.py        # SqlRawFileRepository
│       ├── pages.py            # SqlPageRepository
│       └── blobs.py            # Binaries: chunks in the database (Postgres) or files next to the .db (SQLite); find_inconsistencies()
│
├── tabular/                    # Tabular pipeline (Stage 5)
│   ├── agent.py                # run_tabular_agent(), run_tabular_agent_sync()
│   ├── graph.py                # LangGraph state machine (load_sheets → decide_model → map_columns → write)
│   ├── state.py                # TabularState — LangGraph state schema
│   ├── reader.py               # CSV/XLSX file reading
│   ├── rows.py                 # Cypher-free row logic: value routing, normalization keys, composite instantiation
│   ├── graph_writer.py         # write_tabular_subgraph(): traversal of a sheet (batches, normalization passes; no Cypher; writes through store.tabular.sink())
│   ├── nodes.py                # Per-sheet tabular node processing
│   ├── prompts.py              # Prompt family dispatcher
│   ├── prompts_generic.py      # GENERIC family prompts
│   ├── prompts_claude.py       # CLAUDE family prompts
│   ├── prompts_gpt_reasoning.py # GPT_REASONING family prompts
│   ├── models.py               # Tabular-specific Pydantic models
│   └── ...
│
└── utils/                      # Utilities
    ├── theme_registry.py       # Theme discovery, model loading, get_theme_registry()
    ├── llm_factory.py          # LLM instance creation helpers
    ├── llm_retry.py            # LLM call retry with exponential backoff
    ├── llm_repair.py           # JSON repair loop via secondary LLM
    ├── graph_concurrency.py    # graph concurrency utilities (neo4j_concurrency.py: deprecated alias)
    ├── document_resolver.py    # resolve_leaf_documents() — folder → leaf resolution (query in graph/neo4j/documents.py)
    ├── logging_config.py       # Structured logging setup
    └── uid.py                  # Deterministic UID generation (make_uid, make_instance_uid)
```

---

## 6. Data Flow

### Between Stages

Data flows between stages through three mechanisms:

| Mechanism | Direction | Description |
|---|---|---|
| **In-memory objects** | Stage N → Stage N+1 | `IntermediateDocument` (0→1), `Document` (1→2), document names (2→3→4). Each object is released as soon as the next stage has consumed it. |
| **Intermediate JSON files** | Stage N → disk → Stage N+1 | `*.json` (0→1), `extract-*.json` (1→2) |
| **Graph** | Stage N → graph → Stage N+1 | `:Document`/`:StructureNode` (2→3→4), annotation subgraph (3→4) |


### Intermediate Directory Structure

When intermediate directories are used:

```
converter_output_dir/
├── doc1.json              # Stage 0 output (IntermediateDocument)
├── doc2.json
└── subfolder/
    └── doc3.json

extraction_output_dir/
├── extract-doc1.json      # Stage 1 output (Document)
├── extract-doc2.json
└── subfolder/
    └── extract-doc3.json
```

The subdirectory structure mirrors the input folder hierarchy, preserving the `folder_path` metadata.

### Stage Skipping

Stages can be skipped by providing input from a later stage:

| Skip To | Parameter | Effect |
|---|---|---|
| Stage 1 | `extraction_input_dir` | Skips Stage 0; reads JSON from disk |
| Stage 2 | `ingestion_input_dir` | Skips Stages 0 and 1; reads `extract-*.json` from disk |
| Stage 3 | `document_names` | Skips Stages 0–2; uses already-ingested documents |
| Stage 3 | `document_names_dir` | Skips Stages 0–2; reads names from `extract-*.json` files |

The `stages` parameter controls which stages execute. When `stages=["annotation", "entity_extraction"]`, only Stages 3 and 4 run, and `document_names` or `document_names_dir` must be provided.

### Independent Stage Execution

Each stage function can be called independently:

```python
# Stage 0 only
result = await run_pipeline(input_raw="files/", converter_output_dir="data/json/", stages=["preprocess"])

# Stage 1 only (from disk)
result = await run_pipeline(extraction_input_dir="data/json/", extraction_output_dir="data/extract/", stages=["extraction"])

# Stage 2 only (from disk)
result = await run_pipeline(ingestion_input_dir="data/extract/", stages=["ingestion"])

# Stage 3 only (from the graph)
result = await run_pipeline(document_names=["MyDocument.pdf"], stages=["annotation"])

# Stage 4 only (from the graph)
result = await run_pipeline(document_names=["MyDocument.pdf"], stages=["entity_extraction"])

# Tabular only
result = await run_pipeline(input_raw="files/", stages=["tabular"])
```

---

## 7. Graph Schema

This section describes the graph's labels and relationships, as the Neo4j graph holds them. The PostgreSQL and SQLite tables that hold the same graph are summarised in the [SQL Graph Backends guide](user-guides/sql-graph.md#table-summary).

### Node Labels

| Label | Description | Primary Key |
|---|---|---|
| `:Document` | Ingested document (versioned, per tenant) | `(tenant_id, path, version)` composite |
| `:StructureNode` | Structural division (section, table, row, etc.) | `id` |
| `:InfoUnit` | Semantic information unit | `uid` |
| `:ModelDecision` | Annotation decision for a node | — |
| `:CatalogModel` | Registered Pydantic extraction model | `name` |
| `:ModelField` | Field of a CatalogModel | `(name, model)` composite |
| `:EntityLabel` | Schema-level entity label singleton | `label` |
| `:Theme` | Extraction model theme | — |
| `:ExtractionResult` | Entity extraction result | `uid` |
| `:ModelInstance` | Extracted model instance (nested) | `uid` |
| `:LabeledEntity` | Globally deduplicated entity | `(label, normalized_value)` |
| `:Entity` | Triple extraction entity (fallback) | `uid` |

### Relationship Types

| Type | Source → Target | Description |
|---|---|---|
| `HAS_STRUCTURE` | Document → StructureNode | Root structural nodes |
| `HAS_CHILD` | StructureNode → StructureNode | Hierarchical nesting |
| `HAS_INFO_UNIT` | StructureNode → InfoUnit | Semantic content |
| `IS_COMPOSED_OF` | Document → Document | Folder hierarchy |
| `HAS_NEWER_VERSION` | Document → Document | Version succession |
| `HAS_MODEL_DECISION` | StructureNode → ModelDecision | Annotation result |
| `MATCHED_MODEL` | ModelDecision → CatalogModel | Selected model |
| `BELONGS_TO_THEME` | CatalogModel → Theme | Theme assignment (at the catalog-model level) |
| `HAS_FIELD` | CatalogModel → ModelField | Model schema |
| `PRODUCES_ENTITY` | CatalogModel → EntityLabel | Entity label declaration |
| `AGGREGATES` | CatalogModel → CatalogModel | List-wrapper / aggregate model containment |
| `HAS_EXTRACTION` | StructureNode → ExtractionResult | Extraction output |
| `USES_PRIMARY_MODEL` | ExtractionResult → CatalogModel | Primary model used |
| `USES_COMPLEMENTARY_MODEL` | ExtractionResult → CatalogModel | Complementary model |
| `HAS_<FIELD>` | ExtractionResult → ModelInstance | Nested model instance |
| `REFERENCES` | ModelInstance → LabeledEntity | Entity reference |
| `HAS_ENTITY` | ExtractionResult → Entity | Triple extraction entity (`role` on the edge distinguishes subject/object) |
| *(normalized predicate)* | Entity → Entity | Custom Triple relationship — any predicate the LLM produces during entity extraction. Open-ended type set. |

### Constraints and Indexes (Neo4j)

See `graph/neo4j/schema.py` for the complete DDL, and [Neo4j Graph Storage — Indexes and Constraints](user-guides/neo4j-graph.md#indexes-and-constraints) for the list:
- **Unique constraints** ensuring node identity and preventing duplicates
- **Regular indexes** for query performance: tenant, user and job filters, composite tenant indexes, and the `uid` lookups `restore_document()` relies on
- **Fulltext indexes** for semantic search on InfoUnit content

---

## 8. Storage Backends

The storage layer abstracts raw file and converted page persistence behind repository interfaces:

### Backend Types

| Backend | Description | Configuration |
|---|---|---|
| `"none"` | No persistence; null repositories | Default |
| `"mongodb"` | MongoDB with GridFS for binaries | `mongodb_uri`, `mongodb_database`, etc. |
| `"postgres"` / `"sqlite"` | SQL tables; binaries in chunks in the database (Postgres) or as files next to the `.db` (SQLite) | `sql_url`, `sql_schema`, `sqlite_files_dir`; see [8e](#8e-graph-backends-neo4j-and-sql) |
| `"custom"` | User-provided repository pair | `custom_storage=(raw_repo, page_repo)` |

### MongoDB Structure

When `storage_backend="mongodb"`:
- **GridFS bucket** (`mongodb_gridfs_bucket`, default: `"raw_binaries"`): Stores raw file binaries with metadata (filename, content_type, folder_path, tenant_id, created_by_user_id, job_id)
- **`raw_files` collection** (`mongodb_raw_files_collection`): Raw file metadata records
- **`converted_pages` collection** (`mongodb_pages_collection`): Converted page records with markdown content, the time range and transcript cues of audio / video pages
- **`page_images` collection** (`mongodb_images_collection`) and **`page_image_binaries` GridFS bucket** (`mongodb_images_gridfs_bucket`): the stored described images and video frames, one record per `(raw_file_id, page_index, image_index)`

Every record carries the stored `tenant_id` (`"__public__"` for public uploads), `created_by_user_id` and `job_id` of the upload.

### Repository Interfaces

- **`RawFileRepository`** (ABC): `store(filename, content, content_type, folder_path, *, <owner>) -> str`, `get(raw_file_id, *, <scope>) -> RawFileRecord | None`, `open(raw_file_id, *, <scope>) -> AsyncIterator[bytes] | None`, `open_with_record(raw_file_id, *, <scope>) -> tuple[RawFileRecord, AsyncIterator[bytes]] | None`, `list_raw_files(*, <scope>, folder_path=None, filename=None)` and `delete(raw_file_id, *, <scope>) -> None`; optional (not abstract) image methods: `stores_images`, `store_image()`, `store_image_file()`, `list_images()`, `open_image()` and `delete_images()`
- **`PageRepository`** (ABC): `store_page(raw_file_id, filename, folder_path, page_index, markdown, *, <owner>, start_ms=None, end_ms=None, transcript=None) -> str`, `get_pages(raw_file_id, *, <scope>) -> list[ConvertedPageRecord]`, `get_pages_by_ids(page_ids, *, <scope>) -> list[ConvertedPageRecord]`, and `delete_pages(raw_file_id, *, <scope>) -> int`

`<owner>` is `tenant_id` / `created_by_user_id` / `job_id` (writes; `None` = public). `<scope>` is the navigation scope — `tenant_id` (`None` = all tenants), `include_public`, `created_by_user_id`, `job_id` — shared through `utils/scope.py`. Ingestion verifies that a document's `raw_file_id` belongs to its tenant (`ingest/raw_file_check.py`). See [Storage Backends — Multi-tenancy](user-guides/storage-backends.md#multi-tenancy).

Null implementations (`NullRawFileRepository`, `NullPageRepository`) are used when `storage_backend="none"`.

### Freeze Backend

Document snapshots (see [8c](#8c-document-lifecycle-delete-freeze-restore)) are stored by a separate repository, `FreezeRepository` (`freeze/base.py`), obtained with `get_freeze_storage()`:

- `freeze_backend` is `"none"`, `"mongodb"`, `"postgres"`, `"sqlite"` or `"custom"`. Unset, it inherits the resolved `storage_backend`.
- With `"postgres"` or `"sqlite"`, a snapshot is a row of `frozen_snapshots` plus its bytes (chunks or a file), in the same database as the SQL storage.
- With `"mongodb"`, the snapshot file goes to the GridFS bucket `mongodb_frozen_gridfs_bucket` (default `"frozen_snapshots"`) and its metadata to `mongodb_frozen_collection` (default `"frozen_documents"`), in the same database as the storage backend.
- With `"custom"`, `custom_freeze_storage` is a `FreezeRepository`: `store_snapshot`, `read_snapshot_to_file`, `delete_snapshot`, and optionally `find_snapshots`. Every method is tenant-scoped.

---

## 8b. Graph Navigation Layer

`scinr.newton.navigation` is a **read-only** view over the produced graph,
abstracted along the same axis as storage.

```
get_graph_navigator()  ──reads──▶  cfg.graph_backend   (env GRAPH_BACKEND, default "neo4j")
      │
      ▼
GraphNavigator (ABC)   ~90 async, engine-neutral read methods; engine-neutral Pydantic return models
      │
      ▼
Neo4jGraphNavigator    one mixin per method group over a shared _Neo4jRuntime
      │                (READ transactions + with_neo4j_retry; borrows get_async_driver())
      ▼
Neo4j                  (graph_backend="postgres" / "sqlite" → SqlGraphNavigator, see 8e)
```

- **Interface** (`navigation/base.py`): documents & folder hierarchy, structure
  nodes, info units, annotation decisions, model instances, entities & triples,
  schema introspection, and generic `neighbors` / `shortest_path` / `subgraph`.
- **`where=`** filters use engine-neutral operator objects
  (`Eq`, `In`, `Gte`, `Contains`, …); the backend translates them to parameterised
  predicates. Values are matched verbatim.
- **`execute_raw` / `execute_raw_one`** — an optional, non-portable escape hatch:
  a Cypher string on Neo4j (read-only enforced by a write-keyword guard + READ
  transaction), or read-only SQL on Postgres / SQLite (enforced by the engine),
  with a `dialect=` fail-fast guard. The base ABC raises
  `UnsupportedOperationError`.
- **Source text** (`navigation/pages.py`) bridges to the storage abstraction to
  return verbatim converted pages.

See the [Graph Navigation user guide](user-guides/graph-navigation.md) and the
[Navigation API reference](api/navigation.md).

---

## 8d. Graph Layer (GraphStore)

The pipeline never talks to Neo4j directly. Every write to the graph, and the
internal reads that go with it, goes through `GraphStore`
(`scinr.newton.graph`), obtained with `get_graph_store()`. `Neo4jGraphStore`
runs exactly the Cypher the pipeline always ran; `SqlGraphStore` is the Postgres / SQLite
implementation ([8e](#8e-graph-backends-neo4j-and-sql)). Read-only exploration is a separate
layer ([8b](#8b-graph-navigation-layer)).

```
get_graph_store()  ──reads──▶  cfg.graph_backend   (env GRAPH_BACKEND, default "neo4j")
      │
      ▼
GraphStore (ABC)        facade: one sub-interface per group + sync_scope() / close() / aclose()
      │
      ├── schema        SchemaOps        constraints and indexes
      ├── documents     DocumentOps      versions, document load, replacement, leaf resolution
      ├── annotation    AnnotationOps    catalog_sink(), annotation readers and writers
      ├── extraction    ExtractionOps    sink(), extraction targets
      ├── tabular       TabularOps       sink(), delete_tabular_subgraph()
      ├── deletion      DeletionOps      selection, deletion_pending mark, cascade, document delete
      ├── gc            GcOps            orphan collector, sweep_tenant(), run_pass()
      ├── freeze        FreezeOps        document set, export_snapshot(), marks, reduction to stubs
      └── restore       RestoreOps       batch_writer(), finishing queries
      │
      ▼
Neo4jGraphStore        graph/neo4j/: one module per sub-interface (Neo4j*Ops)
      │                retries (retry.py) inside, errors translated at the boundary (errors.py)
      ▼
Neo4j
```

- **Rules.** No engine object (driver, session, transaction, query text) crosses
  the interface; each method owns its sessions and transactions; retries live
  inside the implementation; semaphores stay with the caller. Each method keeps
  the sync or async flavor it had.
- **Synchronous scope.** `store.sync_scope()` shares one synchronous driver among
  the calls made inside the block, including the worker threads started with
  `asyncio.to_thread`; outside a scope each call opens and closes its own
  connection. `run_pipeline`, `run_ingestion`, `run_tabular_pipeline`,
  `delete_document`, `collect_orphans`, `freeze_document` and `restore_document`
  open one. The asynchronous driver is a process-wide singleton (`configure()`
  discards it).
- **Sinks.** Where the pipeline walks a Pydantic model or a table to write it
  (catalog and themes, entity extraction, tabular sheets), the traversal is domain
  code (`annotation/catalog.py`, `entity_extraction/graph_mapper.py`,
  `tabular/graph_writer.py`) with no Cypher; it calls a *sink* with one method
  per statement. The store hands the sink out as an async context manager
  (`store.annotation.catalog_sink()`, `store.extraction.sink()`,
  `store.tabular.sink()`). A new backend implements the sink, not the traversal.
- **Errors.** Engine failures leave as the `GraphError` hierarchy (see
  [Error Handling](#10-error-handling)), translated outside the retry, with the
  engine's message and the original exception in `__cause__`.
- **Boundaries.** Outside `graph/neo4j/` and `navigation/neo4j/` nothing imports
  `neo4j`, catches `neo4j.exceptions` or contains Cypher text;
  `tests/unit/test_graph_boundaries.py` enforces it. The same holds for the SQL
  drivers outside the `sql/` packages (`tests/unit/test_sql_boundaries.py`).
- **Contract.** `tests/contract/` runs the same tests against every registered
  backend using only `GraphStore`.

See the [Graph Store API reference](api/graph-store.md).

---

## 8e. Graph Backends (Neo4j and SQL)

`graph_backend` picks the engine behind **two** interfaces that always travel together, plus the repositories of the storage layer. The pipeline only ever talks to the interfaces.

| Interface | Role | Neo4j | PostgreSQL / SQLite |
|---|---|---|---|
| `GraphStore` (`graph/base.py`) | Write path and the pipeline's internal reads ([8d](#8d-graph-layer-graphstore)) | `Neo4jGraphStore` (`graph/neo4j/`) | `SqlGraphStore` (`graph/sql/`) |
| `GraphNavigator` (`navigation/base.py`) | Read-only public API, ~90 methods ([8b](#8b-graph-navigation-layer)) | `Neo4jGraphNavigator` (`navigation/neo4j/`) | `SqlGraphNavigator` (`navigation/sql/`) |
| `RawFileRepository`, `PageRepository` (`storage/base.py`) | Raw files, pages, images ([8](#8-storage-backends)) | MongoDB (`storage/mongodb/`) | `SqlRawFileRepository`, `SqlPageRepository` (`storage/sql/`) |
| `FreezeRepository` (`freeze/base.py`) | Snapshots ([8c](#8c-document-lifecycle-delete-freeze-restore)) | MongoDB (`freeze/mongodb/`) | `SqlFreezeRepository` (`freeze/sql/`) |

The three configuration axes are independent — `graph_backend` (`neo4j`, `postgres`, `sqlite`), `storage_backend` and `freeze_backend` (`none`, `mongodb`, `postgres`, `sqlite`, `custom`) — except that every SQL axis shares **one** `sql_url`, so they must name the same engine. The factories (`graph/factory.py`, `navigation/factory.py`, `storage/factory.py`, `freeze/factory.py`) import the implementation inside the branch of their backend, so `import scinr.newton` works without Neo4j or the SQL drivers installed. A missing extra is reported differently per factory: `get_graph_store()` raises an error that names the `pip install` to run (`GraphConnectionError` for Neo4j, `ConfigurationError` for the SQL backends); the navigation, storage and freeze factories import the SQL implementation without that guard, so a missing SQL driver there surfaces as the raw `ImportError`.

```
GraphStore / GraphNavigator / RawFileRepository / PageRepository / FreezeRepository
      │
      ├── Neo4j*       Cypher, one driver per flavor
      └── Sql*         one implementation for both engines, written with SQLAlchemy Core
              │
              └── Dialect (sql/dialect.py)
                    ├── PostgresDialect   JSONB, ARRAY, tsvector, Row-Level Security
                    └── SqliteDialect     JSON1, FTS5, WAL, one writer
```

**One SQL implementation, one `Dialect`.** `SqlGraphStore`, `SqlGraphNavigator` and the SQL repositories are written once. Everything that differs between engines lives in `Dialect` (`sql/dialect.py`): driver URLs, per-connection setup (the SQLite PRAGMAs and the `regexp` function), `INSERT ... ON CONFLICT`, JSON and list columns, case-insensitive containment, regular expressions, text ordering, full-text search, the read-only transaction behind `execute_raw`, error classification, the migration lock and the number of concurrent write transactions. Asking the engine's name outside `sql/dialect.py` is a design error: add a method to the dialect.

**Rules of the SQL layer.**

- SQLAlchemy Core only, no ORM. Queries are built from the table objects of `sql/tables.py` (including the recursive CTEs that replace Cypher's variable-length paths); `sa.text()` is confined to the migrations, `execute_raw` and column defaults. Values are always parameters; the only interpolated names are validated identifiers (`Dialect.validate_identifier`).
- Each method keeps the transaction boundary of its Neo4j counterpart, and the batch sizes (`DELETE_BATCH_ROWS`, `DOCUMENTS_PER_QUERY`, the GC bounds) are shared engine-neutral constants in `graph/types.py`.
- One table per node type, one `edges` table (plus `catalog_edges`), typed columns plus a JSON `props`. Keys are computed in Python, so the same document has the same keys on every engine. See the [SQL Graph Backends](user-guides/sql-graph.md#table-summary) guide.
- Engine errors leave as the same `GraphError` / `StorageError` hierarchy as Neo4j (`sql/errors.py`); a Row-Level Security rejection becomes `TenantAccessError`.
- Retries (`sql/retry.py`) live inside the implementation. SQLite serializes writers (WAL, `busy_timeout`, `BEGIN IMMEDIATE`) and treats `SQLITE_BUSY` as transient; PostgreSQL treats deadlocks, serialization failures, lock timeouts and PgBouncer's `query_wait_timeout` as transient. `with_sql_retry*` accept an optional `max_elapsed` budget, which the tabular writers set to 300 s (`TABULAR_RETRY_BUDGET`), and they also retry a `TransientGraphError`.
- Only `sql/`, `graph/sql/`, `navigation/sql/`, `storage/sql/` and `freeze/sql/` import `sqlalchemy` or a driver, and the drivers are imported lazily (`sql/engine.py`).

**Schema management** (`sql/schema.py`, `sql/migrations/`). Migrations are numbered `.sql` files per dialect (`migrations/postgres/`, `migrations/sqlite/`), applied by an own runner (no Alembic) and recorded in the `newton_schema` table; the Row-Level Security files are a second track (`migrations/postgres/rls/`). `ensure_schema()` runs once per process and target and detects the mode from the schema itself: no schema, newton creates it; schema present and not RLS, newton migrates it if it is behind; schema in RLS mode, newton only verifies the version. The administrator API (`sql/admin.py`) is `setup_sql_schema`, `grant_tenant_access`, `revoke_tenant_access` and `list_tenant_access`.

**Equivalence with Neo4j.** The Neo4j implementation is the specification. `tests/contract/` runs the `GraphStore` contract on every backend; `tests/equivalence/` runs the same scenarios on Neo4j + MongoDB and on each SQL engine and compares the written graph and the results of every navigation call, with the accepted differences in `KNOWN_DIFFERENCES`; `tests/storage_contract/` does the same for the repositories; `tests/sql_rls/` checks that a restricted Postgres role cannot read or write other tenants.

### Adding a SQL engine

A new SQL engine (for example DuckDB) is a new dialect, not a new implementation: the stores, the navigator and the repositories are shared. This is what it takes:

1. **Implement the `Dialect` ABC** (`sql/dialect.py`) in a new subclass: set `name`, `json_type` and `list_type`, and implement every abstract method — URLs for the sync and async drivers, `engine_kwargs`, `on_connect` / `on_begin`, `schema_translate_map`, `insert` (with `on_conflict_do_update`), the list and JSON helpers (`append_unique`, `json_set_keys`, `json_remove_keys`, `json_get`, `json_text`, `json_kind`, `json_number`, `json_bool`, `list_contains`, `list_overlaps`), `instance_key_index_sql`, the text helpers (`contains_ci`, `regex_match`, `text_cmp`, `order_text`), the full-text trio (`fulltext_match`, `fulltext_score`, `fulltext_units`), `read_only` and `single_statement` (the guarantees behind `execute_raw`: a read-only transaction, and a text the driver can only send as one statement), `in_transaction` (client-side check that the statement did not end the transaction), `use_schema`, `classify_error` (transient, unique violation, access denied, connection, authentication, resource), `migration_lock` and `verbatim`. Override `max_concurrent_writes` if the engine has a single writer. Set `raw_refused_keywords` (the first keywords `execute_raw` refuses: transaction and session statements the read-only guarantee does not stop) and, if comments nest, `nested_comments`. Set the class attribute `recursive_branches` (`ClassVar[bool]`) for how the recursive walks of the navigator are built: `True` (SQLite) emits one recursive `SELECT` per edge table and direction, combined with `UNION`, so each branch can search an index; `False` (Postgres) emits a single recursive branch over `UNION ALL`, because Postgres forbids referencing the CTE more than once in the recursive term.
2. **Register it in `get_dialect()`** by URL scheme. In `config.py`, the URL scheme goes in `_SQL_URL_SCHEMES` (scheme to backend name) and the backend name in `_SQL_BACKENDS`, `_GRAPH_BACKENDS` and `_STORAGE_BACKENDS` (and in the factories' lists), plus its extra in `pyproject.toml`.
3. **Write its migrations** in `sql/migrations/<name>/`: `NNNN_description.sql` files numbered from `0001`, with statements separated by a line containing only `-- statement`, reproducing the tables of the other dialects (`{schema}` and `{fulltext_config}` are substituted by the runner). Decide how binaries are stored: the storage tables (`storage_tables()` in `sql/tables.py`) either have `*_chunks` tables (Postgres) or keep a file path (SQLite).
4. **Add it to the test registries:** the `BACKENDS` dict of `tests/contract/conftest.py` (the `GraphStore` contract) and of `tests/storage_contract/conftest.py`, and the `sql_engine` fixture of `tests/equivalence/conftest.py` (with a neutral dump in `tests/sql/_dump.py`). Every contract test then runs on the new engine.
5. **Run the suites and record the differences.** Anything the engine cannot reproduce goes to `KNOWN_DIFFERENCES` in `tests/equivalence/test_read_equivalence.py` and to the [Known differences](user-guides/sql-graph.md#known-differences-from-neo4j) section of the user guide — only with the owner's agreement.

---

## 8c. Document Lifecycle: Delete, Freeze, Restore

Five public `async` functions act on documents that are already in the graph. They are not pipeline stages: each opens and closes its own graph connection (a `store.sync_scope()`), and none of them calls an LLM.

| Function | Module | What it does |
|---|---|---|
| `delete_document()` | `ingest/deletion.py` | Removes the `:Document` node(s), their whole subtree and their stored raw files and pages. Irreversible. |
| `freeze_document()` | `ingest/freeze.py` | Exports the subtree to a snapshot in the freeze backend and reduces the document to a stub (`frozen=true`). `delete_after_export=False` only stores the snapshot (a backup). |
| `restore_document()` | `ingest/restore.py` | Rebuilds the subtree from its snapshot: a frozen stub, or a document that no longer exists. |
| `export_document_snapshot()` | `ingest/freeze.py` | The same snapshot as a `dict`, a file or a stored snapshot, without touching the graph. |
| `collect_orphans()` | `ingest/deletion.py` | Maintenance: deletes every orphaned `:Entity` / `:ModelInstance` / `:LabeledEntity` of one tenant. |

**One selector.** All of them take a mandatory keyword-only `tenant_id` (`None` / `"__public__"` = public documents). Delete, freeze, restore and export then take exactly one of `path` (with an optional `version`) or `job_id`, plus an optional `created_by_user_id` filter, and cascade downwards through `IS_COMPOSED_OF*`.

**Bounded transactions.** Neo4j caps the memory of all running transactions (`dbms.memory.transaction.total.max`, a fixed size on Aura), so none of these operations runs in one transaction:

- Delete and freeze share the cascade in `graph/neo4j/deletion.py`: documents are processed 50 at a time and each delete commits every 1,000 nodes (`CALL { ... } IN TRANSACTIONS`).
- The restore writes idempotent batches (`batch_size` rows, `concurrency` transactions in flight). The engine-independent `_Rebuilder` decides what goes in each batch and in which order; the `RestoreWriter` of `store.restore.batch_writer()` runs them (`lane` and `concurrency` are hints a backend may ignore; `drain()` waits for everything submitted and raises the first error).
- The export reads through an `ExportReader` that streams (`store.freeze.export_snapshot()` retries the whole attempt, output file included) and writes to the snapshot as it reads.
- The price is atomicity, so each operation can be called again to finish. The `:Document` carries a mark while the work is in progress: `deletion_pending`, or `frozen_cleanup_pending` on a stub.

**Snapshot first.** A freeze stores the complete snapshot before it deletes anything, and marks the stubs with its id. Whatever happens afterwards, the document can be restored.

**Garbage collection** (`graph/neo4j/gc.py`, `store.gc`). An `:Entity` / `:ModelInstance` is an orphan when no `:ExtractionResult` reaches it within 7 hops; a `:LabeledEntity`, when nothing points at it.

- Delete and freeze collect only what they can have orphaned: the nodes the deleted `:ExtractionResult` nodes pointed at, then what each deleted orphan pointed at (`store.gc.collector()`, an `OrphanCollector` that keeps opaque handles — element ids in Neo4j — the pipeline never inspects). The cost follows the operation, not the tenant.
- `collect_orphans()` checks every such node of a tenant (`store.gc.sweep_tenant()`). The same sweep runs when a call finishes an interrupted delete or freeze, and when a restore finds extraction results written onto a frozen document.
- Everything is scoped to one tenant.

**Snapshot format.** A streaming JSON document with one entry per document. Nodes are identified by business key (`(tenant_id, path, version)`, `id`, `uid`), never by element id, so a snapshot can be restored into a graph where the nodes no longer exist. It is written with `ingest/_json_stream.py` and read with `ijson`, never loaded whole.

See the [Document Deletion](user-guides/document-deletion.md) and [Document Freezing](user-guides/document-freezing.md) guides.

---

## 9. Prompt System

The prompt system supports three families, each with dedicated prompt files per stage:

### Prompt Resolution

1. `get_prompt_family()` returns the configured `PromptFamily` enum value
2. Each stage's `prompts.py` dispatcher selects the appropriate prompt file based on the family
3. System prompts are resolved from `prompts/system_prompt_*.py`
4. Stage-specific prompts are resolved from their respective module's `prompts_*.py` files

### Prompt File Convention

```
<stage_module>/
├── prompts.py              # Dispatcher: selects file based on PromptFamily
├── prompts_generic.py      # GENERIC prompts (default, model-agnostic)
├── prompts_claude.py       # CLAUDE prompts (XML-structured, extended reasoning)
└── prompts_gpt_reasoning.py # GPT_REASONING prompts (Markdown, goal-based)
```

### Bedrock Prompt Caching

When using `ChatBedrockConverse` with `prompt_caching_enabled=True`, the `make_system_message()` function appends a `cachePoint` block to the system message, reducing token costs by ~90% on repeated calls with the same prompt. It is not available for all bedrock models. It is available for Claude Model, where we recommend using it to reduce costs.

---

## 10. Error Handling

### Exception Hierarchy

All exceptions inherit from `ScinrError`:

```
ScinrError (base)
├── ConfigurationError      # Misconfiguration (missing LLM, invalid storage backend, etc.)
│   ├── GraphConfigurationError  # Graph backend not configured (raised by the Neo4j driver and the SQL engine)
│   └── SchemaVersionError       # RLS schema at the wrong version (also a GraphConnectionError)
├── PreconditionError       # Pipeline called out of order
├── ExtractionError         # LLM extraction failed after retries
├── IngestionError          # Ingesting a document failed (not a graph-engine error)
├── ModelError              # Pydantic model resolution failure
├── StorageError            # Storage backend (MongoDB, PostgreSQL, SQLite) unavailable/misconfigured
│                           #   (ImageStorageError; ScopeError and TenantAccessError also derive from it)
├── FreezeError             # A document cannot be frozen, restored or snapshotted
├── ConversionError         # File converter failure
├── NavigationError         # Graph navigation input/misuse (UnsupportedOperationError, ScopeError)
└── GraphError              # Anything from the graph engine (GraphConnectionError, GraphAuthenticationError,
                            #   SchemaVersionError, TransientGraphError, GraphResourceError,
                            #   GraphConstraintError, DocumentVersionConflict, GraphQueryError,
                            #   TenantAccessError)
```

`ScopeError` (`NavigationError` and `StorageError`), `TenantAccessError` (`GraphError` and `StorageError`) and `SchemaVersionError` (`GraphConnectionError` and `ConfigurationError`) have two parents. See [Exceptions](api/exceptions.md).

### Retry Mechanisms

- **LLM Retry** (`utils/llm_retry.py`): Exponential backoff retry for LLM calls
- **Neo4j Retry** (`graph/neo4j/retry.py`): Exponential backoff retry for Neo4j operations, on transient errors (deadlocks, a full transaction memory pool), an expired session and whatever the driver declares retryable (a leader change in a cluster), and on a `TransientGraphError` already translated by a store method (no other translated error: an unreachable server, an authentication error or a `GraphResourceError` is not retried). `with_neo4j_retry` accepts an optional `max_elapsed` budget; a tabular row (one transaction) is repeated whole within 300 s (`TABULAR_RETRY_BUDGET`)
- **JSON Repair** (`utils/llm_repair.py`): Secondary LLM call to repair malformed JSON output
- **Bedrock Retry** (`utils/bedrock_retry.py`): Bedrock-specific retry with service-aware backoff

### Partial Failure Handling

The `on_partial_failure` parameter controls pipeline behavior when a stage reports failures:

| Value | Behavior |
|---|---|
| `"abort"` | Stops the failing document's remaining stages |
| `"continue"` | Document advances to next stage silently |
| `"warn"` (default) | Document advances with a per-document warning logged |

Note: `on_partial_failure` only affects annotation (Stage 3) and entity extraction (Stage 4) partial failures. Stage 0/1/2 failures always stop the document (no valid artifact to continue with).

---

## 11. Result Types

### Result Hierarchy

```
PipelineResult
├── success: bool
├── total_duration_seconds: float
├── stages_executed: list[str]
├── preprocess: StageResult | None
├── extraction: StageResult | None
├── ingestion: StageResult | None
├── annotation: StageResult | None
├── entity_extraction: StageResult | None
├── tabular: StageResult | None
└── documents_with_omissions: list[DocumentResult]   (property)

StageResult
├── stage: str
├── success: bool
├── documents: list[DocumentResult]
├── total_processed: int
├── total_failed: int
├── duration_seconds: float
└── errors: list[str]

DocumentResult
├── document_name: str
├── nodes_processed: int
├── nodes_failed: int
├── errors: list[str]
├── missing_page_ranges: list[tuple[int, int]] | None   (preprocess, best_effort)
├── missing_segments: list[tuple[int, int]] | None      (preprocess, best_effort)
├── missing_images: list[tuple[int, int]] | None        (preprocess, best_effort)
└── losses: dict[str, int] | None                       (preprocess: DOCX counters; tabular: reader, mapping, normalization, rows)

DeletionResult
├── path: str | None
├── version: int | None
├── job_id, tenant_id, created_by_user_id   (the selector, as passed)
├── found: bool
├── versions_deleted: list[int]
├── documents_deleted: int
├── structure_nodes_deleted: int
├── info_units_deleted: int
├── model_decisions_deleted: int
├── proposed_models_deleted: int
├── proposed_fields_deleted: int
├── extraction_results_deleted: int
├── gc_entity_model_instance_deleted: int
├── gc_entity_model_instance_passes: int
├── gc_labeled_entity_deleted: int
├── gc_labeled_entity_passes: int
├── raw_files_deleted: int
├── converted_pages_deleted: int
└── page_images_deleted: int

OrphanCollectionResult                       (collect_orphans)
├── tenant_id: str | None
└── gc_entity_model_instance_deleted / _passes, gc_labeled_entity_deleted / _passes

FreezeResult                                 (freeze_document)
├── path, version, job_id, tenant_id, created_by_user_id   (the selector, as passed)
├── found: bool
├── mode: "freeze" | "backup"
├── frozen_blob_id: str | None
├── versions_frozen: list[int]
├── documents_frozen: int
├── structure_nodes_deleted / _kept, info_units_deleted
├── model_decisions_deleted / _kept, proposed_models_deleted, proposed_fields_deleted
├── extraction_results_deleted / _kept
└── gc_entity_model_instance_deleted / _passes, gc_labeled_entity_deleted / _passes

RestoreResult                                (restore_document)
├── path, version, job_id, tenant_id, created_by_user_id   (the selector, as passed)
├── found: bool
├── versions_restored: list[int]
├── documents_restored: int
├── documents_recreated: int
├── frozen_blob_ids: list[str]
├── snapshots_deleted: int
├── nodes_created: int
├── nodes_reused: int
├── relationships_created: int
└── gc_entity_model_instance_deleted / _passes, gc_labeled_entity_deleted / _passes
```

### Result Semantics

- **Stages 0–2**: `nodes_processed` = 1 for success, 0 for failure (per document)
- **Stages 3–4**: `nodes_processed` = number of StructureNodes processed (per document)
- **Tabular**: `nodes_processed` = 1 for success, 0 for failure (per file)

All result dataclasses are defined in `results.py` and provide structured, type-safe access to pipeline outcomes.

`PipelineResult` is the final, authoritative outcome of a run. The live state while it runs comes from the progress events (see [Progress Events](#progress-events)): `pipeline_completed.success` equals `PipelineResult.success`, and each `document_finished` summarizes the per-stage `DocumentResult`s of that document.
