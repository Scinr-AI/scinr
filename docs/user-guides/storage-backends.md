# Storage Backends

`scinr.newton` provides an optional persistent storage layer that runs alongside the graph pipeline. Storage backends archive raw source files and their converted pages, giving you a durable record of every document that passes through the pipeline.

The graph (Neo4j by default, or PostgreSQL / SQLite) remains the primary output store. Storage is supplementary — it exists for raw file archival, audit trails, and compliance requirements. You can run the full pipeline with the graph alone and never touch storage.

Five backends are available:

- **`none`** (default) — no persistent storage; all data stays in-memory during pipeline execution.
- **`mongodb`** — MongoDB with GridFS for raw files and a document collection for converted pages.
- **`postgres`** — PostgreSQL: metadata and pages in tables, raw files in chunks inside the database.
- **`sqlite`** — SQLite: metadata and pages in tables, raw files as files in a folder next to the `.db`.
- **`custom`** — user-defined repositories implementing the `RawFileRepository` and `PageRepository` interfaces.

---

## Backend Comparison

| Feature | `none` | `mongodb` | `postgres` | `sqlite` | `custom` |
|---|---|---|---|---|---|
| Raw file storage | No | Yes (GridFS) | Yes (chunks in `raw_file_chunks`) | Yes (files next to the `.db`) | User-defined |
| Page content | No | Yes (document collection) | Yes (`pages` table) | Yes (`pages` table) | User-defined |
| Document metadata | No | Yes (raw_files collection) | Yes (`raw_files` table) | Yes (`raw_files` table) | User-defined |
| Dependencies | None | `motor`, `pymongo` | `scinr[postgres]` | `scinr[sqlite]` | User-defined |
| Use case | Dev/testing, graph-only workflows | Production with audit trail | Production on an existing Postgres; one database for graph and storage | Local tools, single-machine setups, tests | Custom infrastructure needs |

---

## Architecture

The storage layer is composed of two abstract repository interfaces:

```
RawFileRepository             PageRepository
┌────────────────────┐       ┌──────────────────┐
│ .store()           │       │ .store_page()    │
│ .store_file()      │       │   → page_id      │
│   → raw_file_id    │       │ .get_pages()     │
│ .get()   → record  │       │   → list[pages]  │
│ .open()  → stream  │       │ .get_pages_by_ids│
│ .open_with_record()│       │   → list[pages]  │
│ .list_raw_files()  │       │ .delete_pages()  │
│ .delete()          │       │   → int          │
│ (binary files)     │       │ (markdown pages) │
└────────────────────┘       └──────────────────┘
```

- **`RawFileRepository`** — stores the original binary file and returns a `raw_file_id`; `get()` / `open()` read its metadata / binary (`open_with_record()` both, with one lookup), `list_raw_files()` is the inventory, `delete()` removes it.
- **`PageRepository`** — stores converted page content (Markdown) linked to a `raw_file_id`; `get_pages()` reads every page of a file, `get_pages_by_ids()` only the given pages (a structure node's `source_page_ids`), and `delete_pages()` removes a file's pages.

Every record carries its owner (`tenant_id`, `created_by_user_id`, `job_id`) and every read / delete takes the same scope filters as the graph navigation — see [Multi-tenancy](#multi-tenancy).

The pipeline calls `get_storage()` to obtain the configured pair of repositories. All downstream code interacts with the abstract interfaces, keeping the pipeline backend-agnostic.

---

## The "none" Backend (Default)

When `storage_backend="none"` (the default), scinr uses no-op repository implementations that silently discard all writes. This is the recommended setting for development, testing, or when the graph alone is sufficient.

### Configuration

```python
from langchain_ollama import ChatOllama
from scinr.newton import configure

# Explicit — same as omitting storage_backend entirely
configure(
    llm=ChatOllama(model="llama3"),
    storage_backend="none",
)

# storage_backend also resolves from STORAGE_BACKEND in the environment.
# Pass llm= too if this run will execute any LLM stage.
```

### Behavior

- Raw files are **not** archived to any persistent store.
- Converted pages are **not** persisted.
- All data lives in-memory during pipeline execution.
- Intermediate JSON files are written to disk only if you set `converter_output_dir` or `extraction_output_dir` on `run_pipeline()`.
- No additional dependencies are required.

### When to Use

- **Development and testing** — fastest setup, no infrastructure needed.
- **Graph-only workflows** — when the graph is the sole source of truth.
- **CI/CD pipelines** — avoids requiring a storage database in test environments.
- **Quick prototyping** — focus on extraction models without storage concerns.

### Complete Example

```python
import asyncio
from langchain_ollama import ChatOllama
from scinr.newton import configure, run_pipeline

async def main():
    configure(
        llm=ChatOllama(model="llama3"),
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="your_password",
        neo4j_database="neo4j",
        storage_backend="none",  # explicit, but this is the default
    )

    result = await run_pipeline(input_raw="./raw_docs")

    print(f"Pipeline: {'success' if result.success else 'failed'}")
    if result.preprocess:
        print(f"  Converted: {result.preprocess.total_processed} files")

asyncio.run(main())
```

---

## MongoDB Backend

The MongoDB backend stores raw files in GridFS (for arbitrary file sizes) and converted pages in a standard document collection. It provides full durability, queryability, and audit capability.

### Installation

```bash
pip install "scinr[mongodb]"
```

This installs `motor` (async MongoDB driver) and `pymongo` (sync driver, used for connection validation).

### Configuration

```python
from langchain_ollama import ChatOllama
from scinr.newton import configure

configure(
    llm=ChatOllama(model="llama3"),
    storage_backend="mongodb",
    mongodb_uri="mongodb://localhost:27017",
    mongodb_database="scinr",
    mongodb_raw_files_collection="raw_files",
    mongodb_pages_collection="converted_pages",
    mongodb_gridfs_bucket="raw_binaries",
    mongodb_images_collection="page_images",          # described images and frames
    mongodb_images_gridfs_bucket="page_image_binaries",
)
```

Or via environment variables:

```bash
# .env
STORAGE_BACKEND=mongodb
MONGODB_URI=mongodb://user:pass@mongo.internal:27017
MONGODB_DATABASE=scinr_production
MONGODB_RAW_FILES_COLLECTION=raw_files
MONGODB_PAGES_COLLECTION=converted_pages
MONGODB_GRIDFS_BUCKET=raw_binaries
MONGODB_IMAGES_COLLECTION=page_images
MONGODB_IMAGES_GRIDFS_BUCKET=page_image_binaries
```

### Collections

MongoDB creates three storage areas automatically on first use:

#### `raw_files` — Raw File Metadata

Lightweight metadata documents for each ingested file. The binary content itself lives in GridFS.

```json
{
  "_id": "ObjectId('67a3b2c1d4e5f6a7b8c9d0e1')",
  "filename": "clinical_trial_report.pdf",
  "folder_path": "ModuleA/Section3",
  "content_type": "application/pdf",
  "size_bytes": 2458624,
  "checksum_sha256": "a1b2c3d4e5f6789012345678abcdef01234567890abcdef012345678901234567",
  "stored_at": "2025-01-15T10:30:00Z",
  "gridfs_id": "ObjectId('67a3b2c1d4e5f6a7b8c9d0e2')",
  "tenant_id": "acme",
  "created_by_user_id": "user-42",
  "job_id": "job-2025-01-15-001"
}
```

| Field | Type | Description |
|---|---|---|
| `_id` | ObjectId | Unique identifier. Used as `raw_file_id` by pages. |
| `filename` | String | Original filename including extension. |
| `folder_path` | String or null | Relative path from the ingestion root, or `null` for root-level files. |
| `content_type` | String | MIME type of the original file (e.g., `application/pdf`). |
| `size_bytes` | Integer | Size of the binary content in bytes. |
| `checksum_sha256` | String | SHA-256 hex digest of the original binary content. Used for deduplication and integrity verification. |
| `stored_at` | DateTime | UTC timestamp when the record was persisted. |
| `gridfs_id` | ObjectId | Reference to the file stored in GridFS. |
| `tenant_id` | String | Owning tenant, **stored** form: the tenant, or `"__public__"` for a public upload — never `null`. Absent only on records written before multi-tenancy. |
| `created_by_user_id` | String or null | Provenance: user who uploaded the file. |
| `job_id` | String or null | Provenance: job the upload belongs to. |

#### `converted_pages` — Converted Page Content

One document per converted page, linked to its parent raw file.

```json
{
  "_id": "ObjectId('67a3b2c1d4e5f6a7b8c9d0e3')",
  "raw_file_id": "67a3b2c1d4e5f6a7b8c9d0e1",
  "filename": "clinical_trial_report.pdf",
  "folder_path": "ModuleA/Section3",
  "page_index": 0,
  "markdown": "# 3. Clinical Trial Results\n\nThe primary endpoint was...",
  "converted_at": "2025-01-15T10:30:05Z",
  "tenant_id": "acme",
  "created_by_user_id": "user-42",
  "job_id": "job-2025-01-15-001",
  "start_ms": null,
  "end_ms": null,
  "transcript": null
}
```

| Field | Type | Description |
|---|---|---|
| `_id` | ObjectId | Unique identifier for the page record. |
| `raw_file_id` | String | Reference to the parent `raw_files._id`. |
| `filename` | String | Name of the source file with its extension (`clinical_trial_report.pdf`). Pages stored before 0.5.0 hold the name without extension. |
| `folder_path` | String or null | Relative path from the ingestion root, or `null`. |
| `page_index` | Integer | Zero-based page index. Matches the converter's page ordering. |
| `markdown` | String | Full Markdown text of the page as produced by the converter. |
| `converted_at` | DateTime | UTC timestamp when the page was persisted. |
| `tenant_id`, `created_by_user_id`, `job_id` | String | Same values as the parent `raw_files` record. |
| `start_ms`, `end_ms` | Integer or null | Time range `[start_ms, end_ms)` of the page in the source medium: one page per audio / video segment. `null` for documents without a time axis; absent on pages stored before 0.5.0 (read as `null`). See [Multimodal Ingestion](multimodal-ingestion.md#playing-a-segment). |
| `transcript` | Array or null | Transcribed sentences of an audio / video page, as `{start_ms, end_ms, text}` with times absolute in the source medium. Not part of `markdown`. `null` for documents without a time axis and for pages stored before this field existed. |

#### `raw_binaries` — GridFS Bucket

GridFS automatically creates two internal collections:

- `raw_binaries.files` — file metadata (filename, length, chunk size, upload date, GridFS metadata).
- `raw_binaries.chunks` — binary data chunks (255 kB each by default).

GridFS handles files of arbitrary size, removing the 16 MB BSON document limit. The `gridfs_id` in `raw_files` points to the corresponding GridFS file document. The GridFS `metadata` holds `content_type`, `folder_path`, `tenant_id`, `created_by_user_id` and `job_id`, so the owner is also visible from the bucket alone.

#### `page_images` — Stored Images and Frames

One document per described image stored at Stage 0: an embedded image of a DOCX, PPTX or PDF page (`kind: "embedded"`, its original bytes) or a described video frame (`kind: "frame"`, the JPEG that was described). See [Multimodal Ingestion](multimodal-ingestion.md#retrieving-images-and-frames) for what is and is not stored. The bytes live in the `page_image_binaries` GridFS bucket, never in `raw_binaries`.

```json
{
  "_id": "ObjectId('67a3b2c1d4e5f6a7b8c9d0f1')",
  "raw_file_id": "67a3b2c1d4e5f6a7b8c9d0e1",
  "page_index": 3,
  "image_index": 0,
  "kind": "embedded",
  "content_type": "image/png",
  "size_bytes": 48211,
  "checksum_sha256": "9f2c...",
  "width": 1200,
  "height": 800,
  "time_ms": null,
  "description": "Bar chart of quarterly sales in 2025 ...",
  "filename": "report.docx",
  "folder_path": "ModuleA",
  "stored_at": "2025-01-15T10:30:04Z",
  "gridfs_id": "ObjectId('67a3b2c1d4e5f6a7b8c9d0f2')",
  "tenant_id": "acme",
  "created_by_user_id": "user-42",
  "job_id": "job-2025-01-15-001"
}
```

| Field | Type | Description |
|---|---|---|
| `raw_file_id` | String | The upload the image belongs to (`raw_files._id`). |
| `page_index` | Integer | Page of the image (the segment, for a video frame). |
| `image_index` | Integer | The `index` of its `<image index="N">` block in that page's markdown. |
| `kind` | String | `"embedded"` or `"frame"`. |
| `content_type`, `size_bytes`, `checksum_sha256` | | Of the stored bytes. |
| `width`, `height` | Integer or null | Pixel size, when known. |
| `time_ms` | Integer or null | Frames only: instant of the frame in the video. |
| `description` | String | The description written in the page markdown. |
| `filename`, `folder_path` | | Of the source document. |
| `gridfs_id` | ObjectId | The binary in `page_image_binaries`. |
| `tenant_id`, `created_by_user_id`, `job_id` | String | Same values as the parent `raw_files` record. |

`page_image_binaries` is a GridFS bucket like `raw_binaries`; its `metadata` holds `raw_file_id`, `page_index`, `image_index`, `kind` and the owner.

### Indexes

The library creates these indexes by itself: the first `get_storage()` call of the process (for each MongoDB URI / database / collections) pings the server and then creates them with `createIndex`, which is a no-op when an index already exists. There is nothing to call at application startup. Every index is prefixed by `tenant_id`, so a tenant-scoped read is an index seek:

```python
# converted_pages: primary lookup by (tenant, raw_file_id) + page ordering
db.converted_pages.create_index(
    [("tenant_id", 1), ("raw_file_id", 1), ("page_index", 1)],
    name="pages_by_tenant_raw_file_and_index",
)

# converted_pages: secondary lookup by filename + folder within a tenant
db.converted_pages.create_index(
    [("tenant_id", 1), ("filename", 1), ("folder_path", 1)],
    name="pages_by_tenant_filename_folder",
)

# raw_files: integrity / duplicate checks by SHA-256 within a tenant
db.raw_files.create_index(
    [("tenant_id", 1), ("checksum_sha256", 1)],
    name="raw_files_by_tenant_checksum",
)

# raw_files: inventory / audit by provenance (list_raw_files)
db.raw_files.create_index([("tenant_id", 1), ("created_by_user_id", 1)], name="raw_files_by_tenant_user")
db.raw_files.create_index([("tenant_id", 1), ("job_id", 1)], name="raw_files_by_tenant_job")

# page_images: identity of an image inside its upload. Unique: a duplicate is a bug
# and surfaces as a write error (the document fails), never as a silent overwrite.
db.page_images.create_index(
    [("tenant_id", 1), ("raw_file_id", 1), ("page_index", 1), ("image_index", 1)],
    name="page_images_by_tenant_raw_file_page_image",
    unique=True,
)
```

The pre-multitenancy indexes `pages_by_raw_file_and_index`, `pages_by_filename_folder` and `raw_files_by_checksum` are dropped if present.

Reads by `_id` (`get`, `open`, `open_with_record`, `get_pages_by_ids`, the `raw_file_id` ownership check) use the default `_id` index. GridFS creates its own indexes on `raw_binaries.chunks` on the first upload.

#### When the database user cannot create indexes

Index creation needs the `createIndex` privilege (and `dropIndex` for the obsolete ones). If it fails, scinr logs a **warning** and keeps working — storage reads and writes are not blocked, but reads may scan whole collections until the indexes exist. Two options:

- Have operations create the indexes above out of band (same keys and names), and set `mongodb_ensure_indexes=False` (env `MONGODB_ENSURE_INDEXES=false`) so scinr does not try.
- Grant the privilege to the application user.

`scinr.newton.storage.mongodb.client.ensure_indexes()` (async, Motor) and `ensure_indexes_sync(cfg)` (pymongo) create the same indexes on demand, e.g. from a migration script. To verify that the queries really use them, see [Verifying index usage](neo4j-graph.md#verifying-index-usage).

### MongoDB Queries

#### List All Stored Documents

```javascript
db.raw_files.find().pretty();                        // every tenant
db.raw_files.find({ tenant_id: "acme" }).pretty();   // one tenant
db.raw_files.find({ tenant_id: { $exists: false } }) // legacy records (no tenant)
```

#### Get All Pages for a Document

```javascript
// Find the raw_file_id first
db.raw_files.findOne({ tenant_id: "acme", filename: "clinical_trial_report.pdf" });

// Then get all pages, ordered by page index
db.converted_pages
  .find({ tenant_id: "acme", raw_file_id: "67a3b2c1d4e5f6a7b8c9d0e1" })
  .sort({ page_index: 1 });

// Or only the pages of one structure node (its source_page_ids)
db.converted_pages
  .find({ tenant_id: "acme", _id: { $in: [ObjectId("..."), ObjectId("...")] } })
  .sort({ page_index: 1 });
```

#### Get Pages by Filename

```javascript
db.converted_pages
  .find({ filename: "clinical_trial_report.pdf" })
  .sort({ page_index: 1 });
```

#### File Size Statistics by Format

```javascript
db.raw_files.aggregate([
  {
    $group: {
      _id: "$content_type",
      count: { $sum: 1 },
      total_size: { $sum: "$size_bytes" },
      avg_size: { $avg: "$size_bytes" }
    }
  },
  { $sort: { total_size: -1 } }
]);
```

#### Find Duplicate Files by Checksum

```javascript
db.raw_files.aggregate([
  { $group: { _id: { tenant: "$tenant_id", checksum: "$checksum_sha256" }, count: { $sum: 1 }, filenames: { $push: "$filename" } } },
  { $match: { count: { $gt: 1 } } }
]);
```

#### Storage Usage Over Time

```javascript
db.raw_files.aggregate([
  {
    $group: {
      _id: {
        year: { $year: "$stored_at" },
        month: { $month: "$stored_at" }
      },
      count: { $sum: 1 },
      total_bytes: { $sum: "$size_bytes" }
    }
  },
  { $sort: { "_id.year": 1, "_id.month": 1 } }
]);
```

#### Retrieve Raw File from GridFS

From Python, prefer the repository (it applies the tenant scope) or `nav.get_document_original()` — see [Multi-tenancy](#multi-tenancy). The raw `mongosh` equivalent:

```javascript
// Using the gridfs_id from a raw_files document
var gridfsId = ObjectId("67a3b2c1d4e5f6a7b8c9d0e2");
var bucket = new GridFSBucket(db, { bucketName: "raw_binaries" });
var stream = bucket.openDownloadStream(gridfsId);
stream.on("data", function(chunk) { /* process chunk */ });
```

### Connection Validation

When `storage_backend="mongodb"`, the factory validates the MongoDB connection with a synchronous ping (5-second timeout) the first time `get_storage()` is called in the process, and again after every `configure()`. Later calls skip the ping — `get_storage()` runs on every source-text read. If the server is unreachable, a `StorageError` is raised immediately:

```python
from langchain_ollama import ChatOllama
from scinr.newton import configure, run_pipeline
from scinr.newton.exceptions import StorageError

try:
    configure(
        llm=ChatOllama(model="llama3"),
        storage_backend="mongodb",
        mongodb_uri="mongodb://wrong-host:27017",
    )
    await run_pipeline(input_raw="./raw_docs")
except StorageError as e:
    print(f"Storage unavailable: {e}")
```

### Complete Example

```python
import asyncio
from langchain_ollama import ChatOllama
from scinr.newton import configure, run_pipeline

async def main():
    configure(
        llm=ChatOllama(model="llama3"),
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="your_password",
        neo4j_database="neo4j",
        storage_backend="mongodb",
        mongodb_uri="mongodb://user:pass@mongo.internal:27017",
        mongodb_database="scinr_production",
    )

    result = await run_pipeline(
        input_raw="./raw_docs",
        converter_output_dir="./data/converted/",
    )

    print(f"Pipeline: {'success' if result.success else 'failed'}")
    print(f"Raw files and pages stored in MongoDB.")

asyncio.run(main())
```

---

## PostgreSQL and SQLite Backends

The two SQL backends are one implementation (`scinr.newton.storage.sql`) with two dialects. They store the same things as the MongoDB backend — raw files, converted pages, described images and video frames — and also the snapshots of the [freeze backend](#freeze-backend-document-snapshots). Together with `graph_backend="postgres"` / `"sqlite"` they let you run the whole pipeline without Neo4j or MongoDB; see [SQL Graph Backends](sql-graph.md).

All the SQL axes (`graph_backend`, `storage_backend`, `freeze_backend`) share one `sql_url`, so they must use the same engine: you cannot keep the graph in Postgres and the storage in SQLite. You can still mix a SQL engine with MongoDB (graph in SQL and storage in MongoDB, or the other way round).

### Installation

```bash
pip install "scinr[postgres]"   # SQLAlchemy + psycopg 3
pip install "scinr[sqlite]"     # SQLAlchemy + aiosqlite
```

### Configuration

```python
from scinr.newton import configure

# PostgreSQL 14+ (no extension required)
configure(
    storage_backend="postgres",
    sql_url="postgresql://newton:secret@db.internal:5432/scinr",
    sql_schema="newton",        # Postgres schema that holds the tables (default)
)

# SQLite
configure(
    storage_backend="sqlite",
    sql_url="sqlite:////var/lib/scinr/newton.db",
)
```

Or via environment variables:

```bash
# .env
STORAGE_BACKEND=sqlite
SQL_URL=sqlite:////var/lib/scinr/newton.db
SQLITE_FILES_DIR=/var/lib/scinr/files   # optional
```

`sql_url` is required as soon as one axis is `"postgres"` or `"sqlite"`, and its scheme (`postgresql://`, `postgres://` or `sqlite:///`) must match the engine of the axes. A driver suffix (`postgresql+psycopg://`) is accepted and ignored. The URL is redacted in logs and in `repr(config)`. `freeze_backend` inherits the resolved `storage_backend` as usual, so `storage_backend="sqlite"` also stores the snapshots in SQLite.

The first `get_storage()` call of the process creates the tables (or migrates them, or only verifies them in Postgres [RLS mode](sql-graph.md#row-level-security-postgres-only)). See [SQL Graph Backends — Version upgrades](sql-graph.md#version-upgrades).

### Tables

| Table | What it holds |
|---|---|
| `raw_files` | One row per raw file: `id`, `tenant_id`, `created_by_user_id`, `job_id`, `filename`, `folder_path`, `content_type`, `size_bytes`, `checksum_sha256`, `stored_at` |
| `raw_file_chunks` | **Postgres only.** The binary of each raw file, split in 1 MiB chunks (`file_id`, `n`, `data`) |
| `pages` | The converted pages (`raw_file_id`, `page_index`, `markdown`, …), unique per `(raw_file_id, page_index)` |
| `page_images`, `page_image_chunks` | The stored described images and video frames; `page_image_chunks` is Postgres only |
| `frozen_snapshots`, `frozen_snapshot_chunks` | The [freeze](#freeze-backend-document-snapshots) snapshots; `frozen_snapshot_chunks` is Postgres only |

Ids are text generated by newton (24 hexadecimal characters), not MongoDB `ObjectId`s. The graph stores `raw_file_id` and `frozen_blob_id` as opaque text, so the axes stay combinable. Every row carries the stored `tenant_id` (`"__public__"` for public uploads) and the repositories apply the same [scope](#multi-tenancy) as the other backends.

### Where the bytes live

- **Postgres: chunks in the database.** The binary is split in chunks of 1 MiB and written to the `*_chunks` table of its kind **in the same transaction** as its row: a failure leaves neither the row nor chunks, and deleting the row deletes its chunks. At most one chunk is held in memory while reading or writing. Because the chunk tables carry `tenant_id`, they fall under Row-Level Security like every other table.
- **SQLite: files next to the `.db`.** There are no chunk tables. The binary is a file under `<database path without extension>.files/` (so `/var/lib/scinr/newton.db` uses `/var/lib/scinr/newton.files/`), in `raw_files/`, `page_images/` and `snapshots/` sub-folders, named after the id (`raw_files/ab/cd/abcd….bin`). Set `sqlite_files_dir` (`SQLITE_FILES_DIR`) to put them elsewhere. An in-memory SQLite database (`sqlite:///:memory:`) has no folder next to it: `sqlite_files_dir` is then required. The row stores the relative path of its file, and paths are always built from the validated id, never from the file name.

A backup of a SQLite deployment is the `.db` file **and** the files folder.

### Consistency of the SQLite files: `find_inconsistencies()`

The file is written first (to a `.tmp` file, flushed and renamed) and the row after it; a delete removes the row first and the file after. A crash between the two steps leaves a file without a row or a row without a file. newton never repairs this on its own. After a crash, run:

```python
import asyncio
from scinr.newton import configure
from scinr.newton.storage.sql.blobs import find_inconsistencies

configure(storage_backend="sqlite", sql_url="sqlite:////var/lib/scinr/newton.db")

report = asyncio.run(find_inconsistencies())
print(report.clean)                 # True when nothing is out of sync
print(report.files_without_row)     # paths (relative to the files folder), temporary files included
print(report.rows_without_file)     # [(kind, id), ...] with kind in "raw_file", "page_image", "snapshot"
```

It only reports; deleting what it lists is up to you. With Postgres the result is always clean, because the bytes live in the transaction of their row.

---

## Multi-tenancy

The storage layer follows the same tenant model as the graph: the tenant is part of every record, "public" is stored as `"__public__"` (never `null`), and reads take the same filters as the navigation API.

### What is stored

Every `raw_files` record, its GridFS `metadata`, every `converted_pages` record and every `page_images` record (and its GridFS `metadata`) carry the **stored** `tenant_id` plus `created_by_user_id` and `job_id` of the upload (scalars — a raw file belongs to exactly one upload). On write, `tenant_id=None` and `tenant_id="__public__"` both mean public; `""` raises `ValueError`.

The owner comes from the conversion call: `run_pipeline(tenant_id=..., created_by_user_id=..., job_id=...)`, `run_preprocess(...)`, `convert_one` / `convert_folder` / `convert_single_file(...)` and `run_tabular_pipeline(...)`. It is also stamped on the intermediate JSON (`IntermediateDocument.tenant_id`, …), so a later extraction / ingestion of that JSON keeps the tenant unless the run overrides it.

### Reading and deleting: the scope

Every read and delete method takes the four keyword-only filters of the navigation API (`scinr.newton.utils.scope`), with identical semantics and errors:

| `tenant_id` | `include_public` | Records returned |
|---|---|---|
| `None` (default) | any | **all tenants**, legacy records without tenant included |
| `"__public__"` | any | public only |
| `"acme"` | `False` | `acme` only |
| `"acme"` | `True` | `acme` + public |
| `""` | — | `ScopeError` |

`created_by_user_id` / `job_id` take one value or a list (`IN`); `None` = no filter, an empty list raises `ScopeError` (a subclass of both `StorageError` and `NavigationError`). A record outside the scope behaves exactly like a missing one: `get()` / `open()` / `open_with_record()` return `None`, `get_pages()` / `get_pages_by_ids()` return `[]`, `delete()` / `delete_pages()` delete nothing.

The library does **not** impose a restriction — the default is "all tenants", which suits administrative tools. A multi-tenant API layer should **always** pass its tenant:

```python
from scinr.newton.storage.factory import get_storage

raw_repo, page_repo = get_storage()

record = await raw_repo.get(raw_file_id, tenant_id="acme", include_public=True)
stream = await raw_repo.open(raw_file_id, tenant_id="acme")          # None if not acme's
if stream is not None:
    async for chunk in stream:                                       # constant memory
        response.write(chunk)

inventory = await raw_repo.list_raw_files(tenant_id="acme", job_id=["job-1", "job-2"])
pages = await page_repo.get_pages(raw_file_id, tenant_id="acme")
```

From the graph side, the navigator methods resolve the node or document through the navigator (use `nav.scoped(tenant_id=...)`) and then read storage filtered by that node's / document's own tenant — see [Graph Navigation](graph-navigation.md):

- `get_structure_nodes_source_pages()` / `get_info_unit_source_text()` read only the nodes' `source_page_ids` with `get_pages_by_ids()` (one call per stored tenant of the nodes) — the documents and their other pages are never loaded.
- `get_document_source_text()` reads every page of the document with `get_pages()`.
- `get_document_original(document)` reads the record and the binary with `open_with_record()`.
- With `include_images=True`, the three page functions also call `list_images()`, once per `(tenant, raw_file_id)`, in the node's / document's tenant; `get_document_images(document)` does the same without reading pages.
- `get_page_image(image_id)` calls `open_image()` with the call's **full scope**: there is no graph node to resolve from an image id.

### Ingestion checks the owner of `raw_file_id`

A `:Document` links to its upload through `raw_file_id`, which comes from an editable JSON. Before a document with a non-empty `raw_file_id` is written to the graph (`run_pipeline`, `run_ingestion`, `ingest_one`, `ingest_one_from_path`), the stored raw file must exist **and** belong to the document's effective tenant; otherwise the document fails with `IngestionError` and nothing is written. Only the tenant must match — the upload's `created_by_user_id` / `job_id` may differ from the ingestion run's. A tenant never "claims" a public file. With `storage_backend="none"` a non-empty `raw_file_id` cannot be verified and is rejected: configure the storage backend the file was converted with, or clear `raw_file_id` in the JSON.

`delete_document()` deletes each `raw_file_id` scoped to the tenant of the graph node that carries it, so a forged id never deletes another tenant's original.

### Records written before multi-tenancy

There is no backfill. Records without `tenant_id` are only visible with `tenant_id=None` (no tenant filter), like legacy nodes in the navigation; any tenant filter excludes them. A legacy `:Document` (no `tenant_id`) reads its pages unfiltered.

---

## Custom Backend

The `custom` backend lets you provide your own storage implementation. You implement two abstract base classes — `RawFileRepository` and `PageRepository` — and pass them as a tuple to `configure()`.

### Repository Interfaces

```python
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence

# The owner on writes, and the scope on reads / deletes (abbreviated below):
#   OWNER = *, tenant_id: str | None = None, created_by_user_id: str | None = None,
#              job_id: str | None = None
#   SCOPE = *, tenant_id: str | None = None, include_public: bool = False,
#              created_by_user_id: str | Sequence[str] | None = None,
#              job_id: str | Sequence[str] | None = None

class RawFileRepository(ABC):
    @abstractmethod
    async def store(self, filename, content: bytes, content_type, folder_path, OWNER) -> str:
        """Store a raw binary file with its owner and return its ID."""

    async def store_file(self, path: Path, filename, content_type, folder_path, OWNER) -> str:
        """Optional. Store the file at `path`. Default: read it fully and call `store()`."""

    @abstractmethod
    async def get(self, raw_file_id, SCOPE) -> RawFileRecord | None:
        """Metadata, or None if missing / outside the scope."""

    @abstractmethod
    async def open(self, raw_file_id, SCOPE) -> AsyncIterator[bytes] | None:
        """Stream of the binary, or None if missing / outside the scope."""

    @abstractmethod
    async def open_with_record(self, raw_file_id, SCOPE) -> tuple[RawFileRecord, AsyncIterator[bytes]] | None:
        """(metadata, stream) from a single lookup, or None if missing / outside the scope."""

    @abstractmethod
    async def list_raw_files(self, SCOPE, folder_path=None, filename=None) -> list[RawFileRecord]:
        """Inventory inside the scope, ordered by stored_at."""

    @abstractmethod
    async def delete(self, raw_file_id, SCOPE) -> None:
        """Delete binary + metadata if inside the scope. Idempotent (no error if missing)."""

    # --- Optional: stored images (described embedded images and video frames) ---
    @property
    def stores_images(self) -> bool:
        """Optional. True if the backend stores images. Default: False (none are stored)."""

    async def store_image(self, raw_file_id, page_index, image_index, content: bytes, *,
                          kind, content_type, description, filename, folder_path,
                          width=None, height=None, time_ms=None, OWNER) -> str:
        """Optional. Store one image and return its image_id. Default: NotImplementedError."""

    async def store_image_file(self, path: Path, raw_file_id, page_index, image_index, *,
                               ...same keywords...) -> str:
        """Optional. Store the image at `path`. Default: read it and call `store_image()`."""

    async def list_images(self, raw_file_id, *, page_indexes=None, kind=None,
                          SCOPE) -> list[PageImageRecord]:
        """Optional. Images inside the scope, ordered by (page_index, image_index). Default: []."""

    async def open_image(self, image_id, SCOPE) -> tuple[PageImageRecord, AsyncIterator[bytes]] | None:
        """Optional. (record, stream), or None if missing / outside the scope. Default: None."""

    async def delete_images(self, raw_file_id, SCOPE) -> int:
        """Optional. Delete the images inside the scope; return how many. Default: 0."""

class PageRepository(ABC):
    @abstractmethod
    async def store_page(self, raw_file_id, filename, folder_path, page_index, markdown, OWNER,
                         *, start_ms=None, end_ms=None, transcript=None) -> str:
        """Store a converted page with its owner (and time range + transcript cues,
        for audio / video)."""

    @abstractmethod
    async def get_pages(self, raw_file_id, SCOPE) -> list[ConvertedPageRecord]:
        """Pages of a raw file inside the scope, ordered by page_index."""

    @abstractmethod
    async def get_pages_by_ids(self, page_ids, SCOPE) -> list[ConvertedPageRecord]:
        """The given pages inside the scope, ordered by page_index; unknown ids are skipped."""

    @abstractmethod
    async def delete_pages(self, raw_file_id, SCOPE) -> int:
        """Delete the pages inside the scope; return how many were removed (0 if none)."""
```

> **Breaking (multi-tenancy):** `get`, `open`, `open_with_record`, `list_raw_files` and `get_pages_by_ids` are new `@abstractmethod`s, and every method takes the owner (writes) or the scope (reads / deletes) keyword-only arguments. A custom backend written before must add them, or it cannot be instantiated / will fail with `TypeError` on the new keyword arguments.

> Validate and resolve the scope with `scinr.newton.utils.scope.make_scope(tenant_id, include_public, created_by_user_id, job_id)` — it raises the same `ScopeError` as the built-in backends — and store the owner's tenant as `scinr.newton.utils.tenancy.tenant_key(tenant_id)`. For MongoDB-like filters, `scinr.newton.storage.filters.mongo_scope_filter(...)` renders the scope directly. A record outside the scope must behave exactly like a missing one (never reveal it exists). `open()` must locate the binary from the already-filtered record, never from an id supplied by the caller.

> **Image storage is optional.** The image methods are not abstract: a backend that does not override them keeps working, `stores_images` is `False`, no images are stored, and the ingestion logs one warning per process. To store images, return `True` from `stores_images` and implement the six methods with the same scope rules as the raw files; `open_image()` must locate the binary from the already-filtered record. `store_image_file()` defaults to reading the whole file: override it to stream video frames from disk. A failed `store_image()` / `store_image_file()` fails the document (whatever `media_error_strategy`), after `delete_images(raw_file_id)` removes what was already stored. `delete_document()` calls `delete_images()` before `delete_pages()`.

> `store_file` is **optional** (not abstract). The pipeline calls `store_file(path=...)`, whose default implementation reads the whole file and delegates to `store()`, so a backend that only implements `store()` keeps working. Override `store_file` if your backend can upload from a file handle (S3 multipart, Azure Blob, etc.): the built-in `mongodb` backend does this to stream files to GridFS without loading them into memory, which matters for large PDFs. With `storage_backend="none"` the file is never opened.

### Implementing a Custom Backend

Here is a complete example using S3 for raw files and DynamoDB for pages:

```python
import hashlib
from datetime import UTC, datetime

from scinr.newton.storage.base import PageRepository, RawFileRepository
from scinr.newton.storage.models import ConvertedPageRecord
from scinr.newton.utils.tenancy import tenant_key


class S3RawFileRepository(RawFileRepository):
    """Stores raw files in Amazon S3."""

    def __init__(self, bucket: str, region: str = "us-east-1"):
        self.bucket = bucket
        self.region = region
        # Initialize boto3 client
        from boto3 import client
        self.s3 = client("s3", region_name=region)

    async def store(
        self,
        filename: str,
        content: bytes,
        content_type: str,
        folder_path: str | None,
        *,
        tenant_id: str | None = None,
        created_by_user_id: str | None = None,
        job_id: str | None = None,
    ) -> str:
        tenant = tenant_key(tenant_id)  # "__public__" for public uploads
        # Build the S3 key under the tenant's prefix
        rel = f"{folder_path}/{filename}" if folder_path else filename
        key = f"{tenant}/{rel}"

        # Compute checksum for metadata
        checksum = hashlib.sha256(content).hexdigest()

        # Upload to S3
        self.s3.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=content,
            ContentType=content_type,
            Metadata={
                "checksum_sha256": checksum,
                "stored_at": datetime.now(UTC).isoformat(),
                "tenant_id": tenant,
                "created_by_user_id": created_by_user_id or "",
                "job_id": job_id or "",
            },
        )

        # Return an identifier (S3 key as string)
        return key


class DynamoDBPageRepository(PageRepository):
    """Stores converted pages in Amazon DynamoDB."""

    def __init__(self, table_name: str, region: str = "us-east-1"):
        self.table_name = table_name
        self.region = region
        from boto3 import client
        self.dynamodb = client("dynamodb", region_name=region)

    async def store_page(
        self,
        raw_file_id: str,
        filename: str,
        folder_path: str | None,
        page_index: int,
        markdown: str,
        *,
        tenant_id: str | None = None,
        created_by_user_id: str | None = None,
        job_id: str | None = None,
        start_ms: int | None = None,  # audio / video segments (0.5.0)
        end_ms: int | None = None,
    ) -> str:
        import uuid
        page_id = str(uuid.uuid4())

        self.dynamodb.put_item(
            TableName=self.table_name,
            Item={
                "page_id": {"S": page_id},
                "raw_file_id": {"S": raw_file_id},
                "filename": {"S": filename},
                "folder_path": {"S": folder_path or ""},
                "page_index": {"N": str(page_index)},
                "markdown": {"S": markdown},
                "converted_at": {"S": datetime.now(UTC).isoformat()},
                "tenant_id": {"S": tenant_key(tenant_id)},
            },
        )

        return page_id

    async def get_pages(
        self, raw_file_id: str, *, tenant_id=None, include_public=False,
        created_by_user_id=None, job_id=None,
    ) -> list[ConvertedPageRecord]:
        from boto3.dynamodb.types import TypeDeserializer
        from scinr.newton.utils.scope import make_scope

        scope = make_scope(tenant_id, include_public, created_by_user_id, job_id)
        deserializer = TypeDeserializer()

        response = self.dynamodb.query(
            TableName=self.table_name,
            KeyConditionExpression="raw_file_id = :rfid",
            ExpressionAttributeValues={":rfid": {"S": raw_file_id}},
            ScanIndexForward=True,
        )

        pages = []
        for item in response.get("Items", []):
            item_tenant = deserializer.deserialize(item["tenant_id"])
            if scope.tenants is not None and item_tenant not in scope.tenants:
                continue  # outside the scope: behave as if it did not exist
            # (user / job filters omitted for brevity — apply scope.user_ids / scope.job_ids)
            pages.append(ConvertedPageRecord(
                id=deserializer.deserialize(item["page_id"]),
                raw_file_id=deserializer.deserialize(item["raw_file_id"]),
                filename=deserializer.deserialize(item["filename"]),
                folder_path=deserializer.deserialize(item["folder_path"]) or None,
                page_index=int(deserializer.deserialize(item["page_index"])),
                markdown=deserializer.deserialize(item["markdown"]),
                converted_at=datetime.fromisoformat(
                    deserializer.deserialize(item["converted_at"])
                ),
                tenant_id=item_tenant,
            ))

        return pages
```

### Registering the Custom Backend

```python
from langchain_ollama import ChatOllama
from scinr.newton import configure

# Instantiate your custom repositories
raw_repo = S3RawFileRepository(bucket="scinr-raw-files", region="us-east-1")
page_repo = DynamoDBPageRepository(table_name="scinr-pages", region="us-east-1")

# Register them as a tuple
configure(
    llm=ChatOllama(model="llama3"),
    storage_backend="custom",
    custom_storage=(raw_repo, page_repo),
)
```

### Key Points

- **`custom_storage` expects a tuple of instances**, not a class and kwargs. The tuple is `(RawFileRepository, PageRepository)`.
- Both repositories must be **async** — all methods use `async def`.
- Implement **every** abstract method: `store` + `get` + `open` + `open_with_record` + `list_raw_files` + `delete` (raw files) and `store_page` + `get_pages` + `get_pages_by_ids` + `delete_pages` (pages). The S3/DynamoDB sketch above omits several of them for brevity — a real implementation must add them, all honouring the scope filters.
- Store the owner on every record and filter every read / delete by the scope (see [Multi-tenancy](#multi-tenancy)).
- The `store()` and `store_page()` methods return a string identifier. The pipeline uses these IDs to link pages to their parent raw file.
- **Audio and video need `start_ms` / `end_ms` / `transcript` in `store_page()`** (keyword-only; `int | None`, and `list[dict] | None` of `{start_ms, end_ms, text}`), stored and returned on `ConvertedPageRecord` (`transcript` as `list[TranscriptCue]`). The converter passes them only when a page has them, so a repository written against the pre-0.5.0 signature keeps working for every other format; ingesting an audio or video with it fails with a `TypeError` on `store_page()`.
- The image methods of `RawFileRepository` are optional (see above); the in-memory example below omits them, so it stores no images.
- `get_pages()` and `get_pages_by_ids()` return `ConvertedPageRecord` Pydantic models ordered by `page_index` ascending. `get_pages_by_ids()` must fetch only the requested pages (it backs the source text of a single structure node) and skip ids that do not exist, lie outside the scope or are invalid for the backend.
- If `storage_backend="custom"` but `custom_storage` is not provided, the pipeline raises a `ConfigurationError` at `get_storage()` time.

### Minimal Custom Backend (In-Memory)

For testing or lightweight scenarios, an in-memory implementation is straightforward. It shows the whole contract, owner and scope included:

```python
import hashlib
import uuid
from datetime import UTC, datetime

from scinr.newton.storage.base import PageRepository, RawFileRepository
from scinr.newton.storage.models import ConvertedPageRecord, RawFileRecord
from scinr.newton.utils.scope import make_scope
from scinr.newton.utils.tenancy import tenant_key


def _in_scope(rec, scope) -> bool:
    return (
        (scope.tenants is None or rec.tenant_id in scope.tenants)
        and (scope.user_ids is None or rec.created_by_user_id in scope.user_ids)
        and (scope.job_ids is None or rec.job_id in scope.job_ids)
    )


class InMemoryRawFileRepository(RawFileRepository):
    def __init__(self):
        self._files: dict[str, tuple[RawFileRecord, bytes]] = {}

    async def store(self, filename, content, content_type, folder_path, *,
                    tenant_id=None, created_by_user_id=None, job_id=None) -> str:
        record = RawFileRecord(
            id=str(uuid.uuid4()), filename=filename, folder_path=folder_path,
            content_type=content_type, size_bytes=len(content),
            checksum_sha256=hashlib.sha256(content).hexdigest(),
            stored_at=datetime.now(UTC), tenant_id=tenant_key(tenant_id),
            created_by_user_id=created_by_user_id, job_id=job_id,
        )
        self._files[record.id] = (record, content)
        return record.id

    def _find(self, raw_file_id, **filters):
        scope = make_scope(**filters)
        entry = self._files.get(raw_file_id)
        return entry if entry is not None and _in_scope(entry[0], scope) else None

    async def get(self, raw_file_id, **filters):
        entry = self._find(raw_file_id, **filters)
        return entry[0] if entry else None

    async def open(self, raw_file_id, **filters):
        entry = self._find(raw_file_id, **filters)
        if entry is None:
            return None

        async def _chunks():
            yield entry[1]

        return _chunks()

    async def open_with_record(self, raw_file_id, **filters):
        entry = self._find(raw_file_id, **filters)
        if entry is None:
            return None
        return entry[0], await self.open(raw_file_id, **filters)

    async def list_raw_files(self, *, folder_path=None, filename=None, **filters):
        scope = make_scope(**filters)
        return sorted(
            (r for r, _ in self._files.values()
             if _in_scope(r, scope)
             and (folder_path is None or r.folder_path == folder_path)
             and (filename is None or r.filename == filename)),
            key=lambda r: r.stored_at,
        )

    async def delete(self, raw_file_id, **filters) -> None:
        if self._find(raw_file_id, **filters) is not None:
            del self._files[raw_file_id]


class InMemoryPageRepository(PageRepository):
    def __init__(self):
        self._pages: dict[str, list[ConvertedPageRecord]] = {}

    async def store_page(self, raw_file_id, filename, folder_path, page_index, markdown, *,
                         tenant_id=None, created_by_user_id=None, job_id=None,
                         start_ms=None, end_ms=None) -> str:
        record = ConvertedPageRecord(
            id=str(uuid.uuid4()), raw_file_id=raw_file_id, filename=filename,
            folder_path=folder_path, page_index=page_index, markdown=markdown,
            converted_at=datetime.now(UTC), tenant_id=tenant_key(tenant_id),
            created_by_user_id=created_by_user_id, job_id=job_id,
            start_ms=start_ms, end_ms=end_ms,
        )
        self._pages.setdefault(raw_file_id, []).append(record)
        return record.id

    async def get_pages(self, raw_file_id, **filters) -> list[ConvertedPageRecord]:
        scope = make_scope(**filters)
        pages = [p for p in self._pages.get(raw_file_id, []) if _in_scope(p, scope)]
        return sorted(pages, key=lambda p: p.page_index)

    async def get_pages_by_ids(self, page_ids, **filters) -> list[ConvertedPageRecord]:
        scope = make_scope(**filters)
        wanted = set(page_ids)
        pages = [p for ps in self._pages.values() for p in ps
                 if p.id in wanted and _in_scope(p, scope)]
        return sorted(pages, key=lambda p: p.page_index)

    async def delete_pages(self, raw_file_id, **filters) -> int:
        scope = make_scope(**filters)
        pages = self._pages.get(raw_file_id, [])
        keep = [p for p in pages if not _in_scope(p, scope)]
        self._pages[raw_file_id] = keep
        return len(pages) - len(keep)
```

---

## Freeze Backend (Document Snapshots)

`freeze_document()`, `restore_document()` and `export_document_snapshot(destination="storage")` store their snapshots through a third repository, `FreezeRepository`, configured with `freeze_backend`. It is separate from the two storage repositories, but by default it follows them: when neither `freeze_backend` nor `FREEZE_BACKEND` is set, it takes the resolved `storage_backend`. The full description is in [Document Freezing](document-freezing.md#configuration-the-freeze-backend).

```python
configure(..., storage_backend="mongodb")                          # raw files, pages and snapshots in MongoDB
configure(..., storage_backend="sqlite", sql_url="sqlite:///...")  # the same, in SQLite
configure(..., storage_backend="mongodb", freeze_backend="none")   # storage without freezing
configure(..., storage_backend="none", freeze_backend="mongodb")   # snapshots only
```

### MongoDB

The MongoDB freeze backend uses `mongodb_uri` and `mongodb_database` of the storage backend, and adds two storage areas:

- **`frozen_snapshots`** (GridFS bucket, `mongodb_frozen_gridfs_bucket`) holds the snapshot JSON files. They are uploaded and downloaded in streaming.
- **`frozen_documents`** (collection, `mongodb_frozen_collection`) holds one metadata document per snapshot. Its `_id` is the `frozen_blob_id` written on the frozen `:Document`. It carries `tenant_id` (stored form, `"__public__"` for public documents), `created_by_user_id`, `job_id`, `size_bytes`, `checksum_sha256`, `stored_at`, `gridfs_id`, and the snapshot's own metadata: `schema_version`, `mode`, `frozen_at`, `keep_flags`, the `path` / `version` of the selector, and the list of `documents` it holds (`tenant_id`, `path`, `version`, `job_id` and `created_by_user_id` of each).

The indexes are created together with the storage ones (same bootstrap, same `mongodb_ensure_indexes` setting):

```python
# frozen_documents: snapshots by document / by ingestion run of the freeze call
db.frozen_documents.create_index(
    [("tenant_id", 1), ("path", 1), ("version", 1)], name="frozen_by_tenant_path_version"
)
db.frozen_documents.create_index([("tenant_id", 1), ("job_id", 1)], name="frozen_by_tenant_job")

# frozen_documents: newest snapshot holding a document (restore of a deleted document)
db.frozen_documents.create_index(
    [("tenant_id", 1), ("documents.path", 1), ("documents.version", 1), ("stored_at", -1)],
    name="frozen_by_tenant_document",
)
db.frozen_documents.create_index(
    [("tenant_id", 1), ("documents.job_id", 1), ("stored_at", -1)],
    name="frozen_by_tenant_document_job",
)
```

Every read and delete looks the metadata document up by `_id` **and** tenant first, and only then touches GridFS. A snapshot of another tenant behaves as one that does not exist.

A freeze snapshot is deleted by `restore_document()` once no `:Document` references it, by `delete_document(delete_snapshots=True)` under the same condition (by default `delete_document()` keeps it), and by [`collect_orphan_snapshots()`](document-freezing.md#deleting-orphan-snapshots). Backups and exports stay until you delete them.

### PostgreSQL and SQLite

With `freeze_backend="postgres"` or `"sqlite"` (or inherited from `storage_backend`), each snapshot is one row of `frozen_snapshots` plus its bytes: chunks in `frozen_snapshot_chunks` in Postgres, a file under `snapshots/` of the files folder in SQLite (see [PostgreSQL and SQLite Backends](#postgresql-and-sqlite-backends)). The row id is the `frozen_blob_id` written on the frozen `:Document`, and the row carries `tenant_id`, `mode` (`freeze`, `backup` or `export`), `frozen_at`, `size_bytes`, `stored_at` and the list of `documents` it holds. Reads and deletes look the row up by id **and** tenant first, as in MongoDB. The snapshot format is the same as everywhere (`SNAPSHOT_SCHEMA_VERSION = 1`), so a snapshot made on Neo4j and MongoDB can be restored on Postgres or SQLite, and the other way round.

### Custom

Pass an instance of `scinr.newton.freeze.base.FreezeRepository` as `custom_freeze_storage`:

| Method | Contract |
|---|---|
| `store_snapshot(path, *, tenant_id, created_by_user_id=None, job_id=None, metadata) -> str` | Upload the snapshot file at `path` in streaming and return its `frozen_blob_id`. `tenant_id` comes in its API form (`None` or `"__public__"` = public). To report the stored size (`FreezeResult.snapshot_bytes`) return `StoredSnapshot(frozen_blob_id, size_bytes)`, a `str` subclass exported by `scinr.newton.freeze`; a plain id leaves the size `None`. |
| `read_snapshot_to_file(frozen_blob_id, dest_path, *, tenant_id) -> bool` | Download it to `dest_path` in streaming. Return `False`, and write nothing, when it does not exist or belongs to another tenant. |
| `delete_snapshot(frozen_blob_id, *, tenant_id) -> None` | Delete it. Idempotent: a missing snapshot, or one of another tenant, is not an error. |
| `find_snapshots(*, tenant_id, path=None, version=None, job_id=None, created_by_user_id=None) -> list[SnapshotRecord]` | Optional. The snapshots of the tenant holding a matching document, newest first (without filters, all of them). Without it, restoring a document that is no longer in the graph needs `restore_document(frozen_blob_id=...)`, and `collect_orphan_snapshots()` raises `FreezeError`. Fill `SnapshotRecord.size_bytes` and `stored_at` when you can: a snapshot without `stored_at` is never swept. |
| `get_snapshot(frozen_blob_id, *, tenant_id) -> SnapshotRecord \| None` | Optional. The metadata of one snapshot, `None` when unknown. The default looks it up through `find_snapshots`; override it with a direct lookup. A lookup that fails must raise rather than return `None`: `delete_document(delete_snapshots=True)` keeps a snapshot whose metadata cannot be read. |

Reads, lookups and deletes receive the **stored** tenant key, the `tenant_id` property of the frozen `:Document`.

---

## When to Use Each Backend

| Scenario | Recommended Backend | Rationale |
|---|---|---|
| Development / Testing | `none` | Zero infrastructure, fastest iteration. |
| Production with audit trail | `mongodb` | Full durability, queryable, GridFS for large files. |
| Production on an existing PostgreSQL | `postgres` | No extra database to operate; graph, storage and snapshots can share one `sql_url`. |
| Local or single-machine tool | `sqlite` | No server at all; one `.db` file plus a files folder. |
| Production with existing cloud infrastructure | `custom` | Reuse S3, Azure Blob, or other storage you already manage. |
| Graph-only workflow | `none` | Storage is optional; the graph is the primary output. |
| Compliance (raw file retention) | `mongodb` or `custom` | Persistent archive of every ingested file. |
| CI/CD pipeline | `none` | Avoids external dependencies in test environments. |
| Multi-region deployment | `custom` | Route storage to region-appropriate infrastructure. |

---

## Storage and Pipeline Integration

### Where Storage Is Used

Storage is called during **Stage 0 (preprocess)** and the **tabular pipeline**:

1. **Raw file storage** — immediately after reading a file from disk, before conversion. The binary content is stored and a `raw_file_id` is returned.
2. **Image storage** — during conversion, each embedded image or video frame that gets a description is stored right after it, linked to the `raw_file_id` and its page (`store_described_images` / `store_video_frames`, with a backend whose `stores_images` is `True`).
3. **Page storage** — after each page is converted to Markdown, the page content is stored and linked to the `raw_file_id`.

```
Pipeline Flow (with storage enabled):

  ┌──────────────┐     ┌──────────────────┐     ┌──────────────┐
  │  Read File   │ ──→ │  Store Raw File  │ ──→ │  Convert to  │
  │  (binary)    │     │  (raw_file_id)   │     │  Markdown    │
  └──────────────┘     └──────────────────┘     └──────┬───────┘
                                                       │
  ┌──────────────┐     ┌──────────────────┐     ┌──────▼───────┐
  │  Write JSON  │ ←── │  Store Page      │ ←── │  Page N      │
  │  (intermed.) │     │  (page_id)       │     │  (markdown)  │
  └──────────────┘     └──────────────────┘     └──────────────┘
```

### Independence from the graph engine

Storage operates independently of the graph engine (Neo4j, PostgreSQL or SQLite):

- You can configure storage independently of the graph pipeline stages — storage is called during Stage 0 (preprocess) and the tabular pipeline, while the graph is written in Stages 2-4. Both are optional components that can be tuned independently.
- You can have the graph without storage (the default `none` backend).
- Storage does not affect Stages 1-4 (extraction, ingestion, annotation, entity extraction).
- If storage fails, the pipeline continues — storage errors are caught and reported without aborting the pipeline.

### Storage in the Tabular Pipeline

The tabular pipeline (Stage 5) also uses storage when available:

- Raw tabular files (CSV, XLSX) are stored via `RawFileRepository`.
- Converted tabular pages are stored via `PageRepository`.
- If no storage backend is configured, the tabular pipeline uses null repositories automatically.

---

## Configuration Resolution

Storage settings follow the standard triple-resolution pattern:

1. **Explicit argument** to `configure()` (highest priority)
2. **Environment variable** (medium priority)
3. **Hard-coded default** (lowest priority)

```python
# Example: env var sets backend to "mongodb", configure() overrides to "none"
# $ export STORAGE_BACKEND=mongodb
configure(llm=ChatOllama(model="llama3"), storage_backend="none")  # final value: "none"
```

### All Storage Settings

| Setting | `configure()` param | Environment Variable | Default |
|---|---|---|---|
| Backend type | `storage_backend` | `STORAGE_BACKEND` | `"none"` |
| MongoDB URI | `mongodb_uri` | `MONGODB_URI` | `"mongodb://localhost:27017"` |
| MongoDB database | `mongodb_database` | `MONGODB_DATABASE` | `"scinr"` |
| Raw files collection | `mongodb_raw_files_collection` | `MONGODB_RAW_FILES_COLLECTION` | `"raw_files"` |
| Pages collection | `mongodb_pages_collection` | `MONGODB_PAGES_COLLECTION` | `"converted_pages"` |
| GridFS bucket | `mongodb_gridfs_bucket` | `MONGODB_GRIDFS_BUCKET` | `"raw_binaries"` |
| Create indexes automatically | `mongodb_ensure_indexes` | `MONGODB_ENSURE_INDEXES` | `True` |
| Custom storage | `custom_storage` | *(none)* | `None` |
| SQL connection URL (`postgres` / `sqlite`) | `sql_url` | `SQL_URL` | `""` (required for SQL axes) |
| Postgres schema | `sql_schema` | `SQL_SCHEMA` | `"newton"` |
| SQL connection pool size | `sql_pool_size` | `SQL_POOL_SIZE` | `10` |
| Postgres full-text search configuration | `sql_fulltext_config` | `SQL_FULLTEXT_CONFIG` | `"simple"` (applied only when the schema is created) |
| SQLite folder for binaries | `sqlite_files_dir` | `SQLITE_FILES_DIR` | `""` (`<db path without extension>.files/`) |
| Snapshot backend ([Document Freezing](document-freezing.md)) | `freeze_backend` | `FREEZE_BACKEND` | resolved `storage_backend` |
| Snapshot metadata collection | `mongodb_frozen_collection` | `MONGODB_FROZEN_COLLECTION` | `"frozen_documents"` |
| Snapshot GridFS bucket | `mongodb_frozen_gridfs_bucket` | `MONGODB_FROZEN_GRIDFS_BUCKET` | `"frozen_snapshots"` |
| Custom snapshot repository | `custom_freeze_storage` | *(none)* | `None` |
| Stored images collection | `mongodb_images_collection` | `MONGODB_IMAGES_COLLECTION` | `"page_images"` |
| Stored images GridFS bucket | `mongodb_images_gridfs_bucket` | `MONGODB_IMAGES_GRIDFS_BUCKET` | `"page_image_binaries"` |
| Store described embedded images | `store_described_images` | `STORE_DESCRIBED_IMAGES` | `True` |
| Store described video frames | `store_video_frames` | `STORE_VIDEO_FRAMES` | `True` |

---

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `StorageError: Cannot connect to MongoDB` | Wrong URI or MongoDB not running | Verify `mongodb_uri`; check MongoDB is accessible. Use `storage_backend="none"` to bypass. |
| Warning `Could not create MongoDB indexes` | The MongoDB user lacks the `createIndex` privilege | Grant it, or create the indexes out of band and set `mongodb_ensure_indexes=False`. See [Indexes](#indexes). |
| `ConfigurationError: storage_backend='custom' requires passing custom_storage` | Missing `custom_storage` tuple | Pass `custom_storage=(raw_repo, page_repo)` to `configure()`. |
| `ConfigurationError: Unknown storage_backend` | Invalid backend name | Use one of: `"none"`, `"mongodb"`, `"postgres"`, `"sqlite"`, `"custom"`. |
| `ConfigurationError: ... requires sql_url` or `... does not match sql_url` | A SQL axis without `sql_url`, or a URL of the other engine | Set `sql_url` (or `SQL_URL`) with the scheme of the engine. All the SQL axes share it. |
| `ConfigurationError: An in-memory SQLite database has nowhere to keep binary files` | `sqlite:///:memory:` without `sqlite_files_dir` | Set `sqlite_files_dir`, or use a file database. |
| `StorageError: The binary of raw_file ... is missing` | A SQLite row whose file is gone (crash, or the files folder was not backed up with the `.db`) | Run [`find_inconsistencies()`](#consistency-of-the-sqlite-files-find_inconsistencies) and clean up. |
| Pages not found after ingestion | Storage backend was `none` during pipeline run | Re-run with a persistent `storage_backend` (`"mongodb"`, `"postgres"`, `"sqlite"` or `"custom"`). |
| GridFS errors on large files | Very old MongoDB, or a driver/server mismatch | Use a currently supported MongoDB (4.4+ / 5.0+) or a managed MongoDB service. GridFS itself is available in every modern MongoDB release. |
| `ImportError: No module named 'motor'` | MongoDB extras not installed | Run `pip install "scinr[mongodb]"`. |
| Custom backend methods not called | Passed class instead of instance | `custom_storage` expects instantiated objects: `(MyRawRepo(), MyPageRepo())`. |
| Duplicate files ingested | No deduplication check | On MongoDB, the `(tenant_id, checksum_sha256)` index on `raw_files` enables per-tenant dedup queries. Implement pre-ingest checks using the `checksum_sha256` field. |
| `IngestionError: raw_file_id=... does not exist or does not belong to the document's tenant` | The JSON's `raw_file_id` was converted under another tenant (or public), or deleted | Ingest with the tenant used at conversion, re-run the preprocess for this tenant, or clear `raw_file_id`. |
| `IngestionError: ... storage_backend='none' cannot verify it` | A JSON converted with storage is ingested without storage | Configure the same storage backend, or clear `raw_file_id` in the JSON. |
| Pages / original not found for a document | The read is scoped to the document's tenant; legacy records have no tenant | Check `raw_files.tenant_id` matches the `:Document`'s `tenant_id`. |

### Debugging Storage

Enable debug logging to see storage operations:

```python
import logging
from langchain_ollama import ChatOllama
from scinr.newton import configure

logging.basicConfig(level=logging.DEBUG)

configure(
    llm=ChatOllama(model="llama3"),
    storage_backend="mongodb",
    mongodb_uri="mongodb://localhost:27017",
    log_level="DEBUG",
)
```

Debug output includes:

```
DEBUG:scinr.newton.storage.mongodb.raw_files:Stored raw file 'report.pdf' → raw_file_id=67a3..., gridfs_id=67a4... (2458624 bytes, tenant=acme)
DEBUG:scinr.newton.storage.mongodb.pages:Stored page 0 of 'report' → page_id=67a5...
DEBUG:scinr.newton.storage.mongodb.pages:Stored page 1 of 'report' → page_id=67a6...
DEBUG:scinr.newton.storage.mongodb.client:MongoDB indexes ensured.
```

---

## See Also

- **[Configuration](../configuration.md)** — Complete reference for `configure()`, environment variables, and all settings.
- **[Running the Pipeline](running-pipeline.md)** — Pipeline entry points, stage selection, and workflow patterns.
- **[Neo4j Graph Storage](neo4j-graph.md)** — Understanding the graph model and querying results (on Neo4j).
- **[SQL Graph Backends](sql-graph.md)** — The graph, navigation and storage on PostgreSQL or SQLite; Row-Level Security.
- **[Document Freezing](document-freezing.md)** — Freezing, restoring and exporting documents, and the snapshot format.
- **[Architecture](../architecture.md)** — Detailed walkthrough of each pipeline stage and data flow.
- **[Pipeline API](../api/pipeline.md)** — Auto-generated docstring for `run_pipeline()`.
