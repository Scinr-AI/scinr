# Performance Tuning

This guide covers every lever available to tune `scinr.newton` pipeline performance for production deployments. It walks through concurrency, batch sizes, prompt optimization, OCR tuning, scenario-based recommendations, and diagnostic techniques.

!!! note "LLM setup"
    The LLM stages need `configure(llm=...)` (if `llm` is omitted and the env var `MODEL_ID` is set, a Bedrock model is built from it).
    The snippets below assume a model has been built — e.g. a local open-source
    one via [Ollama](https://ollama.com/):

    ```python
    from langchain_ollama import ChatOllama
    llm = ChatOllama(model="llama3")   # or ChatBedrockConverse / ChatOpenAI / ...
    ```

    Each `configure(...)` example below passes `llm=llm`; single-setting
    snippets that omit it are showing only the parameter under discussion.

---

## Introduction

Performance tuning is critical for production deployments of `scinr.newton`. The pipeline processes documents through six stages — preprocess, extraction, ingestion, annotation, entity extraction, and tabular normalization — each with different resource profiles and bottlenecks.

### Three Levers

There are three primary levers for performance tuning:

1. **Concurrency** — How many operations run in parallel (LLM calls, graph sessions, document processing).
2. **Batch Sizes** — How many items are grouped per LLM call (extraction pages, normalization entries).
3. **Prompt Optimization** — Reducing token waste via prompt caching and model-specific prompt families.

### The Trade-off Triangle

Every tuning decision involves a trade-off between:

| Dimension | What it means | How to optimize |
| :--- | :--- | :--- |
| **Speed** | Wall-clock time to process a batch | Increase concurrency, parallel docs |
| **Cost** | Token consumption and API charges | Increase batch sizes, use prompt caching |
| **Quality** | Accuracy of extraction and annotation | Lower batch sizes, appropriate prompt families |

The default configuration (`llm_concurrency=4`, `parallel_docs=5`, `extraction_batch_size=1`) is a conservative starting point that prioritizes quality and cost. Adjust from there based on your workload.

---

## Concurrency Tuning

Concurrency is the most impactful performance lever. The pipeline uses three independent semaphores to control parallelism at different layers.

### LLM Concurrency (`llm_concurrency`)

**Default:** `4`  **Env var:** `LLM_CONCURRENCY`

Controls the maximum number of simultaneous LLM calls across **all** pipeline stages. Every extraction chunk, annotation decision, entity extraction, and tabular normalization call acquires this semaphore before invoking the LLM.

```python
from scinr.newton import configure

configure(
    llm=llm,
    llm_concurrency=4,  # Default
)
```

#### How it works

The global `get_llm_semaphore()` is sized to `llm_concurrency`. All LLM calls across all stages — extraction, annotation, entity extraction, and tabular normalization — share this single semaphore. This prevents exceeding provider rate limits and connection pool limits.

#### Recommendations by workload

| Workload | Docs | `llm_concurrency` | Notes |
| :--- | :--- | :--- | :--- |
| Small | < 10 | 2-4 | Conservative; avoids rate limiting |
| Medium | 10-50 | 4-8 | Balanced speed and reliability |
| Large | 50+ | 8-16 | Requires checking provider limits |
| Very large | 100+ | 16-32 | Monitor rate limits closely |

#### Provider rate limits

| Provider | Default limit | Notes |
| :--- | :--- | :--- |
| AWS Bedrock | Varies by model | Check your account's TPMS/RPM limits |
| OpenAI | Varies by tier | Free tier: very restrictive; paid: higher |
| Ollama | Hardware-bound | Limited by your GPU/CPU capacity |

> **Warning:** Setting `llm_concurrency` too high will cause rate-limit errors. Start with the default (4) and increase gradually while monitoring for `429 Too Many Requests` responses.

### Graph Concurrency (`graph_concurrency`, `graph_sync_concurrency`)

**Default:** `10` / `8`  **Env vars:** `GRAPH_CONCURRENCY` / `GRAPH_SYNC_CONCURRENCY`

> The former names `neo4j_concurrency` / `neo4j_sync_concurrency` (and `NEO4J_CONCURRENCY` / `NEO4J_SYNC_CONCURRENCY`) still work with a `DeprecationWarning` and are removed in 0.7.0. Both values must be >= 1.

Two separate semaphores control access to the graph. They are not Neo4j-specific: the same semaphores bound the annotation, entity-extraction and ingestion stages when the graph is on PostgreSQL or SQLite (see [SQL Backends](#sql-backends-postgresql-and-sqlite)).

On Neo4j:

```python
configure(
    llm=llm,
    graph_concurrency=10,       # Async operations (Stages 3, 4)
    graph_sync_concurrency=8,   # Sync operations (Stage 2)
)
```

#### `graph_concurrency` — Async Operations

Bounds concurrent graph async sessions during annotation (Stage 3) and entity extraction (Stage 4). On Neo4j these stages use the async Neo4j driver for read-heavy operations.

#### `graph_sync_concurrency` — Sync Operations

Bounds concurrent dispatches to `asyncio.to_thread()` for Stage 2 (synchronous ingestion). On Neo4j the sync driver is used for document ingestion because the Neo4j Python driver's synchronous API handles bulk writes efficiently. The semaphore must be acquired and released on the event loop, never inside the worker thread.

#### Recommendations by graph size

| Graph size | `graph_concurrency` | `graph_sync_concurrency` | Notes |
| :--- | :--- | :--- | :--- |
| Small (< 1k nodes) | 5-10 | 5-8 | Default settings are fine |
| Medium (1k-10k) | 10-20 | 8-15 | Monitor Neo4j CPU |
| Large (10k-100k) | 20-30 | 15-25 | Watch memory and transaction logs |
| Very large (100k+) | 30-50 | 25-50 | Consider Neo4j cluster |

> **Tip:** If Neo4j CPU is consistently above 80% during ingestion, reduce `graph_sync_concurrency`. If the database has ample capacity and ingestion is slow, increase it.

### SQL Backends (PostgreSQL and SQLite)

With `graph_backend="postgres"` or `"sqlite"` (see [SQL Graph Backends](sql-graph.md)) the `graph_concurrency` and `graph_sync_concurrency` semaphores keep bounding the concurrent graph sessions of Stages 2-4, exactly as on Neo4j; the former `neo4j_concurrency` / `neo4j_sync_concurrency` names remain as deprecated aliases until 0.7.0. Their recommended values above refer to Neo4j load, so start from the defaults and measure. The tabular pipeline (Stage 5) is **not** bounded by these two semaphores: its write concurrency is `tabular_parallel_files x tabular_row_writers` (see [Tabular Writes](#tabular-writes-tabular_row_writers-tabular_parallel_files) below).

**`sql_pool_size`** (env `SQL_POOL_SIZE`, default `10`, minimum `1`) sizes the connection pool of each SQL engine.

- **PostgreSQL.** The value is applied as the pool size and as the overflow of each engine (`pool_size` and `max_overflow` are both set to it, so each engine opens up to `2 × sql_pool_size` connections under load), with `pool_pre_ping` on. A `graph_concurrency + graph_sync_concurrency` larger than that only makes the extra sessions wait in the pool. Keep `graph_concurrency` and `graph_sync_concurrency` within what the server can serve, and the total of connections of all your processes below the server's `max_connections`.
- **SQLite.** SQLite has a **single writer**. newton opens each database in WAL mode with a busy timeout of 30 s, and every transaction starts with `BEGIN IMMEDIATE`, so write transactions queue behind one another instead of failing immediately. `parallel_docs > 1` works, but the writes are serialized, so raising concurrency does not speed up the write-heavy stages; the LLM stages still overlap. The dialect does not use `sql_pool_size`.

Transient SQL errors are retried with the same exponential back-off schedule as the Neo4j retry. Transient means a deadlock (`40P01`), a serialization failure (`40001`), a lock timeout (`55P03`) and, since 0.7.3, PgBouncer's `query_wait_timeout` (SQLSTATE `08P01`: the client waited too long for a server connection). `with_sql_retry` and `with_sql_retry_sync` take an optional `max_elapsed` (total seconds, including the waits); the tabular writers use `TABULAR_RETRY_BUDGET` (300 s), so a write whose attempts each wait minutes in a PgBouncer queue gives up with its original error instead of retrying for an hour. Elsewhere there is no time limit.

### Tabular Writes (`tabular_row_writers`, `tabular_parallel_files`)

**Defaults:** `10` / the `parallel_docs` of the call  **Env vars:** `TABULAR_ROW_WRITERS` / `TABULAR_PARALLEL_FILES`  Both must be >= 1.

The tabular pipeline writes each sheet in batches, with up to `tabular_row_writers` rows being written at once, and up to `tabular_parallel_files` files at once (by default as many as `parallel_docs`). The real ceiling on concurrent graph writes is therefore `tabular_parallel_files x tabular_row_writers`, whatever `graph_concurrency` and `graph_sync_concurrency` say. With `parallel_docs=50` and 19 files that is up to 190 writers competing for connections.

This matters when the database sits behind a connection pooler with few server connections (for example PgBouncer with a pool of 5 per organization): the excess writers wait in the pooler's queue, and a wait longer than its `query_wait_timeout` fails the write. Keep the product of the two values close to the number of server connections you can really use, for example `tabular_parallel_files=5` and `tabular_row_writers=2`. A write that fails is no longer silent: it counts as a failed sheet or row (`DocumentResult.nodes_failed`) and appears in `StageResult.errors` (see [Tabular Pipeline](tabular-pipeline.md#23-validation-and-outcome-of-each-file)).

### Parallel Documents (`parallel_docs`)

**Default:** `5`  **Set via:** `run_pipeline()` argument

Controls the number of documents processed concurrently across all stages. Each document goes through all stages independently, bounded by this semaphore for its entire duration.

```python
from scinr.newton import run_pipeline

# Process 10 documents concurrently
result = await run_pipeline(
    input_raw="./raw_docs",
    parallel_docs=10,
)

# Process one document at a time (sequential)
result = await run_pipeline(
    input_raw="./raw_docs",
    parallel_docs=1,
)
```

#### How it works

The pipeline uses `asyncio.Semaphore(parallel_docs)` at the document level. Each document is dispatched as an independent task via `asyncio.gather()` and runs through its applicable stages sequentially. Within each stage, additional concurrency control is provided by `llm_concurrency` and `graph_concurrency`.

#### Recommendations by document profile

| Profile | `parallel_docs` | Notes |
| :--- | :--- | :--- |
| Few large documents | 1-3 | Large docs consume more memory per unit |
| Many small documents | 5-10 | Parallelism helps significantly |
| Mixed sizes | 3-5 | Balanced approach |
| Memory-constrained | 1-2 | Reduce to avoid OOM |

> **Important:** `parallel_docs` is set per `run_pipeline()` call, not in `configure()`. This allows you to adjust parallelism per batch without changing global configuration.

---

## Batch Size Tuning

Batch sizes control how many items are grouped into a single LLM call. Larger batches reduce the number of API calls (lowering cost) but increase context size per call (potentially affecting quality).

### Extraction Batch Size (`extraction_batch_size`)

**Default:** `1`  **Env var:** `EXTRACTION_BATCH_SIZE`

The number of pages grouped per extraction LLM call. Each call sends the grouped pages to the LLM for structure parsing.

```python
configure(extraction_batch_size=1)  # Default: 1 page per chunk
```

#### Trade-offs

| Value | Pros | Cons |
| :--- | :--- | :--- |
| `1` (default) | Smallest context, highest quality | More LLM calls, higher cost |
| `2-3` | Fewer calls, moderate context | Slightly larger prompts |
| `4-5` | Fewest calls, lowest cost | Large context may reduce quality |
| `6+` | Maximum cost savings | Risk of context overflow, quality drop |

#### Recommendations by document type

| Document type | `extraction_batch_size` | Reasoning |
| :--- | :--- | :--- |
| Dense technical documents | 1 | Each page has significant content; keeping context small preserves quality |
| Sparse documents (mostly headers) | 2-3 | Pages are lighter; grouping is efficient |
| Very long documents (100+ pages) | 2-3 | Reduces call count significantly |
| Documents with complex tables | 1 | Tables need focused context; grouping may lose detail |

### InfoUnits mode (`info_units_mode`)

**Default:** `"auto"`  **Passed to:** `run_pipeline(info_units_mode=...)`

| Mode | Stage 1 output tokens | Extra calls | When to use |
| :--- | :--- | :--- | :--- |
| `"verbatim"` | Smallest | None | Fastest and cheapest; fine when the documents are mostly clear prose |
| `"auto"` (default) | Small: structure, ranges and one decision per node | One per node rewritten (input bounded by `auto_info_units_max_input_chars`) | Best quality per cost: copies clear text, rewrites tables and context-dependent fragments |
| `"summary"` | Largest | None | The previous behaviour: the LLM rewrites everything |

In `auto`, the number of extra calls is the number of `summary` nodes (more when a node's text
exceeds `auto_info_units_max_input_chars`); check the per-document `Auto info units` log line.
A lower `auto_info_units_max_input_chars` makes more, smaller calls; a higher one makes fewer,
larger ones. The calls respect `llm_concurrency` and use the `extraction` stage LLM, so a
cheaper model can be assigned to them through `llm_stage_configuration`.

#### `verbatim` in detail

Stage 1 output tokens are usually its largest cost, because the LLM writes a summary of every
node. With `info_units_mode="verbatim"` the LLM returns only the structure and the paragraph
ranges of each node, and the pipeline builds the InfoUnits by copying the cited paragraphs:
the output is much smaller, and so are the broken-JSON repair calls. The trade-off is that the
InfoUnits are the original text (annotation and entity extraction receive somewhat more input)
and that content the LLM does not cite is not stored: check the coverage figure of the
per-document `INFO` log. It is independent of `fast_extraction` and can be combined with it.
See [Running the Pipeline](running-pipeline.md#info_units_mode--infounits-of-stage-1).

### Fast Extraction (`fast_extraction`)

**Default:** `False`  **Passed to:** `run_pipeline(fast_extraction=...)` — a per-call
`run_pipeline()` argument, not a `configure()` setting or environment variable
(see [Running the Pipeline](running-pipeline.md#fast_extraction-parallel-stage-1-extraction-opt-in) for why).

By default, Stage 1 extraction processes chunks **sequentially**: each chunk's LLM
call sees the deterministic `active_hierarchy` built from every chunk processed so
far, and the growing document tree is merged one chunk at a time
(`compact_extraction()`). When `fast_extraction=True`, all chunks are extracted **in
parallel** instead — each chunk is extracted independently, with cross-chunk
hierarchy resolution deferred to a single post-extraction consolidation LLM call
that decides every "orphan" node's true parent from the full cross-chunk node pool.

```python
result = await run_pipeline(
    input_raw="files/",
    stages=["preprocess", "extraction", "ingestion"],
    fast_extraction=True,  # opt-in: parallel Stage 1 chunks + consolidation
)
```

Two new `configure()` settings tune the consolidation call's token-ceiling
estimation (used only when `fast_extraction=True`):

```python
configure(
    llm=llm,
    consolidation_token_safety_margin=0.75,     # fraction of max_tokens reserved for output
    consolidation_max_output_tokens=None,       # explicit override; derived from the margin above if unset
    consolidation_max_input_tokens=None,        # explicit input-size ceiling; skipped (no check) if unset
)
```

#### Trade-offs

| Aspect | `fast_extraction=False` (default) | `fast_extraction=True` |
| :--- | :--- | :--- |
| Stage 1 wall-clock time | Sequential — each chunk waits for the previous one | Parallel — can reduce wall-clock time substantially for multi-chunk documents |
| Hierarchy resolution | Incremental, deterministic, per-chunk (`compact_extraction()`) | Deferred to one consolidation LLM call across the whole document |
| Failure blast radius | A bad chunk only affects that chunk's own nodes | A degenerate or partially-failed consolidation response affects every orphan's placement at once |
| Risk profile | Safe, well-tested legacy behavior | Concentrates hierarchy-correctness risk into one LLM call — recommended only after validating output quality against representative documents |

**Risk note:** When `True`, Stage 1 extraction runs chunks in parallel and defers
cross-chunk hierarchy resolution to a single post-extraction consolidation LLM call
instead of incremental deterministic prefix-matching. This can reduce Stage 1
wall-clock time substantially for multi-chunk documents, but concentrates
hierarchy-correctness risk into one LLM call — a degenerate or partially-failed
consolidation response has a larger blast radius than the default per-chunk
behavior. Recommended only after validating output quality against representative
documents. Default: `False` (safe, unchanged legacy behavior).

**Checkpoint artifact note:** While the Map phase runs, a `map-checkpoint-{doc_name}.json`
sibling file is written next to the eventual `extract-{doc_name}.json` output. It is
deleted automatically once consolidation succeeds, but if the consolidation call fails
(or the process crashes) after the Map phase completes, that checkpoint file may be
left behind in the output directory. This is currently a manual-recovery artifact
only — there is no automatic resume logic in this version, so a leftover checkpoint
file can simply be deleted once you've re-run extraction for that document.

### Normalization Batch Size (`normalization_batch_size`)

**Default:** `5`  **Env var:** `NORMALIZATION_BATCH_SIZE`

The number of normalization entries grouped per LLM call in the tabular pipeline. Each call sends multiple table entries to the LLM for structural normalization.

```python
configure(normalization_batch_size=5)  # Default: 5 entries per call
```

#### Trade-offs

| Value | Pros | Cons |
| :--- | :--- | :--- |
| `5` (default) | Balanced quality and cost | Moderate number of calls |
| `10-15` | Fewer calls, lower cost | Larger context per call |
| `15-20` | Maximum cost savings | Risk of context overflow |
| `20+` | Fewest calls | May exceed model context window |

#### Recommendations by complexity

| Normalization complexity | `normalization_batch_size` | Reasoning |
| :--- | :--- | :--- |
| Simple (few columns, clean data) | 10-20 | Entries are small; batching is efficient |
| Complex (many columns, messy data) | 5 (default) or lower | Each entry needs more context |
| Cost-sensitive | 10-15 | Good balance of cost and quality |
| Quality-critical | 3-5 | Smaller batches = more focused normalization |

---

## Prompt Optimization

Prompt optimization reduces token waste and improves LLM response quality through caching and model-specific formatting.

### Prompt Caching (Bedrock)

**Default:** `True`  **Env var:** `PROMPT_CACHING_ENABLED`

Caches system prompts across LLM calls. When enabled, the system prompt (which is identical across calls within a stage) is cached on the Bedrock side, reducing both latency and token costs.

```python
configure(prompt_caching_enabled=True)  # Default: True
```

#### When it helps

| Scenario | Impact |
| :--- | :--- |
| Many small extraction calls | High — system prompt is a large fraction of total tokens |
| Few large extraction calls | Low — system prompt is a small fraction |
| Annotation stage | Moderate — repeated system prompt across many nodes |
| Entity extraction | Moderate — repeated system prompt across many nodes |

#### When to disable

- **Non-Bedrock providers:** Prompt caching is a Bedrock-specific feature. It is ignored for OpenAI, Ollama, and other providers.
- **Very few LLM calls:** If you process only 1-2 documents with few pages, caching overhead may outweigh benefits.
- **Frequently changing prompts:** If you use `context_instructions` that change between runs, caching may be less effective.

```python
# Disable prompt caching (rarely needed)
configure(prompt_caching_enabled=False)
```

### Prompt Families

**Default:** `generic`  **Env var:** `PROMPT_FAMILY`

The `prompt_family` parameter selects a set of prompt templates optimized for different LLM providers.

```python
configure(prompt_family="generic")  # Default
```

| Family | Best for | Characteristics |
| :--- | :--- | :--- |
| `generic` | Any model | Standard prompt format; safe default that works with any LLM |
| `claude` | Anthropic Claude models | Optimized for Claude reasoning; uses Claude-specific formatting and system prompt conventions |
| `gpt_reasoning` | OpenAI o-series | Optimized for reasoning models; uses the specific message structure required by reasoning-capable models |

#### Choosing a prompt family

- **Claude models on Bedrock** — use `"claude"` for best results.
- **OpenAI o-series models** — use `"gpt_reasoning"`.
- **Other providers or unsure** — use `"generic"` (the default).

```python
# Claude on Bedrock
configure(
    llm=llm,
    prompt_family="claude",
    prompt_caching_enabled=True,
)

# OpenAI o-series
configure(
    llm=llm,
    prompt_family="gpt_reasoning",
)

# Ollama or other local model
configure(
    llm=llm,
    prompt_family="generic",
)
```

> **Tip:** Using the wrong prompt family with a model can degrade extraction quality significantly. Always match the prompt family to your model.

---

## Mistral OCR Tuning

**Every PDF is converted through the Mistral OCR API** — there is no alternative code path, so `MISTRAL_API_KEY` (or `configure(mistral_api_key=...)`) is mandatory for any PDF. These settings tune how large PDFs are split into chunks before OCR and how transient OCR errors are handled.

```python
configure(
    llm=llm,
    mistral_ocr_safe_max_pages=900,        # Chunk-split page threshold (default)
    mistral_ocr_safe_max_bytes=47185920,   # Chunk-split size threshold, 45 MiB (default)
    mistral_ocr_max_retries=15,            # Retry count (default)
    mistral_ocr_retry_backoff_seconds=2.0, # Retry backoff base (default)
    mistral_ocr_chunk_concurrency=1,       # OCR chunk concurrency (default)
    mistral_ocr_error_strategy="best_effort",  # Error handling (default is "fail_fast")
    mistral_ocr_concurrency=2,             # PDFs in OCR conversion at once (default)
)
```

### `mistral_ocr_safe_max_pages`

**Default:** `900`  **Env var:** `MISTRAL_OCR_SAFE_MAX_PAGES`

A PDF with more pages than this is split into page-range chunks (by `pdf_splitter.py`) before each chunk is sent to the OCR API, then the pages are reassembled. Smaller PDFs are sent in a single request. The threshold exists because the Mistral OCR API has per-request page/size limits.

| Value | Effect |
| :--- | :--- |
| Lower (e.g., 200) | More/smaller chunks per large PDF — more requests, each cheaper/faster |
| Higher (e.g., 1000) | Fewer, larger chunks — closer to the API's hard limit |
| Default (900) | Safe margin under the API limit |

### `mistral_ocr_safe_max_bytes`

**Default:** `47185920` (45 MiB)  **Env var:** `MISTRAL_OCR_SAFE_MAX_BYTES`

A PDF larger than this (in serialized bytes) is chunk-split before OCR, and a chunk that is still too large is bisected further until each piece fits. Works together with `mistral_ocr_safe_max_pages`.

| Value | Effect |
| :--- | :--- |
| Lower (e.g., 10 MiB) | Smaller chunks — more requests |
| Higher (e.g., 100 MiB) | Larger chunks — risk of hitting the API's size limit |
| Default (45 MiB) | Safe margin under the API limit |

### `mistral_ocr_max_retries`

**Default:** `15`  **Env var:** `MISTRAL_OCR_MAX_RETRIES`

Number of retry attempts per chunk for retryable network/HTTP OCR errors. Each retry uses exponential backoff based on `mistral_ocr_retry_backoff_seconds`.

### `mistral_ocr_retry_backoff_seconds`

**Default:** `2.0`  **Env var:** `MISTRAL_OCR_RETRY_BACKOFF_SECONDS`

Base backoff in seconds between retries. The wait grows exponentially (2s, 4s, 8s, …), capped at 5 minutes between retries.

### `mistral_ocr_chunk_concurrency`

**Default:** `1`  **Env var:** `MISTRAL_OCR_CHUNK_CONCURRENCY`

Number of concurrent OCR chunk processing tasks. A large PDF is split into chunks for parallel OCR processing.

| Value | Effect |
| :--- | :--- |
| `1` (default) | Sequential processing; safest, most predictable |
| `2-4` | Parallel chunks; faster for very large PDFs |
| `4+` | Maximum parallelism; may hit Mistral rate limits |

> **Warning:** Increasing `mistral_ocr_chunk_concurrency` increases API calls proportionally. Monitor Mistral rate limits.

### `mistral_ocr_error_strategy`

**Default:** `"fail_fast"`  **Env var:** `MISTRAL_OCR_ERROR_STRATEGY`

Controls error handling during OCR processing.

| Value | Behavior |
| :--- | :--- |
| `"fail_fast"` | Stops processing the document on first OCR error |
| `"best_effort"` | Continues processing and collects whatever OCR results are available. If every chunk fails, the document still fails. The skipped ranges are reported in `PipelineResult.documents_with_omissions`. |

For production pipelines processing many documents, `"best_effort"` is recommended to avoid a single OCR failure blocking the entire batch.

### `mistral_ocr_concurrency`

**Default:** `2`  **Env var:** `MISTRAL_OCR_CONCURRENCY`

Maximum number of PDFs being converted by Mistral OCR at the same time, per event loop, from the moment a PDF is read until the response for its last chunk arrives. It applies on top of `parallel_docs`: with `parallel_docs=5` and the default `2`, at most two PDFs are in OCR while the other documents keep running their later stages.

Each conversion holds at most one chunk (up to `mistral_ocr_safe_max_bytes`) and Mistral's response for it; the request body itself is streamed, so it needs a few MB whatever the size of the PDF. Lower it to `1` on memory-constrained workers; raise it when many small PDFs make OCR the bottleneck.

### `mistral_ocr_image_max_pages`

**Default:** `50`  **Env var:** `MISTRAL_OCR_IMAGE_MAX_PAGES`

Pages per OCR chunk when the embedded images are requested (`describe_embedded_images` with a `vision_llm`). A response with images weighs far more than a text-only one (about 17 MiB for 50 pages with one ~250 KB image each). The response is parsed page by page, and each chunk's images are described and released before the next chunk is sent, so the extra peak is about one chunk's images. Lower it on memory-constrained workers or for image-heavy PDFs.

---

## Multimodal Ingestion

See [Multimodal Ingestion](multimodal-ingestion.md). The peak depends on the size of one unit (an image, a segment, a chunk), never on the length of a medium or the number of images:

| Setting | Default | Effect |
| --- | --- | --- |
| `media_concurrency` (`MEDIA_CONCURRENCY`) | `1` | Audio / video files in conversion at once per event loop, on top of `parallel_docs`. Each holds one temporary segment on disk; raise it when the transcriber or vision server has spare capacity. |
| `llm_concurrency` | `4` | Also bounds the images and frames being described at once (same semaphore as the other LLM calls). Reading and decoding an image is not multiplied by it: decoding has its own limit (next row), and only the downscaled copies wait for the model. |
| `image_decode_concurrency` | `1` | Images read and decoded at once per event loop. The peak grows with it: one 12 MP photo is about 36 MB of pixels while it is decoded. With a real model it does not change the speed, because decoding (~80 ms for a 6 MP PNG) overlaps the calls. Measured with 10 images of 6 MP on one page and `llm_concurrency=4`: 1 lane and 4 lanes both take 1.7 s at 0.5 s per call and 9.2 s at 3 s per call. Only a model that answers instantly makes 1 lane slower (0.8 s against 0.4 s). Raise it on machines with memory to spare and a fast local model. |
| `image_max_side_px` | `1568` | Size of what is sent to the `vision_llm`: smaller is cheaper and lighter, larger keeps small text legible. |
| `max_images_per_page`, `image_min_side_px` | `10`, `64` | How many embedded images are described: the main cost lever for image-heavy documents. |
| `media_segment_seconds` | `300` | Page size of audio / video. Cloud transcription APIs cap the request size (~25 MB); a 5-minute mono 16 kHz FLAC stays well below it. |
| `media_min_segment_seconds` | `10` | Minimum length of the last segment, so a medium never ends in a segment of a few milliseconds, which some providers reject. 300.05 s in 300 s segments gives 290 s + 10.05 s. |
| `video_frames_per_minute` | `2.0` | Vision calls per minute of video; `0` for transcription only. |
| `store_video_frames` | `True` | Each described frame is also stored: about `video_frames_per_minute × duration` JPEGs at `image_max_side_px` per video (~600 for 5 h at 2 per minute). Set it to `False` to keep only the embedded images of documents (`store_described_images`). Storing does not change the memory peak (frames are uploaded from disk as a stream). |

Measured with `scripts/memory_bench/bench_media.py` (tracemalloc, library only, simulated providers):

| Case | Peak |
| --- | --- |
| 300-page PDF, text only / with one image per page described | 1.9 / 23.9 MiB |
| DOCX with 20 / 100 images, extra cost of describing them | +3.0 / +4.1 MiB |
| PPTX with 20 / 100 images, extra cost of describing them | +3.7 / +3.7 MiB |
| Audio of 30 min / 2 h | 1.5 / 1.5 MiB |
| Video of 7.8 MB / 363 MB | 5.2 / 5.7 MiB |
| 8 audios with `parallel_docs=4` | 1.4 MiB, one conversion in flight |
| Storing the described images / frames (DOCX 100 images, PDF 300 pages, video) | +0.2 / +0.2 / +0.5 MiB |

Run inference out of the workers for bulk ingestion: a shared GPU server (Ollama, vLLM, a self-hosted Whisper server) or a cloud API. A local vision model needs gigabytes of RAM and is slow on CPU.

---

## Scenario-Based Recommendations

### Small Scale (1-10 documents)

Lightweight configuration for development, testing, or small document sets.

```python
from langchain_ollama import ChatOllama
from scinr.newton import configure, run_pipeline

llm = ChatOllama(model="llama3")
configure(
    llm=llm,
    llm_concurrency=2,           # Conservative LLM calls
    graph_concurrency=5,         # Light graph load
    graph_sync_concurrency=5,    # Light sync load
    extraction_batch_size=1,     # Maximum quality (default)
    normalization_batch_size=5,  # Default
    prompt_caching_enabled=True, # Still useful for small batches
)

result = await run_pipeline(
    input_raw="./docs",
    parallel_docs=2,             # Low document parallelism
)
```

**Expected profile:**
- Speed: Moderate (quality-focused)
- Cost: Higher per document (small batches)
- Quality: Maximum (small context per call)

### Medium Scale (10-100 documents)

Balanced configuration for typical production workloads.

```python
configure(
    llm=llm,
    llm_concurrency=8,           # More parallel LLM calls
    graph_concurrency=15,        # Moderate graph load
    graph_sync_concurrency=12,   # Moderate sync load
    extraction_batch_size=2,     # Slightly larger batches
    normalization_batch_size=10, # Larger normalization batches
    prompt_caching_enabled=True, # Significant savings at this scale
)

result = await run_pipeline(
    input_raw="./docs",
    parallel_docs=5,             # Default parallelism
)
```

**Expected profile:**
- Speed: Good balance
- Cost: Moderate (larger batches reduce calls)
- Quality: High (still reasonable context sizes)

### Large Scale (100+ documents)

Maximum throughput configuration for large document sets.

```python
configure(
    llm=llm,
    llm_concurrency=16,          # High parallel LLM calls
    graph_concurrency=25,        # High graph throughput
    graph_sync_concurrency=20,   # High sync throughput
    extraction_batch_size=2,     # Larger extraction batches
    normalization_batch_size=15, # Large normalization batches
    prompt_caching_enabled=True, # Critical for cost at this scale
)

result = await run_pipeline(
    input_raw="./docs",
    parallel_docs=10,            # High document parallelism
)
```

**Expected profile:**
- Speed: Maximum (high concurrency everywhere)
- Cost: Lower per document (large batches, prompt caching)
- Quality: Good (slightly larger contexts)

> **Warning:** At large scale, monitor Neo4j CPU, memory, and transaction logs. You may need to tune Neo4j database settings independently.

### Cost-Sensitive

Minimize API costs while maintaining acceptable quality.

```python
configure(
    llm=llm,
    llm_concurrency=2,            # Fewer parallel calls (no rush)
    extraction_batch_size=3,      # More pages per call
    normalization_batch_size=15,  # Larger normalization batches
    prompt_caching_enabled=True,  # Cache prompts (Bedrock)
)

result = await run_pipeline(
    input_raw="./docs",
    parallel_docs=3,              # Moderate parallelism
)
```

**Cost-saving strategies:**
- Larger extraction batches = fewer LLM calls per document
- Larger normalization batches = fewer LLM calls per table
- Prompt caching = reduced token costs on Bedrock
- Lower concurrency = no wasted retries from rate limiting

> **Note:** PDF OCR cost is fixed per page — every PDF goes through the Mistral OCR API. The `mistral_ocr_safe_max_*` settings only affect how a large PDF is chunked, not whether OCR runs.

### Speed-Sensitive

Minimize wall-clock time while maintaining acceptable cost.

```python
configure(
    llm=llm,
    llm_concurrency=16,          # Max parallel LLM calls
    graph_concurrency=30,        # Max graph throughput
    graph_sync_concurrency=25,   # Max sync throughput
    extraction_batch_size=1,     # Smaller batches = faster per call
    normalization_batch_size=5,  # Default batch size
    mistral_ocr_chunk_concurrency=4,  # Parallel OCR
    mistral_ocr_error_strategy="best_effort",  # Don't wait on failures
)

result = await run_pipeline(
    input_raw="./docs",
    parallel_docs=10,            # Max document parallelism
)
```

**Speed-optimization strategies:**
- Maximum concurrency at every layer
- Smaller extraction batches = faster individual LLM calls
- Parallel OCR chunks = faster PDF processing
- `best_effort` error strategy = no blocking on failures
- Higher `parallel_docs` = more documents in flight

---

## Deleting, Freezing and Restoring at Scale

`delete_document()`, `freeze_document()` and `restore_document()` call no LLM. On Neo4j, their limit is the **transaction memory**: the server caps the memory of all running transactions together (`dbms.memory.transaction.total.max`, a fixed size on Aura), and a transaction holds everything it writes or deletes until it commits. All three therefore work in bounded transactions, and their memory does not grow with the size of the operation.

| Operation | How the work is split | Tunable |
|---|---|---|
| `delete_document()`, `freeze_document()` | Documents 50 at a time; each delete commits every 1,000 nodes | No |
| `restore_document()` | Batches of `batch_size` rows, `concurrency` transactions in flight | `batch_size` (1000), `concurrency` (4) |

Measured on a local Neo4j 2026.08 with a synthetic folder of 732 documents (475,000 nodes, 520,000 relationships), transaction pool capped at 24 MiB:

| Operation | Peak transaction memory | Time |
|---|---|---|
| `freeze_document()` | 13 MiB | 41 s |
| `delete_document()` | 13 MiB | 10 s |
| `restore_document()`, defaults | 8 MiB (2 MiB per transaction in flight) | about 10,000 nodes per second |

Take the times as orders of magnitude: they depend on the server and on how much each document extracted.

What to expect on a large multi-tenant graph:

- **The cost of a delete or a freeze follows the documents selected, not the tenant.** The garbage collection only checks what the deleted extraction results pointed at: about 0.1 s for one document and 0.2 s for twenty, in a tenant of 140,000 extraction nodes.
- **`collect_orphans()` grows with the tenant.** It checks every `:Entity`, `:ModelInstance` and `:LabeledEntity` of the tenant, whatever there is to collect (0.2 to 0.5 s for those 140,000 nodes). Schedule it; do not call it after every operation. The same sweep runs when a call finishes an interrupted delete or freeze.
- **For a bulk operation that covers most of a tenant, the scoped collection is the slower of the two**: about 1.9 s against 0.6 s for 300 documents that were the whole tenant. It is a small part of the total (the freeze took 17 s).
- **Restore while an ingestion is running**: lower `concurrency` (down to 1) rather than `batch_size`. The restore and the ingestion lock the same shared nodes (catalog nodes, the tenant's `:ModelInstance` / `:LabeledEntity`), and contention, not memory, is what slows them down. See [Batch size and concurrency](document-freezing.md#batch-size-and-concurrency).
- **Large properties**, such as InfoUnits with tens of kilobytes of text, are the one thing that makes a restore transaction grow. Lower `batch_size` then.

Both `freeze_document()` and `restore_document()` log the duration of each phase at `INFO` level (`timings: …`), which tells export, upload, delete, garbage collection and rebuild apart.

---

## Monitoring and Diagnostics

### Pipeline Result Inspection

`run_pipeline()` returns a `PipelineResult` with structured per-stage metrics. Use these to identify bottlenecks.

```python
result = await run_pipeline(input_raw="./docs")

# Overall timing
print(f"Total: {result.total_duration_seconds:.1f}s")

# Per-stage timing
for stage_name in result.stages_executed:
    stage = getattr(result, stage_name)
    if stage:
        print(f"{stage_name}: {stage.duration_seconds:.1f}s, "
              f"{stage.total_processed} processed, {stage.total_failed} failed")
```

### Detailed Per-Stage Breakdown

```python
result = await run_pipeline(input_raw="./docs")

# Calculate stage percentages
total = result.total_duration_seconds
for stage_name in result.stages_executed:
    stage = getattr(result, stage_name)
    if stage and total > 0:
        pct = (stage.duration_seconds / total) * 100
        print(f"{stage_name:>20s}: {stage.duration_seconds:6.1f}s ({pct:5.1f}%)")
```

### Bottleneck Identification

| Symptom | Likely Bottleneck | Tuning Action |
| :--- | :--- | :--- |
| Stage 0 (preprocess) is the slowest stage | PDF conversion or OCR bottleneck | Increase `mistral_ocr_chunk_concurrency`, check Mistral API |
| Stage 1 (extraction) is the slowest stage | LLM concurrency too low | Increase `llm_concurrency` |
| Stage 2 (ingestion) is the slowest stage | Graph sync concurrency too low | Increase `graph_sync_concurrency` |
| Stage 3 (annotation) is the slowest stage | LLM concurrency too low | Increase `llm_concurrency` |
| Stage 4 (entity extraction) is the slowest stage | LLM concurrency too low | Increase `llm_concurrency` |
| High LLM costs per document | Batch sizes too small | Increase `extraction_batch_size` |
| OCR timeout errors | Large PDFs, low concurrency | Increase `mistral_ocr_chunk_concurrency` |
| Memory errors (OOM) | Too many parallel documents | Decrease `parallel_docs` |
| Graph connection pool exhausted | Graph concurrency too high | Decrease `graph_concurrency` |
| Rate limit errors (429) | LLM concurrency too high | Decrease `llm_concurrency` |
| Inconsistent extraction quality | Batch size too large | Decrease `extraction_batch_size` |

### Finding the Dominant Stage

The stage that consumes the most time is your primary bottleneck. Focus tuning efforts there:

```python
result = await run_pipeline(input_raw="./docs")

# Find the slowest stage
slowest = max(
    (getattr(result, name) for name in result.stages_executed),
    key=lambda s: s.duration_seconds if s else 0
)

print(f"Bottleneck: {slowest.stage} ({slowest.duration_seconds:.1f}s)")
```

### Monitoring Concurrency Saturation

If a stage is slow but you suspect concurrency is the issue, check if you're hitting semaphore limits:

```python
from scinr.newton import get_config

config = get_config()
print(f"LLM semaphore size: {config.llm_concurrency}")
print(f"Graph async semaphore: {config.graph_concurrency}")
print(f"Graph sync semaphore: {config.graph_sync_concurrency}")
```

If the LLM stage is slow and `llm_concurrency` is at its maximum, try increasing it. If the graph stages are slow and the semaphore is maxed, try increasing the relevant graph concurrency setting.

### Live Progress

`PipelineResult` tells you where the time went once the run is over. To see where documents pile up **while** it runs, pass a `ProgressTracker` and watch `running_by_stage`:

```python
import asyncio
from scinr.newton import ProgressTracker, run_pipeline

tracker = ProgressTracker()
task = asyncio.create_task(run_pipeline(input_raw="./data", parallel_docs=8, callbacks=[tracker]))
while not task.done():
    snap = tracker.snapshot()
    print(f"{snap.percent:5.1f}%  in progress by stage: {dict(snap.running_by_stage)}")
    await asyncio.sleep(5)
result = await task
```

If most of the `parallel_docs` slots sit in `annotation` / `entity_extraction`, the LLM is the bottleneck (`llm_concurrency`); if they sit in `ingestion`, look at the graph semaphores. `completed_by_stage` and the per-document `DocumentProgress` (`started_at` / `finished_at`) give the same picture per document.

A slow callback does not slow the pipeline down: events are queued and delivered by a separate task. An **async** callback that blocks internally (`requests`, `pymongo`, `time.sleep` inside an `async def`) does: it freezes the event loop the pipeline runs on. Write blocking callbacks as `ProgressCallback` (sync), which runs in its own thread. See [Progress Tracking](progress-tracking.md#sync-vs-async-callbacks).

---

## Provider-Specific Tuning

### AWS Bedrock

Bedrock is the primary supported provider with the most tuning options.

```python
from langchain_aws import ChatBedrockConverse

configure(
    llm=ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-6",
        region_name="us-east-1",
        max_tokens=65536,          # set on the model itself
    ),
    # Cheaper model for the JSON repair loop
    repair_llm=ChatBedrockConverse(model="us.anthropic.claude-haiku-3", region_name="us-east-1"),

    prompt_caching_enabled=True,   # critical for cost at scale
    prompt_family="claude",
    llm_concurrency=8,             # tuned for Bedrock rate limits
)
```

**Bedrock-specific tips:**
- **Prompt caching** is the single biggest cost reducer. Always keep it enabled.
- Pass a cheaper/faster model as `repair_llm=` (e.g. Claude Haiku) for JSON repair operations, saving cost on retries.
- Set `max_tokens` on the model you build. Too high wastes tokens; too low truncates responses.
- Check your account's **TPMS** (Tokens Per Minute) and **RPM** (Requests Per Minute) limits in the AWS Console.

### OpenAI

OpenAI has different rate limit characteristics and prompt requirements.

```python
from langchain_openai import ChatOpenAI
from scinr.newton import configure

configure(
    llm=ChatOpenAI(model="gpt-4o"),

    # Use gpt_reasoning family for o-series models
    prompt_family="gpt_reasoning",  # for o-series
    # prompt_family="generic",      # for gpt-4o, etc.

    # OpenAI rate limits vary by tier
    llm_concurrency=4,  # Start conservative
)
```

**OpenAI-specific tips:**
- **Rate limits** vary significantly by tier. Free tier is very restrictive; paid tiers are more permissive. Check your dashboard.
- Use `gpt_reasoning` prompt family for o-series models (o1, o3, etc.). These models require a specific message structure.
- Use `generic` prompt family for standard models (gpt-4o, gpt-4o-mini, etc.).
- Prompt caching is not available; consider larger batch sizes to compensate.

### Ollama (Local Models)

Local models have no rate limits but are hardware-bound.

```python
from langchain_ollama import ChatOllama
from scinr.newton import configure

configure(
    llm=ChatOllama(model="llama3"),

    # No rate limits, but hardware-bound
    llm_concurrency=2,  # Start low; increase if GPU has headroom

    # Generic prompt family for local models
    prompt_family="generic",

    # Prompt caching not applicable
    prompt_caching_enabled=False,
)
```

**Ollama-specific tips:**
- **No rate limits** — you can set `llm_concurrency` as high as your hardware allows.
- **GPU-bound** — each concurrent LLM call consumes GPU memory. Start with `llm_concurrency=2` and increase if you have headroom.
- **CPU-bound** — if running on CPU, keep `llm_concurrency=1` to avoid context-switching overhead.
- **Model size matters** — larger models (70B+) may only support 1 concurrent call on consumer hardware.
- Prompt caching is not applicable for local models.

---

## Advanced Tuning Patterns

### Two-Tier Configuration

Use different concurrency settings for different pipeline phases by reconfiguring between runs:

```python
from langchain_ollama import ChatOllama
from scinr.newton import configure, run_pipeline

llm = ChatOllama(model="llama3")

# Phase 1: Preprocess + Extraction (LLM-heavy)
configure(
    llm=llm,
    llm_concurrency=16,           # Max LLM calls for extraction
    graph_concurrency=5,          # Minimal graph load (not used yet)
)
result1 = await run_pipeline(
    input_raw="./docs",
    extraction_output_dir="./data/extracted/",
    stages=["preprocess", "extraction"],
    parallel_docs=10,
)

# Phase 2: Ingestion (graph-heavy)
configure(
    llm=llm,
    llm_concurrency=2,            # Minimal LLM (not used)
    graph_concurrency=25,         # Max graph concurrency for ingestion
    graph_sync_concurrency=20,
)
result2 = await run_pipeline(
    ingestion_input_dir="./data/extracted/",
    stages=["ingestion"],
    parallel_docs=10,
)

# Phase 3: Annotation + Extraction (LLM-heavy again)
configure(
    llm=llm,
    llm_concurrency=16,           # Max LLM calls
    graph_concurrency=15,         # Moderate graph load
)
result3 = await run_pipeline(
    stages=["annotation", "entity_extraction"],
    document_names_dir="./data/extracted/",
    parallel_docs=10,
)
```

### Adaptive Concurrency

Dynamically adjust concurrency based on pipeline feedback:

```python
import asyncio
from langchain_ollama import ChatOllama
from scinr.newton import configure, run_pipeline

async def adaptive_run(input_dir: str, max_docs: int = 100) -> None:
    llm = ChatOllama(model="llama3")
    # Start conservative
    configure(
        llm=llm,
        llm_concurrency=4,
        graph_concurrency=10,
    )

    # Process a small batch first
    result = await run_pipeline(
        input_raw=input_dir,
        parallel_docs=3,
    )

    # Analyze results
    for stage_name in result.stages_executed:
        stage = getattr(result, stage_name)
        if stage and stage.total_failed == 0:
            # No failures — safe to increase concurrency
            pass
        elif stage and stage.total_failed > 0:
            # Failures detected — keep conservative settings
            print(f"Warning: {stage_name} had failures. "
                  f"Keeping conservative concurrency.")
            return

    # If first batch was clean, increase concurrency for the main run
    configure(
        llm=llm,
        llm_concurrency=12,
        graph_concurrency=20,
    )

    result = await run_pipeline(
        input_raw=input_dir,
        parallel_docs=8,
    )

    print(f"Adaptive run complete: {result.success}")
```

### Batch Processing with Progress Tracking

To follow a single large run, pass a `ProgressTracker` (see [Live Progress](#live-progress) and [Progress Tracking](progress-tracking.md)) — the run reports its own progress per document and stage, so you do not need to split it. Batching remains useful to bound how much one run holds, to commit work in steps, or to restart from the last finished batch. Combined with a tracker per batch:

```python
import asyncio
from pathlib import Path
from langchain_ollama import ChatOllama
from scinr.newton import ProgressTracker, configure, run_pipeline

async def batch_run(input_dir: str, batch_size: int = 20) -> None:
    llm = ChatOllama(model="llama3")
    configure(
        llm=llm,
        llm_concurrency=8,
        graph_concurrency=15,
        parallel_docs=5,
    )

    files = list(Path(input_dir).rglob("*"))
    files = [f for f in files if f.is_file()]

    total = len(files)
    processed = 0

    for i in range(0, total, batch_size):
        batch = files[i:i + batch_size]
        batch_dir = f"./temp_batch_{i // batch_size}"
        Path(batch_dir).mkdir(exist_ok=True)

        # Copy batch files to temp directory
        for f in batch:
            import shutil
            shutil.copy(f, batch_dir)

        tracker = ProgressTracker()
        task = asyncio.create_task(run_pipeline(
            input_raw=batch_dir,
            parallel_docs=5,
            callbacks=[tracker],
        ))
        while not task.done():
            print(f"  batch {i // batch_size + 1}: {tracker.snapshot().percent:.1f}%")
            await asyncio.sleep(5)
        result = await task

        processed += len(batch)
        snap = tracker.snapshot()
        print(f"Batch {i // batch_size + 1}: "
              f"{processed}/{total} files, "
              f"{snap.documents_failed} failed "
              f"({result.total_duration_seconds:.1f}s)")

        # Clean up temp directory
        import shutil
        shutil.rmtree(batch_dir)
```

---

## See Also

- **[Configuration](../configuration.md)** — Complete reference for `configure()`, environment variables, and all settings.
- **[Running the Pipeline](running-pipeline.md)** — Full `run_pipeline()` reference including `parallel_docs` and other parameters.
- **[Architecture](../architecture.md)** — Detailed walkthrough of concurrency layers, semaphores, and async design.
- **[Tabular Pipeline](tabular-pipeline.md)** — Tabular normalization performance and `normalization_batch_size` tuning.
- **[Custom Models](custom-models.md)** — Defining extraction models that affect annotation and extraction stage performance.
- **[Document Deletion](document-deletion.md)** and **[Document Freezing](document-freezing.md)** — Bounded transactions, garbage collection, and the restore's `batch_size` / `concurrency`.
- **[Progress Tracking](progress-tracking.md)** — Live progress per document and stage with `ProgressTracker` or your own callbacks.
- **[Pipeline API](../api/pipeline.md)** — Auto-generated docstring for `run_pipeline()`.
- **[Results API](../api/results.md)** — Auto-generated documentation for `PipelineResult`, `StageResult`, and `DocumentResult`.
