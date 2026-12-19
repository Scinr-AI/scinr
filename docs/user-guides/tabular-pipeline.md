# Tabular Pipeline

The tabular pipeline is a **complete alternative path** to the standard Stages 0-4 of `scinr.newton`. It processes `.csv`, `.xlsx`, and `.xls` files directly — reading headers, mapping columns to extraction model fields, instantiating Pydantic models from row data, and writing structured graph subgraphs to the graph database.

This is the definitive reference for the tabular pipeline. Every aspect of file discovery, header normalization, column mapping, model instantiation, normalization integration, and graph output is documented here.

!!! note "LLM setup"
    The tabular pipeline calls an LLM for theme classification, model decision
    and column mapping, so it needs `configure(llm=...)` (if `llm` is omitted and the env var
    `MODEL_ID` is set, a Bedrock model is built from it). The examples use a local open-source model via
    [Ollama](https://ollama.com/) (`pip install "scinr[ollama]"`, then
    `ollama pull llama3`):

    ```python
    from langchain_ollama import ChatOllama
    llm = ChatOllama(model="llama3")   # or any LangChain BaseChatModel
    ```

---

## 1. Introduction

### What the tabular pipeline is

The tabular pipeline takes structured tabular files (CSV, XLSX) and converts each row into typed Pydantic model instances, which are then written as `:ModelInstance` and `:LabeledEntity` nodes in the graph. It bypasses the document-oriented Stages 0-4 entirely, using a dedicated LangGraph workflow instead:

```
load_sheets → prepare_sheet → classify_theme → decide_model → map_columns → write_tabular → (loop for next sheet)
```

When `decide_model` finds no model, it is repeated with an alternative theme (`next_theme`, see [§2.2](#22-per-sheet-processing)).

### How it differs from the unstructured pipeline

The standard pipeline (Stages 0-4) is designed for unstructured documents (PDF, DOCX). It converts files to intermediate representations, extracts document structure via LLM, ingests a hierarchical graph of `:Document` and `:StructureNode` nodes, annotates each section with a model, and extracts entities from free text.

The tabular pipeline replaces this entire flow for structured data:

| Aspect | Unstructured Pipeline (Stages 0-4) | Tabular Pipeline |
| :--- | :--- | :--- |
| **Input** | PDF, DOCX | CSV, XLSX |
| **Stages** | 0 → 1 → 2 → 3 → 4 | Direct (bypasses 0-4) |
| **Internal flow** | Sequential stages with intermediate files | LangGraph StateGraph per file |
| **Document hierarchy** | Full hierarchy (`:Document` → `:StructureNode` tree) | `:Document` + `:Table` + `:Row` (flat per sheet) |
| **Model selection** | LLM annotation per structure node (Stage 3) | LLM column mapping per sheet |
| **Entity extraction** | LLM extracts from free text per section | Column values mapped to model fields directly |
| **LLM calls** | One per section (annotation) + one per section (extraction) | Three per sheet: classify theme, decide model, map columns (one more `decide_model` per alternative theme tried) |
| **Normalization** | Optional (LLM hint via `description=`) | **Primary use case** for `normalization_model` fields |
| **Graph output** | `:Document` + `:StructureNode` tree + entities | `:Document` + `:Table` + `:Row` + `:ModelInstance` + `:LabeledEntity` |

### When to use it

Use the tabular pipeline when:

- Your source data is **already structured** in tabular format (CSV, XLSX).
- You have a known extraction model that can receive column values directly.
- You need **LLM-based normalization** of raw column values into structured nested models (the `normalization_model` mechanism).
- You want to avoid the overhead of document conversion, structure extraction, and free-text entity extraction.

---

## 2. Pipeline Architecture

### 2.1 LangGraph StateGraph

> **Names.** A tabular file's `:Document` name and `doc_path` keep the extension (`sub/ventas.csv`, `ventas.xlsx`), and each sheet's stored page is named `{file name}_{sheet}` (`ventas.xlsx_Hoja1`). Documents ingested before 0.5.0 keep their extension-less names.

The tabular pipeline uses a LangGraph `StateGraph` that processes one file at a time, iterating over its sheets (CSV files have one sheet; XLSX files can have multiple):

```
┌─────────────┐
│ load_sheets │  Read file, build previews, store pages
└──────┬──────┘
       │
       ▼
┌───────────────┐
│ check_done? ──┼──── end ──► END
└──────┬────────┘
       │ more sheets
       ▼
┌───────────────┐
│ prepare_sheet │  Load current sheet data
└──────┬────────┘
       │
       ▼
┌────────────────┐
│ classify_theme │  LLM Call 0: detect thematic domain
└──────┬─────────┘
       │
       ▼
┌───────────────┐
│ decide_model  │  LLM Call 1: select best extraction model
└──────┬────────┘  no model and alternative themes left:
       │           next_theme → decide_model again
       ▼
┌───────────────┐
│ map_columns   │  LLM Call 2: map columns → model fields
└──────┬────────┘
       │
       ▼
┌───────────────┐
│ write_tabular │  Write Table + Row subgraph + entities to the graph
└──────┬────────┘
       │
       ▼
┌───────────────┐
│ check_done? ──┼──── end ──► END
└───────────────┘
       │ more sheets
       └──────► loop back to prepare_sheet
```

### 2.2 Per-sheet processing

Each sheet goes through three LLM calls:

1. **`classify_theme`** — The LLM examines column headers and a data preview to classify the sheet's thematic domain (e.g., `"pharmaceutical_quality"`). This narrows the model catalog to the relevant theme. The same call also proposes up to two **alternative themes** (`alternative_themes`, most likely first); the ones that are not registered themes or repeat the main theme are discarded.

2. **`decide_model`** — The LLM receives the sheet preview (headers + up to 5 representative rows as Markdown) and the catalog of models from the classified theme. It selects the best `AnnotationDecision` (primary model class, optional complementary models, supplementary fields).

   If it returns no model (`matched_model_class` is `None`) and alternative themes are left, the `next_theme` node switches the sheet to the next one and `decide_model` runs again with that theme's catalog, until a model is found or the alternatives run out (then the sheet is written as `GenericTabularRow`, as before). A sheet that finds its model at the first theme costs no extra call; each alternative tried costs one more `decide_model` call. The themes offered, in order, are stored on the `ModelDecision` node as `tried_themes` (the last one is the `theme` of the `:Table` and its rows). A failed decision (parse error after repair) is not retried.

3. **`map_columns`** — The LLM maps each column header to a field in the selected model, producing a `ColumnMapping` with confidence scores and notes. Unmapped columns are tracked separately and stored on the `ModelDecision` ([§6.3](#63-column-to-field-mapping-llm-call-2)).

After mapping, `write_tabular` instantiates Pydantic models from each row, runs normalization (if enabled), and writes the complete subgraph to the graph.

### 2.3 Validation and outcome of each file

Before anything is stored, `run_tabular_pipeline()` scans each file (headers, row count and preview — the same scan `load_sheets` then reuses, so the file is not read twice). A file is **skipped** when:

- it cannot be read: binary content in a `.csv` (for example an AppleDouble `__MACOSX/._name.csv` from a macOS zip), a `.csv` whose encoding cannot be detected or that is not valid in the detected one, a corrupt workbook, or an `.xls` file;
- none of its sheets has a data row (empty file, header only).

A skipped file stores no raw file and creates no `:Document`. Files are judged only by extension and content; there is no list of names or folders to ignore.

Every other file gets its `:Document` and goes through the graph. Its `DocumentResult` in `result.tabular.documents` counts **sheets** in `nodes_processed` and **sheets and rows** in `nodes_failed`:

| Outcome | `nodes_processed` | `nodes_failed` | Progress status |
| :--- | :--- | :--- | :--- |
| Every sheet written, no errors | tables written | `0` | `"success"` |
| Some tables written, some sheets or rows failed | tables written | sheets with errors + rows not written | `"partial"` |
| No table written (every sheet failed, or an unexpected error) | `0` | sheets with errors (at least `1`) | `"failed"` |
| Skipped (unreadable / no data rows) | `0` | `0` | `"skipped"` |

A row that cannot be written (the graph rejected it, or a connection wait timed out after the retries) used to be logged and forgotten, so a file could report `"success"` with rows missing. It now counts once in `nodes_failed`, whatever number of its columns failed. The text of each error stays in `DocumentResult.errors`.

`StageResult.errors` gets **one summary line per file with losses**, made only of positions, counts and exception types, never file names or cell content (the errors of a database may carry both): for example `file 3 of 19: table written, 2 of 8 rows not written; error types: RuntimeError x2`, or `file 5 of 19: no table written; ...` when the `:Document` or the tables were not created.

`StageResult.success` is `False` as soon as one file has `nodes_failed > 0`. With `run_pipeline(on_partial_failure="abort")` on a mixed folder, that stops the other documents. See [Progress Tracking](progress-tracking.md#tabular-files) for the events each file emits.

---

## 3. Running the Tabular Pipeline

### 3.1 Via `run_pipeline()` — Auto-Detection

When `run_pipeline()` receives an `input_raw` directory containing tabular files, it automatically routes them to the tabular pipeline alongside the standard Stages 0-4:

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
    )

    # Auto-detection: CSV/XLSX files in input_raw are processed by tabular pipeline
    # PDF/DOCX files are processed by Stages 0-4
    result = await run_pipeline(input_raw="./mixed_data")

    # Inspect tabular results
    if result.tabular:
        print(f"Tabular: {result.tabular.total_processed} tables written, "
              f"{result.tabular.total_failed} sheets failed")

asyncio.run(main())
```

### 3.2 Via `run_pipeline()` — Tabular Only

To process **only** tabular files (skipping Stages 0-4 entirely):

```python
# Tabular-only pipeline
result = await run_pipeline(
    input_raw="./tabular_data",
    stages=["tabular"],
)
```

> **Important:** `"tabular"` cannot be combined with other stages in the `stages=` list. When you set `stages=["tabular"]`, it runs exclusively. When you omit `"tabular"` from `stages` (the default), tabular files in `input_raw` are auto-detected and processed automatically alongside the main pipeline.

### 3.3 Via `run_tabular_pipeline()` — Direct Call

For full control, call the tabular pipeline directly:

```python
from langchain_ollama import ChatOllama
from scinr.newton import configure, run_tabular_pipeline

async def main():
    configure(
        llm=ChatOllama(model="llama3"),
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="your_password",
        neo4j_database="neo4j",
    )

    result = await run_tabular_pipeline(
        input_raw="./tabular_data",
        parallel_docs=4,
        tabular_extensions={".csv", ".xlsx"},
        tabular_delimiter=",",
    )

    print(f"Success: {result.success}")
    print(f"Tables written: {result.total_processed}")

asyncio.run(main())
```

### 3.4 Full Signature

```python
async def run_tabular_pipeline(
    input_raw: str,
    update_mode: bool = False,
    parallel_docs: int = 1,
    tabular_extensions: set | None = None,
    tabular_delimiter: str | None = None,
    tabular_header_row: int | None = None,
    tabular_header_rows: int | None = None,
    tenant_id: str | None = None,
    created_by_user_id: str | None = None,
    job_id: str | None = None,
    *,
    files: Sequence[tuple[Path, int]] | None = None,
    emitter: _ProgressEmitter = _NULL_EMITTER,
    batch_version: int | None = None,
) -> StageResult
```

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `input_raw` | `str` | *(required)* | Folder containing raw tabular files (searched recursively). |
| `update_mode` | `bool` | `False` | If `True`, wipe existing Table/Row subgraph and re-insert at the same version. |
| `parallel_docs` | `int` | `1` | Maximum number of files to process concurrently. Default is 1 (sequential). |
| `tabular_extensions` | `set[str] \| None` | `{".csv", ".xlsx", ".xls"}` | File extensions to treat as tabular. |
| `tabular_delimiter` | `str \| None` | `None` | Field delimiter for CSV files. When `None`, auto-detected ([§4.3](#43-custom-delimiter)). |
| `tabular_header_row` | `int \| None` | `None` | 1-based row of the file where the header starts. `None` detects it ([§5.1](#51-header-preamble-and-width)). Applies to every sheet of every file of the call. |
| `tabular_header_rows` | `int \| None` | `None` | How many rows make up the header (their cells are joined with ` / `). `None` is one row, or two when an XLSX header has merged cells over a second row. Applies to every sheet of every file of the call. |
| `tenant_id` | `str \| None` | `None` | Tenant owning every document created (`None` = public). |
| `created_by_user_id`, `job_id` | `str \| None` | `None` | Provenance metadata written onto every `:Document` created. |
| `files` | `Sequence[tuple[Path, int]] \| None` | `None` | Files already discovered, each with its `document_index` for progress events. `None` discovers them under `input_raw`. Used by `run_pipeline()`. |
| `emitter` | internal | no-op | Progress emitter; `run_pipeline()` passes its own. |
| `batch_version` | `int \| None` | `None` | Batch version already resolved by the caller. `run_pipeline()` resolves one version for the whole run (tabular files and documents) and passes it here, so a folder shared by both is not split across two versions. `None` resolves it from this call's tabular paths and `tenant_id`. |

---

## 4. File Discovery

### 4.1 Default Extensions

The pipeline searches recursively in `input_raw` for files with these extensions (case-insensitive):

| Extension | Format | Support |
| :--- | :--- | :--- |
| `.csv` | Comma-separated values | Full (auto-delimiter detection) |
| `.xlsx` | Excel 2007+ | Full (multi-sheet support) |
| `.xls` | Excel 97-2003 | **Not supported** — raises `ConversionError` |

> **Note:** `.xls` files (Excel 97-2003 binary format) are not supported by `openpyxl`. If discovered, the pipeline raises a `ConversionError` with instructions to convert the file to `.xlsx` first.

### 4.2 Custom Extensions

Extend the set of recognized extensions:

```python
# Include .tsv and .dat files as tabular data
result = await run_pipeline(
    input_raw="./data",
    tabular_extensions={".csv", ".tsv", ".dat", ".xlsx"},
)
```

Custom extensions are passed through to the tabular agent. If the extension is not `.csv` or `.xlsx`, the reader will raise a `ValueError` for unsupported formats.

### 4.3 Custom Delimiter

Force a specific delimiter for CSV files:

```python
# Force tab-delimited CSV processing
result = await run_pipeline(
    input_raw="./data",
    tabular_delimiter="\t",
)
```

When `tabular_delimiter` is `None` (default), the delimiter is detected from the first 50 non-empty records: for each of `,`, `;`, `\t` and `|` the fields per record are counted, and the candidate whose field count is stable (at least 80 % of the records that have several fields agree) wins; `csv.Sniffer` breaks a tie. A file in which no candidate is stable (a short or ragged file, or a title above the header) uses the candidate that splits the most records, provided it splits the first record or at least 75 % of them. When no candidate splits the file at all, it is read as **one column** and nothing is split. The delimiter chosen (`""` for one column) is logged at `DEBUG` and is available as `SheetScan.delimiter`.

Pass `tabular_header_row` / `tabular_header_rows` when the header is not where the detection looks for it:

```python
# The table starts at row 4 and has a two-row header (rows 4 and 5)
result = await run_tabular_pipeline(
    input_raw="./tabular_data",
    tabular_header_row=4,
    tabular_header_rows=2,
)
```

Both must be positive integers (`ValueError` otherwise). They apply to every sheet of every file of the call.

---

## 5. File Reading and Header Normalization

### 5.1 Header, preamble and width

The reader keeps what the file says. These rules are the same for CSV and XLSX:

1. **Header.** It is the first row that is not *sparse*: a row with at least half as many cells with text as the typical width of the (up to 10) rows below it. The rows above it are the **preamble** (a title, a report line, the date of the export): they are not data rows. The preamble goes to the LLM as a `<preamble>` block in `classify_theme`, `decide_model` and `map_columns`, is stored on the `:Table` node (`preamble`, one source row per line, cells joined with ` | `) and is counted in `losses["preamble_rows"]`. A sheet without a sparse row above the table has no preamble: row 1 is the header, as before. Set `tabular_header_row` when the detection is wrong.
2. **Multi-row header.** `tabular_header_rows=N` joins the cells of N rows with ` / ` (`Sales / Q1`). Without it, an XLSX whose first header row has merged cells over a second row that fills every merged column is read as a two-row header.
3. **Nothing is trimmed.** The width of a sheet is that of its widest row. A column beyond the header gets the name `col_N` (CSV) or its column letter (XLSX), and so does a header cell without text. Short CSV records are padded with empty cells. Previously a row longer than the header lost its extra cells without notice. They are counted in `losses["extra_columns"]` (columns beyond the header) and `losses["ragged_rows"]` (CSV rows whose length differs from the header's).
4. **Headers never collide.** A repeated name gets `_2`, `_3`, ... and a suffix that is already taken by another header is skipped:

```python
# Example: CSV with duplicate headers
# Name, Code, Name, Value
# A, X, B, Y
#
# After deduplication:
# headers = ["Name", "Code", "Name_2", "Value"]
```

5. **Rows.** Empty rows are skipped; the other rows are streamed in file order. Each keeps the line (CSV) or row (XLSX) of the file it came from: it is written as the `source_row` property of the `:Row` node. The identifiers do not change: the n-th data row is still `row_n`, whatever its `source_row`.
6. **Text.** Cell values are strings with the whitespace at both ends removed. In the Markdown of a row (`InfoUnit.description`) a `|` in a value is written `\|` and a line break `<br>`, so a cell cannot split the table.

### 5.2 CSV Reading

The CSV is streamed once (never loaded as a whole text):

1. **Encoding.** A BOM decides (UTF-8, UTF-16, UTF-32). Without one, the file is UTF-8 when its first MiB is valid UTF-8; otherwise the encoding is detected with `charset-normalizer` (a direct dependency). On short Western text the detector often ranks the look-alike Latin code pages (Windows-1250) first, and then Windows-1252 is used when it is among the candidates, so `ñ` stays `ñ`. A Central-European file that is read as Windows-1252 must be re-saved as UTF-8. The file is decoded strictly: a byte that does not decode is an error (`ConversionError` naming the file and the line), never a replacement character. The encoding chosen is `SheetScan.encoding`.
2. **Binary files.** A NUL byte without a UTF-16/32 BOM makes the file "binary content" and it is skipped ([§2.3](#23-validation-and-outcome-of-each-file)).
3. **Delimiter.** See [§4.3](#43-custom-delimiter).
4. **Fields.** The limit of the size of a field is the platform maximum, so a cell of several hundred KB is read.

### 5.3 XLSX Reading

XLSX files are read via `openpyxl` in `read_only=True, data_only=True` mode, for every worksheet, plus a pass over the sheet XML for what `openpyxl` does not expose. The reader keeps:

- **The value that is shown.** Dates are ISO (`2024-03-01`, with the time when it is not midnight), percentages as shown (`7.5%`), zero-padded numbers as shown (`00123`), whole numbers without `.0` or an exponent.
- **Formulas.** The formula is a note of the cell: `<formula>=A2*2</formula>`. When the file has no cached value for it (it was never calculated, for example one written by a library) the cell is empty and `losses["formulas_without_value"]` counts it.
- **Merged cells.** The value of the top-left cell is copied to the others, marked `<merged from="A9">`; the copies do not count as content.
- **Comments and hyperlinks.** `<comment author="...">text</comment>`, and `[text](url)` (or `<link>url</link>` when the cell has no text).
- **Hidden content.** Cells in hidden rows or columns are marked `<hidden>`; a hidden sheet is read and the `:Table` node gets `hidden = true`.
- **List validations** (drop-downs with a literal list): the allowed values go to the LLM as `<column_context>` for the column.
- A wrong `<dimension>` in the sheet no longer hides rows: the real extent of the sheet is read.

The notes are written after the value of the cell in the Markdown of the row and in the preview the LLM sees; the prompts include a legend of the tags. A part of the workbook that cannot be read (a corrupt comments part) is logged and treated as absent.

Each worksheet becomes a separate `TabularSheet` entry, processed independently through the LangGraph. Empty worksheets are skipped.

### 5.4 What is counted as lost

Everything the pipeline cannot keep as data is counted in `DocumentResult.losses` (and flags the document in `has_omissions`):

| Key | Meaning |
| :--- | :--- |
| `preamble_rows` | Rows above the header (kept as context, not as data). |
| `extra_columns` | Columns beyond the header (named `col_N` / letter). |
| `ragged_rows` | CSV rows with more or fewer cells than the header. |
| `formulas_without_value` | XLSX formulas with no cached value: the cell is empty. |
| `unmapped_columns` | Columns that the column mapping does not take into a model field (only on sheets where a model matched). |

### 5.5 Preview Generation

For LLM calls (classify_theme, decide_model, map_columns), the pipeline generates a preview of up to 5 representative rows:

- **≤ 5 rows:** all rows included.
- **> 5 rows:** rows at indices 0, ~25%, ~50%, ~75%, and last row.

The preview is rendered as a GFM Markdown table for LLM context.

### 5.6 Memory: rows are streamed, not held in the graph state

The pipeline never keeps a sheet's data rows in memory. `load_sheets` only *scans* each sheet (headers, row count and the preview above — a sheet with more than 5 rows is read twice to pick the preview rows), so the LangGraph state carries no rows. The rows are re-read from the source file in batches of 500 when the sheet is written, so the memory of the write path depends on the batch, not on the number of rows. With normalization enabled the file is read in three sequential passes (scan the normalization keys → normalize the unique keys → write). Memory is O(batch + unique normalization keys); time and LLM calls still grow with the number of unique values.

> **The source file must not be modified while it is being processed:** it is read several times, and the passes must see the same rows.

The materialising helpers `read_csv()`, `read_xlsx()` and `read_tabular_file()` still exist and return `all_rows`; the streaming API is `scan_tabular_file()` and `iter_sheet_batches()`.

---

## 6. Column Mapping

### 6.1 Theme Classification (LLM Call 0)

Before model selection, the pipeline classifies the sheet's thematic domain. The LLM receives:

- Document name and sheet name.
- All column headers.
- Preview rows as Markdown table.

Output: a `ThemeClassification` with the detected theme path, a justification and up to two `alternative_themes` (validated against the theme registry). On any failure, falls back to `"default"` (never crashes the graph).

### 6.2 Model Decision (LLM Call 1)

The LLM receives:

- The catalog of models from the classified theme (class docstrings, field descriptions).
- Sheet preview as Markdown (headers + up to 5 rows).
- Total row count.

Output: an `AnnotationDecision` containing:
- `matched_model_class` — the primary extraction model class name.
- `complementary_models` — optional additional models to extract alongside.
- `supplementary_fields` — optional additional fields to include.
- `confidence` — the LLM's confidence level.
- `justification` — reasoning for the decision.

If no model matches, `matched_model_class` is `None` and all columns are mapped to `__extra__` (stored as raw data without model instantiation).

### 6.3 Column-to-Field Mapping (LLM Call 2)

The LLM receives:

- The selected model class and its full schema.
- Sheet preview as Markdown.
- All column headers.

Output: a `ColumnMapping` containing:
- `mappings` — list of `ColumnFieldMapping` entries (column name → model field name, with confidence and notes).
- `unmapped_columns` — columns that could not be mapped to any field.

The mapping is stored on the sheet's `ModelDecision` node, so a query can tell which column fed which field: `column_mapping` is a JSON text `{"column": [{"field": "...", "target_model": "...", "confidence": "high"}]}` and `unmapped_columns` a list with the columns that no field takes (those mapped to `__extra__` or with `confidence == "low"`, or absent from the mapping). Both are stored only for sheets where a model matched; the number of unmapped columns is added to `losses["unmapped_columns"]`.

Each mapping entry:

```python
class ColumnFieldMapping:
    column_name: str          # Original column header
    model_field_name: str     # Target field in the extraction model
    confidence: str           # "high", "medium", "low"
    notes: str                # Explanation of the mapping
```

### 6.4 Mapping Fallbacks

If the LLM mapping fails entirely (parse error + repair loop exhaustion), all columns are mapped to `__extra__` with `confidence="low"`. This ensures the pipeline never crashes — data is still stored, just without model structuring.

---

## 7. Model Instantiation

### 7.1 Row-to-Model Conversion

After column mapping, each data row is converted into a Pydantic model instance:

1. The column mapping defines which column value goes to which model field. Entries with `confidence == "low"` and entries mapped to `__extra__` are skipped, as are fields that the primary model does not declare (with a warning).
2. The non-empty cell values (already stripped by the reader) are assembled per field. Several columns mapped to one field are combined (see [§7.4](#74-combining-values-when-multiple-columns-map-to-the-same-field)).
3. The primary model, each complementary model and the supplementary fields are built with **`model_construct()`**, and so is the composite that holds them.

### 7.2 No validation: no `post` functions, no type conversion

`model_construct()` skips Pydantic validation entirely, so a row instance is **never validated**:

- **No type conversion:** a value for an `int`, `float`, `date` or `Enum` field stays the cell's text. Declare tabular fields as `str` / `list[str]`, or use a `normalization_model` field (§8), the only step that validates a value in this pipeline.
- **No validators and no normalization functions:** `@field_validator` / `@model_validator` never run, and neither do the `post` functions of a [theme spec](theme-specs.md#normalization-functions) (they are validators). A document's extraction runs them (`model_validate`); a spreadsheet row does not.
- **Required fields** that no column fills stay unset, and `extra="forbid"` is not enforced (the fields the primary model does not declare were dropped in step 1).
- **Unmapped columns** (listed in `ColumnMapping.unmapped_columns`, mapped to `__extra__` or with `confidence == "low"`) are not part of the instance. A sheet for which no model matches is written row by row without a model (`GenericTabularRow`).

To see what a theme would produce from a spreadsheet before ingesting it (the chosen model, the column mapping, the first rows as the instances above and their normalizations), use the [tabular dry run](theme-specs.md#dry-run-of-a-tabular-file): `dry_run_tabular()` writes nothing and flags `post_steps_skipped` when the sheet's models declare `post` functions.

### 7.3 Complementary Models

When the `AnnotationDecision` includes complementary models, the pipeline resolves them and composes a composite schema. Each row can produce instances of the primary model and all complementary models simultaneously.

### 7.4 Combining Values When Multiple Columns Map to the Same Field

It is common for the LLM column mapping (`map_columns`) to map **two or more columns to the same model field** — for example, when a sheet does not have a clean 1:1 header-to-field correspondence and the LLM reasonably assigns overlapping columns to the same target. When this happens, the pipeline **combines** the values instead of silently letting the last-processed column overwrite the field.

**Combination logic — applies only to `str` and `list[str]` fields:**

1. Every non-empty value routed to the same field is collected, in the order the LLM emitted the corresponding entries in `ColumnMapping.mappings` — **not** the column's left-to-right position in the source file.
2. Repeated values are dropped: a value is discarded only when an earlier one is **identical** to it once the whitespace is collapsed (case matters). A value that is merely contained in another (`"500 mg"` inside `"Amox 500 mg"`) is information of its own and is kept. Before 0.8.0 contained values were dropped.
3. The surviving values are combined:
   - **`str` fields:** joined with `"; "` as the separator.
   - **`list[str]` fields:** appended as separate list elements (no string concatenation).
4. Empty values (`""`, whitespace-only) never participate — they are filtered out before deduplication even starts.

**Example:**

Three columns — `"Drug"`, `"Strength (mg)"`, `"Unit"` — are all mapped to the same field (e.g. `product_description: str`). For a given row:

```
"Drug"           → "Amox 500 mg"
"Strength (mg)"  → "500 mg"
"Unit"           → "mg"
```

The three values are different, so all of them are kept. The final value written to `product_description` is:

```
"Amox 500 mg; 500 mg; mg"
```

If a column repeated `"Amox 500 mg"`, the repeat would be dropped. If the field were `list[str]` instead of `str`, the same dedup applies, but the surviving values are appended as list elements rather than joined into a single string.

**Any other field type (`int`, `float`, `bool`, `date`, `datetime`, `Enum`, nested submodels, …):**

The combine/dedup logic described above applies **only** to `str` and `list[str]` fields. For every other field type, the pipeline does **not** attempt to merge multiple column values — it keeps the **last** value it processes (the pre-existing "last write wins" behavior) and emits a **warning** in the logs. No exception is raised and the pipeline never crashes because of this, but values from earlier-processed columns mapped to that field are silently discarded.

> **⚠️ Model design recommendation:** because of this asymmetry, **extraction models intended for the tabular pipeline should declare every mappable field as `str` or `list[str]`.** If a field genuinely needs a non-string type (a parsed `int`, a `date`, a validated `Enum` member, etc.), **do not** try to solve it with a `@model_validator`/`@field_validator` on the model — every row instantiation in the tabular pipeline uses `model_construct(**kwargs)` (never a normal constructor call), and `model_construct()` unconditionally skips **all** Pydantic validators, in every mode (`"before"`, `"after"`, `"wrap"`). A validator added for this purpose will simply never execute in the tabular pipeline; the field will silently stay a raw string. The only mechanism that actually performs real Pydantic validation/coercion in this pipeline today is the existing LLM-based normalization system: wrap the value in a **nested Pydantic submodel** and mark it `json_schema_extra={"normalization_model": True, ...}` (see **[§8.1](#81-the-normalization_model-mechanism)**) — the `NormalizationEngine` fills it via `with_structured_output()` + `TypeAdapter(...).validate_python(...)`, which is real validation, applied to the nested submodel. See **[Custom Models](custom-models.md)** and the model-creation `AGENTS.md` §4.7 for the full explanation and a worked example.

**Determinism and configuration:**

- Combination order follows the order of entries for that field in `ColumnMapping.mappings` — i.e., the order the LLM emitted the mappings, not the column's position in the source file.
- This behavior is **always active**; there is no `configure()` flag to disable it. Given the same row values and the same column mapping, the combined result is always the same.

---

## 8. Normalization Integration

### 8.1 The `normalization_model` Mechanism

The `normalization_model` field annotation is the **primary feature** of the tabular pipeline. It enables LLM-based normalization of raw column values into structured nested models:

```python
from pydantic import Field
from scinr.newton.models.base import ExtractionModel


class NormalizedSubstance(ExtractionModel):
    """Structured, normalized substance data."""

    substance_name: str | None = Field(
        default=None,
        description="Canonical substance name.",
    )
    substance_type: str | None = Field(
        default=None,
        description="Type: API, excipient, preservative, etc.",
    )
    cas_number: str | None = Field(
        default=None,
        description="CAS registry number, if present.",
    )


class ProductRecord(ExtractionModel):
    """A single product record from a product catalogue CSV."""

    product_name: str = Field(
        ...,
        description="Product name from the 'Name' column.",
    )
    raw_substance: str = Field(
        ...,
        description="Active substance as written in the source column.",
    )
    raw_strength: str = Field(
        ...,
        description="Strength as written in the source column.",
    )
    manufacturer: str = Field(
        ...,
        description="Manufacturer name.",
    )

    # Normalization: raw → structured (tabular pipeline)
    normalized_substance: NormalizedSubstance | None = Field(
        default=None,
        description="Structured substance data derived from raw_substance.",
        json_schema_extra={
            "normalization_model": True,
            "normalization_source_fields": ["raw_substance"],
        },
    )
    normalized_strength: NormalizedStrength | None = Field(
        default=None,
        description="Structured strength data derived from raw_strength.",
        json_schema_extra={
            "normalization_model": True,
            "normalization_source_fields": ["raw_strength"],
        },
    )
```

### 8.2 How Normalization Works

The `NormalizationEngine` processes instances in batches:

1. **Detection:** For each model instance, the engine scans fields for `json_schema_extra["normalization_model"] == True`.
2. **Source extraction:** For each normalizable field, it extracts the values of the sibling fields listed in `normalization_source_fields`.
3. **Deduplication:** Instances with identical source values are grouped by a hash key — the LLM is called once per unique source combination.
4. **Batching:** Unique entries are grouped by target type and processed in batches of `normalization_batch_size` (default: 5).
5. **LLM call:** Each batch is sent to the LLM with structured output, requesting normalized instances of the target type.
6. **Application:** Results are applied back to the original instances via `setattr` (with validation bypass fallback).
7. **Caching:** Results are cached by hash key — duplicate source values reuse the cached normalization.

### 8.3 `normalization_model` is Mandatory for Tabular Pipeline

Without the `normalization_model: True` + `normalization_source_fields` annotation on a nested field, the tabular `NormalizationEngine` hook has nothing to trigger on. The nested submodel field silently stays `None` for every row, with no error raised.

| Pipeline | `normalization_model` required? |
| :--- | :--- |
| Tabular only | ✅ **Mandatory** — without it, the nested field is never populated |
| Unstructured only (Stages 3-4) | ⚪ Optional — the extraction LLM fills it from `description=` |
| Both | ✅ **Recommended** — mandatory for tabular, optional-but-useful for unstructured |

### 8.4 `normalization_source_fields`: Always Explicit

**Never omit `normalization_source_fields`.** If you omit it or leave it empty, the engine silently uses **all other scalar fields** of the parent model as source data — wasting tokens and leaking irrelevant context.

```python
# ✅ GOOD — explicit, minimal source fields
normalized_address: NormalizedAddress | None = Field(
    default=None,
    description="...",
    json_schema_extra={
        "normalization_model": True,
        "normalization_source_fields": ["raw_address"],  # only what's needed
    },
)

# ❌ BAD — implicit fallback vacuums ALL scalar fields
normalized_address: NormalizedAddress | None = Field(
    default=None,
    description="...",
    json_schema_extra={
        "normalization_model": True,
        # Missing normalization_source_fields — sends raw_name, raw_address,
        # raw_phone, internal_notes, etc. to the LLM
    },
)
```

### 8.5 Normalization Caching

The `NormalizationEngine` caches results by a hash of the source values. If two rows have identical source data (e.g., the same `"Paracetamol 500mg"` in `raw_strength`), the LLM is called only once and the result is reused. This dramatically reduces LLM calls for datasets with repeated values.

---

## 9. Graph Output

### 9.1 Graph Structure

The tabular pipeline reuses the **same** subgraph writer (`write_extraction_subgraph` in `entity_extraction/graph_mapper.py`) as the unstructured pipeline, so the node and relationship types match the [Neo4j Graph Model](neo4j-graph.md) (the same graph on every backend). One sheet becomes a `:StructureNode:Table`; each data row becomes a `:StructureNode:Row`:

```
(:Document)
  └── [:HAS_STRUCTURE] ──► (:StructureNode:Table)
                                ├── [:HAS_MODEL_DECISION] ──► (:ModelDecision)
                                │                                   └── [:MATCHED_MODEL] ──► (:CatalogModel {name: "ProductRecord"})
                                │                                                                └── [:BELONGS_TO_THEME] ──► (:Theme)
                                └── [:HAS_CHILD] ──► (:StructureNode:Row)
                                                        ├── [:HAS_INFO_UNIT] ──► (:InfoUnit)
                                                        ├── [:HAS_MODEL_DECISION] ──► (:ModelDecision)
                                                        └── [:HAS_EXTRACTION] ──► (:ExtractionResult)
                                                                                    ├── [:USES_PRIMARY_MODEL] ──► (:CatalogModel)
                                                                                    └── [:HAS_<FIELD>] ──► (:ModelInstance {model_class: "ProductRecord"})
                                                                                                              ├── [:REFERENCES] ──► (:LabeledEntity)
                                                                                                              ├── (field properties from model data)
                                                                                                              └── [:HAS_<NORMALIZED_FIELD>] ──► (:ModelInstance {model_class: "NormalizedXxx", ...})
```

> A field marked `normalization_model: True` produces its own child `:ModelInstance` node (linked via `[:HAS_<FIELDNAME>]`) — never a flattened/embedded property on the parent row's node.

### 9.2 Node Types

| Node | Labels | Description |
| :--- | :--- | :--- |
| Document | `:Document` | Source file tracking node (`path`, `version`, `raw_file_id`, …). |
| Table | `:StructureNode:Table` | One per sheet. Root structure node of the sheet. |
| Row | `:StructureNode:Row` | One per data row, a child of the table. |
| InfoUnit | `:InfoUnit` | The row rendered as a Markdown table, attached to the `:Row`. |
| ModelDecision | `:ModelDecision` | The LLM's model-selection decision for the table (also linked from each row). |
| ExtractionResult | `:ExtractionResult` | One per row; anchors the row's extraction output. |
| ModelInstance | `:ModelInstance` (`model_class: "{ModelName}"`) | One per row. All model field values as properties. |
| LabeledEntity | `:LabeledEntity` (`label: "{Label}"`) | One per `entity_label` field value. Globally deduplicated. |
| CatalogModel / Theme | `:CatalogModel`, `:Theme` | The registered model and its theme. |

### 9.3 Relationships

| Relationship | Source → Target | Description |
| :--- | :--- | :--- |
| `HAS_STRUCTURE` | Document → Table | Links document to its (root) table sheet node. |
| `HAS_CHILD` | Table → Row | Links table to its data rows. |
| `HAS_INFO_UNIT` | Row → InfoUnit | Row's data rendered as Markdown. |
| `HAS_MODEL_DECISION` | Table → ModelDecision / Row → ModelDecision | The model-selection decision for this table (also linked from each row). |
| `MATCHED_MODEL` | ModelDecision → CatalogModel | The selected extraction model class. |
| `BELONGS_TO_THEME` | CatalogModel → Theme | The classified thematic domain (declared at the catalog-model level). |
| `HAS_EXTRACTION` | Row → ExtractionResult | The row's extraction output. |
| `USES_PRIMARY_MODEL` | ExtractionResult → CatalogModel | The primary model used for the row. |
| `HAS_<FIELD>` | ExtractionResult → ModelInstance | The row's model instance (relationship type derived from the field name). |
| `REFERENCES` | ModelInstance → LabeledEntity | Entity fields (from `entity_label` annotation). |

### 9.4 Entity Relationships

Fields with `field_relationships` or `instance_relationships` in their `json_schema_extra` create additional graph edges:

- **`field_relationships`:** Connects two `:LabeledEntity` nodes within the same model instance (sibling fields with `entity_label`).
- **`instance_relationships`:** Connects `:ModelInstance` nodes across rows or documents via `join_via` key matching.

> **Note:** without an `instance_key` declared on the target model, the `:ModelInstance` nodes created by `instance_relationships` are permanent "shell" nodes that never merge with the real, fully-extracted instance — they stay separate and unresolved. See [Cross-Section ModelInstance Linking via instance_key](neo4j-graph.md#cross-section-modelinstance-linking-via-instance_key) for the full mechanism.

These work identically to the unstructured pipeline — the tabular pipeline uses the same entity extraction subgraph writer.

---

## 10. Configuration

### 10.1 Normalization Settings

The tabular normalization engine is configured via `configure()`:

```python
from langchain_ollama import ChatOllama
from scinr.newton import configure

configure(
    # ── LLM (used for theme classification, model decision, column mapping) ──
    llm=ChatOllama(model="llama3"),

    # ── Neo4j ──────────────────────────────────────────────────────
    neo4j_uri="bolt://localhost:7687",
    neo4j_user="neo4j",
    neo4j_password="your_password",
    neo4j_database="neo4j",

    # ── Tabular normalization ──────────────────────────────────────
    normalization_enabled=True,           # On by default; pass False to disable
    normalization_batch_size=10,          # Max entries per LLM batch (default: 5)
    normalization_llm=ChatOllama(model="llama3"),  # Optional dedicated LLM for normalization
)
```

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `normalization_enabled` | `bool` | `True` | Enable/disable the `NormalizationEngine`. When `False`, `normalization_model` fields are inert and stay `None`. |
| `normalization_batch_size` | `int` | `5` | Maximum number of unique normalization entries per LLM call. Higher values batch more entries but increase prompt size. |
| `normalization_llm` | `BaseChatModel` | `None` | Dedicated LLM for normalization calls. Falls back to the main `llm` when `None`. Use a cheaper/faster model here. |

### 10.2 Concurrency

**Writing to the graph.** Files and rows are written concurrently, and the bound is not `graph_concurrency` or `graph_sync_concurrency` (the tabular pipeline does not take those semaphores):

| Setting | Default | Meaning |
| :--- | :--- | :--- |
| `tabular_parallel_files` (`TABULAR_PARALLEL_FILES`) | `None`: the `parallel_docs` of the call | Files processed at once. |
| `tabular_row_writers` (`TABULAR_ROW_WRITERS`) | `10` | Row writes in flight per sheet. |

Both must be >= 1 (`ConfigurationError` otherwise). The ceiling of simultaneous writers is their product: 19 files at `parallel_docs=50` and the default `10` writers is up to 190 writes, which a database behind a small connection pool (PgBouncer with 5 server connections, say) answers with long waits and `query_wait_timeout` errors. Lower them together when the pool is small, for example `tabular_parallel_files=5`, `tabular_row_writers=2`; see [Performance Tuning](performance-tuning.md#tabular-writes-tabular_row_writers-tabular_parallel_files).

**How a sheet is written** (PostgreSQL and SQLite; Neo4j writes row by row, as before):

- Creating the `:Document` of a file and `schema.setup()` run in a worker thread (`asyncio.to_thread`): a wait for a connection no longer freezes the event loop, and with it the transactions of every other file. The creation is idempotent, so it is retried whole.
- A sheet **with a model**: each row is **one transaction** (the `ExtractionResult`, its instances, entities and relationships). A row that fails halfway leaves nothing behind, and a transient error (a deadlock, a lock timeout, a connection wait timeout) rewrites that whole row. Rows that share a common `Entity` (a value such as `Yes` or `0`) take locks on the same node, so concurrent rows can deadlock (`40P01`); that case is retried like the others.
- A sheet **without a model** (raw rows): the rows of each batch are written together, one transaction for their `ExtractionResults` and one for the entities and links of their columns. A value repeated within a batch is written once, with the provenance of all its rows.
- Retries use the exponential back-off of `with_sql_retry`, with a total budget of 300 s per write (`TABULAR_RETRY_BUDGET`). A `query_wait_timeout` from PgBouncer counts as transient since 0.7.3. A write that runs out of budget fails with its original error and is counted as described in [§2.3](#23-validation-and-outcome-of-each-file).

**On Neo4j, a sheet with a model** is written the same way since 0.8.0: each row is one explicit transaction, a row that fails halfway leaves nothing behind (before, a deadlock could leave the `ExtractionResult` with only part of its subgraph, counted as a lost row although it was in the graph), and a deadlock with another row rewrites the whole row (`with_neo4j_retry`, same 300 s budget). A row keeps its locks until it commits, so the writer avoids the ones other rows would queue on:

- before the rows of a batch, the nodes two or more of them share (a repeated organisation, substance or strength, its `LabeledEntity` and the links between them) are written once, with this job's provenance. Only what two or more rows write goes there: a value or link of a single row is written by that row, so a row that fails leaves nothing of its own (what every row of a batch shares can outlive them only if all of them fail; then no `ExtractionResult` reaches it and `collect_orphans()` removes it);
- inside a row, a matched node is only written when its provenance or properties change, and a link that starts from one of the row's own new nodes (its `ExtractionResult`, a keyless instance) is created after checking it is not there, instead of `MERGE`, which would lock the other end (the `CatalogModel` every row links) until the commit.

Only a transient error (a deadlock) rewrites the row. A Neo4j server that cannot be reached, an authentication error or a full transaction memory pool (`GraphResourceError`) fails the row at once, so an outage does not hold every row for 300 s. Documents (not tabular) keep writing statement by statement, as before.

**LLM calls.** Tabular normalization LLM calls share the global LLM semaphore configured via `llm_concurrency` in `configure()`. This prevents the normalization engine from exceeding the provider's connection pool limits. The `NormalizationEngine.concurrency` parameter is kept for API compatibility but no longer creates a local semaphore.

---

## 11. Complete Example

### 11.1 Full Pipeline Run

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
        # Enable normalization for tabular data
        normalization_enabled=True,
        normalization_batch_size=10,
    )

    result = await run_pipeline(
        input_raw="./product_catalogues",
        stages=["tabular"],
        tabular_extensions={".csv", ".xlsx"},
    )

    print(f"Success: {result.success}")
    if result.tabular:
        print(f"Tables written: {result.tabular.total_processed}")
        print(f"Sheets failed: {result.tabular.total_failed}")
        for doc in result.tabular.documents:
            status = "OK" if doc.nodes_failed == 0 else f"FAILED ({doc.errors})"
            print(f"  {doc.document_name}: {status}")

asyncio.run(main())
```

### 11.2 Mixed Pipeline (Documents + Tabular)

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
        normalization_enabled=True,
    )

    # input_raw contains both PDFs and CSVs
    # PDFs → Stages 0-4 (unstructured pipeline)
    # CSVs → tabular pipeline (auto-detected)
    result = await run_pipeline(input_raw="./mixed_data")

    # Inspect both pipeline results
    if result.ingestion:
        print(f"Documents ingested: {result.ingestion.total_processed}")
    if result.tabular:
        print(f"Tabular files processed: {result.tabular.total_processed}")

asyncio.run(main())
```

### 11.3 Direct Tabular Pipeline with Custom Settings

```python
import asyncio
from langchain_ollama import ChatOllama
from scinr.newton import configure, run_tabular_pipeline

async def main():
    configure(
        llm=ChatOllama(model="llama3"),
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="your_password",
        neo4j_database="neo4j",
        normalization_enabled=True,
        normalization_batch_size=5,
    )

    result = await run_tabular_pipeline(
        input_raw="./clinical_data",
        update_mode=False,
        parallel_docs=4,
        tabular_extensions={".csv", ".xlsx"},
        tabular_delimiter=";",  # Force semicolon delimiter
    )

    print(f"Tabular pipeline: {result.success}")
    print(f"Duration: {result.duration_seconds:.2f}s")

asyncio.run(main())
```

---

## 12. Troubleshooting

### 12.1 Common Issues

| Problem | Cause | Fix |
| :--- | :--- | :--- |
| Tabular files not processed | Extension not in `tabular_extensions` | Add extension to `tabular_extensions={".csv", ".tsv", ".dat"}` |
| Normalized fields are `None` | `normalization_enabled=False` in `configure()` | Set `normalization_enabled=True` |
| Normalized fields are `None` | Missing `normalization_model: True` on field | Add `json_schema_extra={"normalization_model": True, ...}` |
| Normalized fields are `None` | Missing `normalization_source_fields` | Add explicit `normalization_source_fields` list |
| Column mapping wrong | Model fields don't match column semantics | Adjust field descriptions to be more specific |
| Column mapping wrong | Theme classification incorrect | Check `THEME_DESCRIPTION` in your `catalog.py` |
| CSV delimiter wrong | Auto-detection failed on unusual format | Set `tabular_delimiter=";"` or `tabular_delimiter="\t"` |
| `.xls` files skipped | Excel 97-2003 format not supported | Convert to `.xlsx` first |
| A `._name.csv` file is reported as skipped | AppleDouble resource fork from a macOS zip (`__MACOSX/`): binary content | Nothing to do — it is skipped without creating a `:Document` |
| Only one of several mapped columns' data survives on a field | Field type is not `str`/`list[str]` — multi-column combination only applies to those two types; other types keep the last value processed | Change the field to `str` or `list[str]`. Do **not** add a `model_validator` — it never runs in the tabular pipeline (`model_construct()` skips it). If a real type is genuinely needed, wrap it in a nested submodel marked `normalization_model: True` (see [§7.4](#74-combining-values-when-multiple-columns-map-to-the-same-field) and [§8.1](#81-the-normalization_model-mechanism)) |
| Validation errors on row | Extra columns not mapped to model fields | Add missing fields to model, or use `default=None` |
| Duplicate headers cause issues | Source file has repeated column names | Headers are auto-deduped (`col`, `col_2`, `col_3`) — check mapping |
| XLSX sheet skipped | Worksheet is entirely empty | Empty worksheets are silently skipped (expected behavior) |
| Model decision is `None` | No model in the catalog of the classified theme or of its alternative themes matches the sheet data | Add appropriate extraction models to your theme catalog, or improve the model descriptions; `tried_themes` on the `ModelDecision` shows which themes were tried |
| All columns mapped to `__extra__` | Model decision failed + repair loop exhausted | Check LLM connectivity and model catalog availability |

### 12.2 Debugging Column Mapping

To inspect the column mapping for a specific sheet, query the graph (Cypher, on the Neo4j backend):

```cypher
MATCH (t:Table)
WHERE t.title = 'Sheet1'
MATCH (t)-[:HAS_MODEL_DECISION]->(md:ModelDecision)
RETURN t.title AS table,
       md.matched_model_class AS model,
       md.confidence AS confidence,
       md.justification AS justification
```

### 12.3 Debugging Normalization

A normalized field is a **separate child `:ModelInstance` node** (linked via `[:HAS_<FIELDNAME>]`), not a property on the parent row's node. To count how many parent instances got a normalized child:

```cypher
// Rows that produced a normalized_substance child
MATCH (parent:ModelInstance)-[:HAS_NORMALIZED_SUBSTANCE]->(:ModelInstance)
RETURN count(DISTINCT parent) AS normalized_count;

// Rows of a given model class that did NOT
MATCH (parent:ModelInstance {model_class: "ProductRecord"})
WHERE NOT (parent)-[:HAS_NORMALIZED_SUBSTANCE]->(:ModelInstance)
RETURN count(parent) AS unnormalized_count;
```

---

## 13. Performance Considerations

### 13.1 LLM Call Budget

Each sheet requires 3 LLM calls (classify theme, decide model, map columns), plus one `decide_model` call per alternative theme tried (at most 2, only when no model was found with the previous theme). Normalization adds additional calls proportional to unique source-value combinations divided by `normalization_batch_size`.

For a file with N sheets and M unique normalization entries per type:

```
Total LLM calls = N × 3 + (M / normalization_batch_size) × number_of_normalization_types
```

### 13.2 Parallelism

`parallel_docs` controls how many files are processed concurrently (default `1` for `run_tabular_pipeline()` called directly, `5` through `run_pipeline()`), unless `tabular_parallel_files` is set, which takes precedence for tabular files. Each sheet also writes up to `tabular_row_writers` rows at once ([§10.2](#102-concurrency)). Increase `parallel_docs` when:

- Processing many small files.
- LLM provider has high concurrency limits.
- Network latency is the bottleneck.

Do not raise it past what the graph database can serve: the write concurrency is `files x row writers`, not bounded by `graph_concurrency`.

### 13.3 Normalization Caching

The `NormalizationEngine` caches results by source-value hash. Datasets with many repeated values (e.g., a product catalogue with the same manufacturer across hundreds of rows) benefit significantly from this — the LLM is called once per unique value, not once per row.

---

## See Also

- **[Running the Pipeline](running-pipeline.md)** — Full reference for `run_pipeline()`, including `stages=["tabular"]` and tabular options.
- **[Configuration](../configuration.md)** — All `configure()` parameters, including `normalization_enabled`, `normalization_batch_size`, and `normalization_llm`.
- **[Custom Models](custom-models.md)** — Defining extraction models with `normalization_model` fields for tabular use.
- **[Theme Specs — Dry run of a tabular file](theme-specs.md#dry-run-of-a-tabular-file)** — `dry_run_tabular()`: test a theme on the first rows of a CSV / XLSX without writing anything.
- **[Neo4j Graph Storage — Normalized Models](neo4j-graph.md#normalized-models-tabular-pipeline)** — How a normalized field is written to the graph as a separate, linked `:ModelInstance` node (never an embedded property).
- **[Neo4j Graph Storage — instance_key linking](neo4j-graph.md#cross-section-modelinstance-linking-via-instance_key)** — Why `instance_relationships` targets need `instance_key` on the target model to actually merge into one node instead of staying permanent unresolved shells.
- **[Architecture](../architecture.md)** — Detailed walkthrough of each pipeline stage, including the tabular LangGraph workflow.
- **[Pipeline API](../api/pipeline.md)** — Auto-generated docstring for `run_pipeline()`.
- **[Tabular API](../api/stages.md)** — Auto-generated docstring for `run_tabular_pipeline()`.
