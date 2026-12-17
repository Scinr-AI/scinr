"""tabular/state.py — LangGraph state TypedDicts for the tabular pipeline.

NOTE: No 'from __future__ import annotations' here — LangGraph requires
runtime evaluation of TypedDict field annotations.
"""

from typing import TYPE_CHECKING, NotRequired, TypedDict

if TYPE_CHECKING:
    pass


class TabularFileData(TypedDict):
    """Metadata of one sheet of a tabular file.

    Deliberately carries **no data rows**: the rows are streamed from
    ``file_path`` in batches when the sheet is written (see
    ``tabular.reader.iter_sheet_batches``), so the LangGraph state stays small
    and independent of the number of rows.
    """

    file_path: str  # source file the batches are re-read from
    sheet_name: str
    headers: list
    total_rows: int
    preview: dict  # TabularPreview at runtime
    preview_markdown: str  # GFM markdown of the preview, ready for LLM prompts
    # The rest comes from the sheet scan (see ``tabular.reader.SheetScan``); a sheet built by
    # hand may lack it.
    header_row: NotRequired[int]  # 1-based row of the file where the header starts
    header_rows: NotRequired[int]  # how many rows make up the header
    preamble: NotRequired[list]  # list[list[str]]: non-empty rows above the header
    column_context: NotRequired[dict]  # header -> "allowed: a, b", notes of the header cells
    hidden: NotRequired[bool]  # XLSX: the sheet is hidden
    losses: NotRequired[dict]  # dict[str, int] counted by the scan (see scinr.newton.losses)


class TabularState(TypedDict):
    """LangGraph state for the tabular pipeline. One state per file (N sheets)."""

    # Input (set once before graph runs)
    file_path: str  # absolute path to the source CSV/XLSX file
    document_name: str  # display name (file name with extension)
    doc_path: str  # relative path for graph Document key
    tenant_id: (
        str  # stored tenant key (utils.tenancy.tenant_key applied) — part of the Document key
    )
    created_by_user_id: (
        str | None
    )  # provenance of the upload (stored raw file / pages); None when omitted
    job_id: str | None  # provenance of the upload (stored raw file / pages); None when omitted
    update_mode: bool  # run_tabular_pipeline(update_mode=...)
    resolved_version: int  # pre-computed batch version
    raw_file_id: str  # ObjectId str, or "" when no storage backend is configured
    sheet_page_ids: list  # list[str] — one page_id per sheet (from storage/mongodb/pages.py), or [] when no storage backend
    delimiter: str | None  # CSV field delimiter; None = detected from the file
    header_row: int | None  # 1-based row of the file where the header starts; None = detected
    header_rows: int | None  # how many rows make up the header; None = detected
    prefetched_scans: (
        list | None
    )  # list[SheetScan] already read by the caller, or None (load_sheets scans the file)

    # Sheet data (set by load_sheets, one entry per sheet)
    sheets: list  # list[TabularFileData]
    current_sheet_index: int  # which sheet is currently being processed

    # Per-sheet transient state (reset each iteration)
    current_sheet: dict  # TabularFileData | None at runtime
    current_decision: object  # AnnotationDecision | None at runtime
    current_mapping: object  # ColumnMapping | None at runtime
    current_theme: str  # detected theme path, e.g. "pharmaceutical_quality"
    candidate_themes: list  # list[str]: alternative themes not tried yet, most likely first
    tried_themes: list  # list[str]: themes whose models decide_model has been offered, in order

    # Accumulation
    ingested_table_node_ids: list  # list[str] of composite IDs of Table nodes written
    errors: list  # list[str]
    rows_failed: int  # rows (of the written sheets) whose extraction could not be written
    columns_failed: int  # raw-path columns that could not be written
    error_types: dict  # dict[str, int]: exception type name -> times it happened (no text)
    losses: dict  # dict[str, int]: loss key -> count (see scinr.newton.losses); {} when none
