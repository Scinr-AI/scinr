"""tabular/agent.py — Public API for the tabular ingestion pipeline."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from scinr.newton.graph import get_graph_store
from scinr.newton.tabular.graph import tabular_graph
from scinr.newton.tabular.reader import SheetScan
from scinr.newton.tabular.state import TabularState
from scinr.newton.utils.tenancy import tenant_key

logger = logging.getLogger(__name__)


async def run_tabular_agent(
    file_path: Path,
    document_name: str,
    doc_path: str,
    resolved_version: int,
    update_mode: bool = False,
    raw_file_id: str = "",
    tenant_id: str | None = None,
    created_by_user_id: str | None = None,
    job_id: str | None = None,
    delimiter: str | None = None,
    scans: list[SheetScan] | None = None,
    header_row: int | None = None,
    header_rows: int | None = None,
) -> dict:
    """Run the full tabular pipeline for one CSV or XLSX file.

    1. Creates the Document node and folder hierarchy in the graph (one transaction;
       it uses the connection of the surrounding ``store.sync_scope()``, if any).
    2. Runs the LangGraph: load_sheets → classify_theme → decide_model (→ next_theme → decide_model)
       → map_columns → write_tabular (per sheet).
    3. Returns the final TabularState dict.

    Parameters
    ----------
    file_path : Path to the source file (absolute).
    document_name : Display name (source file name with extension, e.g. ``ventas.xlsx``).
    doc_path : Relative path used as graph Document key.
    resolved_version : Pre-computed batch version.
    update_mode : If True, existing Table/Row subgraph is wiped before re-inserting.
    raw_file_id : ObjectId string for the stored raw file, or "" when no storage backend is configured.
    tenant_id : Optional caller-supplied tenant (``None`` = public document).
        Normalized here, once, with :func:`~scinr.newton.utils.tenancy.tenant_key`;
        the stored key is part of the :Document key and is carried in the graph
        state down to every Table/Row node.
    created_by_user_id, job_id : Optional caller-supplied provenance metadata
        written verbatim onto the leaf :Document node and every ancestor
        folder-parent node (always SET; null when omitted).
    delimiter : CSV field delimiter; ``None`` sniffs it from the file. Ignored for
        XLSX/XLS.
    scans : Result of ``scan_tabular_file(file_path, delimiter, header_row=..., header_rows=...)``
        when the caller already scanned the file (``run_tabular_pipeline`` does, to reject
        empty or unreadable files before creating the Document); ``load_sheets`` then reuses
        it instead of reading the file again. ``None`` scans it in ``load_sheets``.
    header_row, header_rows : The 1-based row of the file where the header starts and how many
        rows make it up; ``None`` detects them (see ``tabular.reader``). They apply to every
        sheet of an XLSX.
    """
    tenant = tenant_key(tenant_id)

    # Step 1: create Document node + folder hierarchy. The call is synchronous and waits for a
    # connection: in a thread, so the event loop (and the row writes of the other files) go on.
    await asyncio.to_thread(
        get_graph_store().documents.create_tabular_document,
        document_name=document_name,
        doc_path=doc_path,
        version=resolved_version,
        raw_file_id=raw_file_id,
        tenant=tenant,
        created_by_user_id=created_by_user_id,
        job_id=job_id,
    )

    # Step 2: run LangGraph
    initial_state: TabularState = {
        "file_path": str(file_path),
        "document_name": document_name,
        "doc_path": doc_path,
        "tenant_id": tenant,
        "created_by_user_id": created_by_user_id,
        "job_id": job_id,
        "update_mode": update_mode,
        "resolved_version": resolved_version,
        "raw_file_id": raw_file_id,
        "delimiter": delimiter,
        "header_row": header_row,
        "header_rows": header_rows,
        "prefetched_scans": scans,
        "sheets": [],
        "current_sheet_index": 0,
        "current_sheet": None,
        "current_decision": None,
        "current_mapping": None,
        "current_theme": "default",  # reset before classify_theme runs
        "candidate_themes": [],
        "tried_themes": [],
        "ingested_table_node_ids": [],
        "errors": [],
        "rows_failed": 0,
        "columns_failed": 0,
        "error_types": {},
        "losses": {},
    }

    final_state = await tabular_graph.ainvoke(initial_state)

    errors = final_state.get("errors", [])
    if errors:
        logger.warning("tabular agent: completed with %d error(s): %s", len(errors), errors)
    else:
        logger.info(
            "tabular agent: '%s' complete — %d table(s) written",
            document_name,
            len(final_state.get("ingested_table_node_ids", [])),
        )

    return final_state


def run_tabular_agent_sync(
    file_path: Path,
    document_name: str,
    doc_path: str,
    resolved_version: int,
    update_mode: bool = False,
    raw_file_id: str = "",
    tenant_id: str | None = None,
    created_by_user_id: str | None = None,
    job_id: str | None = None,
    delimiter: str | None = None,
    scans: list[SheetScan] | None = None,
    header_row: int | None = None,
    header_rows: int | None = None,
) -> dict:
    """Synchronous wrapper around run_tabular_agent."""
    return asyncio.run(
        run_tabular_agent(
            file_path,
            document_name,
            doc_path,
            resolved_version,
            update_mode,
            raw_file_id,
            tenant_id=tenant_id,
            created_by_user_id=created_by_user_id,
            job_id=job_id,
            delimiter=delimiter,
            scans=scans,
            header_row=header_row,
            header_rows=header_rows,
        )
    )


def decide_content_type(file_suffix: str):
    match file_suffix.lower():
        case ".csv":
            return "text/csv"
        case ".xlsx":
            return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        case ".xls":
            return "application/vnd.ms-excel"
        case ".xls":
            return "application/vnd.ms-excel"
        case _:
            return "text/plain"
