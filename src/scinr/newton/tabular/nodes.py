"""tabular/nodes.py — LangGraph nodes for the tabular ingestion pipeline."""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

from langchain_core.messages import HumanMessage

from scinr.newton.annotation.models import AnnotationDecision
from scinr.newton.config import get_llm, make_system_message
from scinr.newton.losses import LossCounter
from scinr.newton.tabular.models import ColumnFieldMapping, ColumnMapping
from scinr.newton.tabular.prompts import build_tabular_decision_prompt, build_tabular_mapping_prompt
from scinr.newton.tabular.reader import (
    SheetScan,
    iter_sheet_batches,
    preamble_text,
    preview_to_markdown,
    scan_tabular_file,
)
from scinr.newton.tabular.state import TabularFileData, TabularState
from scinr.newton.utils.llm_repair import extract_raw_payload, run_repair_loop
from scinr.newton.utils.llm_retry import with_llm_retry

logger = logging.getLogger(__name__)

# Characters of the preamble given to the LLM in a prompt (the full text is on the Table node).
_PREAMBLE_PROMPT_MAX_CHARS = 4000
_CELL_NOTES_LEGEND = (
    "Cells may be followed by tags that say where extra information comes from "
    "(<formula>, <comment>, <merged from=...>, <hidden>, [text](url)); they are not part of "
    "the value."
)


def tabular_file_data(scan: SheetScan, file_path: Path) -> TabularFileData:
    """The state entry of one sheet from its scan (the scan's preview and layout, no rows)."""
    data: TabularFileData = {
        "file_path": str(file_path),
        "sheet_name": scan["sheet_name"],
        "headers": scan["headers"],
        "total_rows": scan["total_rows"],
        "preview": dict(scan["preview"]),
        "preview_markdown": preview_to_markdown(scan["preview"]),
    }
    for key in ("header_row", "header_rows", "preamble", "column_context", "hidden", "losses"):
        if key in scan:
            data[key] = scan[key]
    return data


def _context_blocks(sheet: TabularFileData) -> str:
    """Prompt text with what the sheet carries besides headers and rows: preamble, column notes.

    ``<preamble>``: the rows above the header (a title, report metadata): context of the table,
    not data. ``<column_context>``: allowed values of a column and notes of its header cell.
    The legend of cell tags is added when the preview has any.
    """
    blocks: list[str] = []
    preamble = preamble_text(sheet.get("preamble"))
    if preamble:
        if len(preamble) > _PREAMBLE_PROMPT_MAX_CHARS:
            preamble = preamble[:_PREAMBLE_PROMPT_MAX_CHARS] + "..."
        blocks.append(
            "<preamble>\nRows above the header of the table (title, report metadata): "
            f"context, not data rows.\n{preamble}\n</preamble>"
        )
    context = sheet.get("column_context")
    if context:
        lines = "\n".join(f"- {column}: {note}" for column, note in context.items())
        blocks.append(f"<column_context>\n{lines}\n</column_context>")
    if any(
        tag in sheet["preview_markdown"]
        for tag in ("<formula>", "<comment", "<merged", "<hidden>", "](")
    ):
        blocks.append(_CELL_NOTES_LEGEND)
    return "\n".join(blocks)


# ── Node: load_sheets ─────────────────────────────────────────────────────────


async def load_sheets(state: TabularState) -> dict:
    """Scan the tabular file and populate state.sheets with TabularFileData.

    Pass A of the streaming design: only headers, row count and a small preview
    are kept per sheet — the data rows are re-read in batches at write time.
    Reuses ``state.prefetched_scans`` when the caller already scanned the file.

    Also ensures catalog models and theme structure exist in the graph database (idempotent),
    mirroring the annotation pipeline's load_nodes() behaviour.
    """
    from scinr.newton.annotation.catalog import (
        ensure_catalog_models_once,
        ensure_theme_structure_once,
    )
    from scinr.newton.utils.theme_registry import get_theme_registry

    theme_registry = get_theme_registry()

    await ensure_catalog_models_once(theme_registry)
    await ensure_theme_structure_once(theme_registry)

    file_path = Path(state["file_path"])
    scans = state.get("prefetched_scans")
    try:
        if scans is None:
            logger.info("load_sheets: reading %s", file_path)
            scans = scan_tabular_file(
                file_path,
                state.get("delimiter"),
                None,
                state.get("header_row"),
                state.get("header_rows"),
            )
    except Exception as exc:
        errors = list(state.get("errors", []))
        errors.append(f"load_sheets: could not read {file_path}: {exc}")
        return {"sheets": [], "current_sheet_index": 0, "errors": errors}

    sheets: list[TabularFileData] = []
    for scan in scans:
        sheets.append(tabular_file_data(scan, file_path))

    logger.info("load_sheets: found %d sheet(s) in %s", len(sheets), file_path.name)

    # Store each sheet as a converted_page in the document store (graceful fallback)
    sheet_page_ids: list[str] = []
    raw_file_id = state.get("raw_file_id", "")
    if raw_file_id:
        try:
            from scinr.newton.storage.factory import get_storage

            _, page_repo = get_storage()
            # Derive folder_path from doc_path (part before the last /)
            doc_path: str = state.get("doc_path", "")
            folder_path = doc_path.rsplit("/", 1)[0] if "/" in doc_path else None
            for i, sheet_data in enumerate(sheets):
                try:
                    page_id = await page_repo.store_page(
                        raw_file_id=raw_file_id,
                        filename=f"{state['document_name']}_{sheet_data['sheet_name']}",
                        folder_path=folder_path,
                        page_index=i,
                        markdown="",
                        # Same owner as the raw file stored by run_tabular_pipeline
                        # (tenant_key is idempotent on the stored key).
                        tenant_id=state.get("tenant_id"),
                        created_by_user_id=state.get("created_by_user_id"),
                        job_id=state.get("job_id"),
                    )
                    sheet_page_ids.append(page_id)
                    logger.debug(
                        "load_sheets: stored page for sheet '%s' → page_id=%s",
                        sheet_data["sheet_name"],
                        page_id,
                    )
                except Exception as page_exc:
                    logger.warning(
                        "load_sheets: failed to store page for sheet '%s': %s",
                        sheet_data["sheet_name"],
                        page_exc,
                    )
                    sheet_page_ids.append("")
        except Exception as storage_exc:
            logger.warning(
                "load_sheets: storage unavailable, skipping page storage: %s", storage_exc
            )
            sheet_page_ids = [""] * len(sheets)
    else:
        sheet_page_ids = [""] * len(sheets)

    return {
        "sheets": sheets,
        "current_sheet_index": 0,
        "sheet_page_ids": sheet_page_ids,
        "ingested_table_node_ids": [],
        "errors": list(state.get("errors", [])),
    }


# ── Node: prepare_sheet ───────────────────────────────────────────────────────


async def prepare_sheet(state: TabularState) -> dict:
    """Load current_sheet from sheets[current_sheet_index] and reset per-sheet state."""
    idx = state["current_sheet_index"]
    sheet = state["sheets"][idx]
    logger.info(
        "prepare_sheet: sheet %d/%d — '%s' (%d rows, %d cols)",
        idx + 1,
        len(state["sheets"]),
        sheet["sheet_name"],
        sheet["total_rows"],
        len(sheet["headers"]),
    )
    return {
        "current_sheet": sheet,
        "current_decision": None,
        "current_mapping": None,
        "candidate_themes": [],
        "tried_themes": [],
    }


# ── Node: classify_theme ──────────────────────────────────────────────────────


def _theme_update(classification) -> dict:
    """State update of a theme classification: the main theme and the alternatives to retry.

    An alternative that is not a registered theme path, repeats the main theme (or the theme it
    resolves to) or another alternative is dropped; the order given by the LLM is kept.
    """
    from scinr.newton.utils.theme_registry import get_theme_registry

    registry = get_theme_registry()
    theme = classification.theme
    known = set(registry.get_all_theme_paths())
    seen = {theme, registry.find_best_theme(theme).path}
    candidates: list[str] = []
    for alternative in classification.alternative_themes:
        if alternative in known and alternative not in seen:
            seen.add(alternative)
            candidates.append(alternative)
    return {"current_theme": theme, "candidate_themes": candidates, "tried_themes": [theme]}


async def classify_theme(state: TabularState) -> dict:
    """
    Classify the thematic domain of the current sheet using headers + preview.

    LLM Call 0 (before decide_model): structured output → ThemeClassification.
    Input context: sheet name, column headers, preview markdown.
    On any failure: falls back to 'default' (never crashes the graph).

    The same call proposes up to two alternative themes, kept (validated against the registry)
    in ``candidate_themes`` for ``next_theme`` to try when ``decide_model`` finds no model.

    Returns: {"current_theme": ..., "candidate_themes": [...], "tried_themes": [current_theme]}
    """
    from scinr.newton.annotation.models import ThemeClassification
    from scinr.newton.tabular.prompts import build_tabular_theme_prompt

    sheet = state["current_sheet"]
    if sheet is None or not sheet["headers"]:
        logger.warning("classify_theme: no sheet or headers, defaulting to 'default'")
        return {"current_theme": "default", "candidate_themes": [], "tried_themes": ["default"]}

    sheet_name = sheet["sheet_name"]

    system_prompt = build_tabular_theme_prompt(
        document_name=state["document_name"],
        sheet_name=sheet_name,
        headers=sheet["headers"],
        preview_markdown=sheet["preview_markdown"],
    )
    human_content = (
        f"Classify the thematic domain of sheet '{sheet_name}' "
        f"from file '{state['document_name']}'. "
        f"Base your decision on the column headers and the preview rows shown above."
    )
    context_blocks = _context_blocks(sheet)
    if context_blocks:
        human_content += f"\n\n{context_blocks}"

    _msgs = [
        make_system_message(system_prompt, stage="tabular"),
        HumanMessage(content=human_content),
    ]
    llm_structured = get_llm(temperature=0.0, stage="tabular").with_structured_output(
        ThemeClassification, include_raw=True
    )
    result = await with_llm_retry(lambda: llm_structured.ainvoke(_msgs))

    parsed: ThemeClassification | None = result["parsed"]
    if parsed is not None:
        logger.info(
            "classify_theme: '%s/%s' → theme='%s' (justification: %s)",
            state["document_name"],
            sheet_name,
            parsed.theme,
            parsed.justification[:80] if parsed.justification else "",
        )
        return _theme_update(parsed)

    # Parse failed — enter repair loop
    current_raw = extract_raw_payload(result["raw"])
    current_error = str(result.get("parsing_error") or "Unknown parsing error")
    logger.warning(
        "classify_theme: structured output parse failed for '%s/%s', entering repair loop",
        state["document_name"],
        sheet_name,
    )
    repaired = await run_repair_loop(
        schema=ThemeClassification,
        initial_raw=current_raw,
        initial_error=current_error,
        context_label=f"{state['document_name']}/{sheet_name}/classify_theme",
    )
    if repaired is not None:
        logger.info(
            "classify_theme: repair successful for '%s/%s' → theme='%s'",
            state["document_name"],
            sheet_name,
            repaired.theme,
        )
        return _theme_update(repaired)

    logger.error(
        "classify_theme: all attempts exhausted for '%s/%s', defaulting to 'default'",
        state["document_name"],
        sheet_name,
    )
    errors = list(state.get("errors", []))
    errors.append(f"classify_theme failed for sheet '{sheet_name}'")
    return {
        "current_theme": "default",
        "candidate_themes": [],
        "tried_themes": ["default"],
        "errors": errors,
    }


# ── Node: decide_model ────────────────────────────────────────────────────────


async def decide_model(state: TabularState) -> dict:
    """LLM Call 1: Determine which Pydantic model best describes one row of this sheet.

    System message: full tabular decision prompt with catalog block.
    Human message: table context (preview markdown + headers).
    Structured output: AnnotationDecision.
    """
    from scinr.newton.utils.theme_registry import get_theme_registry

    theme_registry = get_theme_registry()

    sheet = state["current_sheet"]
    if sheet is None:
        return {"current_decision": None}

    sheet_name = sheet["sheet_name"]
    preview_markdown = sheet["preview_markdown"]
    headers = sheet["headers"]

    if not headers:
        logger.warning("decide_model: sheet '%s' has no headers, skipping", sheet_name)
        return {"current_decision": None}

    theme_node = theme_registry.find_best_theme(state.get("current_theme", "default"))
    logger.info(
        "decide_model: using theme='%s' for sheet '%s'",
        state.get("current_theme", "default"),
        sheet["sheet_name"],
    )
    decision_prompt = build_tabular_decision_prompt(theme_node, preview_markdown, headers)

    human_content = (
        f"<table_context>\n"
        f"File: {state['document_name']}\n"
        f"Sheet: {sheet_name}\n"
        f"Total rows: {sheet['total_rows']}\n\n"
        f"Preview:\n{preview_markdown}\n"
        f"</table_context>"
    )
    context_blocks = _context_blocks(sheet)
    if context_blocks:
        human_content += f"\n{context_blocks}"

    _msgs = [
        make_system_message(decision_prompt, stage="tabular"),
        HumanMessage(content=human_content),
    ]
    llm_structured = get_llm(temperature=0.0, stage="tabular").with_structured_output(
        AnnotationDecision, include_raw=True
    )
    result = await with_llm_retry(lambda: llm_structured.ainvoke(_msgs))

    parsed: AnnotationDecision | None = result["parsed"]
    if parsed is not None:
        logger.info(
            "decide_model: sheet '%s' → class=%s, confidence=%s",
            sheet_name,
            parsed.matched_model_class,
            parsed.confidence,
        )
        return {"current_decision": parsed}

    # Repair loop
    current_raw = extract_raw_payload(result["raw"])
    current_error = str(result.get("parsing_error") or "Unknown parsing error")
    logger.warning("decide_model: parse failed for sheet '%s', entering repair loop", sheet_name)
    repaired = await run_repair_loop(
        schema=AnnotationDecision,
        initial_raw=current_raw,
        initial_error=current_error,
        context_label=f"{state['document_name']}/{sheet_name}",
    )
    if repaired is not None:
        return {"current_decision": repaired}

    logger.error("decide_model: all repair attempts exhausted for sheet '%s'", sheet_name)
    errors = list(state.get("errors", []))
    errors.append(f"decide_model failed for sheet '{sheet_name}'")
    return {"current_decision": None, "errors": errors}


# ── Node: next_theme ──────────────────────────────────────────────────────────


def after_decide_model(state: TabularState) -> str:
    """Router after ``decide_model``: 'next_theme' when no model matched and a theme is left.

    A failed decision (``None``, already reported in ``errors``) goes straight to
    'map_columns', as does a decision with a model or with no alternative left.
    """
    decision = state.get("current_decision")
    no_model = decision is not None and decision.matched_model_class is None
    if no_model and state.get("candidate_themes"):
        return "next_theme"
    return "map_columns"


async def next_theme(state: TabularState) -> dict:
    """Switch the sheet to its next alternative theme so ``decide_model`` runs again with it."""
    candidates = list(state.get("candidate_themes", []))
    theme = candidates.pop(0)
    logger.info(
        "next_theme: sheet '%s' — no model in theme(s) %s, trying '%s'",
        state["current_sheet"]["sheet_name"],
        state.get("tried_themes", []),
        theme,
    )
    return {
        "current_theme": theme,
        "candidate_themes": candidates,
        "tried_themes": [*state.get("tried_themes", []), theme],
        "current_decision": None,
    }


# ── Node: map_columns ─────────────────────────────────────────────────────────


async def map_columns(state: TabularState) -> dict:
    """LLM Call 2: Map each column to a model field.

    If decision.matched_model_class is None, skip LLM and map all to '__extra__'.
    """
    sheet = state["current_sheet"]
    decision = state["current_decision"]

    if sheet is None:
        return {"current_mapping": None}

    headers = sheet["headers"]
    sheet_name = sheet["sheet_name"]

    # No model matched: produce synthetic mapping without LLM call
    if decision is None or decision.matched_model_class is None:
        logger.info(
            "map_columns: no model for sheet '%s', mapping all columns to __extra__",
            sheet_name,
        )
        mappings = [
            ColumnFieldMapping(
                column_name=h,
                model_field_name="__extra__",
                confidence="low",
                notes="No model matched",
            )
            for h in headers
        ]
        return {"current_mapping": ColumnMapping(mappings=mappings, unmapped_columns=headers)}

    # Build mapping prompt
    mapping_prompt = build_tabular_mapping_prompt(
        matched_model_class=decision.matched_model_class,
        preview_markdown=sheet["preview_markdown"],
        headers=headers,
        supplementary_fields=[sf.model_dump() for sf in decision.supplementary_fields]
        if decision.supplementary_fields
        else None,
        complementary_model_names=[cm.model_class for cm in decision.complementary_models]
        if decision.complementary_models
        else None,
    )
    human_content = (
        f"Map the columns of sheet '{sheet_name}' "
        f"(model: {decision.matched_model_class}) to the model fields. "
        f"Headers: {', '.join(repr(h) for h in headers)}"
    )
    context_blocks = _context_blocks(sheet)
    if context_blocks:
        human_content += f"\n\n{context_blocks}"

    _msgs = [
        make_system_message(mapping_prompt, stage="tabular"),
        HumanMessage(content=human_content),
    ]
    llm_structured = get_llm(temperature=0.0, stage="tabular").with_structured_output(
        ColumnMapping, include_raw=True
    )
    result = await with_llm_retry(lambda: llm_structured.ainvoke(_msgs))

    parsed: ColumnMapping | None = result["parsed"]
    if parsed is not None:
        logger.info(
            "map_columns: sheet '%s' — %d columns mapped (%d extra)",
            sheet_name,
            len(parsed.mappings),
            len(parsed.unmapped_columns),
        )
        return {"current_mapping": parsed}

    # Repair loop
    current_raw = extract_raw_payload(result["raw"])
    current_error = str(result.get("parsing_error") or "Unknown parsing error")
    logger.warning("map_columns: parse failed for sheet '%s', entering repair loop", sheet_name)
    repaired = await run_repair_loop(
        schema=ColumnMapping,
        initial_raw=current_raw,
        initial_error=current_error,
        context_label=f"{state['document_name']}/{sheet_name}",
    )
    if repaired is not None:
        return {"current_mapping": repaired}

    # Fallback: all columns to __extra__
    logger.error(
        "map_columns: all repair attempts failed for '%s', mapping all to __extra__",
        sheet_name,
    )
    mappings = [
        ColumnFieldMapping(
            column_name=h,
            model_field_name="__extra__",
            confidence="low",
            notes="Repair failed",
        )
        for h in headers
    ]
    return {"current_mapping": ColumnMapping(mappings=mappings, unmapped_columns=headers)}


# ── Node: write_tabular ───────────────────────────────────────────────────────


def _with_outcome(state: TabularState, outcome) -> dict:
    """State update that adds the lost rows / columns of one sheet to the running totals."""
    error_types = Counter(state.get("error_types", {}))
    error_types.update(outcome.error_types)
    losses = LossCounter(state.get("losses"))
    losses.merge(outcome.losses)
    return {
        "rows_failed": state.get("rows_failed", 0) + outcome.rows_failed,
        "columns_failed": state.get("columns_failed", 0) + outcome.columns_failed,
        "error_types": dict(error_types),
        "losses": losses.as_dict() or {},
    }


async def write_tabular(state: TabularState) -> dict:
    """Write Table + Row subgraph to the graph for the current sheet. Advances sheet index."""
    from scinr.newton.tabular.graph_writer import SheetWriteOutcome, write_tabular_subgraph

    sheet = state["current_sheet"]
    decision = state["current_decision"]
    mapping = state["current_mapping"]
    idx = state["current_sheet_index"]

    new_index = idx + 1

    if sheet is None or decision is None or mapping is None:
        logger.warning("write_tabular: missing state for sheet %d, skipping", idx)
        return {"current_sheet_index": new_index}

    sheet_path = Path(sheet["file_path"])
    sheet_name = sheet["sheet_name"]

    def row_batches(batch_size: int):
        # Each call is a new streaming pass over the file (one batch alive at a time).
        return iter_sheet_batches(
            sheet_path, sheet_name, batch_size, state.get("delimiter"), layout=sheet
        )

    sheet_page_ids = state.get("sheet_page_ids", [])
    sheet_page_id = sheet_page_ids[idx] if idx < len(sheet_page_ids) else ""
    outcome = SheetWriteOutcome()
    try:
        table_id = await write_tabular_subgraph(
            doc_path=state["doc_path"],
            document_name=state["document_name"],
            resolved_version=state["resolved_version"],
            sheet=sheet,
            row_batches=row_batches,
            sheet_index=idx,
            decision=decision,
            mapping=mapping,
            update_mode=state.get("update_mode", False),
            theme=state.get("current_theme", "default"),
            tried_themes=state.get("tried_themes"),
            sheet_page_id=sheet_page_id,
            tenant_id=state["tenant_id"],
            outcome=outcome,
        )
        node_ids = list(state.get("ingested_table_node_ids", []))
        node_ids.append(table_id)
        update = {"current_sheet_index": new_index, "ingested_table_node_ids": node_ids}
        if outcome.rows_failed or outcome.columns_failed or outcome.losses:
            logger.warning(
                "write_tabular: sheet %d '%s' written with %d row(s) and %d column(s) lost; "
                "losses: %s",
                idx,
                sheet["sheet_name"],
                outcome.rows_failed,
                outcome.columns_failed,
                outcome.losses.as_dict() or {},
            )
            update.update(_with_outcome(state, outcome))
        return update
    except Exception as exc:
        logger.error(
            "write_tabular: failed for sheet %d '%s': %s",
            idx,
            sheet["sheet_name"],
            exc,
        )
        errors = list(state.get("errors", []))
        errors.append(f"write_tabular failed for sheet {idx}: {exc}")
        error_types = Counter(state.get("error_types", {}))
        error_types[type(exc).__name__] += 1
        return {
            "current_sheet_index": new_index,
            "errors": errors,
            "error_types": dict(error_types),
        }


# ── Conditional edge router ───────────────────────────────────────────────────


def check_done_router(state: TabularState) -> str:
    """Returns 'prepare_sheet' if more sheets remain, 'end' otherwise."""
    if state["current_sheet_index"] < len(state["sheets"]):
        return "prepare_sheet"
    return "end"
