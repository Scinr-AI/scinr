"""
Dry run of a tabular file (CSV / XLSX): what the tabular ingest would do with a few rows, writing nothing.

For each chosen sheet it reproduces the tabular pipeline with the theme fixed: the same scan and
5-row preview (:func:`~scinr.newton.tabular.reader.scan_tabular_file`), the same model decision
and column mapping (:func:`~scinr.newton.tabular.nodes.decide_model`,
:func:`~scinr.newton.tabular.nodes.map_columns`, LLM stage ``tabular``), and the same row routing,
composite instantiation and ``normalization_model`` normalization as
:func:`~scinr.newton.tabular.graph_writer.write_tabular_subgraph`, on the first N data rows.
It never calls ``classify_theme``, never touches the graph store or the document storage, and,
like the ingest, does **not** run the ``post`` functions nor convert types on rows (the rows
are built with ``model_construct``).
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from langchain_core.callbacks import get_usage_metadata_callback
from pydantic import BaseModel, Field
from pydantic_core import to_jsonable_python

from scinr.newton.annotation.models import AnnotationDecision
from scinr.newton.config import get_config
from scinr.newton.entity_extraction.schema_composer import _to_snake_case
from scinr.newton.exceptions import ConfigurationError, ConversionError, TabularFileError
from scinr.newton.spec.dry_run import _check_model, _check_theme, _sum_tokens
from scinr.newton.spec.post import post_steps_of, record_steps_of
from scinr.newton.tabular.graph_writer import (
    _RAW_VALUE_MAX_CHARS,
    normalize_unique_keys,
    tabular_normalization_llm,
    uses_tabular_normalization,
)
from scinr.newton.tabular.models import ColumnMapping
from scinr.newton.tabular.nodes import decide_model, map_columns, tabular_file_data
from scinr.newton.tabular.normalization.detector import (
    _get_json_schema_extra,
    get_normalization_specs,
)
from scinr.newton.tabular.normalization.engine import NormalizationEngine
from scinr.newton.tabular.reader import (
    SheetScan,
    iter_sheet_batches,
    list_tabular_sheet_headers,
    scan_tabular_file,
)
from scinr.newton.tabular.rows import (
    RowSchema,
    _build_normalization_dedup_map,
    _build_row_dict,
    _instantiate_composite_plain,
    _instantiate_composite_with_normalization,
    compute_row_normalization_keys,
    resolve_row_schema,
)

logger = logging.getLogger(__name__)

DEFAULT_ROWS_PER_SHEET = 20
DEFAULT_MAX_SHEETS = 10
DEFAULT_MAX_ROWS_PER_SHEET = 50
DEFAULT_MAX_TOTAL_ROWS = 200

NO_DATA_ROWS = "no_data_rows"
WARNING_REPLACEMENT_CHARACTERS = "replacement_characters"
WARNING_DUPLICATE_HEADERS = "duplicate_headers"
_REPLACEMENT_CHARACTER = "�"

ColumnStatus = Literal["used", "low_confidence", "extra", "unknown_field", "unknown_model"]


class DryRunColumnTarget(BaseModel):
    """One entry of the LLM's column mapping, and whether the rows really use it.

    ``status``: ``used`` (its values reach the instance), ``low_confidence`` (the ingest ignores
    ``confidence == "low"`` entries), ``extra`` (``__extra__``: no field), ``unknown_field`` (the
    field is not in the target model), ``unknown_model`` (the target class is not one of the
    sheet's resolved complementary models, or the sheet has no model).
    """

    target_model: (
        str  # "primary", "supplementary" or a complementary class name, as the LLM gave it
    )
    model: str | None  # class of the field (None for supplementary fields and __extra__)
    field: str
    confidence: str
    notes: str | None = None
    status: ColumnStatus


class DryRunColumn(BaseModel):
    """A column of the sheet with its mapping entries (``targets: []``: the LLM did not name it)."""

    column: str
    targets: list[DryRunColumnTarget] = Field(default_factory=list)


class DryRunFieldWithoutColumn(BaseModel):
    """A field of the sheet's classes that no used mapping entry fills."""

    model: str | None  # None for a supplementary field
    field: str
    required: bool


class DryRunRowNormalization(BaseModel):
    """One ``normalization_model`` field of a row: its source values and the LLM's result."""

    model: str
    field: str
    source_values: dict[str, Any]
    result: dict[str, Any] | None = None  # None: the normalization LLM returned nothing for it


class DryRunRowResult(BaseModel):
    """One data row: its cells, the instance the ingest would write and its normalizations."""

    row_index: int  # 0-based among the sheet's data rows
    values: dict[str, str]  # header -> cell, cut to 500 characters
    extraction: dict[str, Any] | None = None  # model_dump(mode="json") of the composite instance
    normalizations: list[DryRunRowNormalization] = Field(default_factory=list)
    error: str | None = None
    instance: Any = Field(default=None, exclude=True)  # the composite in memory (not validated)


class DryRunSheetResult(BaseModel):
    """What the dry run found on one sheet."""

    sheet_index: int  # 0-based among the non-empty sheets (sheet number - 1)
    sheet_name: str
    headers: list[str]
    total_rows: int
    preview_row_indices: list[int]  # the data rows the LLM saw (spread over the whole sheet)
    chosen_model: str | None = None
    forced: bool = False
    confidence: str | None = None
    rationale: str | None = None
    complementary_models: list[str] = Field(default_factory=list)
    supplementary_fields: list[dict[str, Any]] = Field(default_factory=list)
    mapping: dict[str, Any] | None = None  # the LLM's ColumnMapping, as returned
    columns: list[DryRunColumn] = Field(default_factory=list)
    fields_without_column: list[DryRunFieldWithoutColumn] = Field(default_factory=list)
    normalization_applied: bool = False
    post_steps_skipped: bool = False
    warnings: list[str] = Field(default_factory=list)
    rows: list[DryRunRowResult] = Field(default_factory=list)
    error: str | None = None


class DryRunTabularResult(BaseModel):
    """Result of :func:`dry_run_tabular`."""

    kind: Literal["tabular"] = "tabular"
    theme_path: str
    sheet_count: int  # non-empty sheets in the file
    sheets: list[DryRunSheetResult]
    input_tokens: int | None = None
    output_tokens: int | None = None
    duration_ms: int


def _is_normalization_field(field_info: Any) -> bool:
    return bool(_get_json_schema_extra(field_info).get("normalization_model", False))


def _supplementary_names(schema: RowSchema) -> list[str]:
    taken = {schema.primary_field_name, *(_to_snake_case(c) for c in schema.comp_class_names)}
    return [name for name in schema.composite_cls.model_fields if name not in taken]


def _target_status(
    entry: Any, schema: RowSchema | None, supplementary: set[str]
) -> tuple[str | None, ColumnStatus]:
    """``(model, status)`` of one mapping entry, following ``rows._route_row_values``."""
    if entry.model_field_name == "__extra__":
        return None, "extra"
    target = entry.target_model
    if schema is None:
        return None, "unknown_model"
    if target == "primary":
        model = schema.primary_cls.__name__
        known = entry.model_field_name in schema.primary_cls.model_fields
    elif target == "supplementary":
        model = None
        known = entry.model_field_name in supplementary
    else:
        comp_cls = schema.comp_cls_map.get(target)
        if comp_cls is None or _to_snake_case(target) not in schema.composite_cls.model_fields:
            return target, "unknown_model"
        model = target
        known = entry.model_field_name in comp_cls.model_fields
    if entry.confidence == "low":
        return model, "low_confidence"
    return model, "used" if known else "unknown_field"


def analyze_mapping(
    headers: Sequence[str], mapping: ColumnMapping | None, schema: RowSchema | None
) -> tuple[list[DryRunColumn], list[DryRunFieldWithoutColumn]]:
    """What the rows really take from the LLM's column mapping.

    One :class:`DryRunColumn` per header, in order, with the mapping entries that name it (in
    mapping order; entries for a column that is not in *headers* are ignored). The statuses follow
    the ingest's routing: ``__extra__`` → ``extra``; ``confidence == "low"`` → ``low_confidence``;
    a field the target class does not have → ``unknown_field``; a complementary class that did not
    resolve, or no model at all (*schema* ``None``) → ``unknown_model``.

    The fields without column are those of the primary model, of each resolved complementary model
    and the supplementary fields that no ``used`` entry fills, in that order. Fields with
    ``normalization_model: True`` are left out: they are filled by the normalization, not by a
    column.
    """
    supplementary = set(_supplementary_names(schema)) if schema is not None else set()
    columns = {h: DryRunColumn(column=h) for h in headers}
    used: set[tuple[str | None, str]] = set()
    for entry in mapping.mappings if mapping is not None else []:
        column = columns.get(entry.column_name)
        if column is None:
            continue
        model, status = _target_status(entry, schema, supplementary)
        column.targets.append(
            DryRunColumnTarget(
                target_model=entry.target_model,
                model=model,
                field=entry.model_field_name,
                confidence=entry.confidence,
                notes=entry.notes,
                status=status,
            )
        )
        if status == "used":
            used.add((model, entry.model_field_name))

    missing: list[DryRunFieldWithoutColumn] = []
    if schema is not None:
        classes = [(schema.primary_cls.__name__, schema.primary_cls)]
        classes += [
            (name, schema.comp_cls_map[name])
            for name in schema.comp_class_names
            if _to_snake_case(name) in schema.composite_cls.model_fields
        ]
        for model_name, cls in classes:
            for field_name, info in cls.model_fields.items():
                if _is_normalization_field(info) or (model_name, field_name) in used:
                    continue
                missing.append(
                    DryRunFieldWithoutColumn(
                        model=model_name, field=field_name, required=info.is_required()
                    )
                )
        for field_name in _supplementary_names(schema):
            if (None, field_name) in used:
                continue
            info = schema.composite_cls.model_fields[field_name]
            missing.append(
                DryRunFieldWithoutColumn(model=None, field=field_name, required=info.is_required())
            )
    return list(columns.values()), missing


# --- The run ----------------------------------------------------------------------------


def _check_limits(
    sheet_from: int,
    sheet_to: int | None,
    rows_per_sheet: int,
    max_sheets: int,
    max_rows_per_sheet: int,
    max_total_rows: int,
) -> None:
    if sheet_from < 1:
        raise ConfigurationError(f"sheet_from must be 1 or more (got {sheet_from})")
    if sheet_to is not None and sheet_to < sheet_from:
        raise ConfigurationError(
            f"sheet_to must be sheet_from or more (got {sheet_from}..{sheet_to})"
        )
    if not 1 <= rows_per_sheet <= max_rows_per_sheet:
        raise ConfigurationError(
            f"A dry run takes between 1 and {max_rows_per_sheet} rows per sheet "
            f"(got {rows_per_sheet})"
        )
    sheets = sheet_to - sheet_from + 1 if sheet_to is not None else max_sheets
    if sheets > max_sheets:
        raise ConfigurationError(f"A dry run tests at most {max_sheets} sheets (got {sheets})")
    if sheets * rows_per_sheet > max_total_rows:
        raise ConfigurationError(
            f"A dry run tests at most {max_total_rows} rows in total "
            f"({sheets} sheets x {rows_per_sheet} rows per sheet)"
        )


def _unreadable(path: Path, exc: Exception) -> TabularFileError:
    if isinstance(exc, ConversionError) and path.suffix.lower() == ".xls":
        reason = "Excel 97-2003 (.xls) files are not supported: save it as .xlsx"
    else:
        reason = type(exc).__name__
    return TabularFileError(f"{path.name} cannot be read as a tabular file ({reason})")


def _read_first_rows(
    path: Path, scan: SheetScan, rows: int, delimiter: str | None
) -> list[list[str]]:
    """The first *rows* data rows of the sheet: one batch of the ingest's stream, then closed."""
    batches = iter_sheet_batches(path, scan["sheet_name"], rows, delimiter, layout=scan)
    try:
        return next(iter(batches), [])
    finally:
        close = getattr(batches, "close", None)
        if close is not None:
            close()


def _has_post_steps(cls: type) -> bool:
    """Whether *cls* declares ``post`` functions on a field or record steps (itself or a parent)."""
    fields = getattr(cls, "model_fields", {})
    if any(post_steps_of(info) for info in fields.values()):
        return True
    return any(record_steps_of(klass) for klass in cls.__mro__)


def _has_replacement(cells: Sequence[str]) -> bool:
    return any(_REPLACEMENT_CHARACTER in cell for cell in cells)


def _dump(instance: BaseModel) -> dict[str, Any]:
    try:
        return instance.model_dump(mode="json", warnings=False)
    except Exception:  # an unvalidated instance can hold values its serializer rejects
        return to_jsonable_python(dict(instance), fallback=repr)


async def _build_rows(
    rows: list[list[str]],
    headers: list[str],
    mapping: ColumnMapping,
    decision: AnnotationDecision,
    schema: RowSchema | None,
) -> tuple[list[DryRunRowResult], bool]:
    """Rows as the ingest instantiates them (``write_tabular_subgraph``); returns ``(rows, normalized)``."""
    results = [
        DryRunRowResult(
            row_index=i,
            values={h: v[:_RAW_VALUE_MAX_CHARS] for h, v in _build_row_dict(headers, row).items()},
        )
        for i, row in enumerate(rows)
    ]
    if schema is None:  # no model: the ingest writes the raw values
        return results, False

    cfg = get_config()
    engine: NormalizationEngine | None = None
    specs_cache: dict[type, list] = {}

    def specs(cls: type) -> list:
        if cls not in specs_cache:
            specs_cache[cls] = get_normalization_specs(cls)
        return specs_cache[cls]

    if uses_tabular_normalization(schema, cfg):
        llm = tabular_normalization_llm(cfg)
        dedup_map, _ = _build_normalization_dedup_map(
            headers=headers,
            row_batches=[rows],
            primary_cls=schema.primary_cls,
            comp_cls_map=schema.comp_cls_map,
            comp_class_names=schema.comp_class_names,
            mapping=mapping,
            get_specs_fn=specs,
        )
        if dedup_map:
            engine = await normalize_unique_keys(dedup_map, cfg, llm)

    for result, row in zip(results, rows, strict=True):
        row_keys = []
        if engine is not None:
            row_keys = compute_row_normalization_keys(
                headers=headers,
                row_values=row,
                mapping=mapping,
                primary_cls=schema.primary_cls,
                comp_cls_map=schema.comp_cls_map,
                comp_class_names=schema.comp_class_names,
                get_specs_fn=specs,
            )
        if engine is not None and row_keys:
            _, _, composite, _ = _instantiate_composite_with_normalization(
                table_composite_id="dry_run",
                row_index=result.row_index,
                headers=headers,
                row_values=row,
                mapping=mapping,
                decision=decision,
                primary_cls=schema.primary_cls,
                composite_cls=schema.composite_cls,
                primary_field_name=schema.primary_field_name,
                comp_cls_map=schema.comp_cls_map,
                comp_class_names=schema.comp_class_names,
                engine=engine,
                row_keys=row_keys,
            )
            for key in row_keys:
                normalized = engine.result_cache.get(key.unique_key)
                result.normalizations.append(
                    DryRunRowNormalization(
                        model=key.model_class_name,
                        field=key.field_name,
                        source_values=to_jsonable_python(key.source_values, fallback=str),
                        result=_dump(normalized) if normalized is not None else None,
                    )
                )
        else:
            _, _, composite, _ = _instantiate_composite_plain(
                table_composite_id="dry_run",
                row_index=result.row_index,
                headers=headers,
                row_values=row,
                mapping=mapping,
                decision=decision,
                primary_cls=schema.primary_cls,
                composite_cls=schema.composite_cls,
                primary_field_name=schema.primary_field_name,
                comp_cls_map=schema.comp_cls_map,
            )
        if composite is None:
            result.error = "The row did not produce an instance"
        else:
            result.extraction = _dump(composite)
            result.instance = composite
    return results, engine is not None


async def _decide_map_and_build(
    result: DryRunSheetResult,
    scan: SheetScan,
    path: Path,
    theme_path: str,
    model: str | None,
    rows_per_sheet: int,
    delimiter: str | None,
) -> list[list[str]]:
    """Decide (or force) the model, map the columns and build the rows; fills *result*.

    Returns the data rows read (``[]`` when the decision failed: ``result.error`` says why).
    """
    sheet = tabular_file_data(scan, path)
    state: dict[str, Any] = {
        "current_sheet": sheet,
        "current_theme": theme_path,  # fixed: classify_theme is not called
        "current_decision": None,
        "document_name": path.name,
        "errors": [],
    }
    if model is None:
        decided = await decide_model(state)  # type: ignore[arg-type]
        decision = decided.get("current_decision")
        if decision is None:
            errors = decided.get("errors") or []
            result.error = errors[-1] if errors else "The model decision returned nothing"
            return []
        result.chosen_model = decision.matched_model_class
        result.confidence = decision.confidence
        result.rationale = decision.rationale
        result.complementary_models = [cm.model_class for cm in decision.complementary_models]
        result.supplementary_fields = [
            sf.model_dump(mode="json") for sf in decision.supplementary_fields
        ]
    else:
        decision = AnnotationDecision(
            matched_model_class=model, rationale="Model forced by the dry run."
        )
        result.chosen_model = model
    state["current_decision"] = decision
    mapping: ColumnMapping = (await map_columns(state))["current_mapping"]  # type: ignore[arg-type]
    result.mapping = mapping.model_dump(mode="json")

    schema = resolve_row_schema(decision)
    result.columns, result.fields_without_column = analyze_mapping(scan["headers"], mapping, schema)
    if schema is not None:
        classes = [schema.primary_cls, *schema.comp_cls_map.values()]
        result.post_steps_skipped = any(_has_post_steps(c) for c in classes)

    rows = await asyncio.to_thread(_read_first_rows, path, scan, rows_per_sheet, delimiter)
    result.rows, result.normalization_applied = await _build_rows(
        rows, scan["headers"], mapping, decision, schema
    )
    return rows


async def _run_sheet(
    index: int,
    raw_header: list[str],
    scan: SheetScan,
    path: Path,
    theme_path: str,
    model: str | None,
    rows_per_sheet: int,
    delimiter: str | None,
) -> DryRunSheetResult:
    headers = scan["headers"]
    preview = scan["preview"]
    result = DryRunSheetResult(
        sheet_index=index,
        sheet_name=scan["sheet_name"],
        headers=headers,
        total_rows=scan["total_rows"],
        preview_row_indices=preview["row_indices"],
        forced=model is not None,
    )
    seen_cells = [*headers, *(cell for row in preview["preview_rows"] for cell in row)]
    if len(set(raw_header)) != len(raw_header):
        result.warnings.append(WARNING_DUPLICATE_HEADERS)
    rows: list[list[str]] = []
    if scan["total_rows"] == 0:
        result.error = NO_DATA_ROWS
    else:
        try:
            rows = await _decide_map_and_build(
                result, scan, path, theme_path, model, rows_per_sheet, delimiter
            )
        except Exception as exc:
            logger.warning("dry run: sheet %d failed: %s", index, type(exc).__name__)
            result.error = f"{type(exc).__name__}: {exc}"
            result.rows = []
    if _has_replacement([*seen_cells, *(cell for row in rows for cell in row)]):
        result.warnings.append(WARNING_REPLACEMENT_CHARACTERS)
    return result


async def dry_run_tabular(
    theme_path: str,
    path: Path,
    *,
    sheet_from: int = 1,
    sheet_to: int | None = None,
    rows_per_sheet: int = DEFAULT_ROWS_PER_SHEET,
    model: str | None = None,
    delimiter: str | None = None,
    header_row: int | None = None,
    header_rows: int | None = None,
    max_sheets: int = DEFAULT_MAX_SHEETS,
    max_rows_per_sheet: int = DEFAULT_MAX_ROWS_PER_SHEET,
    max_total_rows: int = DEFAULT_MAX_TOTAL_ROWS,
) -> DryRunTabularResult:
    """
    Run the tabular ingest on the first rows of some sheets of a CSV / XLSX, writing nothing.

    Call ``configure(user_theme_specs=[...], ...)`` first: the run uses the configured theme
    registry, LLM (stage ``tabular``) and normalization settings (``normalization_enabled``,
    ``normalization_batch_size``, ``normalization_llm``), like the ingest.

    Sheets are numbered from 1 in file order **among the non-empty sheets** (a sheet with only a
    header counts; the numbering of the ingest's ``table_<n>``). For each sheet from *sheet_from*
    to *sheet_to* (``None``: up to the last one, at most *max_sheets*), in order:

    1. The sheet is scanned like the ingest: headers, total rows and the 5-row preview spread
       over the whole sheet (the sheet is read entirely, in streaming). A sheet with a header and
       no data rows gets ``error = "no_data_rows"`` and no LLM call.
    2. The model is decided with the theme fixed to *theme_path* (``decide_model``;
       ``classify_theme`` is not called), or *model* is used as is (no decision, no
       complementary models nor supplementary fields).
    3. The columns are mapped (``map_columns``).
    4. The first *rows_per_sheet* data rows are routed and instantiated like the ingest
       (``model_construct``: **no** ``post`` functions, **no** type conversion), with the
       ``normalization_model`` normalization over those rows when the ingest would apply it.

    A sheet that fails keeps its ``error`` and does not stop the others. The other sheets of the
    file are read only up to their header. Nothing is written to the graph or the storage.

    Limits (checked before reading the file): ``1 <= sheet_from``, ``sheet_to >= sheet_from``,
    ``1 <= rows_per_sheet <= max_rows_per_sheet``, at most *max_sheets* sheets, and
    ``sheets x rows_per_sheet <= max_total_rows``, where *sheets* is ``sheet_to - sheet_from + 1``,
    or *max_sheets* when *sheet_to* is ``None`` (so "all sheets" takes at most
    ``max_total_rows // max_sheets`` rows per sheet).

    Args:
        theme_path: Path of a registered theme (not a support theme).
        path: The CSV / XLSX file; its name is the document name given to the LLM.
        sheet_from: First sheet (1-based, among the non-empty sheets).
        sheet_to: Last sheet, or ``None`` for all the remaining ones (up to *max_sheets*).
        rows_per_sheet: Data rows taken from the start of each sheet.
        model: Force this model class (it must belong to the theme) instead of deciding.
        delimiter: CSV delimiter; ``None`` detects it, like the ingest.
        header_row, header_rows: Where the header starts and how many rows make it up
            (``tabular_header_row`` / ``tabular_header_rows`` of the ingest); ``None`` detects
            them.
        max_sheets: Largest number of sheets tested.
        max_rows_per_sheet: Largest *rows_per_sheet* accepted.
        max_total_rows: Largest number of rows tested in all (see the limits above).

    Returns:
        A :class:`DryRunTabularResult`; ``sheets`` is empty when the range starts past the last
        non-empty sheet. Each row carries the composite instance in memory (``instance``, left
        out of ``model_dump``).

    Raises:
        ConfigurationError: Unknown or support theme, a limit not met, or a model that is not
            registered or does not belong to the theme.
        TabularFileError: The file cannot be read (binary CSV, broken workbook, ``.xls``,
            extension that is not tabular).
    """
    _check_theme(theme_path)
    _check_limits(
        sheet_from, sheet_to, rows_per_sheet, max_sheets, max_rows_per_sheet, max_total_rows
    )
    _check_model(theme_path, model)
    path = Path(path)
    started = time.monotonic()
    try:
        sheet_headers = await asyncio.to_thread(
            list_tabular_sheet_headers, path, delimiter, header_row, header_rows
        )
    except Exception as exc:
        raise _unreadable(path, exc) from exc

    last = len(sheet_headers) if sheet_to is None else min(sheet_to, len(sheet_headers))
    chosen = list(range(sheet_from - 1, min(last, sheet_from - 1 + max_sheets)))
    results: list[DryRunSheetResult] = []
    input_tokens = output_tokens = None
    if chosen:
        names = [sheet_headers[i][0] for i in chosen]
        try:
            scans = await asyncio.to_thread(
                scan_tabular_file, path, delimiter, names, header_row, header_rows
            )
        except Exception as exc:
            raise _unreadable(path, exc) from exc
        by_name = {scan["sheet_name"]: scan for scan in scans}
        if set(by_name) != set(names):
            raise TabularFileError(f"{path.name} changed while it was being read")
        with get_usage_metadata_callback() as usage_callback:
            for index in chosen:
                name, raw_header = sheet_headers[index]
                results.append(
                    await _run_sheet(
                        index,
                        raw_header,
                        by_name[name],
                        path,
                        theme_path,
                        model,
                        rows_per_sheet,
                        delimiter,
                    )
                )
        input_tokens, output_tokens = _sum_tokens(usage_callback.usage_metadata)
    return DryRunTabularResult(
        theme_path=theme_path,
        sheet_count=len(sheet_headers),
        sheets=results,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        duration_ms=int((time.monotonic() - started) * 1000),
    )
