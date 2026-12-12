"""
Dry-run extraction: pick a model and extract from a few pages without writing anything.

The run works on the theme registry that ``configure()`` already built (with the draft
specification and its dependencies in ``user_theme_specs``). It reuses the annotation and
extraction helpers of the pipeline that need no graph store, and never touches the graph
or the document storage.
"""

from __future__ import annotations

import logging
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback
from pydantic import BaseModel, Field
from pydantic_core import to_jsonable_python

from scinr.newton.annotation.nodes import _decide_model
from scinr.newton.config import get_llm_semaphore
from scinr.newton.converters.base import ConversionError, IntermediateDocument, IntermediatePage
from scinr.newton.converters.main import convert_single_file
from scinr.newton.entity_extraction.model_resolver import resolve_model_class
from scinr.newton.entity_extraction.nodes import _compose_schema, _extract_entities
from scinr.newton.exceptions import ConfigurationError, ModelError
from scinr.newton.spec.post import trace_post_changes
from scinr.newton.utils.theme_registry import get_theme_registry

logger = logging.getLogger(__name__)

DEFAULT_MAX_PAGES = 10


class PostChange(BaseModel):
    """One change made by a normalization function (``trace_post_changes``)."""

    model: str | None
    field: str
    before: Any
    after: Any
    error: str | None = None


class DryRunPageResult(BaseModel):
    """What the dry run found on one page."""

    page_index: int
    chosen_model: str | None
    forced: bool
    confidence: str | None = None
    rationale: str | None = None
    complementary_models: list[str] = Field(default_factory=list)
    extraction: dict[str, Any] | None = None
    post_changes: list[PostChange] = Field(default_factory=list)
    error: str | None = None


class DryRunResult(BaseModel):
    """Result of :func:`dry_run_extraction`."""

    theme_path: str
    pages: list[DryRunPageResult]
    input_tokens: int | None = None
    output_tokens: int | None = None
    duration_ms: int


def _check_theme(theme_path: str) -> None:
    """The theme must be registered and not a support theme (``ConfigurationError``)."""
    registry = get_theme_registry()
    if theme_path in registry.support_theme_paths():
        raise ConfigurationError(
            f"Theme {theme_path!r} is a support theme: it has no selectable models. "
            f"Test a theme that uses it."
        )
    if theme_path not in registry.get_all_theme_paths():
        raise ConfigurationError(f"Unknown theme {theme_path!r}")


def _check_model(theme_path: str, model: str | None) -> None:
    """A forced *model* must be registered and belong to the theme (``ConfigurationError``)."""
    if model is None:
        return
    registry = get_theme_registry()
    try:
        model_class = resolve_model_class(model)
    except ModelError as exc:
        raise ConfigurationError(f"Model {model!r} is not registered") from exc
    node = registry.find_best_theme(theme_path)
    if model_class not in node.all_models:
        raise ConfigurationError(f"Model {model!r} does not belong to theme {theme_path!r}")


def _check_request(theme_path: str, page_count: int, model: str | None, max_pages: int) -> None:
    _check_theme(theme_path)
    if not 1 <= page_count <= max_pages:
        raise ConfigurationError(
            f"A dry run needs between 1 and {max_pages} pages (got {page_count})"
        )
    _check_model(theme_path, model)


def _page_context(index: int, text: str) -> dict:
    info_units = [
        {
            "info_unit_id": f"dry_run_{index}",
            "title": f"Page {index + 1}",
            "description": text,
            "order": 0,
        }
    ]
    return {
        "node_id": f"page_{index + 1}",
        "full_id": f"dry_run::{index}",
        "title": f"Page {index + 1}",
        "role": "page",
        "info_units": info_units,
        "children": [],
    }


async def _run_page(
    index: int, text: str, theme_path: str, model: str | None, user_context: str
) -> DryRunPageResult:
    ctx = _page_context(index, text)
    result = DryRunPageResult(page_index=index, chosen_model=model, forced=model is not None)
    target: dict[str, Any] = {
        "model_class": model,
        "complementary_models": [],
        "supplementary_fields": [],
        "node_full_id": ctx["full_id"],
    }
    if model is None:
        async with get_llm_semaphore():
            decision, error = await _decide_model(ctx, ctx["node_id"], theme_path, user_context)
        if decision is None:
            result.error = error or "Annotation returned no decision"
            return result
        result.chosen_model = decision.matched_model_class
        result.confidence = decision.confidence
        result.rationale = decision.rationale
        result.complementary_models = [cm.model_class for cm in decision.complementary_models]
        target["model_class"] = decision.matched_model_class
        target["complementary_models"] = [cm.model_dump() for cm in decision.complementary_models]
        target["supplementary_fields"] = [sf.model_dump() for sf in decision.supplementary_fields]
    schema, error = _compose_schema(target)
    if schema is None:
        result.error = error
        return result
    async with get_llm_semaphore():
        parsed, error = await _extract_entities(
            schema,
            ctx["info_units"],
            ctx["full_id"],
            node_id=ctx["node_id"],
            node_title=ctx["title"],
        )
    if parsed is None:
        result.error = error or "Extraction returned nothing"
        return result
    result.extraction = parsed.model_dump(mode="json")
    return result


def _sum_tokens(usage: dict[str, Any]) -> tuple[int | None, int | None]:
    if not usage:
        return None, None
    return (
        sum(int(u.get("input_tokens", 0)) for u in usage.values()),
        sum(int(u.get("output_tokens", 0)) for u in usage.values()),
    )


async def dry_run_extraction(
    theme_path: str,
    *,
    pages: Sequence[str | IntermediatePage],
    model: str | None = None,
    user_context: str = "",
    max_pages: int = DEFAULT_MAX_PAGES,
) -> DryRunResult:
    """
    Choose a model (or use *model*) and extract from each page, writing nothing.

    Call ``configure(user_theme_specs=[...], ...)`` first: the run uses the configured
    theme registry. Each page is one node with one information unit. Pages are processed
    in order; a page that fails keeps its ``error`` and does not stop the others.

    Args:
        theme_path: Path of a registered theme.
        pages: Page texts or converted pages (1 to *max_pages*).
        model: Force this model class (it must belong to the theme) instead of annotating.
        user_context: Free text given to the annotator.
        max_pages: Largest number of pages accepted.

    Raises:
        ConfigurationError: Unknown theme, page count out of range, or a model that is not
            registered or does not belong to the theme.
    """
    _check_request(theme_path, len(pages), model, max_pages)
    started = time.monotonic()
    results: list[DryRunPageResult] = []
    with get_usage_metadata_callback() as usage_callback:
        for index, page in enumerate(pages):
            text = page if isinstance(page, str) else page.markdown
            with trace_post_changes() as changes:
                try:
                    page_result = await _run_page(index, text, theme_path, model, user_context)
                except Exception as exc:
                    logger.warning("dry run: page %d failed: %s", index, type(exc).__name__)
                    page_result = DryRunPageResult(
                        page_index=index,
                        chosen_model=model,
                        forced=model is not None,
                        error=f"{type(exc).__name__}: {exc}",
                    )
            page_result.post_changes = [
                PostChange(
                    model=change["model"],
                    field=change["field"],
                    before=to_jsonable_python(change["before"]),
                    after=to_jsonable_python(change["after"]),
                    error=change["error"],
                )
                for change in changes
            ]
            results.append(page_result)
    input_tokens, output_tokens = _sum_tokens(usage_callback.usage_metadata)
    return DryRunResult(
        theme_path=theme_path,
        pages=results,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        duration_ms=int((time.monotonic() - started) * 1000),
    )


async def convert_file_to_pages(
    path: Path, *, max_pages: int = DEFAULT_MAX_PAGES
) -> list[IntermediatePage]:
    """
    Convert a file to pages without storing anything (a temporary directory holds the JSON).

    Raises:
        ConversionError: The converter failed or produced no pages.
        UnsupportedFormatError: No converter exists for the file's extension.
    """
    with tempfile.TemporaryDirectory() as tmp:
        written = await convert_single_file(path, Path(tmp), raw_file_repo=None, page_repo=None)
        if written is None:
            raise ConversionError(f"Conversion of {path.name} produced no output")
        document = IntermediateDocument.model_validate_json(written.read_text(encoding="utf-8"))
    if not document.pages:
        raise ConversionError(f"{path.name} has no pages")
    return document.pages[:max_pages]
