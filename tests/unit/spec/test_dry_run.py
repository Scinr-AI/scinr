"""dry_run_extraction and convert_file_to_pages: extraction without a graph or storage."""

from __future__ import annotations

from pathlib import Path

import pytest

from scinr.newton import configure
from scinr.newton.annotation.models import AnnotationDecision
from scinr.newton.converters.base import ConversionError, IntermediatePage
from scinr.newton.exceptions import ConfigurationError
from scinr.newton.spec import dry_run as dry_run_module
from scinr.newton.spec.build import _clear_spec_cache
from scinr.newton.spec.dry_run import (
    DryRunResult,
    convert_file_to_pages,
    dry_run_extraction,
)

pytestmark = pytest.mark.usefixtures("legacy_converters")

NEO = {"neo4j_user": "neo4j", "neo4j_password": "pw"}


@pytest.fixture(autouse=True)
def _clean_cache():
    _clear_spec_cache()
    yield
    _clear_spec_cache()


def spec(path: str, model: str, *, extra: dict | None = None) -> dict:
    fields = {"name": {"type": "str | None", "default": None, "description": "Name."}}
    fields.update(extra or {})
    return {
        "spec_version": 1,
        "theme": {"path": path, "description": f"Theme {path}", "depends_on": []},
        "models": {model: {"base": "plain", "doc": "d", "fields": fields}},
        "selectable": [model],
    }


class FakeLlm:
    """Stands in for the annotation and extraction calls (no real LLM)."""

    def __init__(self, monkeypatch, *, model: str = "StabilitySection", payload=None):
        self.model = model
        self.payload = payload or {"name": "alpha"}
        self.decide_calls = 0
        self.extract_calls = 0
        self.fail_extract_at: dict[int, str] = {}
        monkeypatch.setattr(dry_run_module, "_decide_model", self.decide)
        monkeypatch.setattr(dry_run_module, "_extract_entities", self.extract)

    async def decide(self, ctx, node_id, theme, user_context):
        self.decide_calls += 1
        return AnnotationDecision(
            matched_model_class=self.model, confidence="high", rationale="It fits."
        ), None

    async def extract(self, schema, info_units, node_full_id, node_id=None, node_title=None):
        index = self.extract_calls
        self.extract_calls += 1
        mode = self.fail_extract_at.get(index)
        if mode == "returns":
            return None, "extract failed"
        if mode == "raises":
            raise RuntimeError("boom")
        field = next(iter(schema.model_fields))
        return schema.model_validate({field: self.payload}), None


def configured(*specs) -> None:
    configure(
        **NEO, user_theme_specs=list(specs), spec_namespace="org_test", spec_tenant_id="tenant_test"
    )


async def test_annotation_chooses_the_model(monkeypatch):
    configured(spec("stability", "StabilitySection"))
    fake = FakeLlm(monkeypatch)
    result = await dry_run_extraction("stability", pages=["Some text", "More text"])
    assert isinstance(result, DryRunResult)
    assert result.theme_path == "stability"
    assert [p.page_index for p in result.pages] == [0, 1]
    page = result.pages[0]
    assert page.chosen_model == "StabilitySection"
    assert page.forced is False
    assert page.confidence == "high"
    assert page.rationale == "It fits."
    assert page.extraction == {"stability_section": {"name": "alpha"}}
    assert page.error is None
    assert fake.decide_calls == 2
    assert result.duration_ms >= 0
    result.model_dump(mode="json")


async def test_forced_model_skips_the_annotator(monkeypatch):
    configured(spec("stability", "StabilitySection"))
    fake = FakeLlm(monkeypatch)
    result = await dry_run_extraction("stability", pages=["text"], model="StabilitySection")
    assert fake.decide_calls == 0
    page = result.pages[0]
    assert page.forced is True
    assert page.chosen_model == "StabilitySection"
    assert page.confidence is None
    assert page.extraction is not None


async def test_pages_can_be_intermediate_pages(monkeypatch):
    configured(spec("stability", "StabilitySection"))
    seen = []
    fake = FakeLlm(monkeypatch)
    original = fake.decide

    async def spy(ctx, node_id, theme, user_context):
        seen.append((ctx["info_units"][0]["description"], ctx["full_id"], user_context))
        return await original(ctx, node_id, theme, user_context)

    monkeypatch.setattr(dry_run_module, "_decide_model", spy)
    await dry_run_extraction(
        "stability",
        pages=[IntermediatePage(index=0, markdown="# Page body")],
        user_context="ctx",
    )
    assert seen == [("# Page body", "dry_run::0", "ctx")]


async def test_decision_without_model_uses_the_default_triples(monkeypatch):
    configured(spec("stability", "StabilitySection"))
    fake = FakeLlm(monkeypatch)

    async def no_match(ctx, node_id, theme, user_context):
        return AnnotationDecision(matched_model_class=None, rationale="Nothing fits."), None

    monkeypatch.setattr(dry_run_module, "_decide_model", no_match)
    seen = []

    async def extract(schema, *args, **kwargs):
        seen.append(schema.__name__)
        return schema.model_validate({"triples": []}), None

    monkeypatch.setattr(dry_run_module, "_extract_entities", extract)
    result = await dry_run_extraction("stability", pages=["text"])
    assert fake.extract_calls == 0
    assert seen == ["Triple"]
    assert result.pages[0].chosen_model is None


async def test_annotation_error_is_reported_per_page(monkeypatch):
    configured(spec("stability", "StabilitySection"))
    FakeLlm(monkeypatch)
    calls = {"n": 0}

    async def flaky(ctx, node_id, theme, user_context):
        calls["n"] += 1
        if calls["n"] == 1:
            return None, "decide_model failed"
        return AnnotationDecision(
            matched_model_class="StabilitySection", confidence="low", rationale="r"
        ), None

    monkeypatch.setattr(dry_run_module, "_decide_model", flaky)
    result = await dry_run_extraction("stability", pages=["a", "b"])
    assert result.pages[0].error == "decide_model failed"
    assert result.pages[0].extraction is None
    assert result.pages[1].error is None


async def test_invalid_requests_are_configuration_errors(monkeypatch):
    configured(spec("stability", "StabilitySection"), spec("other", "OtherModel"))
    FakeLlm(monkeypatch)
    with pytest.raises(ConfigurationError, match="OtherModel"):
        await dry_run_extraction("stability", pages=["t"], model="OtherModel")
    with pytest.raises(ConfigurationError, match="unknown"):
        await dry_run_extraction("unknown", pages=["t"])
    with pytest.raises(ConfigurationError, match="NoSuchModel"):
        await dry_run_extraction("stability", pages=["t"], model="NoSuchModel")
    with pytest.raises(ConfigurationError, match="pages"):
        await dry_run_extraction("stability", pages=["t"] * 11, max_pages=10)
    with pytest.raises(ConfigurationError, match="pages"):
        await dry_run_extraction("stability", pages=[])


@pytest.mark.parametrize("mode", ["returns", "raises"])
async def test_a_failing_page_does_not_stop_the_others(monkeypatch, mode):
    configured(spec("stability", "StabilitySection"))
    fake = FakeLlm(monkeypatch)
    fake.fail_extract_at = {1: mode}
    result = await dry_run_extraction("stability", pages=["a", "b", "c"])
    assert [p.error is None for p in result.pages] == [True, False, True]
    assert result.pages[1].extraction is None
    if mode == "returns":
        assert result.pages[1].error == "extract failed"
    else:
        assert result.pages[1].error == "RuntimeError: boom"
    assert result.pages[2].extraction is not None


async def test_post_functions_are_traced(monkeypatch):
    configured(
        spec(
            "stability",
            "StabilitySection",
            extra={
                "batch": {"type": "str | None", "default": None, "description": "Batch."},
                "expiry": {
                    "type": "str | None",
                    "default": None,
                    "description": "Expiry.",
                    "post": [{"fn": "clear_if_empty", "args": {"fields": ["batch"]}}],
                },
                "date": {
                    "type": "str | None",
                    "default": None,
                    "description": "Date.",
                    "post": [{"fn": "date", "args": {"formats": ["%d/%m/%Y"]}}],
                },
            },
        )
    )
    FakeLlm(monkeypatch, payload={"date": "15/04/2023", "expiry": "2030", "batch": None})
    result = await dry_run_extraction("stability", pages=["t"])
    page = result.pages[0]
    assert page.extraction["stability_section"]["date"] == "2023-04-15"
    assert page.extraction["stability_section"]["expiry"] is None
    by_field = {c.field: c for c in page.post_changes}
    assert by_field["date"].before == "15/04/2023"
    assert by_field["date"].after == "2023-04-15"
    assert by_field["date"].error is None
    assert by_field["expiry"].before == "2030"
    assert by_field["expiry"].after is None


async def test_a_failing_post_function_keeps_the_value_and_reports_the_error(monkeypatch):
    configured(
        spec(
            "stability",
            "StabilitySection",
            extra={
                "date": {
                    "type": "str | None",
                    "default": None,
                    "description": "Date.",
                    "post": [{"fn": "date", "args": {"formats": ["%d/%m/%Y"]}}],
                },
            },
        )
    )
    FakeLlm(monkeypatch, payload={"date": "pending"})
    result = await dry_run_extraction("stability", pages=["t"])
    page = result.pages[0]
    assert page.extraction["stability_section"]["date"] == "pending"
    assert [c.error is not None for c in page.post_changes] == [True]
    assert page.post_changes[0].before == page.post_changes[0].after == "pending"


async def test_nothing_is_written_to_the_graph(monkeypatch):
    configured(spec("stability", "StabilitySection"))
    FakeLlm(monkeypatch)

    def forbidden(*args, **kwargs):
        raise AssertionError("dry_run_extraction must not touch the graph store")

    for target in (
        "scinr.newton.graph.get_graph_store",
        "scinr.newton.annotation.nodes.get_graph_store",
        "scinr.newton.entity_extraction.nodes.get_graph_store",
    ):
        monkeypatch.setattr(target, forbidden)
    result = await dry_run_extraction("stability", pages=["t"])
    assert result.pages[0].error is None


async def test_tokens_are_none_without_usage(monkeypatch):
    configured(spec("stability", "StabilitySection"))
    FakeLlm(monkeypatch)
    result = await dry_run_extraction("stability", pages=["t"])
    assert result.input_tokens in (None, 0)
    assert result.output_tokens in (None, 0)


async def test_convert_file_to_pages_reads_a_text_file(tmp_path: Path, monkeypatch):
    source = tmp_path / "note.txt"
    source.write_text("First paragraph.\n\nSecond paragraph.", encoding="utf-8")
    created: list[Path] = []
    real = dry_run_module.tempfile.TemporaryDirectory

    class Spy(real):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(Path(self.name))

    monkeypatch.setattr(dry_run_module.tempfile, "TemporaryDirectory", Spy)
    pages = await convert_file_to_pages(source)
    assert pages
    assert all(isinstance(p, IntermediatePage) for p in pages)
    assert "First paragraph." in pages[0].markdown
    assert created and not created[0].exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["note.txt"]


async def test_convert_file_to_pages_limits_the_pages(tmp_path: Path, monkeypatch):
    source = tmp_path / "note.txt"
    source.write_text("text", encoding="utf-8")
    pages = [IntermediatePage(index=i, markdown=f"p{i}") for i in range(5)]

    from scinr.newton.converters.base import IntermediateDocument

    async def fake_convert(path, output_dir, **kwargs):
        assert kwargs["raw_file_repo"] is None and kwargs["page_repo"] is None
        target = output_dir / "doc.json"
        target.write_text(IntermediateDocument(pages=pages).to_json(), encoding="utf-8")
        return target

    monkeypatch.setattr(dry_run_module, "convert_single_file", fake_convert)
    assert len(await convert_file_to_pages(source, max_pages=3)) == 3


async def test_convert_file_to_pages_without_pages_is_a_conversion_error(
    tmp_path: Path, monkeypatch
):
    source = tmp_path / "note.txt"
    source.write_text("text", encoding="utf-8")
    from scinr.newton.converters.base import IntermediateDocument

    async def fake_convert(path, output_dir, **kwargs):
        target = output_dir / "doc.json"
        target.write_text(IntermediateDocument(pages=[]).to_json(), encoding="utf-8")
        return target

    monkeypatch.setattr(dry_run_module, "convert_single_file", fake_convert)
    with pytest.raises(ConversionError):
        await convert_file_to_pages(source)


def test_dry_run_rejects_support_theme():
    support = {
        "spec_version": 1,
        "theme": {"path": "onto/core", "description": "Shared.", "role": "support"},
        "models": {
            "Organization": {
                "base": "plain",
                "doc": "d",
                "fields": {"name": {"type": "str | None", "default": None, "description": "n"}},
            }
        },
    }
    configure(**NEO, user_theme_specs=[support], spec_namespace="org_t", spec_tenant_id="t")
    with pytest.raises(ConfigurationError, match="support theme"):
        dry_run_module._check_request("onto/core", 1, None, 5)
