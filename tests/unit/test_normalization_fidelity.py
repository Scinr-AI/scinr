"""
tests/unit/test_normalization_fidelity.py -- the tabular normalization loses nothing silently
(plan ingesta-fiel/02, cases 1-3 of the report script, no LLM and no database).

1. A ``list[X]`` normalization field receives a list with every element (not one loose object).
2. The LLM answers with the entry number, a trimmed key or the hash: every answer is found; what
   is unanswered is re-sent one by one and, if it stays unanswered, counted.
3. The row is revalidated after normalizing: keys a parent derives for its children are there,
   ``dict`` submodels become instances, and what cannot be converted is counted.

The minimal models reproduce the ontology of the report: a ``list[X]`` normalized field, a
``mode="before"`` validator that computes the children's keys, ``validate_assignment``.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Annotated, Any

import pytest
from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from scinr.newton.entity_extraction.graph_mapper import _count_stringified_submodel
from scinr.newton.losses import LossCounter, collecting, record_loss
from scinr.newton.results import DocumentResult, PipelineResult, StageResult
from scinr.newton.tabular.graph_writer import normalize_unique_keys
from scinr.newton.tabular.models import ColumnFieldMapping, ColumnMapping
from scinr.newton.tabular.normalization.detector import get_normalization_specs
from scinr.newton.tabular.normalization.engine import NormalizationEngine
from scinr.newton.tabular.normalization.models import NormalizationEntry
from scinr.newton.tabular.rows import (
    _build_normalization_dedup_map,
    _instantiate_composite_plain,
    _instantiate_composite_with_normalization,
    _revalidate_composite,
)


def norm(source: str) -> dict:
    return {"normalization_model": True, "normalization_source_fields": [source]}


class Line(BaseModel):
    text: str | None = None
    key: str | None = None


class Record(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    lines_raw: str | None = None
    lines: list[Line] | None = Field(default=None, json_schema_extra=norm("lines_raw"))


class RecordWithKeys(Record):
    """The parent computes the key of each child (usual ontology pattern)."""

    @model_validator(mode="before")
    @classmethod
    def _derive(cls, data: Any) -> Any:
        values = dict(data)
        items = values.get("lines")
        if items:
            values["lines"] = [
                {**dict(item), "key": f"K:{dict(item).get('text')}"} for item in items
            ]
        return values


class _ScriptedLLM:
    """``with_structured_output`` fake: ``answer(entries)`` returns the ``results`` of each call.

    ``entries`` are the ``(number, source_text)`` pairs of the ``--- Entry N ---`` blocks sent.
    """

    def __init__(self, answer) -> None:
        self.answer = answer
        self.calls: list[list[tuple[str, str]]] = []

    def with_structured_output(self, schema, **_):
        outer = self

        class _Runnable:
            async def ainvoke(self, messages):
                import re

                text = str(messages[-1].content) + "\n"
                entries = re.findall(r"--- Entry (\S+) ---\nSource data:\n((?:  .*\n)*)", text)
                outer.calls.append(entries)
                return schema.model_validate({"results": outer.answer(entries)})

        return _Runnable()


@pytest.fixture(autouse=True)
def _llm_semaphore(monkeypatch):
    import asyncio

    semaphore = asyncio.Semaphore(4)
    monkeypatch.setattr("scinr.newton.config.get_llm_semaphore", lambda: semaphore)


def _entries(n: int, target=Line, is_list: bool = False) -> list[NormalizationEntry]:
    return [
        NormalizationEntry(
            instance_id=0,
            model_class_name="Record",
            field_name="lines",
            target_type=target,
            source_values={"lines_raw": f"value {i}"},
            unique_key=NormalizationEngine.make_unique_key(
                target, is_list, {"lines_raw": f"value {i}"}
            ),
            is_list=is_list,
        )
        for i in range(n)
    ]


# --- Case 1: list fields ---------------------------------------------------------------------


def test_the_spec_knows_the_field_is_a_list():
    (spec,) = get_normalization_specs(Record)
    assert spec.target_type is Line and spec.is_list is True


def test_is_list_is_detected_through_optional_and_annotated():
    class A(BaseModel):
        plain: Line | None = Field(default=None, json_schema_extra=norm("x"))
        wrapped: Annotated[list[Line], "meta"] = Field(default=[], json_schema_extra=norm("x"))
        union: list[Line] | None = Field(default=None, json_schema_extra=norm("x"))

    by_name = {s.field_name: s.is_list for s in get_normalization_specs(A)}
    assert by_name == {"plain": False, "wrapped": True, "union": True}


def test_a_list_key_does_not_share_cache_with_a_simple_field():
    values = {"lines_raw": "a"}
    simple = NormalizationEngine.make_unique_key(Line, False, values)
    as_list = NormalizationEngine.make_unique_key(Line, True, values)
    assert simple.startswith("Line:") and as_list.startswith("Line[]:")
    assert simple.split(":")[1] == as_list.split(":")[1] != ""


async def test_the_llm_is_asked_for_a_list_and_the_field_gets_every_element():
    llm = _ScriptedLLM(
        lambda entries: [
            {"key": n, "result": [{"text": "primera línea"}, {"text": "segunda línea"}]}
            for n, _ in entries
        ]
    )
    engine = NormalizationEngine(llm=llm)
    (entry,) = _entries(1, is_list=True)

    await engine.process_key_batch([entry])

    record = Record.model_construct(lines_raw="primera línea\nsegunda línea")
    assert engine.apply_cached_to_instance(record, "lines", entry.unique_key) is True
    assert isinstance(record.lines, list) and len(record.lines) == 2
    assert all(isinstance(line, Line) for line in record.lines)


async def test_the_list_schema_asks_for_list_of_the_model():
    seen = {}

    class _Llm:
        def with_structured_output(self, schema, **_):
            seen["result"] = (
                schema.model_fields["results"].annotation.__args__[0].model_fields["result"]
            )

            class _R:
                async def ainvoke(self, _m):
                    return schema.model_validate({"results": []})

            return _R()

    await NormalizationEngine(llm=_Llm()).process_key_batch(_entries(1, is_list=True))
    assert seen["result"].annotation == list[Line]
    assert "empty list" in seen["result"].description


def test_a_value_the_field_rejects_is_not_assigned_and_is_counted(caplog):
    class Other(BaseModel):
        x: int = 0

    engine = NormalizationEngine(llm=None)
    engine.result_cache["Line[]:k"] = Other(x=1)  # a single loose object where a list is due
    record = Record.model_construct(lines_raw="a")

    with caplog.at_level(logging.WARNING):
        applied = engine.apply_cached_to_instance(record, "lines", "Line[]:k")

    assert applied is False
    assert record.lines is None  # no unvalidated object left in the field
    assert engine.losses["normalization_rejected"] == 1
    assert any("Line[]:k" in r.message and "lines" in r.message for r in caplog.records)


# --- Case 2: trimmed keys, retry, unanswered -------------------------------------------------


async def test_trimmed_keys_still_find_their_entry():
    entries = _entries(5)
    # The report: the model answered with the hash only, without the 'Type:' prefix.
    llm = _ScriptedLLM(
        lambda _e: [
            {"key": e.unique_key.split(":", 1)[1], "result": {"text": "ok"}} for e in entries
        ]
    )
    engine = NormalizationEngine(llm=llm)

    out = await engine.process_key_batch(entries)

    assert len(llm.calls) == 1  # no retry needed
    assert len(out) == 5 and all(e.unique_key in engine.result_cache for e in entries)
    assert not engine.losses


async def test_answers_by_number_full_key_and_hash_are_all_matched():
    entries = _entries(4)
    keys = ["2", entries[0].unique_key, entries[3].unique_key.split(":", 1)[1], "Entry 3"]
    llm = _ScriptedLLM(
        lambda _e: [{"key": k, "result": {"text": f"r{i}"}} for i, k in enumerate(keys)]
    )
    engine = NormalizationEngine(llm=llm)

    await engine.process_key_batch(entries)

    texts = {e.unique_key: engine.result_cache[e.unique_key].text for e in entries}
    assert texts[entries[1].unique_key] == "r0"  # number "2"
    assert texts[entries[0].unique_key] == "r1"  # full key
    assert texts[entries[3].unique_key] == "r2"  # hash
    assert texts[entries[2].unique_key] == "r3"  # "Entry 3"


async def test_unknown_and_duplicate_keys_are_dropped(caplog):
    entries = _entries(2)
    llm = _ScriptedLLM(
        lambda _e: [
            {"key": "1", "result": {"text": "first"}},
            {"key": "1", "result": {"text": "duplicate"}},
            {"key": "99", "result": {"text": "unknown"}},
            {"key": "2", "result": {"text": "second"}},
        ]
    )
    engine = NormalizationEngine(llm=llm)

    with caplog.at_level(logging.WARNING):
        await engine.process_key_batch(entries)

    assert engine.result_cache[entries[0].unique_key].text == "first"
    assert engine.result_cache[entries[1].unique_key].text == "second"
    assert len(engine.result_cache) == 2
    assert len(llm.calls) == 1


async def test_omitted_entries_are_resent_one_by_one_once():
    entries = _entries(5)

    def answer(sent):
        # The batch call omits entries 2 and 4; the single calls get answered.
        omitted = {"2", "4"} if len(sent) == 5 else set()
        return [{"key": n, "result": {"text": f"v{n}"}} for n, _ in sent if n not in omitted]

    llm = _ScriptedLLM(answer)
    engine = NormalizationEngine(llm=llm)

    out = await engine.process_key_batch(entries)

    assert [len(c) for c in llm.calls] == [5, 1, 1]  # the batch, then one call per omitted entry
    assert len(out) == 5 and len(engine.result_cache) == 5
    assert not engine.losses


async def test_an_entry_that_never_gets_an_answer_is_counted():
    entries = _entries(3)
    stubborn = "value 1"

    def answer(sent):
        return [{"key": n, "result": {"text": "ok"}} for n, src in sent if stubborn not in src]

    llm = _ScriptedLLM(answer)
    engine = NormalizationEngine(llm=llm)

    out = await engine.process_key_batch(entries)

    assert len(llm.calls) == 2  # the batch + ONE retry of the stubborn entry (no further retry)
    assert len(out) == 2 and entries[1].unique_key not in engine.result_cache
    assert engine.losses["normalization_unanswered"] == 1


async def test_a_failed_batch_call_counts_its_entries_as_unanswered(monkeypatch):
    class _Llm:
        def with_structured_output(self, schema, **_):
            class _R:
                async def ainvoke(self, _m):
                    raise ValueError("boom")

            return _R()

    engine = NormalizationEngine(llm=_Llm())
    out = await engine.process_key_batch(_entries(3))
    assert out == {} and engine.losses["normalization_unanswered"] == 3


async def test_normalize_unique_keys_hands_the_losses_to_the_caller():
    entries = _entries(2)
    llm = _ScriptedLLM(lambda sent: [])  # never answers
    losses = LossCounter()
    cfg = SimpleNamespace(normalization_batch_size=5, llm_concurrency=2)

    engine = await normalize_unique_keys(
        {e.unique_key: e for e in entries}, cfg, llm, losses=losses
    )

    assert engine.losses is losses
    assert losses["normalization_unanswered"] == 2


async def test_list_and_simple_entries_of_one_type_go_in_separate_calls():
    simple = _entries(1)
    listed = _entries(1, is_list=True)
    # An answer that is a single object: valid for the simple schema, not for the list one.
    llm = _ScriptedLLM(lambda sent: [{"key": n, "result": {"text": "s"}} for n, _ in sent])
    engine = NormalizationEngine(llm=llm)

    # A heterogeneous list is split by (type, is_list) instead of failing an assert.
    await engine.process_key_batch(simple + listed)

    assert len(llm.calls) == 2
    assert set(engine.result_cache) == {simple[0].unique_key}
    assert engine.losses["normalization_unanswered"] == 1


# --- Case 3: the row is revalidated after normalizing ----------------------------------------


MAPPING = ColumnMapping(
    mappings=[ColumnFieldMapping(column_name="lines_raw", model_field_name="lines_raw")],
    unmapped_columns=[],
)
DECISION = SimpleNamespace(matched_model_class="RecordWithKeys")


async def _normalized_row(primary_cls: type, text: str, llm) -> tuple[Any, NormalizationEngine]:
    composite_cls = create_model("Composite", record=(primary_cls | None, None))
    headers, row = ["lines_raw"], [text]
    dedup, _ = _build_normalization_dedup_map(
        headers=headers,
        row_batches=[[row]],
        primary_cls=primary_cls,
        comp_cls_map={},
        comp_class_names=[],
        mapping=MAPPING,
    )
    cfg = SimpleNamespace(normalization_batch_size=5, llm_concurrency=2)
    engine = await normalize_unique_keys(dedup, cfg, llm)
    _, _, composite, _ = _instantiate_composite_with_normalization(
        table_composite_id="t",
        row_index=0,
        headers=headers,
        row_values=row,
        mapping=MAPPING,
        decision=DECISION,
        primary_cls=primary_cls,
        composite_cls=composite_cls,
        primary_field_name="record",
        comp_cls_map={},
        comp_class_names=[],
        engine=engine,
    )
    return composite, engine


async def test_keys_the_parent_derives_for_its_children_survive_the_normalization():
    llm = _ScriptedLLM(
        lambda sent: [{"key": n, "result": [{"text": "a"}, {"text": "b"}]} for n, _ in sent]
    )

    composite, engine = await _normalized_row(RecordWithKeys, "a\nb", llm)

    lines = composite.record.lines
    assert [line.key for line in lines] == ["K:a", "K:b"]
    assert all(isinstance(line, Line) for line in lines)
    assert not engine.losses


async def test_a_row_without_derivation_is_still_normalized_into_a_list():
    llm = _ScriptedLLM(lambda sent: [{"key": n, "result": [{"text": "a"}]} for n, _ in sent])
    composite, _ = await _normalized_row(Record, "a", llm)
    assert [line.text for line in composite.record.lines] == ["a"]


class Worker(BaseModel):
    name: str
    id_key: str | None = None


class Batch(BaseModel):
    must: str  # required: a tabular row may not have it
    workers: list[Worker] | None = None


class Sheet(BaseModel):
    title: str | None = None
    workers: list[Worker] | None = None

    @classmethod
    def model_construct(cls, _fields_set=None, **values):
        # What an ontology does with ``derive_keys_on_construct``: dicts, not instances.
        values.setdefault("workers", [{"name": values.get("title")}])
        return super().model_construct(_fields_set, **values)


def _composite(**fields):
    cls = create_model("C", **{k: (type(v) | None, None) for k, v in fields.items()})
    return cls.model_construct(**fields)


def test_a_row_that_does_not_validate_uses_the_reserve_plan_and_is_counted():
    batch = Batch.model_construct(workers=[{"name": "x"}, {"nope": 1}])  # `must` is missing
    composite = _composite(batch=batch)
    losses = LossCounter()

    _revalidate_composite(composite, "batch", {}, losses)

    assert composite.batch is batch  # the instance is kept
    assert len(batch.workers) == 1 and isinstance(batch.workers[0], Worker)
    assert losses["row_revalidation_failed"] == 1  # the reserve plan dropped an item
    assert losses["submodel_items_dropped"] == 1


def test_a_row_the_reserve_plan_fully_converts_is_not_counted_as_failed():
    batch = Batch.model_construct(workers=[{"name": "x"}])  # `must` is missing, nothing else
    composite = _composite(batch=batch)
    losses = LossCounter()

    _revalidate_composite(composite, "batch", {}, losses)

    assert isinstance(batch.workers[0], Worker)  # converted by the reserve plan
    assert losses["row_revalidation_failed"] == 0
    assert losses["submodel_items_dropped"] == 0


def test_a_row_with_a_submodel_the_reserve_plan_cannot_convert_is_counted_as_failed():
    batch = Batch.model_construct(workers={"nope": 1})  # a single submodel that does not convert
    composite = _composite(batch=batch)
    losses = LossCounter()

    _revalidate_composite(composite, "batch", {}, losses, always=["batch"])

    assert batch.workers == {"nope": 1}
    assert losses["row_revalidation_failed"] == 1


def test_dicts_without_normalization_become_submodel_instances():
    mapping = ColumnMapping(
        mappings=[ColumnFieldMapping(column_name="title", model_field_name="title")],
        unmapped_columns=[],
    )
    composite_cls = create_model("Composite", sheet=(Sheet | None, None))
    losses = LossCounter()

    _, _, composite, _ = _instantiate_composite_plain(
        table_composite_id="t",
        row_index=0,
        headers=["title"],
        row_values=["boss"],
        mapping=mapping,
        decision=SimpleNamespace(matched_model_class="Sheet"),
        primary_cls=Sheet,
        composite_cls=composite_cls,
        primary_field_name="sheet",
        comp_cls_map={},
        losses=losses,
    )

    (worker,) = composite.sheet.workers
    assert isinstance(worker, Worker) and worker.name == "boss"
    assert not losses  # it validated: nothing lost


def test_a_row_without_dicts_is_not_revalidated():
    batch = Batch.model_construct(workers=[Worker(name="x")])  # would fail: `must` missing
    composite = _composite(batch=batch)
    losses = LossCounter()

    _revalidate_composite(composite, "batch", {}, losses)

    assert composite.batch is batch and not losses  # nothing to convert: no validation, no count


def test_revalidation_keeps_the_fields_that_were_set():
    sheet = Sheet.model_construct(title="t")
    composite = _composite(sheet=sheet)

    _revalidate_composite(composite, "sheet", {}, LossCounter())

    assert composite.sheet is not sheet  # replaced by the validated instance
    assert composite.sheet.model_fields_set == sheet.model_fields_set


# --- Loss counters ---------------------------------------------------------------------------


def test_loss_counter_accumulates_and_reports_none_when_empty():
    losses = LossCounter()
    assert losses.as_dict() is None and not losses
    losses.add("a")
    losses.add("a", 2)
    losses.add("b", 0)  # zero is never stored
    losses.merge({"a": 1, "c": 4})
    other = LossCounter({"c": 1})
    losses.merge(other)
    assert losses.as_dict() == {"a": 4, "c": 5}


def test_record_loss_goes_to_the_collecting_counter_only():
    record_loss("x")  # nobody collects: no-op
    losses = LossCounter()
    with collecting(losses):
        record_loss("x")
        record_loss("x", 2)
    record_loss("x")
    assert losses.as_dict() == {"x": 3}


async def test_record_loss_reaches_the_counter_from_tasks_created_inside():
    import asyncio

    losses = LossCounter()

    async def work():
        record_loss("task")

    with collecting(losses):
        await asyncio.gather(work(), work())
    assert losses["task"] == 2


def test_a_dict_stored_for_a_submodel_field_is_counted_as_stringified():
    losses = LossCounter()
    with collecting(losses):
        _count_stringified_submodel(Sheet.model_fields["workers"])
        _count_stringified_submodel(Sheet.model_fields["title"])  # a plain str field: not counted
    assert losses.as_dict() == {"submodels_stringified": 1}


def test_losses_make_a_document_an_omission():
    clean = DocumentResult("a.csv", 1, 0)
    lossy = DocumentResult("b.csv", 1, 0, losses={"normalization_unanswered": 2})
    assert clean.has_omissions is False and lossy.has_omissions is True

    stage = StageResult("tabular", True, [clean, lossy], 2, 0, 0.1)
    result = PipelineResult(True, 0.1, ["tabular"], tabular=stage)
    assert result.documents_with_omissions == [lossy]
