"""
tests/unit/test_tabular_shared_helpers.py — helpers of the tabular write path shared with the dry run.

``resolve_row_schema`` (step 6 of ``write_tabular_subgraph``), ``uses_tabular_normalization``
(the condition of the normalization-first path), ``tabular_normalization_llm`` and
``normalize_unique_keys`` (the LLM pass over the unique keys). The write path itself is
covered, unchanged, by ``test_tabular_graph_writer.py`` and ``graph_neo4j/test_tabular_ops.py``.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

from scinr.newton.annotation.models import AnnotationDecision, ComplementaryModel, ProposedField
from scinr.newton.exceptions import ConfigurationError
from scinr.newton.tabular import graph_writer
from scinr.newton.tabular.graph_writer import (
    normalize_unique_keys,
    tabular_normalization_llm,
    uses_tabular_normalization,
)
from scinr.newton.tabular.normalization.engine import NormalizationEngine
from scinr.newton.tabular.normalization.models import NormalizationEntry
from scinr.newton.tabular.rows import RowSchema, resolve_row_schema


class Address(BaseModel):
    city: str | None = None


class Customer(BaseModel):
    name: str | None = None


class Order(BaseModel):
    order_id: str | None = None
    address_raw: str | None = None
    address: Address | None = Field(
        default=None,
        json_schema_extra={
            "normalization_model": True,
            "normalization_source_fields": ["address_raw"],
        },
    )


class Plain(BaseModel):
    value: str | None = None


_CLASSES = {"Order": Order, "Customer": Customer, "Plain": Plain}


@pytest.fixture
def registry(monkeypatch):
    def resolve(name):
        if name not in _CLASSES:
            raise KeyError(name)
        return _CLASSES[name]

    monkeypatch.setattr(
        "scinr.newton.entity_extraction.model_resolver.resolve_model_class", resolve
    )


def _decision(model, comps=(), supp=()):
    return AnnotationDecision(
        matched_model_class=model,
        confidence="high",
        rationale="r",
        complementary_models=[ComplementaryModel(model_class=c, coverage_note="n") for c in comps],
        supplementary_fields=[
            ProposedField(field_name=s, field_type="str | None", description="d", required=False)
            for s in supp
        ],
    )


class TestResolveRowSchema:
    def test_no_model_is_none(self, registry):
        assert resolve_row_schema(_decision(None)) is None

    def test_primary_complementary_and_supplementary(self, registry):
        schema = resolve_row_schema(_decision("Order", comps=["Customer"], supp=["channel"]))
        assert isinstance(schema, RowSchema)
        assert schema.primary_cls is Order
        assert schema.primary_field_name == "order"
        assert schema.comp_class_names == ["Customer"]
        assert schema.comp_cls_map == {"Customer": Customer}
        assert set(schema.composite_cls.model_fields) == {"order", "customer", "channel"}

    def test_unknown_complementary_is_left_out(self, registry, caplog):
        schema = resolve_row_schema(_decision("Order", comps=["Missing", "Customer"]))
        assert schema.comp_class_names == ["Customer"]
        assert "Missing" in caplog.text

    def test_unknown_primary_falls_back_to_none(self, registry):
        assert resolve_row_schema(_decision("Missing")) is None


class TestUsesTabularNormalization:
    def _schema(self, primary, comps=()):
        return RowSchema(
            primary_cls=primary,
            composite_cls=object,
            primary_field_name="x",
            comp_class_names=[c.__name__ for c in comps],
            comp_cls_map={c.__name__: c for c in comps},
        )

    def test_conditions(self):
        on = SimpleNamespace(normalization_enabled=True)
        off = SimpleNamespace(normalization_enabled=False)
        assert uses_tabular_normalization(self._schema(Order), on) is True
        assert uses_tabular_normalization(self._schema(Order), off) is False
        assert uses_tabular_normalization(self._schema(Plain), on) is False
        assert uses_tabular_normalization(self._schema(Plain, comps=[Order]), on) is True
        assert uses_tabular_normalization(None, on) is False


class TestNormalizationLlm:
    def test_dedicated_llm_first_then_the_main_one(self):
        dedicated, main = object(), object()
        assert (
            tabular_normalization_llm(SimpleNamespace(normalization_llm=dedicated, llm=main))
            is dedicated
        )
        assert tabular_normalization_llm(SimpleNamespace(normalization_llm=None, llm=main)) is main

    def test_no_llm_is_a_configuration_error(self):
        with pytest.raises(ConfigurationError, match="normalization requires an LLM"):
            tabular_normalization_llm(SimpleNamespace(normalization_llm=None, llm=None))


class TestNormalizeUniqueKeys:
    async def test_keys_are_batched_by_type_under_the_global_semaphore(self, monkeypatch):
        batches: list[list[str]] = []
        held: list[bool] = []
        semaphore = asyncio.Semaphore(1)

        async def fake_process_key_batch(self, entries):
            held.append(semaphore.locked())
            batches.append([e.unique_key for e in entries])
            for e in entries:
                self.result_cache[e.unique_key] = Address(city=e.unique_key)
            return {}

        monkeypatch.setattr(NormalizationEngine, "process_key_batch", fake_process_key_batch)
        monkeypatch.setattr("scinr.newton.config.get_llm_semaphore", lambda: semaphore)

        def entry(type_, n):
            return NormalizationEntry(
                instance_id=0,
                model_class_name="Order",
                field_name="address",
                target_type=type_,
                source_values={"address_raw": n},
                unique_key=f"{type_.__name__}:{n}",
            )

        dedup = {
            e.unique_key: e for e in [entry(Address, i) for i in range(5)] + [entry(Customer, 9)]
        }
        cfg = SimpleNamespace(normalization_batch_size=2, llm_concurrency=3)
        llm = object()

        engine = await normalize_unique_keys(dedup, cfg, llm)

        assert isinstance(engine, NormalizationEngine)
        assert engine.llm is llm and engine.batch_size == 2
        assert sorted(len(b) for b in batches) == [1, 1, 2, 2]
        assert all(len({k.split(":")[0] for k in b}) == 1 for b in batches)
        assert sorted(k for b in batches for k in b) == sorted(dedup)
        assert held and all(held)
        assert set(engine.result_cache) == set(dedup)

    async def test_bounded_by_llm_concurrency(self, monkeypatch):
        seen = {}

        async def fake_run_bounded(items, worker, limit):
            seen["limit"] = limit
            for item in items:
                await worker(item)

        monkeypatch.setattr(graph_writer, "_run_bounded", fake_run_bounded)
        monkeypatch.setattr(
            NormalizationEngine, "process_key_batch", lambda self, e: asyncio.sleep(0)
        )
        await normalize_unique_keys(
            {}, SimpleNamespace(normalization_batch_size=5, llm_concurrency=0), object()
        )
        assert seen["limit"] == 1
