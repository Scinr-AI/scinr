"""analyze_mapping and the result models of dry_run_tabular (pure, no LLM)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from scinr.newton.entity_extraction.schema_composer import compose_extraction_schema
from scinr.newton.spec.tabular_dry_run import (
    DryRunRowResult,
    DryRunSheetResult,
    DryRunTabularResult,
    analyze_mapping,
)
from scinr.newton.tabular.models import ColumnFieldMapping, ColumnMapping
from scinr.newton.tabular.rows import RowSchema


class Address(BaseModel):
    city: str | None = None


class Order(BaseModel):
    order_id: str
    order_date: str | None = None
    currency: str | None = None
    address_raw: str | None = None
    address: Address | None = Field(
        default=None,
        json_schema_extra={
            "normalization_model": True,
            "normalization_source_fields": ["address_raw"],
        },
    )


class Customer(BaseModel):
    name: str | None = None
    vat: str | None = None


def _schema(supplementary=()) -> RowSchema:
    composite = compose_extraction_schema(
        primary_class=Order,
        complementary_classes=[Customer],
        supplementary_fields=[
            {"field_name": n, "field_type": "str | None", "description": "d", "required": req}
            for n, req in supplementary
        ],
    )
    return RowSchema(
        primary_cls=Order,
        composite_cls=composite,
        primary_field_name="order",
        comp_class_names=["Customer"],
        comp_cls_map={"Customer": Customer},
    )


def m(column, field, target="primary", confidence="high", notes=None):
    return ColumnFieldMapping(
        column_name=column,
        model_field_name=field,
        target_model=target,
        confidence=confidence,
        notes=notes,
    )


def _by_column(columns):
    return {c.column: [t.model_dump() for t in c.targets] for c in columns}


def test_every_status():
    headers = ["Id", "Fecha", "Notas", "Moneda", "Cliente", "Canal", "Otro", "Nada"]
    mapping = ColumnMapping(
        mappings=[
            m("Id", "order_id"),
            m("Fecha", "order_date", confidence="medium", notes="date"),
            m("Notas", "__extra__", confidence="low", notes="free text"),
            m("Moneda", "currency", confidence="low"),
            m("Cliente", "name", target="Customer"),
            m("Canal", "channel", target="supplementary"),
            m("Otro", "nope"),
            m("Otro", "x", target="Supplier"),
            m("Otro", "nope", target="Customer"),
            m("Otro", "nope", target="supplementary"),
        ],
        unmapped_columns=["Notas"],
    )
    columns, _ = analyze_mapping(headers, mapping, _schema(supplementary=[("channel", False)]))
    by = _by_column(columns)
    assert [c.column for c in columns] == headers
    assert by["Id"] == [
        {"target_model": "primary", "model": "Order", "field": "order_id", "confidence": "high",
         "notes": None, "status": "used"}
    ]  # fmt: skip
    assert by["Fecha"][0]["status"] == "used" and by["Fecha"][0]["notes"] == "date"
    assert by["Notas"] == [
        {"target_model": "primary", "model": None, "field": "__extra__", "confidence": "low",
         "notes": "free text", "status": "extra"}
    ]  # fmt: skip
    assert by["Moneda"][0]["status"] == "low_confidence"
    assert by["Cliente"][0] == {
        "target_model": "Customer", "model": "Customer", "field": "name", "confidence": "high",
        "notes": None, "status": "used",
    }  # fmt: skip
    assert by["Canal"][0]["status"] == "used" and by["Canal"][0]["model"] is None
    assert [t["status"] for t in by["Otro"]] == [
        "unknown_field", "unknown_model", "unknown_field", "unknown_field",
    ]  # fmt: skip
    assert by["Nada"] == []  # a column the LLM did not name


def test_a_column_with_two_targets_keeps_both_in_order():
    mapping = ColumnMapping(
        mappings=[m("Cliente", "name", target="Customer"), m("Cliente", "order_id")]
    )
    columns, _ = analyze_mapping(["Cliente"], mapping, _schema())
    (column,) = columns
    assert [(t.target_model, t.field, t.status) for t in column.targets] == [
        ("Customer", "name", "used"),
        ("primary", "order_id", "used"),
    ]


def test_mapping_entries_for_columns_not_in_the_file_are_ignored():
    mapping = ColumnMapping(mappings=[m("Ghost", "order_id"), m("Id", "order_id")])
    columns, missing = analyze_mapping(["Id"], mapping, _schema())
    assert [c.column for c in columns] == ["Id"]
    assert "order_id" not in {f.field for f in missing if f.model == "Order"}


def test_fields_without_column():
    mapping = ColumnMapping(
        mappings=[
            m("Id", "order_id"),
            m("Moneda", "currency", confidence="low"),  # ignored when routing: still without column
            m("Cliente", "name", target="Customer"),
        ]
    )
    _, missing = analyze_mapping(
        ["Id", "Moneda", "Cliente"], mapping, _schema(supplementary=[("channel", True)])
    )
    assert [f.model_dump() for f in missing] == [
        {"model": "Order", "field": "order_date", "required": False},
        {"model": "Order", "field": "currency", "required": False},
        {"model": "Order", "field": "address_raw", "required": False},
        # "address" is filled by normalization, not by a column
        {"model": "Customer", "field": "vat", "required": False},
        {"model": None, "field": "channel", "required": True},
    ]


def test_required_primary_field_without_column():
    mapping = ColumnMapping(mappings=[m("Fecha", "order_date")])
    _, missing = analyze_mapping(["Fecha"], mapping, _schema())
    assert {"model": "Order", "field": "order_id", "required": True} in [
        f.model_dump() for f in missing
    ]


def test_without_a_model_every_column_is_extra_and_no_field_is_missing():
    headers = ["a", "b"]
    mapping = ColumnMapping(
        mappings=[m(h, "__extra__", confidence="low", notes="No model matched") for h in headers],
        unmapped_columns=headers,
    )
    columns, missing = analyze_mapping(headers, mapping, None)
    assert [[t.status for t in c.targets] for c in columns] == [["extra"], ["extra"]]
    assert missing == []


def test_without_schema_a_named_field_is_an_unknown_model():
    mapping = ColumnMapping(mappings=[m("a", "order_id")])
    columns, _ = analyze_mapping(["a"], mapping, None)
    assert columns[0].targets[0].status == "unknown_model"
    assert columns[0].targets[0].model is None


def test_without_mapping_every_column_has_no_target():
    columns, missing = analyze_mapping(["a"], None, None)
    assert columns[0].targets == [] and missing == []


def test_the_instance_is_kept_in_memory_but_not_dumped():
    composite = _schema().composite_cls.model_construct(order=Order.model_construct(order_id="1"))
    row = DryRunRowResult(
        row_index=0, values={"Id": "1"}, extraction={"order": {"order_id": "1"}}, instance=composite
    )
    assert row.instance is composite
    assert "instance" not in row.model_dump()
    sheet = DryRunSheetResult(
        sheet_index=0, sheet_name="s", headers=["Id"], total_rows=1, preview_row_indices=[0],
        rows=[row],
    )  # fmt: skip
    result = DryRunTabularResult(theme_path="t", sheet_count=1, sheets=[sheet], duration_ms=1)
    dumped = result.model_dump(mode="json")
    assert dumped["kind"] == "tabular"
    assert "instance" not in dumped["sheets"][0]["rows"][0]
    assert set(dumped["sheets"][0]) == {
        "sheet_index", "sheet_name", "headers", "total_rows", "preview_row_indices",
        "chosen_model", "forced", "confidence", "rationale", "complementary_models",
        "supplementary_fields", "mapping", "columns", "fields_without_column",
        "normalization_applied", "post_steps_skipped", "warnings", "rows", "error",
    }  # fmt: skip
    assert set(dumped) == {
        "kind", "theme_path", "sheet_count", "sheets", "input_tokens", "output_tokens",
        "duration_ms",
    }  # fmt: skip
    assert set(dumped["sheets"][0]["rows"][0]) == {
        "row_index", "values", "extraction", "normalizations", "error",
    }  # fmt: skip
