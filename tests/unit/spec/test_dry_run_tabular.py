"""dry_run_tabular: the tabular pipeline on the first N rows of a CSV / XLSX, writing nothing.

The real ``decide_model`` / ``map_columns`` / normalization engine run against a fake chat model
(``_tabular_fake_llm.FakeTabularLlm``): no real LLM, no graph store, no storage.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from scinr.newton import configure
from scinr.newton.annotation.models import AnnotationDecision, ComplementaryModel, ProposedField
from scinr.newton.exceptions import ConfigurationError, TabularFileError
from scinr.newton.spec import tabular_dry_run as module
from scinr.newton.spec.build import _clear_spec_cache
from scinr.newton.spec.tabular_dry_run import DryRunTabularResult, dry_run_tabular
from scinr.newton.tabular import nodes
from scinr.newton.tabular.models import ColumnFieldMapping, ColumnMapping
from scinr.newton.tabular.reader import preview_indices
from tests.unit.spec._tabular_fake_llm import (
    INPUT_TOKENS_PER_CALL,
    OUTPUT_TOKENS_PER_CALL,
    FakeTabularLlm,
    Script,
)

NEO = {"neo4j_user": "neo4j", "neo4j_password": "pw"}
HEADERS = ["Id", "Cliente", "Cantidad", "Direccion", "Notas"]


@pytest.fixture(autouse=True)
def _clean_cache():
    _clear_spec_cache()
    yield
    _clear_spec_cache()


def _str(description="d", **extra):
    return {"type": "str | None", "default": None, "description": description, **extra}


def sales_spec(*, post: bool = False, normalization: bool = True) -> dict:
    order_fields = {
        "order_id": _str("Order id."),
        "customer_name": _str("Customer.", **({"post": [{"fn": "case", "args": {"to": "upper"}}]} if post else {})),
        "quantity": {"type": "int | None", "default": None, "description": "Quantity."},
        "address_raw": _str("Raw address."),
    }  # fmt: skip
    if normalization:
        order_fields["address"] = {
            "type": "Address | None",
            "default": None,
            "description": "Normalized address.",
            "graph": {"normalization_model": True, "normalization_source_fields": ["address_raw"]},
        }
    return {
        "spec_version": 1,
        "theme": {"path": "sales", "description": "Sales orders.", "depends_on": []},
        "models": {
            "Address": {"base": "plain", "doc": "An address.", "fields": {"city": _str("City.")}},
            "Order": {"base": "plain", "doc": "An order.", "fields": order_fields},
            "Customer": {"base": "plain", "doc": "A customer.", "fields": {"name": _str("Name."), "vat": _str("VAT.")}},
        },
        "selectable": ["Order", "Customer"],
    }  # fmt: skip


def other_spec() -> dict:
    return {
        "spec_version": 1,
        "theme": {"path": "other", "description": "Other.", "depends_on": []},
        "models": {"Invoice": {"base": "plain", "doc": "i", "fields": {"number": _str()}}},
        "selectable": ["Invoice"],
    }


def decision(model="Order", *, comps=(), supp=(), confidence="high") -> AnnotationDecision:
    return AnnotationDecision(
        matched_model_class=model,
        confidence=confidence,
        rationale="Each row is an order.",
        complementary_models=[ComplementaryModel(model_class=c, coverage_note="n") for c in comps],
        supplementary_fields=[
            ProposedField(field_name=s, field_type="str | None", description="d", required=False)
            for s in supp
        ],
    )


ORDER_MAPPING = ColumnMapping(
    mappings=[
        ColumnFieldMapping(column_name="Id", model_field_name="order_id"),
        ColumnFieldMapping(column_name="Cliente", model_field_name="customer_name"),
        ColumnFieldMapping(
            column_name="Cantidad", model_field_name="quantity", confidence="medium"
        ),
        ColumnFieldMapping(column_name="Direccion", model_field_name="address_raw"),
        ColumnFieldMapping(column_name="Notas", model_field_name="__extra__", confidence="low"),
    ],
    unmapped_columns=["Notas"],
)


def upper_city(target, source):
    return {"city": source["address_raw"].upper()}


def setup(script: Script, *specs, **config) -> FakeTabularLlm:
    llm = FakeTabularLlm(script=script)
    configure(
        **NEO,
        llm=llm,
        user_theme_specs=list(specs) or [sales_spec()],
        spec_namespace="org_test",
        spec_tenant_id="tenant_test",
        **config,
    )
    return llm


def write_csv(path: Path, n_rows: int, *, delimiter: str = ";", encoding: str = "utf-8") -> Path:
    with path.open("w", newline="", encoding=encoding) as f:
        w = csv.writer(f, delimiter=delimiter)
        w.writerow(HEADERS)
        for r in range(n_rows):
            address = "" if r % 4 == 3 else f"calle {r % 3}"
            w.writerow([f"o{r}", f"cliente {r % 2}", str(r + 1), address, f"nota {r}"])
    return path


def write_book(path: Path) -> Path:
    import openpyxl

    wb = openpyxl.Workbook()
    first = wb.active
    first.title = "Pedidos"
    first.append(HEADERS)
    for r in range(8):
        first.append([f"o{r}", f"cliente {r}", r + 1, f"calle {r}", ""])
    wb.create_sheet("Vacia")
    second = wb.create_sheet("Clientes")
    second.append(["Nombre", "NIF"])
    second.append(["ACME", "B1"])
    second.append(["Beta", "B2"])
    only_header = wb.create_sheet("Solo cabecera")
    only_header.append(["a", "b"])
    wb.save(path)
    return path


def names(script: Script) -> list[str]:
    return [name for name, _ in script.calls]


async def test_theme_is_fixed_and_classify_theme_is_not_called(tmp_path, monkeypatch):
    script = Script(decision=decision(), mapping=ORDER_MAPPING, normalize=upper_city)
    setup(script)
    themes = []
    real = nodes.build_tabular_decision_prompt

    def spy(theme_node, *args, **kwargs):
        themes.append(theme_node.path)
        return real(theme_node, *args, **kwargs)

    monkeypatch.setattr(nodes, "build_tabular_decision_prompt", spy)
    path = write_csv(tmp_path / "ventas.csv", 30)

    result = await dry_run_tabular("sales", path, rows_per_sheet=5)

    assert isinstance(result, DryRunTabularResult)
    assert themes == ["sales"]
    assert "ThemeClassification" not in names(script)
    assert names(script)[:2] == ["AnnotationDecision", "ColumnMapping"]
    assert result.kind == "tabular" and result.theme_path == "sales" and result.sheet_count == 1
    (sheet,) = result.sheets
    assert (sheet.sheet_index, sheet.sheet_name, sheet.headers, sheet.total_rows) == (
        0, "ventas", HEADERS, 30,
    )  # fmt: skip
    assert (sheet.chosen_model, sheet.forced, sheet.confidence) == ("Order", False, "high")
    assert sheet.rationale == "Each row is an order."
    assert sheet.mapping == ORDER_MAPPING.model_dump(mode="json")
    assert [c.column for c in sheet.columns] == HEADERS
    assert sheet.columns[4].targets[0].status == "extra"
    assert sheet.error is None
    first = sheet.rows[0]
    assert first.values == {
        "Id": "o0",
        "Cliente": "cliente 0",
        "Cantidad": "1",
        "Direccion": "calle 0",
        "Notas": "nota 0",
    }
    assert first.extraction["order"]["order_id"] == "o0"
    assert first.instance is not None and first.instance.order.order_id == "o0"


async def test_forced_model_skips_the_decision_but_maps_the_columns(tmp_path):
    script = Script(decision=AssertionError("no decision"), mapping=ORDER_MAPPING)
    setup(script, sales_spec(normalization=False))
    path = write_csv(tmp_path / "ventas.csv", 3)

    result = await dry_run_tabular("sales", path, model="Order")

    assert names(script) == ["ColumnMapping"]
    (sheet,) = result.sheets
    assert (sheet.chosen_model, sheet.forced, sheet.confidence, sheet.rationale) == (
        "Order",
        True,
        None,
        None,
    )
    assert sheet.complementary_models == [] and sheet.supplementary_fields == []
    assert [r.extraction["order"]["order_id"] for r in sheet.rows] == ["o0", "o1", "o2"]


async def test_only_the_first_n_rows_are_read_and_the_preview_is_the_whole_sheet(
    tmp_path, monkeypatch
):
    script = Script(decision=decision(), mapping=ORDER_MAPPING)
    setup(script, sales_spec(normalization=False))
    path = write_csv(tmp_path / "ventas.csv", 30)
    delivered = []
    real = module.iter_sheet_batches

    def counting(*args, **kwargs):
        for batch in real(*args, **kwargs):
            delivered.append(len(batch))
            yield batch

    monkeypatch.setattr(module, "iter_sheet_batches", counting)

    result = await dry_run_tabular("sales", path, rows_per_sheet=7)

    assert delivered == [7]
    (sheet,) = result.sheets
    assert [r.row_index for r in sheet.rows] == list(range(7))
    assert [r.values["Id"] for r in sheet.rows] == [f"o{i}" for i in range(7)]
    assert sheet.preview_row_indices == preview_indices(30) == [0, 7, 15, 22, 29]


async def test_normalization_runs_on_the_n_rows_only(tmp_path):
    script = Script(decision=decision(), mapping=ORDER_MAPPING, normalize=upper_city)
    setup(script, normalization_batch_size=2)
    path = write_csv(tmp_path / "ventas.csv", 30)

    result = await dry_run_tabular("sales", path, rows_per_sheet=4)

    (sheet,) = result.sheets
    assert sheet.normalization_applied is True
    # rows 0..3: addresses "calle 0", "calle 1", "calle 2", "" -> 3 unique keys, batches of 2
    sent = [k for batch in script.normalized_keys for k in batch]
    assert len(sent) == len(set(sent)) == 3
    assert sorted(len(b) for b in script.normalized_keys) == [1, 2]
    assert [r.extraction["order"]["address"] for r in sheet.rows] == [
        {"city": "CALLE 0"}, {"city": "CALLE 1"}, {"city": "CALLE 2"}, None,
    ]  # fmt: skip
    norm = sheet.rows[0].normalizations
    assert [n.model_dump() for n in norm] == [
        {"model": "Order", "field": "address", "source_values": {"address_raw": "calle 0"},
         "result": {"city": "CALLE 0"}},
    ]  # fmt: skip
    assert sheet.rows[3].normalizations == []


async def test_a_normalization_without_answer_has_a_null_result(tmp_path):
    script = Script(decision=decision(), mapping=ORDER_MAPPING, normalize=lambda t, s: None)
    setup(script)
    path = write_csv(tmp_path / "ventas.csv", 2)

    result = await dry_run_tabular("sales", path, rows_per_sheet=2)

    row = result.sheets[0].rows[0]
    assert row.extraction["order"]["address"] is None
    assert [(n.field, n.result) for n in row.normalizations] == [("address", None)]


async def test_normalization_disabled_calls_no_normalization(tmp_path):
    script = Script(decision=decision(), mapping=ORDER_MAPPING, normalize=upper_city)
    setup(script, normalization_enabled=False)
    path = write_csv(tmp_path / "ventas.csv", 5)

    result = await dry_run_tabular("sales", path, rows_per_sheet=5)

    assert not [n for n in names(script) if n.startswith("BatchResponse_")]
    (sheet,) = result.sheets
    assert sheet.normalization_applied is False
    assert all(r.normalizations == [] for r in sheet.rows)
    assert all(r.extraction["order"]["address"] is None for r in sheet.rows)


async def test_post_functions_and_types_are_not_applied_to_rows(tmp_path):
    script = Script(decision=decision(), mapping=ORDER_MAPPING)
    setup(script, sales_spec(post=True, normalization=False))
    path = write_csv(tmp_path / "ventas.csv", 2)

    result = await dry_run_tabular("sales", path)

    (sheet,) = result.sheets
    assert sheet.post_steps_skipped is True
    order = sheet.rows[0].extraction["order"]
    assert order["customer_name"] == "cliente 0"  # not "CLIENTE 0": post does not run
    assert order["quantity"] == "1"  # text: no type conversion


async def test_no_post_steps_means_no_warning(tmp_path):
    setup(Script(decision=decision(), mapping=ORDER_MAPPING), sales_spec(normalization=False))
    result = await dry_run_tabular("sales", write_csv(tmp_path / "v.csv", 1))
    assert result.sheets[0].post_steps_skipped is False


async def test_warnings_for_replacement_characters_and_duplicate_headers(tmp_path):
    setup(Script(decision=decision(), mapping=ORDER_MAPPING), sales_spec(normalization=False))
    broken = tmp_path / "broken.csv"
    broken.write_text("Id;Cliente\no1;Pe\ufffda\n", encoding="utf-8")
    dup = tmp_path / "dup.csv"
    dup.write_text("Id;Id;Cliente\no1;o2;x\n", encoding="utf-8")
    clean = write_csv(tmp_path / "clean.csv", 2)

    assert (await dry_run_tabular("sales", broken)).sheets[0].warnings == ["replacement_characters"]
    dup_sheet = (await dry_run_tabular("sales", dup)).sheets[0]
    assert dup_sheet.warnings == ["duplicate_headers"]
    assert dup_sheet.headers == ["Id", "Id_2", "Cliente"]
    assert (await dry_run_tabular("sales", clean)).sheets[0].warnings == []


async def test_a_sheet_without_a_matching_model_keeps_the_raw_values(tmp_path):
    no_match = AnnotationDecision(matched_model_class=None, rationale="Nothing fits.")
    script = Script(decision=no_match, mapping=AssertionError("no mapping call"))
    setup(script)
    path = write_csv(tmp_path / "ventas.csv", 3)

    result = await dry_run_tabular("sales", path)

    assert names(script) == ["AnnotationDecision"]  # the mapping is synthetic, no LLM
    (sheet,) = result.sheets
    assert sheet.chosen_model is None and sheet.error is None
    assert all(t.status == "extra" for c in sheet.columns for t in c.targets)
    assert sheet.fields_without_column == []
    assert [r.extraction for r in sheet.rows] == [None, None, None]
    assert sheet.rows[1].values["Id"] == "o1"
    assert all(r.instance is None for r in sheet.rows)


async def test_a_failed_decision_is_a_sheet_error_and_the_other_sheets_go_on(tmp_path):
    def by_sheet(sheet):
        return RuntimeError("llm down") if sheet == "Pedidos" else decision("Customer")

    mapping = ColumnMapping(
        mappings=[ColumnFieldMapping(column_name="Nombre", model_field_name="name")]
    )
    script = Script(decision=by_sheet, mapping=mapping)
    setup(script, sales_spec(normalization=False))
    path = write_book(tmp_path / "libro.xlsx")

    result = await dry_run_tabular("sales", path, sheet_from=1, sheet_to=2, rows_per_sheet=5)

    first, second = result.sheets
    assert first.error == "RuntimeError: llm down" and first.rows == []
    assert second.error is None
    assert [r.extraction["customer"]["name"] for r in second.rows] == ["ACME", "Beta"]


async def test_a_decision_that_cannot_be_parsed_is_a_sheet_error(tmp_path, monkeypatch):
    async def no_repair(**kwargs):
        return None

    monkeypatch.setattr(nodes, "run_repair_loop", no_repair)
    setup(Script(decision=None, mapping=ORDER_MAPPING))
    path = write_csv(tmp_path / "ventas.csv", 2)

    (sheet,) = (await dry_run_tabular("sales", path)).sheets

    assert sheet.error == "decide_model failed for sheet 'ventas'"
    assert sheet.rows == [] and sheet.mapping is None


async def test_a_model_outside_the_registry_fails_the_sheet_like_the_ingest(tmp_path):
    setup(Script(decision=decision("Ghost"), mapping=ORDER_MAPPING))
    (sheet,) = (await dry_run_tabular("sales", write_csv(tmp_path / "v.csv", 2))).sheets
    assert sheet.error.startswith("ModelError: ")
    assert sheet.rows == []


async def test_sheet_numbers_skip_empty_sheets_and_a_sheet_without_rows_is_not_sent_to_the_llm(
    tmp_path,
):
    mapping = ColumnMapping(
        mappings=[ColumnFieldMapping(column_name="Nombre", model_field_name="name")]
    )
    script = Script(decision=decision("Customer"), mapping=mapping)
    setup(script, sales_spec(normalization=False))
    path = write_book(tmp_path / "libro.xlsx")

    result = await dry_run_tabular("sales", path, sheet_from=2, sheet_to=3)

    assert result.sheet_count == 3  # "Vacia" does not count
    clientes, solo = result.sheets
    assert (clientes.sheet_index, clientes.sheet_name, clientes.total_rows) == (1, "Clientes", 2)
    assert (solo.sheet_index, solo.sheet_name, solo.total_rows) == (2, "Solo cabecera", 0)
    assert solo.error == "no_data_rows" and solo.rows == [] and solo.chosen_model is None
    assert [s for _, s in script.calls] == ["Clientes", "Clientes"]


async def test_all_sheets_up_to_the_cap(tmp_path):
    mapping = ColumnMapping(mappings=[])
    setup(Script(decision=decision("Customer"), mapping=mapping), sales_spec(normalization=False))
    path = write_book(tmp_path / "libro.xlsx")
    result = await dry_run_tabular("sales", path, sheet_to=None)
    assert [s.sheet_name for s in result.sheets] == ["Pedidos", "Clientes", "Solo cabecera"]
    capped = await dry_run_tabular(
        "sales", path, sheet_from=1, sheet_to=None, max_sheets=2, rows_per_sheet=5
    )
    assert [s.sheet_name for s in capped.sheets] == ["Pedidos", "Clientes"]


async def test_a_range_past_the_last_sheet_is_empty(tmp_path):
    script = Script(decision=decision(), mapping=ORDER_MAPPING)
    setup(script)
    path = write_book(tmp_path / "libro.xlsx")

    result = await dry_run_tabular("sales", path, sheet_from=4, sheet_to=5)

    assert result.sheets == [] and result.sheet_count == 3
    assert script.calls == []
    assert result.input_tokens is None and result.output_tokens is None


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"rows_per_sheet": 51}, "rows per sheet"),
        ({"rows_per_sheet": 0}, "rows per sheet"),
        ({"sheet_from": 0}, "sheet_from"),
        ({"sheet_from": 3, "sheet_to": 2}, "sheet_to"),
        ({"sheet_from": 1, "sheet_to": 11, "rows_per_sheet": 1}, "at most 10 sheets"),
        ({"sheet_from": 1, "sheet_to": 5, "rows_per_sheet": 41}, "at most 200 rows"),
        ({"sheet_to": None, "rows_per_sheet": 21}, "at most 200 rows"),
    ],
)
async def test_limits_are_configuration_errors(tmp_path, kwargs, message):
    script = Script(decision=decision(), mapping=ORDER_MAPPING)
    setup(script)
    path = write_csv(tmp_path / "v.csv", 2)
    with pytest.raises(ConfigurationError, match=message):
        await dry_run_tabular("sales", path, **kwargs)
    assert script.calls == []


async def test_limits_at_the_edge_are_accepted(tmp_path):
    setup(Script(decision=decision(), mapping=ORDER_MAPPING))
    path = write_csv(tmp_path / "v.csv", 2)
    await dry_run_tabular("sales", path, sheet_from=1, sheet_to=4, rows_per_sheet=50)
    await dry_run_tabular("sales", path, sheet_from=1, sheet_to=10, rows_per_sheet=20)
    await dry_run_tabular("sales", path, sheet_to=None, rows_per_sheet=20)


async def test_theme_and_model_are_checked(tmp_path):
    setup(Script(decision=decision(), mapping=ORDER_MAPPING), sales_spec(), other_spec())
    path = write_csv(tmp_path / "v.csv", 2)
    with pytest.raises(ConfigurationError, match="unknown"):
        await dry_run_tabular("unknown", path)
    with pytest.raises(ConfigurationError, match="Invoice"):
        await dry_run_tabular("sales", path, model="Invoice")
    with pytest.raises(ConfigurationError, match="NoSuchModel"):
        await dry_run_tabular("sales", path, model="NoSuchModel")


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("binario.csv", b"\x00\x01\x02secret,values\n1,2\n"),
        ("viejo.xls", b"\xd0\xcf\x11\xe0secret"),
        ("roto.xlsx", b"PK\x03\x04secret not a workbook"),
        ("notas.txt", b"secret,values\n"),
    ],
)
async def test_an_unreadable_file_is_a_tabular_file_error(tmp_path, name, content):
    script = Script(decision=decision(), mapping=ORDER_MAPPING)
    setup(script)
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(TabularFileError) as info:
        await dry_run_tabular("sales", path)
    assert name in str(info.value)
    assert "secret" not in str(info.value)
    assert script.calls == []


async def test_nothing_touches_the_graph_or_the_storage(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("dry_run_tabular must not touch the graph or the storage")

    for target in (
        "scinr.newton.graph.get_graph_store",
        "scinr.newton.tabular.graph_writer.get_graph_store",
        "scinr.newton.tabular.agent.get_graph_store",
        "scinr.newton.storage.factory.get_storage",
        "scinr.newton.annotation.catalog.ensure_catalog_models_once",
        "scinr.newton.annotation.catalog.ensure_theme_structure_once",
        "scinr.newton.tabular.graph_writer.write_extraction_subgraph",
    ):
        monkeypatch.setattr(target, forbidden)
    setup(Script(decision=decision(), mapping=ORDER_MAPPING, normalize=upper_city))
    result = await dry_run_tabular("sales", write_csv(tmp_path / "v.csv", 6))
    assert result.sheets[0].error is None
    assert result.sheets[0].rows[0].extraction is not None


async def test_tokens_and_duration(tmp_path):
    script = Script(decision=decision(), mapping=ORDER_MAPPING, normalize=upper_city)
    setup(script, normalization_batch_size=10)
    path = write_csv(tmp_path / "ventas.csv", 6)

    result = await dry_run_tabular("sales", path, rows_per_sheet=6)

    calls = len(script.calls)
    assert names(script) == ["AnnotationDecision", "ColumnMapping", "BatchResponse_Address"]
    assert result.input_tokens == calls * INPUT_TOKENS_PER_CALL
    assert result.output_tokens == calls * OUTPUT_TOKENS_PER_CALL
    assert result.duration_ms >= 0


async def test_complementary_and_supplementary_fields_reach_the_instance(tmp_path):
    mapping = ColumnMapping(
        mappings=[
            ColumnFieldMapping(column_name="Id", model_field_name="order_id"),
            ColumnFieldMapping(
                column_name="Cliente", model_field_name="name", target_model="Customer"
            ),
            ColumnFieldMapping(
                column_name="Notas", model_field_name="channel", target_model="supplementary"
            ),
        ]
    )
    script = Script(decision=decision(comps=["Customer"], supp=["channel"]), mapping=mapping)
    setup(script, sales_spec(normalization=False))

    result = await dry_run_tabular("sales", write_csv(tmp_path / "v.csv", 2))

    (sheet,) = result.sheets
    assert sheet.complementary_models == ["Customer"]
    assert [f["field_name"] for f in sheet.supplementary_fields] == ["channel"]
    row = sheet.rows[1].extraction
    assert row["order"]["order_id"] == "o1"
    assert row["customer"]["name"] == "cliente 1"
    assert row["channel"] == "nota 1"
    assert {"model": "Customer", "field": "vat", "required": False} in [
        f.model_dump() for f in sheet.fields_without_column
    ]


async def test_long_cells_are_cut_to_500_characters(tmp_path):
    setup(Script(decision=decision(), mapping=ORDER_MAPPING), sales_spec(normalization=False))
    path = tmp_path / "long.csv"
    path.write_text("Id;Notas\no1;" + "x" * 800 + "\n", encoding="utf-8")
    row = (await dry_run_tabular("sales", path)).sheets[0].rows[0]
    assert len(row.values["Notas"]) == 500


async def test_the_result_dumps_to_json_without_instances(tmp_path):
    setup(Script(decision=decision(), mapping=ORDER_MAPPING, normalize=upper_city))
    result = await dry_run_tabular("sales", write_csv(tmp_path / "v.csv", 3))
    dumped = result.model_dump(mode="json")
    assert dumped["kind"] == "tabular"
    assert all("instance" not in r for r in dumped["sheets"][0]["rows"])
    assert result.sheets[0].rows[0].instance is not None


async def test_warnings_survive_a_failed_decision(tmp_path):
    setup(Script(decision=RuntimeError("llm down"), mapping=ORDER_MAPPING))
    broken = tmp_path / "broken.csv"
    broken.write_text("Id;Id;Cliente\no1;o2;Pe\ufffda\n", encoding="utf-8")
    (sheet,) = (await dry_run_tabular("sales", broken)).sheets
    assert sheet.error == "RuntimeError: llm down"
    assert sheet.warnings == ["duplicate_headers", "replacement_characters"]
