"""Normalization functions (``post``)."""

import logging
from typing import Annotated, Any

import pytest
from pydantic import BaseModel, ConfigDict

from scinr.newton.exceptions import SpecError
from scinr.newton.spec import post as post_mod
from scinr.newton.spec.bases import StrictBase
from scinr.newton.spec.models import PostStep
from scinr.newton.spec.post import (
    POST_MODEL_VALIDATOR_NAME,
    REGEX_TIMEOUT_S,
    PostCycleError,
    check_post_steps,
    clear_if_empty_order,
    get_post_function_info,
    list_post_functions,
    post_model_validator,
    post_steps_of,
    post_target_for,
    post_validator,
    trace_post_changes,
)
from scinr.newton.spec.types import parse_type


def _apply(steps: list[dict], value: Any, field_type: str = "str | None") -> Any:
    class M(BaseModel):
        v: Annotated[Any, post_validator(steps, field_type)] = None

    return M(v=value).v


def _run(steps, value, field_type="str | None"):
    """Apply the chain through the validator, as the library does."""
    return _apply(steps, value, field_type)


VARIATION = [
    {"fn": "replace", "args": {"pattern": r"^([A-Za-z])\.[1l]\.", "replacement": r"\1.I."}},
    {"fn": "replace", "args": {"pattern": r"(\d)\.([a-zA-Z])$", "replacement": r"\1(\2)"}},
]

CASES: list[tuple[list[dict], Any, Any, str]] = [
    (VARIATION, "B.1.a.1", "B.I.a.1", "str"),
    (VARIATION, "B.I.a.1.a", "B.I.a.1(a)", "str"),
    (VARIATION, "B.1.a.1.a", "B.I.a.1(a)", "str"),
    ([{"fn": "map", "args": {"values": {"IA": "IAIN", "IN": "IAIN"}}}], "IA", "IAIN", "str"),
    ([{"fn": "map", "args": {"values": {"IA": "IAIN"}}}], "ia", "IAIN", "str"),
    ([{"fn": "map", "args": {"values": {"IA": "IAIN"}}}], "zz", "zz", "str"),
    (
        [{"fn": "map", "args": {"values": {"IA": "IAIN"}, "default": "null"}}],
        "zz",
        None,
        "str | None",
    ),
    ([{"fn": "number", "args": {"decimal": ","}}], "1.234,5 mg", 1234.5, "float | None"),
    ([{"fn": "number", "args": {"decimal": ","}}], "500.000 comp.", 500000.0, "float | None"),
    ([{"fn": "number"}], "1,234.5", 1234.5, "float | None"),
    ([{"fn": "number"}], "7", 7, "int | None"),
    ([{"fn": "date"}], "15/04/2023", "2023-04-15", "str | None"),
    ([{"fn": "date"}], "2023-04-15 10:30:00", "2023-04-15", "date | None"),
    ([{"fn": "split"}], "A; B, C", ["A", "B", "C"], "list[str]"),
    ([{"fn": "trim"}], "  a \n  b ", "a b", "str"),
    ([{"fn": "trim", "args": {"collapse": False}}], "  a  b ", "a  b", "str"),
    ([{"fn": "case", "args": {"to": "upper"}}], "abc", "ABC", "str"),
    ([{"fn": "case", "args": {"to": "title"}}], "abc def", "Abc Def", "str"),
    ([{"fn": "null_if", "args": {"values": ["N/A", "-"]}}], " n/a ", None, "str | None"),
    ([{"fn": "null_if", "args": {"values": ["N/A"]}}], "x", "x", "str | None"),
    (
        [{"fn": "extract", "args": {"pattern": r"(\d+)\s*mg", "group": 1}}],
        "take 20 mg",
        "20",
        "str",
    ),
    ([{"fn": "extract", "args": {"pattern": r"\d+"}}], "none", "none", "str"),
    (
        [{"fn": "extract", "args": {"pattern": r"\d+", "if_no_match": "null"}}],
        "none",
        None,
        "str | None",
    ),
    ([{"fn": "round", "args": {"digits": 1}}], 2.46, 2.5, "float"),
    ([{"fn": "boolean"}], "Sí", True, "bool | None"),
    ([{"fn": "boolean"}], " NO ", False, "bool | None"),
    ([{"fn": "pad", "args": {"length": 5}}], "12", "00012", "str"),
    ([{"fn": "pad", "args": {"length": 4, "char": "x", "side": "right"}}], "ab", "abxx", "str"),
    ([{"fn": "join", "args": {"separator": "; "}}], ["a", None, 3], "a; 3", "str"),
    (
        [{"fn": "replace", "args": {"pattern": "a.c", "replacement": "X", "regex": False}}],
        "a.c abc",
        "X abc",
        "str",
    ),
    (
        [
            {
                "fn": "replace",
                "args": {
                    "pattern": "ABC",
                    "replacement": r"\1",
                    "regex": False,
                    "ignore_case": True,
                },
            }
        ],
        "xabcx",
        "x\\1x",
        "str",
    ),
]


@pytest.mark.parametrize(("steps", "value", "expected", "ftype"), CASES)
def test_table(steps, value, expected, ftype):
    result = _run(steps, value, ftype)
    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(("steps", "value", "expected", "ftype"), CASES)
def test_idempotent(steps, value, expected, ftype):
    once = _run(steps, value, ftype)
    assert _run(steps, once, ftype) == once


def test_number_on_int_field_with_decimals_keeps_value(caplog):
    with caplog.at_level(logging.WARNING):
        assert _run([{"fn": "number"}], "7.5", "int | None") == "7.5"
    assert caplog.records


def test_other_types_pass_untouched():
    assert _run([{"fn": "number"}], 12.5, "float") == 12.5
    assert _run([{"fn": "trim"}], 3, "str") == 3
    for fn, args, ftype in [
        ("trim", {}, "str | None"),
        ("case", {"to": "upper"}, "str | None"),
        ("number", {}, "float | None"),
        ("date", {}, "date | None"),
        ("boolean", {}, "bool | None"),
        ("pad", {"length": 3}, "str | None"),
    ]:
        assert _run([{"fn": fn, "args": args}], None, ftype) is None


def test_list_field_applies_per_item_and_flattens():
    assert _run([{"fn": "trim"}], [" a ", " b"], "list[str]") == ["a", "b"]
    assert _run([{"fn": "split"}], ["a,b", "c"], "list[str]") == ["a", "b", "c"]
    assert _run([{"fn": "trim"}], " a ", "list[str]") == ["a"]
    assert _run([{"fn": "null_if", "args": {"values": ["x"]}}], ["x", "y"], "list[str]") == ["y"]


def test_failure_keeps_original_and_logs_without_value(caplog):
    secret = "pending-secret-value"
    steps = [{"fn": "trim"}, {"fn": "number"}]

    class Named(BaseModel):
        model_config = ConfigDict(title="Named")
        v: Annotated[Any, post_validator(steps, "float | None")] = None

    with caplog.at_level(logging.WARNING):
        assert Named(v=secret).v == secret
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "number" in text
    assert secret not in text


def test_timeout_keeps_original(monkeypatch, caplog):
    import regex

    real_compile = regex.compile

    class _Boom:
        def __init__(self, compiled):
            self._c = compiled

        def sub(self, *a, **k):
            raise TimeoutError("timed out")

    monkeypatch.setattr(post_mod.regex, "compile", lambda *a, **k: _Boom(real_compile(*a, **k)))
    with caplog.at_level(logging.WARNING):
        out = _run([{"fn": "replace", "args": {"pattern": "a", "replacement": "b"}}], "aaa")
    assert out == "aaa"
    assert caplog.records


def test_sub_is_called_with_timeout(monkeypatch):
    import regex

    seen: dict[str, Any] = {}
    real_compile = regex.compile

    class _Spy:
        def __init__(self, compiled):
            self._c = compiled

        def __getattr__(self, name):
            return getattr(self._c, name)

        def sub(self, repl, string, *a, **k):
            seen.update(k)
            return self._c.sub(repl, string, *a, **k)

        def search(self, string, *a, **k):
            seen["search"] = k
            return self._c.search(string, *a, **k)

    monkeypatch.setattr(post_mod.regex, "compile", lambda *a, **k: _Spy(real_compile(*a, **k)))
    _run([{"fn": "replace", "args": {"pattern": "a", "replacement": "b"}}], "aaa")
    assert seen["timeout"] == REGEX_TIMEOUT_S
    _run([{"fn": "extract", "args": {"pattern": "a"}}], "aaa")
    assert seen["search"]["timeout"] == REGEX_TIMEOUT_S


def test_long_values_pass_unchanged():
    long = "a " * (post_mod.MAX_VALUE_CHARS)
    assert _run([{"fn": "trim"}], long) == long


def test_validator_passes_info():
    validator = post_validator([{"fn": "trim"}], "str")
    import inspect

    assert inspect.isfunction(validator.func)
    assert "info" in inspect.signature(validator.func).parameters
    assert validator.func.__scinr_post_steps__ == [{"fn": "trim"}]
    assert validator.func.__scinr_post_field_type__ == "str"


def test_post_validator_rejects_invalid_chain():
    with pytest.raises(SpecError):
        post_validator([{"fn": "nope"}], "str")
    with pytest.raises(SpecError):
        post_validator([{"fn": "number"}], "str")


def test_post_validator_accepts_poststep_objects():
    v = post_validator([PostStep(fn="trim")], "str")
    assert v.func.__scinr_post_steps__ == [{"fn": "trim"}]


def test_schema_unchanged_by_validator():
    class Plain(BaseModel):
        v: float | None = None

    class WithPost(BaseModel):
        v: Annotated[
            float | None,
            post_validator([{"fn": "number", "args": {"decimal": ","}}], "float | None"),
        ] = None

    assert WithPost(v="1.234,5").v == 1234.5
    assert WithPost.model_json_schema()["properties"] == Plain.model_json_schema()["properties"]


def test_post_steps_of():
    class M(BaseModel):
        a: Annotated[str | None, post_validator([{"fn": "trim"}], "str | None")] = None
        b: str | None = None

    assert post_steps_of(M.model_fields["a"]) == [{"fn": "trim"}]
    assert post_steps_of(M.model_fields["b"]) is None


def test_trace_collects_changes_and_errors():
    class Tr(BaseModel):
        model_config = ConfigDict(title="Tr")
        a: Annotated[Any, post_validator([{"fn": "trim"}], "str")] = None
        n: Annotated[Any, post_validator([{"fn": "number"}], "float | None")] = None

    Tr(a=" x ")
    with trace_post_changes() as changes:
        Tr(a=" x ", n="nope")
        Tr(a="clean")
    assert len(changes) == 2
    assert (
        changes[0]["field"] == "a" and changes[0]["before"] == " x " and changes[0]["after"] == "x"
    )
    assert changes[0]["model"] == "Tr" and changes[0]["error"] is None
    assert changes[1]["field"] == "n" and "number" in changes[1]["error"]
    with trace_post_changes() as after:
        pass
    assert after == []


def test_trace_is_capped():
    class T(BaseModel):
        a: Annotated[Any, post_validator([{"fn": "trim"}], "str")] = None

    with trace_post_changes() as changes:
        for _ in range(post_mod.MAX_TRACE + 20):
            T(a=" x ")
    assert len(changes) == post_mod.MAX_TRACE


# --- check_post_steps -------------------------------------------------------


def _codes(steps, type_text, **kw):
    return [
        c
        for _, c, _ in check_post_steps([PostStep(**s) for s in steps], parse_type(type_text), **kw)
    ]


def test_check_valid_chain():
    steps = [
        {"fn": "null_if", "args": {"values": ["-"]}},
        {"fn": "number", "args": {"decimal": ","}},
    ]
    assert _codes(steps, "float | None") == []


def test_check_unsupported_field():
    assert _codes([{"fn": "trim"}], "Foo", enum_names=()) == ["post_unsupported_field"]
    assert _codes([{"fn": "trim"}], "list[list[str]]") == ["post_unsupported_field"]
    assert _codes([{"fn": "trim"}], 'Literal["a", 1]') == ["post_unsupported_field"]


def test_check_unknown_function_and_args():
    assert _codes([{"fn": "nope"}], "str") == ["unknown_post_function"]
    assert _codes([{"fn": "replace", "args": {"pattern": "("}}], "str") == ["invalid_post_args"]
    assert _codes([{"fn": "trim", "args": {"extra": 1}}], "str") == ["invalid_post_args"]
    assert _codes([{"fn": "replace", "args": {"pattern": "x" * 501}}], "str") == [
        "invalid_post_args"
    ]


def test_check_too_many_steps():
    steps = [{"fn": "trim"}] * (post_mod.MAX_POST_STEPS + 1)
    assert "invalid_post_args" in _codes(steps, "str")


def test_check_chain_and_output_mismatch():
    chained = [{"fn": "round"}, {"fn": "trim"}]
    assert "post_type_mismatch" in _codes(chained, "str")
    assert _codes([{"fn": "number"}], "str") == ["post_type_mismatch"]
    assert _codes([{"fn": "split"}], "str") == ["post_type_mismatch"]
    assert _codes([{"fn": "join"}], "list[str]") == ["post_type_mismatch"]
    assert _codes([{"fn": "date"}], "str | None") == []
    assert _codes([{"fn": "date"}], "date") == []


def test_check_enum_target_is_text():
    assert _codes([{"fn": "trim"}], "Color | None", enum_names={"Color"}) == []


def test_post_target_for():
    t = post_target_for(parse_type("list[int] | None"))
    assert (t.kind, t.is_list, t.is_int) == ("number", True, True)
    t = post_target_for(parse_type("datetime"))
    assert (t.kind, t.is_datetime) == ("date", True)
    assert post_target_for(parse_type("Literal[True]")).kind == "boolean"
    assert post_target_for(parse_type("Foo")) is None


# --- clear_if_empty ---------------------------------------------------------


def _clear(*fields, when="any"):
    args: dict[str, Any] = {"fields": list(fields)}
    if when != "any":
        args["when"] = when
    return [{"fn": "clear_if_empty", "args": args}]


def test_clear_if_empty_basic():
    class Rec(BaseModel):
        batch_number: str | None = None
        expiry_date: Annotated[str | None, post_validator(_clear("batch_number"), "str | None")] = (
            None
        )
        scinr_post_after = post_model_validator()

    assert POST_MODEL_VALIDATOR_NAME in {
        d.cls_var_name for d in Rec.__pydantic_decorators__.model_validators.values()
    }
    for empty in (None, "", "  "):
        assert Rec(batch_number=empty, expiry_date="2025-01").expiry_date is None
    assert Rec(batch_number="B1", expiry_date="2025-01").expiry_date == "2025-01"


def test_clear_if_empty_when_all_and_list_field():
    class Rec(BaseModel):
        a: str | None = None
        b: str | None = None
        tags: Annotated[list[str], post_validator(_clear("a", "b", when="all"), "list[str]")] = []
        scinr_post_after = post_model_validator()

    assert Rec(tags=["x"]).tags == []
    assert Rec(a="1", tags=["x"]).tags == ["x"]


def test_clear_if_empty_propagates_in_reverse_declaration_order():
    class Rec(BaseModel):
        c: Annotated[str | None, post_validator(_clear("b"), "str | None")] = None
        b: Annotated[str | None, post_validator(_clear("a"), "str | None")] = None
        a: str | None = None
        scinr_post_after = post_model_validator()

    out = Rec(a=None, b="x", c="y")
    assert out.b is None and out.c is None
    assert Rec(a="1", b="x", c="y").c == "y"


def test_clear_if_empty_with_validate_assignment_does_not_recurse():
    class Rec(StrictBase):
        batch: str | None = None
        expiry: Annotated[str | None, post_validator(_clear("batch"), "str | None")] = None
        scinr_post_after = post_model_validator()

    with trace_post_changes() as changes:
        rec = Rec(expiry="2025")
        assert rec.expiry is None
        rec.batch = "B"
        rec.expiry = "2026"
        assert rec.expiry == "2026"
    assert len(changes) == 1


def test_clear_if_empty_subclass_redeclares_and_runs_each_rule_once():
    class Base(BaseModel):
        a: str | None = None
        b: Annotated[str | None, post_validator(_clear("a"), "str | None")] = None
        scinr_post_after = post_model_validator()

    class Child(Base):
        c: Annotated[str | None, post_validator(_clear("a"), "str | None")] = None
        scinr_post_after = post_model_validator()

    with trace_post_changes() as changes:
        out = Child(b="x", c="y")
    assert out.b is None and out.c is None
    assert sorted(c["field"] for c in changes) == ["b", "c"]


def test_clear_if_empty_sees_null_if_result():
    class Rec(BaseModel):
        a: Annotated[
            str | None,
            post_validator([{"fn": "null_if", "args": {"values": ["N/A"]}}], "str | None"),
        ] = None
        b: Annotated[str | None, post_validator(_clear("a"), "str | None")] = None
        scinr_post_after = post_model_validator()

    assert Rec(a="N/A", b="x").b is None


def test_clear_if_empty_trace_records_clearing():
    class Rec(BaseModel):
        model_config = ConfigDict(title="Rec")
        a: str | None = None
        b: Annotated[str | None, post_validator(_clear("a"), "str | None")] = None
        scinr_post_after = post_model_validator()

    with trace_post_changes() as changes:
        Rec(b="x")
    assert changes == [{"model": "Rec", "field": "b", "before": "x", "after": None, "error": None}]


def test_clear_if_empty_unknown_field_is_skipped(caplog):
    class Rec(BaseModel):
        b: Annotated[str | None, post_validator(_clear("zzz"), "str | None")] = None
        scinr_post_after = post_model_validator()

    with caplog.at_level(logging.WARNING):
        assert Rec(b="x").b == "x"
    assert caplog.records


def test_clear_if_empty_cycle_applies_nothing(caplog):
    class Rec(BaseModel):
        a: Annotated[str | None, post_validator(_clear("b"), "str | None")] = None
        b: Annotated[str | None, post_validator(_clear("a"), "str | None")] = None
        scinr_post_after = post_model_validator()

    with caplog.at_level(logging.WARNING):
        out = Rec(a="x", b=None)
    assert out.a == "x"
    assert caplog.records


def test_clear_if_empty_order():
    assert clear_if_empty_order({"c": ["b"], "b": ["a"], "a": []}) == ["a", "b", "c"]
    assert clear_if_empty_order({"z": ["x"], "y": ["x"]}) == ["y", "z"]
    with pytest.raises(PostCycleError):
        clear_if_empty_order({"a": ["b"], "b": ["a"]})


def test_clear_if_empty_not_on_nested_model_values():
    class Inner(BaseModel):
        x: int = 1

    class Rec(BaseModel):
        a: Inner | None = None
        b: Annotated[str | None, post_validator(_clear("a"), "str | None")] = None
        scinr_post_after = post_model_validator()

    assert Rec(a=Inner(), b="keep").b == "keep"


def test_check_model_steps():
    clear = {"fn": "clear_if_empty", "args": {"fields": ["a"]}}
    trim = {"fn": "trim"}
    assert _codes([clear], "str | None") == []
    assert _codes([clear], "list[str]") == []
    assert _codes([clear], "Foo | None", enum_names=()) == []
    assert _codes([clear, trim], "str | None") == ["invalid_post_args"]
    assert _codes([clear, clear], "str | None") == ["invalid_post_args"]
    assert _codes([clear], "str") == ["post_type_mismatch"]
    assert _codes([clear], "str | None", model_fields={"b"}, field_name="x") == [
        "invalid_post_args"
    ]
    assert _codes(
        [{"fn": "clear_if_empty", "args": {"fields": ["x"]}}],
        "str | None",
        model_fields={"x"},
        field_name="x",
    ) == ["invalid_post_args"]
    assert _codes([clear], "str | None", model_fields={"a", "b"}, field_name="b") == []


def test_catalog():
    names = [f.name for f in list_post_functions()]
    assert names == sorted(names)
    assert set(names) == {
        "trim", "case", "replace", "extract", "map", "null_if", "number", "round",
        "date", "boolean", "split", "join", "pad", "clear_if_empty",
        "enum", "key", "slug", "unique", "first", "label_key",
        "derive", "clear_values", "split_fields", "slug_fields",
    }  # fmt: skip
    info = get_post_function_info("clear_if_empty")
    assert info.stage == "model" and info.output_kind is None
    assert info.args_schema["properties"]["fields"]["x-scinr-widget"] == "model_fields"
    assert get_post_function_info("trim").stage == "value"
    record = {f.name for f in list_post_functions() if f.stage == "record"}
    assert record == {"derive", "clear_values", "split_fields", "slug_fields"}
    assert get_post_function_info("nope") is None


def test_record_functions_declare_the_field_widgets():
    """The editor shows a field picker for every argument that names fields of the model."""
    expected = {
        "derive": {"target": "model_field", "from": "model_fields"},
        "clear_values": {"fields": "model_fields"},
        "split_fields": {"fields": "model_fields"},
        "slug_fields": {"fields": "model_fields"},
    }
    for name, widgets in expected.items():
        properties = get_post_function_info(name).args_schema["properties"]
        assert {k: properties[k]["x-scinr-widget"] for k in widgets} == widgets, name
