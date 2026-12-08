"""
Normalization functions (``post``) of a theme specification.

Each field of a specification can name, in order, functions of a **fixed catalog** that
clean the value the LLM extracted (``trim``, ``replace``, ``number``, ``date``...). No code
comes from the specification: the catalog lives here and only the arguments are the
client's. The functions run as a Pydantic ``BeforeValidator`` per field, so the schema the
LLM sees does not change.

``clear_if_empty`` is the one function that looks at other fields. It is a *model*
function: it is declared in the field's ``post`` but runs in a ``model_validator(mode="after")``
(:func:`post_model_validator`) once every field has been validated.

If a step fails, the whole chain of that field is dropped and the received value is kept
(a warning is logged, without the value, which may be client data).
"""

import logging
import math
import re
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, get_args, get_origin
from weakref import WeakKeyDictionary

import regex
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic.fields import FieldInfo

from scinr.newton.exceptions import SpecError
from scinr.newton.spec.models import PostStep
from scinr.newton.spec.types import (
    ListOf,
    LiteralOf,
    Named,
    Optional_,
    Prim,
    TypeExpr,
    parse_type,
    referenced_names,
)

logger = logging.getLogger(__name__)

PostKind = Literal["text", "number", "boolean", "date"]

REGEX_TIMEOUT_S = 1.0
MAX_POST_STEPS = 10
MAX_VALUE_CHARS = 10_000
MAX_TRACE = 200
MAX_PATTERN_CHARS = 500
POST_MODEL_VALIDATOR_NAME = "scinr_post_after"

_PRIMITIVE_KINDS: dict[str, PostKind] = {
    "str": "text",
    "int": "number",
    "float": "number",
    "bool": "boolean",
    "date": "date",
    "datetime": "date",
}


class PostFunctionError(ValueError):
    """A normalization function could not convert a value. Messages never contain the value."""


class PostCycleError(ValueError):
    """The ``clear_if_empty`` rules of a model depend on each other in a cycle."""


# --- Field types ------------------------------------------------------------------------


@dataclass(frozen=True)
class PostTarget:
    """The field a chain applies to."""

    kind: PostKind
    is_list: bool
    is_int: bool = False
    is_datetime: bool = False


def post_target_for(expr: TypeExpr, *, enum_names: Collection[str] = ()) -> PostTarget | None:
    """
    What a normalization chain would apply to for a field of type ``expr``.

    Returns ``None`` when the field does not admit value functions (a model, a union of
    models, ``list[list[...]]``, a mixed ``Literal``).
    """
    inner = expr.inner if isinstance(expr, Optional_) else expr
    is_list = isinstance(inner, ListOf)
    if isinstance(inner, ListOf):
        inner = inner.item
        if isinstance(inner, Optional_):
            inner = inner.inner
    if isinstance(inner, Prim):
        return PostTarget(
            _PRIMITIVE_KINDS[inner.name],
            is_list,
            is_int=inner.name == "int",
            is_datetime=inner.name == "datetime",
        )
    if isinstance(inner, Named):
        return PostTarget("text", is_list) if inner.name in enum_names else None
    if isinstance(inner, LiteralOf):
        values = inner.values
        if all(isinstance(v, bool) for v in values):
            return PostTarget("boolean", is_list)
        if all(isinstance(v, str) for v in values):
            return PostTarget("text", is_list)
        if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
            return PostTarget("number", is_list)
    return None


# --- Catalog ----------------------------------------------------------------------------


@dataclass(frozen=True)
class PostFunctionInfo:
    """Public description of a normalization function."""

    name: str
    description: str
    args_schema: dict
    input_kind: PostKind | None
    output_kind: PostKind | None
    applies_to: Literal["any", "list", "scalar"]
    stage: Literal["value", "model"] = "value"


@dataclass(frozen=True)
class _PostFunction:
    info: PostFunctionInfo
    args_model: type[BaseModel]
    make: Callable[[Any, PostTarget | None], Callable[[Any], Any]]
    guard: bool = True


_FUNCTIONS: dict[str, _PostFunction] = {}


def _is_kind(kind: PostKind | None, value: Any) -> bool:
    if kind == "text":
        return isinstance(value, str)
    if kind == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    return True


def _register(
    name: str,
    description: str,
    args_model: type[BaseModel],
    make: Callable[[Any, PostTarget | None], Callable[[Any], Any]],
    *,
    input_kind: PostKind | None,
    output_kind: PostKind | None,
    applies_to: Literal["any", "list", "scalar"] = "any",
    stage: Literal["value", "model"] = "value",
    guard: bool = True,
) -> None:
    info = PostFunctionInfo(
        name=name,
        description=description,
        args_schema=args_model.model_json_schema(),
        input_kind=input_kind,
        output_kind=output_kind,
        applies_to=applies_to,
        stage=stage,
    )
    _FUNCTIONS[name] = _PostFunction(info, args_model, make, guard)


def list_post_functions() -> list[PostFunctionInfo]:
    """The normalization functions Newton ships, sorted by name."""
    return sorted((f.info for f in _FUNCTIONS.values()), key=lambda i: i.name)


def get_post_function_info(name: str) -> PostFunctionInfo | None:
    """The description of one function, or ``None`` if it does not exist."""
    function = _FUNCTIONS.get(name)
    return function.info if function else None


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _compile(pattern: str, ignore_case: bool) -> Any:
    flags = regex.IGNORECASE if ignore_case else 0
    try:
        return regex.compile(pattern, flags)
    except regex.error as exc:
        raise ValueError(f"The pattern is not a valid regular expression: {exc}") from exc


# trim
class _TrimArgs(_Args):
    collapse: bool = True


def _make_trim(args: _TrimArgs, target: PostTarget | None) -> Callable[[Any], Any]:
    if args.collapse:
        return lambda v: " ".join(v.split())
    return lambda v: v.strip()


# case
class _CaseArgs(_Args):
    to: Literal["upper", "lower", "title"]


def _make_case(args: _CaseArgs, target: PostTarget | None) -> Callable[[Any], Any]:
    method = {"upper": str.upper, "lower": str.lower, "title": str.title}[args.to]
    return method


# replace
class _ReplaceArgs(_Args):
    pattern: str = Field(min_length=1, max_length=MAX_PATTERN_CHARS)
    replacement: str = ""
    regex: bool = True
    ignore_case: bool = False


def _make_replace(args: _ReplaceArgs, target: PostTarget | None) -> Callable[[Any], Any]:
    if args.regex:
        compiled = _compile(args.pattern, args.ignore_case)
        return lambda v: compiled.sub(args.replacement, v, timeout=REGEX_TIMEOUT_S)
    if args.ignore_case:
        literal = _compile(regex.escape(args.pattern), True)
        return lambda v: literal.sub(lambda m: args.replacement, v, timeout=REGEX_TIMEOUT_S)
    return lambda v: v.replace(args.pattern, args.replacement)


# extract
class _ExtractArgs(_Args):
    pattern: str = Field(min_length=1, max_length=MAX_PATTERN_CHARS)
    group: int | str = 0
    ignore_case: bool = False
    if_no_match: Literal["keep", "null"] = "keep"


def _make_extract(args: _ExtractArgs, target: PostTarget | None) -> Callable[[Any], Any]:
    compiled = _compile(args.pattern, args.ignore_case)
    if isinstance(args.group, int):
        if not 0 <= args.group <= compiled.groups:
            raise ValueError(f"The pattern has no group {args.group}")
    elif args.group not in compiled.groupindex:
        raise ValueError(f"The pattern has no group named {args.group!r}")

    def extract(v: str) -> str | None:
        match = compiled.search(v, timeout=REGEX_TIMEOUT_S)
        found = match.group(args.group) if match else None
        if found is None:
            return v if args.if_no_match == "keep" else None
        return found

    return extract


# map
class _MapArgs(_Args):
    values: dict[str, str] = Field(min_length=1, max_length=1000)
    case_sensitive: bool = False
    default: Literal["keep", "null"] = "keep"


def _make_map(args: _MapArgs, target: PostTarget | None) -> Callable[[Any], Any]:
    table = args.values if args.case_sensitive else {k.lower(): v for k, v in args.values.items()}

    def mapper(v: str) -> str | None:
        key = v.strip()
        found = table.get(key if args.case_sensitive else key.lower())
        if found is not None:
            return found
        return v if args.default == "keep" else None

    return mapper


# null_if
class _NullIfArgs(_Args):
    values: list[str] = Field(min_length=1, max_length=100)
    case_sensitive: bool = False


def _make_null_if(args: _NullIfArgs, target: PostTarget | None) -> Callable[[Any], Any]:
    blocked = set(args.values if args.case_sensitive else (x.lower() for x in args.values))
    return lambda v: (
        None if (v.strip() if args.case_sensitive else v.strip().lower()) in blocked else v
    )


# number
class _NumberArgs(_Args):
    decimal: Literal[".", ","] = "."


_NUMBER_RE = re.compile(r"[-+]?\d[\d.,' ]*")


def _make_number(args: _NumberArgs, target: PostTarget | None) -> Callable[[Any], Any]:
    drop = "'. " if args.decimal == "," else "', "
    is_int = bool(target and target.is_int)

    def number(v: str) -> int | float:
        match = _NUMBER_RE.search(v)
        if not match:
            raise PostFunctionError("No number found in the text")
        text = re.sub(r"\D+$", "", match.group())
        for char in drop:
            text = text.replace(char, "")
        if args.decimal == ",":
            text = text.replace(",", ".")
        try:
            result = float(text)
        except ValueError:
            raise PostFunctionError("The text is not a valid number") from None
        if not math.isfinite(result):
            raise PostFunctionError("The number is out of range")
        if is_int:
            if not result.is_integer():
                raise PostFunctionError("The number has decimals but the field is an integer")
            return int(result)
        return result

    return number


# round
class _RoundArgs(_Args):
    digits: int = Field(default=0, ge=0, le=10)


def _make_round(args: _RoundArgs, target: PostTarget | None) -> Callable[[Any], Any]:
    if target is not None and target.is_int:
        return lambda v: int(round(v, args.digits))
    return lambda v: round(v, args.digits)


# date
_DEFAULT_DATE_FORMATS = [
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d.%m.%Y",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
]


class _DateArgs(_Args):
    formats: list[str] = Field(
        default_factory=lambda: list(_DEFAULT_DATE_FORMATS), min_length=1, max_length=20
    )

    @field_validator("formats")
    @classmethod
    def _check_formats(cls, formats: list[str]) -> list[str]:
        for fmt in formats:
            if "%" not in fmt or len(fmt) > 50:
                raise ValueError("Each format needs a '%' directive and at most 50 characters")
        return formats


def _make_date(args: _DateArgs, target: PostTarget | None) -> Callable[[Any], Any]:
    keep_time = bool(target and target.is_datetime)

    def to_date(v: str) -> str:
        text = v.strip()
        for fmt in args.formats:
            try:
                parsed = datetime.strptime(text, fmt)
            except ValueError:
                continue
            return parsed.isoformat() if keep_time else parsed.date().isoformat()
        raise PostFunctionError("The text matches none of the date formats")

    return to_date


# boolean
class _BooleanArgs(_Args):
    true_values: list[str] = Field(default_factory=lambda: ["true", "yes", "y", "si", "sí", "1"])
    false_values: list[str] = Field(default_factory=lambda: ["false", "no", "n", "0"])


def _make_boolean(args: _BooleanArgs, target: PostTarget | None) -> Callable[[Any], Any]:
    true_set = {x.strip().lower() for x in args.true_values}
    false_set = {x.strip().lower() for x in args.false_values}

    def to_bool(v: str) -> bool:
        key = v.strip().lower()
        if key in true_set:
            return True
        if key in false_set:
            return False
        raise PostFunctionError("The text is neither a true nor a false value")

    return to_bool


# split
class _SplitArgs(_Args):
    separators: list[str] = Field(default_factory=lambda: [",", ";"], min_length=1, max_length=10)
    trim: bool = True

    @field_validator("separators")
    @classmethod
    def _check_separators(cls, separators: list[str]) -> list[str]:
        if any(not 1 <= len(s) <= 10 for s in separators):
            raise ValueError("Each separator needs 1 to 10 characters")
        return separators


def _make_split(args: _SplitArgs, target: PostTarget | None) -> Callable[[Any], Any]:
    splitter = re.compile("|".join(re.escape(s) for s in args.separators))

    def split(v: str) -> list[str]:
        parts = splitter.split(v)
        if args.trim:
            parts = [p.strip() for p in parts]
        return [p for p in parts if p]

    return split


# join
class _JoinArgs(_Args):
    separator: str = Field(default=", ", max_length=10)


def _make_join(args: _JoinArgs, target: PostTarget | None) -> Callable[[Any], Any]:
    def join(v: Any) -> Any:
        if isinstance(v, list):
            return args.separator.join(str(x) for x in v if x is not None)
        return v

    return join


# pad
class _PadArgs(_Args):
    length: int = Field(ge=1, le=100)
    char: str = Field(default="0", min_length=1, max_length=1)
    side: Literal["left", "right"] = "left"


def _make_pad(args: _PadArgs, target: PostTarget | None) -> Callable[[Any], Any]:
    if args.side == "left":
        return lambda v: v.rjust(args.length, args.char)
    return lambda v: v.ljust(args.length, args.char)


# clear_if_empty (model function, I-21)
class _ClearIfEmptyArgs(_Args):
    fields: list[str] = Field(
        min_length=1,
        max_length=10,
        json_schema_extra={"x-scinr-widget": "model_fields"},
    )
    when: Literal["any", "all"] = "any"

    @field_validator("fields")
    @classmethod
    def _check_fields(cls, fields: list[str]) -> list[str]:
        if len(set(fields)) != len(fields):
            raise ValueError("The field names must not repeat")
        return fields


def _make_clear_if_empty(
    args: _ClearIfEmptyArgs, target: PostTarget | None
) -> Callable[[Any], Any]:
    return lambda v: v  # runs in the model validator, never as a value function


_register("trim", "Strip the text and collapse inner whitespace.", _TrimArgs, _make_trim,
          input_kind="text", output_kind="text")  # fmt: skip
_register("case", "Change the text to upper, lower or title case.", _CaseArgs, _make_case,
          input_kind="text", output_kind="text")  # fmt: skip
_register("replace", "Replace text, by regular expression or literally.", _ReplaceArgs,
          _make_replace, input_kind="text", output_kind="text")  # fmt: skip
_register("extract", "Keep the part of the text that matches a regular expression.",
          _ExtractArgs, _make_extract, input_kind="text", output_kind="text")  # fmt: skip
_register("map", "Replace a value with another one from a table.", _MapArgs, _make_map,
          input_kind="text", output_kind="text")  # fmt: skip
_register("null_if", "Turn the value into null when it is one of the listed ones.",
          _NullIfArgs, _make_null_if, input_kind="text", output_kind="text")  # fmt: skip
_register("number", "Read the first number in the text, with a decimal separator.",
          _NumberArgs, _make_number, input_kind="text", output_kind="number")  # fmt: skip
_register("round", "Round a number to a number of decimals.", _RoundArgs, _make_round,
          input_kind="number", output_kind="number")  # fmt: skip
_register("date", "Read a date from the text with the given formats and write it as ISO.",
          _DateArgs, _make_date, input_kind="text", output_kind="date")  # fmt: skip
_register("boolean", "Turn the text into true or false.", _BooleanArgs, _make_boolean,
          input_kind="text", output_kind="boolean")  # fmt: skip
_register("split", "Split the text into a list by separators.", _SplitArgs, _make_split,
          input_kind="text", output_kind="text", applies_to="list")  # fmt: skip
_register("join", "Join a list into one text.", _JoinArgs, _make_join,
          input_kind="text", output_kind="text", applies_to="scalar", guard=False)  # fmt: skip
_register("pad", "Pad the text to a length with a character.", _PadArgs, _make_pad,
          input_kind="text", output_kind="text")  # fmt: skip
_register("clear_if_empty", "Leave the field empty when other fields of the record are empty.",
          _ClearIfEmptyArgs, _make_clear_if_empty, input_kind=None, output_kind=None,
          stage="model")  # fmt: skip


# --- Checking a chain -------------------------------------------------------------------

Problem = tuple[int | None, str, str]


def _first_error(exc: ValidationError) -> str:
    error = exc.errors()[0]
    where = ".".join(str(p) for p in error["loc"])
    return f"{where}: {error['msg']}" if where else error["msg"]


def check_post_steps(
    steps: Sequence[PostStep],
    expr: TypeExpr,
    *,
    enum_names: Collection[str] = (),
    field_name: str | None = None,
    model_fields: Collection[str] | None = None,
) -> list[Problem]:
    """
    Check a normalization chain against the type of the field it is declared on.

    Returns ``(step index or None, code, message)`` for every problem; an empty list means
    the chain is valid. ``model_fields`` (the fields of the model, inherited included)
    enables checking the names a ``clear_if_empty`` step lists.
    """
    problems: list[Problem] = []
    target = post_target_for(expr, enum_names=enum_names)

    def stage_of(step: PostStep) -> str:
        function = _FUNCTIONS.get(step.fn)
        return function.info.stage if function else "value"

    value_indexes = [i for i, s in enumerate(steps) if stage_of(s) == "value"]
    model_indexes = [i for i, s in enumerate(steps) if stage_of(s) == "model"]

    if value_indexes and target is None:
        problems.append(
            (None, "post_unsupported_field", "This field's type does not admit value functions")
        )
        return problems
    if len(steps) > MAX_POST_STEPS:
        problems.append((None, "invalid_post_args", f"At most {MAX_POST_STEPS} steps are allowed"))

    for i, step in enumerate(steps):
        function = _FUNCTIONS.get(step.fn)
        if function is None:
            problems.append((i, "unknown_post_function", f"Unknown function {step.fn!r}"))
            continue
        try:
            parsed = function.args_model.model_validate(step.args)
            function.make(parsed, target)
        except ValidationError as exc:
            problems.append((i, "invalid_post_args", f"{step.fn}: {_first_error(exc)}"))
            continue
        except ValueError as exc:
            problems.append((i, "invalid_post_args", f"{step.fn}: {exc}"))
            continue
        applies_to = function.info.applies_to
        if target is not None and (
            (applies_to == "list" and not target.is_list)
            or (applies_to == "scalar" and target.is_list)
        ):
            wanted = "a list" if applies_to == "list" else "a single value"
            problems.append(
                (i, "post_type_mismatch", f"{step.fn} needs a field that holds {wanted}")
            )

    known_values = [i for i in value_indexes if steps[i].fn in _FUNCTIONS]
    for previous, current in zip(known_values, known_values[1:], strict=False):
        before = _FUNCTIONS[steps[previous].fn].info
        after = _FUNCTIONS[steps[current].fn].info
        if after.input_kind != before.output_kind:
            problems.append(
                (
                    current,
                    "post_type_mismatch",
                    f"{after.name} expects {after.input_kind} but {before.name} returns "
                    f"{before.output_kind}",
                )
            )
    if value_indexes and target is not None and steps[value_indexes[-1]].fn in _FUNCTIONS:
        last = value_indexes[-1]
        output = _FUNCTIONS[steps[last].fn].info.output_kind
        accepted = {
            "text": {"text"},
            "number": {"number"},
            "boolean": {"boolean"},
            "date": {"date", "text"},
        }
        if output is not None and target.kind not in accepted[output]:
            problems.append(
                (
                    last,
                    "post_type_mismatch",
                    f"{steps[last].fn} returns {output} but the field is {target.kind}",
                )
            )

    if model_indexes:
        problems.extend(_check_model_steps(steps, model_indexes, expr, field_name, model_fields))
    return problems


def _check_model_steps(
    steps: Sequence[PostStep],
    model_indexes: list[int],
    expr: TypeExpr,
    field_name: str | None,
    model_fields: Collection[str] | None,
) -> list[Problem]:
    problems: list[Problem] = []
    if len(model_indexes) > 1:
        problems.append(
            (model_indexes[1], "invalid_post_args", "Only one clear_if_empty per field")
        )
    elif model_indexes[0] != len(steps) - 1:
        problems.append(
            (model_indexes[0], "invalid_post_args", "clear_if_empty must be the last step")
        )
    if not isinstance(expr, Optional_ | ListOf):
        problems.append(
            (
                model_indexes[0],
                "post_type_mismatch",
                "The field must accept null or be a list to be cleared",
            )
        )
    if model_fields is not None:
        index = model_indexes[0]
        try:
            names = _ClearIfEmptyArgs.model_validate(steps[index].args).fields
        except ValidationError:
            return problems  # already reported as invalid_post_args
        for name in names:
            if name == field_name:
                problems.append((index, "invalid_post_args", "A field cannot depend on itself"))
            elif name not in model_fields:
                problems.append((index, "invalid_post_args", f"Unknown field {name!r} in fields"))
    return problems


# --- Running a chain --------------------------------------------------------------------

_POST_TRACE: ContextVar[list[dict] | None] = ContextVar("scinr_post_trace", default=None)


@contextmanager
def trace_post_changes() -> Iterator[list[dict]]:
    """Collect what the normalization functions change while the block runs (dry runs)."""
    changes: list[dict] = []
    token = _POST_TRACE.set(changes)
    try:
        yield changes
    finally:
        _POST_TRACE.reset(token)


def _record(
    model: str | None, field: str | None, before: Any, after: Any, error: str | None
) -> None:
    trace = _POST_TRACE.get()
    if trace is not None and len(trace) < MAX_TRACE:
        trace.append(
            {"model": model, "field": field, "before": before, "after": after, "error": error}
        )


def _too_long(value: Any) -> bool:
    if isinstance(value, str):
        return len(value) > MAX_VALUE_CHARS
    if isinstance(value, list):
        return any(isinstance(x, str) and len(x) > MAX_VALUE_CHARS for x in value)
    return False


def _normalize_steps(steps: Sequence[PostStep | Mapping[str, Any]]) -> list[PostStep]:
    return [s if isinstance(s, PostStep) else PostStep.model_validate(s) for s in steps]


def post_validator(
    steps: Sequence[PostStep | Mapping[str, Any]], field_type: str
) -> BeforeValidator:
    """
    A Pydantic ``BeforeValidator`` that applies a normalization chain to one field.

    ``field_type`` is the type string of the specification (``FieldSpec.type``).

    Raises:
        SpecError: The chain does not fit the field (see :func:`check_post_steps`).
    """
    parsed_steps = _normalize_steps(steps)
    expr = parse_type(field_type)
    # A name here is treated as an enum: value functions on a model field are rejected earlier.
    enum_names = referenced_names(expr)
    problems = check_post_steps(parsed_steps, expr, enum_names=enum_names)
    if problems:
        raise SpecError("; ".join(message for _, _, message in problems))
    target = post_target_for(expr, enum_names=enum_names)

    functions: list[tuple[str, Callable[[Any], Any]]] = []
    for step in parsed_steps:
        function = _FUNCTIONS[step.fn]
        if function.info.stage != "value":
            continue
        made = function.make(function.args_model.model_validate(step.args), target)
        functions.append((step.fn, _guarded(function, made)))
    is_list = bool(target and target.is_list)

    def apply_chain(value: Any, current: list[str]) -> Any:
        for name, function in functions:
            current[0] = name
            value = function(value)
            if value is None:
                return None
        return value

    def run(value: Any, info: ValidationInfo) -> Any:
        if value is None or not functions or _too_long(value):
            return value
        current = [""]
        try:
            if is_list:
                items = value if isinstance(value, list) else [value]
                result: Any = []
                for item in items:
                    out = apply_chain(item, current)
                    if isinstance(out, list):
                        result.extend(x for x in out if x is not None)
                    elif out is not None:
                        result.append(out)
            else:
                result = apply_chain(value, current)
        except Exception as exc:
            _report_failure(info, current[0], exc, value)
            return value
        if result != value:
            _record((info.config or {}).get("title"), info.field_name, value, result, None)
        return result

    run.__scinr_post_steps__ = [s.model_dump(exclude_unset=True) for s in parsed_steps]  # type: ignore[attr-defined]
    run.__scinr_post_field_type__ = field_type  # type: ignore[attr-defined]
    return BeforeValidator(run)


def _guarded(function: _PostFunction, made: Callable[[Any], Any]) -> Callable[[Any], Any]:
    if not function.guard:
        return made
    kind = function.info.input_kind
    return lambda v: made(v) if _is_kind(kind, v) else v


def _report_failure(info: ValidationInfo, fn: str, exc: Exception, value: Any) -> None:
    try:
        model = (info.config or {}).get("title")
        message = str(exc) if isinstance(exc, PostFunctionError) else type(exc).__name__
        logger.warning("post function %s failed on %s.%s: %s", fn, model, info.field_name, message)
        _record(model, info.field_name, value, value, f"{fn}: {message}")
    except Exception:  # noqa: S110 - reporting must never break validation
        pass


def post_steps_of(field_info: FieldInfo) -> list[dict] | None:
    """The steps a field declares through :func:`post_validator`, or ``None``."""
    for item in field_info.metadata:
        func = getattr(item, "func", None)
        steps = getattr(func, "__scinr_post_steps__", None)
        if steps is not None:
            return steps
    return None


# --- Model functions (clear_if_empty) ---------------------------------------------------


def clear_if_empty_order(rules: Mapping[str, Sequence[str]]) -> list[str]:
    """
    The fields that have a rule, dependencies first (ties in alphabetical order).

    ``rules`` maps a field to the fields it depends on.

    Raises:
        PostCycleError: The rules depend on each other in a cycle.
    """
    pending = {name: {d for d in deps if d in rules and d != name} for name, deps in rules.items()}
    for name, deps in rules.items():
        if name in deps:
            raise PostCycleError(f"Field {name!r} depends on itself")
    ordered: list[str] = []
    while pending:
        ready = sorted(n for n, deps in pending.items() if not deps)
        if not ready:
            raise PostCycleError(
                "The clear_if_empty rules form a cycle between: " + ", ".join(sorted(pending))
            )
        ordered.extend(ready)
        for name in ready:
            del pending[name]
        for deps in pending.values():
            deps.difference_update(ready)
    return ordered


@dataclass(frozen=True)
class _ClearRule:
    field: str
    depends_on: tuple[str, ...]
    when: Literal["any", "all"]
    is_list: bool


_RULES_CACHE: WeakKeyDictionary[type, list[_ClearRule]] = WeakKeyDictionary()


def _is_list_annotation(annotation: Any) -> bool:
    if get_origin(annotation) is list:
        return True
    return any(get_origin(a) is list for a in get_args(annotation) if a is not type(None))


def _rules_for(cls: type[BaseModel]) -> list[_ClearRule]:
    cached = _RULES_CACHE.get(cls)
    if cached is not None:
        return cached
    rules: dict[str, _ClearRule] = {}
    for name, field_info in cls.model_fields.items():
        steps = post_steps_of(field_info) or []
        step = next((s for s in steps if s.get("fn") == "clear_if_empty"), None)
        if step is None:
            continue
        try:
            args = _ClearIfEmptyArgs.model_validate(step.get("args", {}))
        except ValidationError:
            logger.warning(
                "Ignoring clear_if_empty on %s.%s: invalid arguments", cls.__name__, name
            )
            continue
        unknown = [f for f in args.fields if f not in cls.model_fields]
        if unknown:
            logger.warning(
                "Ignoring clear_if_empty on %s.%s: unknown fields %s", cls.__name__, name, unknown
            )
            continue
        rules[name] = _ClearRule(
            name, tuple(args.fields), args.when, _is_list_annotation(field_info.annotation)
        )
    try:
        ordered = [
            rules[n] for n in clear_if_empty_order({n: r.depends_on for n, r in rules.items()})
        ]
    except PostCycleError as exc:
        logger.warning("Ignoring the clear_if_empty rules of %s: %s", cls.__name__, exc)
        ordered = []
    _RULES_CACHE[cls] = ordered
    return ordered


def _is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return isinstance(value, list | dict) and not value


def post_model_validator() -> Any:
    """
    The model validator that runs the ``clear_if_empty`` rules of a class.

    Set it in a class body as ``scinr_post_after = post_model_validator()`` (the name is
    :data:`POST_MODEL_VALIDATOR_NAME`; fields starting with ``scinr_`` are reserved). It writes
    with ``self.__dict__`` because ``setattr`` would run the model validators again under
    ``validate_assignment=True``.
    """

    def scinr_post_after(self: Any) -> Any:
        cls = type(self)
        title = cls.model_config.get("title") or cls.__name__
        for rule in _rules_for(cls):
            try:
                empties = [_is_empty(getattr(self, f, None)) for f in rule.depends_on]
                triggered = any(empties) if rule.when == "any" else all(empties)
                current = getattr(self, rule.field, None)
                if not triggered or _is_empty(current):
                    continue
                cleared: Any = [] if rule.is_list else None
                self.__dict__[rule.field] = cleared
                _record(title, rule.field, current, cleared, None)
            except Exception as exc:
                logger.warning(
                    "clear_if_empty failed on %s.%s: %s", title, rule.field, type(exc).__name__
                )
        return self

    scinr_post_after.__scinr_post_model__ = True  # type: ignore[attr-defined]
    return model_validator(mode="after")(scinr_post_after)
