"""
Builders of specification documents shared by the export and the Python translator.

Both build the plain ``dict`` form of a ``ThemeSpec`` through these functions, with the same
rule for which keys are written, so the same theme gives the same ``spec_hash`` whichever way
it was read.
"""

from typing import Any

SPEC_VERSION = 1
NO_DEFAULT: Any = object()


def field_document(
    *,
    type_: str | dict[str, Any],
    default: Any = NO_DEFAULT,
    description: str | None = None,
    graph: dict[str, Any] | None = None,
    post: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {"type": type_}
    if default is not NO_DEFAULT:
        doc["default"] = default
    if description is not None:
        doc["description"] = description
    if graph is not None:
        doc["graph"] = graph
    if post is not None:
        doc["post"] = post
    return doc


def model_document(
    *,
    base: str | None,
    extends: str | list[str] | None,
    doc: str | None,
    metadata: dict[str, Any],
    fields: dict[str, dict[str, Any]],
    post: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    document: dict[str, Any] = {}
    if extends is not None:
        document["extends"] = extends
        if isinstance(extends, list) and base is not None:
            document["base"] = base  # several parents and a profile
    else:
        document["base"] = base
    if doc is not None:
        document["doc"] = doc
    if metadata:
        document["metadata"] = metadata
    if fields:
        document["fields"] = fields
    if post:
        document["post"] = post
    return document


def enum_document(values: list[str], doc: str | None) -> list[str] | dict[str, Any]:
    """An enum: the list of its values, or ``{doc, values}`` when it has a description."""
    return values if doc is None else {"doc": doc, "values": values}


def theme_document(
    *,
    path: str,
    description: str,
    depends_on: list[str],
    enums: dict[str, list[str] | dict[str, Any]],
    models: dict[str, dict[str, Any]],
    selectable: list[str],
    role: str = "selectable",
) -> dict[str, Any]:
    theme: dict[str, Any] = {"path": path, "description": description, "depends_on": depends_on}
    if role == "support":
        theme["role"] = role  # written only for support themes: other documents keep their hash
    return {
        "spec_version": SPEC_VERSION,
        "theme": theme,
        "enums": enums,
        "models": models,
        "selectable": selectable,
    }


def is_json_value(value: Any) -> bool:
    """True when *value* is made only of JSON types (``None``, ``bool``, numbers, text, lists, text-keyed dicts)."""
    if value is None or isinstance(value, bool | int | str):
        return True
    if isinstance(value, float):
        return value == value and value not in (float("inf"), float("-inf"))
    if isinstance(value, list):
        return all(is_json_value(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and is_json_value(v) for k, v in value.items())
    return False
