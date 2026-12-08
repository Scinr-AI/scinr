"""Reading, writing and hashing of theme specification documents."""

import hashlib
import json
from typing import Any, Literal

import yaml
from pydantic import ValidationError

from scinr.newton.exceptions import SpecFormatError
from scinr.newton.spec.models import ThemeSpec


def _parse_text(text: str, fmt: Literal["auto", "yaml", "json"]) -> Any:
    if fmt in ("auto", "json"):
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            if fmt == "json":
                raise SpecFormatError(
                    f"Invalid JSON: {exc.msg}", [{"loc": [], "msg": exc.msg}]
                ) from exc
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SpecFormatError("Invalid YAML document", [{"loc": [], "msg": str(exc)}]) from exc


def load_theme_spec(
    data: str | bytes | dict, *, format: Literal["auto", "yaml", "json"] = "auto"
) -> ThemeSpec:
    """
    Read a theme specification from a dict, or from JSON or YAML text.

    With ``format="auto"`` text is tried as JSON first, then as YAML.

    Raises:
        SpecFormatError: The text cannot be parsed, the document is not a mapping, or it
            does not match the ``ThemeSpec`` schema (``errors`` lists ``loc`` and ``msg``).
    """
    if isinstance(data, bytes):
        try:
            data = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SpecFormatError(
                "The document is not valid UTF-8 text", [{"loc": [], "msg": str(exc)}]
            ) from exc
    document = data if isinstance(data, dict) else _parse_text(data, format)
    if not isinstance(document, dict):
        raise SpecFormatError(
            "The document must be a mapping", [{"loc": [], "msg": "The document must be a mapping"}]
        )
    try:
        return ThemeSpec.model_validate(document)
    except ValidationError as exc:
        errors = [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
        raise SpecFormatError("The document does not match the ThemeSpec schema", errors) from exc


def _plain(spec: ThemeSpec) -> dict[str, Any]:
    return spec.model_dump(mode="json", exclude_unset=True)


def dump_theme_spec(spec: ThemeSpec, *, format: Literal["yaml", "json"] = "yaml") -> str:
    """Write a specification as YAML or JSON, keeping only what the document declared."""
    plain = _plain(spec)
    if format == "json":
        return json.dumps(plain, indent=2, ensure_ascii=False)
    return yaml.safe_dump(plain, sort_keys=False, allow_unicode=True)


def spec_hash(spec: ThemeSpec) -> str:
    """SHA-256 (hex) of the canonical JSON of the specification: stable across key order."""
    canonical = json.dumps(_plain(spec), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def theme_spec_json_schema() -> dict[str, Any]:
    """The JSON Schema of ``ThemeSpec`` (used by editors)."""
    return ThemeSpec.model_json_schema()
