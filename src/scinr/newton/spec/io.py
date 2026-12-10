"""Reading, writing and hashing of theme specification documents."""

import hashlib
import json
from typing import Any, Literal

import yaml
from pydantic import ValidationError

from scinr.newton.exceptions import SpecFormatError
from scinr.newton.spec.models import ThemeBundle, ThemeSpec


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


def _document_of(data: str | bytes | dict, fmt: Literal["auto", "yaml", "json"]) -> dict:
    if isinstance(data, bytes):
        try:
            data = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SpecFormatError(
                "The document is not valid UTF-8 text", [{"loc": [], "msg": str(exc)}]
            ) from exc
    document = data if isinstance(data, dict) else _parse_text(data, fmt)
    if not isinstance(document, dict):
        raise SpecFormatError(
            "The document must be a mapping", [{"loc": [], "msg": "The document must be a mapping"}]
        )
    return document


def load_theme_bundle(
    data: str | bytes | dict,
    *,
    format: Literal["auto", "yaml", "json"] = "auto",
    allow_single_theme: bool = False,
) -> ThemeBundle:
    """
    Read a theme bundle (several theme specifications) from a dict, or from JSON or YAML text.

    A document with a ``theme`` key and no ``themes`` is a single theme specification: with
    ``allow_single_theme=True`` it becomes a bundle of one theme.

    Raises:
        SpecFormatError: The text cannot be parsed, the document is not a mapping, it is a
            single theme and ``allow_single_theme`` is false, or it does not match the schema.
    """
    document = _document_of(data, format)
    if "theme" in document and "themes" not in document:
        if not allow_single_theme:
            message = "The document is a single theme specification; use load_theme_spec"
            raise SpecFormatError(message, [{"loc": [], "msg": message}])
        document = {"bundle_version": 1, "themes": [document]}
    try:
        return ThemeBundle.model_validate(document)
    except ValidationError as exc:
        errors = [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
        raise SpecFormatError("The document does not match the ThemeBundle schema", errors) from exc


def _bundle_plain(bundle: ThemeBundle) -> dict[str, Any]:
    plain: dict[str, Any] = {"bundle_version": bundle.bundle_version}
    if bundle.description is not None:
        plain["description"] = bundle.description
    plain["themes"] = [_plain(spec) for spec in bundle.themes]
    return plain


def dump_theme_bundle(bundle: ThemeBundle, *, format: Literal["yaml", "json"] = "yaml") -> str:
    """Write a bundle as YAML or JSON; each theme keeps only what its document declared."""
    plain = _bundle_plain(bundle)
    if format == "json":
        return json.dumps(plain, indent=2, ensure_ascii=False)
    return yaml.safe_dump(plain, sort_keys=False, allow_unicode=True)


def theme_bundle_json_schema() -> dict[str, Any]:
    """The JSON Schema of ``ThemeBundle`` (used by editors)."""
    return ThemeBundle.model_json_schema()
