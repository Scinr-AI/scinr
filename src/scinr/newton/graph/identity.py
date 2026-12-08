"""
graph/identity.py — Business-key identity of graph nodes, shared by every backend.

``node_identity(labels)`` names the primary label of a node and the properties that make it
unique; ``encode_key`` / ``decode_key`` turn those properties into the text ``key`` that
identifies a node in the navigation API (and in the ``_key`` column of the SQL tables).

This module has no engine dependency (no SQLAlchemy, no Neo4j driver): ``ingest.freeze`` and
``sql.keys`` re-export these names, and ``navigation._map`` imports them from here so a
Neo4j-only install does not need the ``sql`` package.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from scinr.newton.exceptions import FreezeError
from scinr.newton.utils.tenancy import GLOBAL_CATALOG_TENANT, PUBLIC_TENANT

__all__ = [
    "CATALOG_KEY_FIELDS",
    "GLOBAL_CATALOG_TENANT",
    "PRIMARY_LABELS",
    "UID_LABELS",
    "decode_key",
    "encode_key",
    "node_identity",
    "require_catalog_tenant",
    "require_catalog_value",
]

_DOCUMENT_KEY_FIELDS = ("tenant_id", "path", "version")

# Catalog nodes (global, ``tenant_id = '__global__'``, or of one tenant): never exported as
# nodes nor deleted, only referenced as relationship targets by their own key. The tenant
# comes first in every identity.
CATALOG_KEY_FIELDS: dict[str, tuple[str, ...]] = {
    "CatalogModel": ("tenant_id", "name"),
    "ModelField": ("tenant_id", "name", "model"),
    "EntityLabel": ("tenant_id", "label"),
    "Theme": ("tenant_id", "path"),
}

# The catalog labels whose second key field is a free-form text a key can be built from.
_CATALOG_VALUE_FIELD = {"CatalogModel": "name", "EntityLabel": "label", "Theme": "path"}

# Per-document and merged node labels keyed by ``uid``.
UID_LABELS = (
    "InfoUnit",
    "ModelDecision",
    "ProposedModel",
    "ProposedField",
    "ComplementaryMatch",
    "SupplementaryField",
    "ExtractionResult",
    "ModelInstance",
    "Entity",
    "LabeledEntity",
)

#: Every primary label, in the order ``node_identity`` tries them.
PRIMARY_LABELS: tuple[str, ...] = ("Document", "StructureNode", *CATALOG_KEY_FIELDS, *UID_LABELS)


def node_identity(labels: Sequence[str]) -> tuple[str, tuple[str, ...]]:
    """Return ``(primary label, business-key fields)`` for a node's labels.

    The primary label is the one whose constraint/index backs the key
    (``StructureNode`` for the multi-label structure nodes). Raises
    :class:`FreezeError` for a node type the snapshot does not know how to
    rebuild.
    """
    if "Document" in labels:
        return "Document", _DOCUMENT_KEY_FIELDS
    if "StructureNode" in labels:
        return "StructureNode", ("id",)
    for label, fields in CATALOG_KEY_FIELDS.items():
        if label in labels:
            return label, fields
    for label in UID_LABELS:
        if label in labels:
            return label, ("uid",)
    raise FreezeError(f"Node with labels {list(labels)!r} has no known business key.")


def encode_key(primary_label: str, props: Mapping[str, Any]) -> str:
    """The ``_key`` of a node.

    Single-field keys (``uid``, ``id``) are the value itself; composite keys (``Document``
    and every catalog label) are a compact JSON array in the field order of
    :func:`node_identity`. A catalog key always starts with the tenant:
    ``["__global__","Product"]``, ``["acme","dose","Product"]``. A catalog node with no
    ``tenant_id`` (an old node, row or snapshot) is read as global.

    Raises:
        KeyError: If *props* lacks a key field (a caller error).
        FreezeError: If *primary_label* is not a known node label.
    """
    _, fields = node_identity([primary_label])
    if primary_label in CATALOG_KEY_FIELDS:
        tenant = props.get("tenant_id")
        values = [GLOBAL_CATALOG_TENANT if tenant is None else tenant]
        values.extend(props[f] for f in fields[1:])
    else:
        values = [props[f] for f in fields]
        if len(values) == 1:
            return str(values[0])
    return json.dumps(values, ensure_ascii=False, separators=(",", ":"))


def decode_key(primary_label: str, key: str) -> dict[str, Any]:
    """The key properties of a node, from its ``_key`` (inverse of :func:`encode_key`).

    Single-field keys come back as text, composite keys with the JSON types they had. A
    catalog key in the old format (no tenant: ``Product``, ``["dose","Product"]``) is read
    as global: ``tenant_id`` is always in the result for a catalog label.

    Raises:
        ValueError: If *key* is not a well-formed key of that label.
    """
    _, fields = node_identity([primary_label])
    if primary_label in CATALOG_KEY_FIELDS:
        return _decode_catalog_key(primary_label, fields, key)
    if len(fields) == 1:
        return {fields[0]: key}
    values = json.loads(key)
    if not isinstance(values, list) or len(values) != len(fields):
        raise ValueError(f"Malformed {primary_label} key: {key!r}")
    return dict(zip(fields, values, strict=True))


def _decode_catalog_key(label: str, fields: tuple[str, ...], key: str) -> dict[str, Any]:
    """The new format wins over the old one: every key written by scinr 0.7 decodes."""
    wanted = len(fields)
    if key.startswith("["):
        values = json.loads(key)
        if isinstance(values, list):
            if len(values) == wanted and isinstance(values[0], str) and values[0]:
                return dict(zip(fields, values, strict=True))
            if label == "ModelField" and len(values) == wanted - 1:
                return {
                    "tenant_id": GLOBAL_CATALOG_TENANT,
                    **dict(zip(fields[1:], values, strict=True)),
                }
    elif wanted == 2:
        return {"tenant_id": GLOBAL_CATALOG_TENANT, fields[1]: key}
    raise ValueError(f"Malformed {label} key: {key!r}")


def require_catalog_tenant(tenant_id: str | None) -> str:
    """The tenant of a catalog node about to be written: ``'__global__'`` or a tenant.

    Every write of the catalog goes through here, so a missing tenant is an error and never
    a silent global write.

    Raises:
        ValueError: If *tenant_id* is not a non-empty text, or is ``'__public__'`` (that is
            the tenant of public data, not of a catalog).
    """
    if not isinstance(tenant_id, str) or not tenant_id:
        raise ValueError(
            f"A catalog node needs a tenant_id (text or {GLOBAL_CATALOG_TENANT!r}), got {tenant_id!r}."
        )
    if tenant_id == PUBLIC_TENANT:
        raise ValueError(f"{PUBLIC_TENANT!r} is the tenant of public data, not of a catalog node.")
    return tenant_id


def require_catalog_value(label: str, value: str) -> str:
    """The name, label or path of a catalog node about to be written.

    The text of a ``CatalogModel`` name, ``EntityLabel`` label or ``Theme`` path cannot start
    with ``[``: that keeps the old key format (the bare value) apart from the new one (a JSON
    array).

    Raises:
        ValueError: If *value* starts with ``[`` for one of those three labels.
    """
    if label in _CATALOG_VALUE_FIELD and isinstance(value, str) and value.startswith("["):
        raise ValueError(
            f"The {_CATALOG_VALUE_FIELD[label]} of a {label} cannot start with '[': {value!r}."
        )
    return value
