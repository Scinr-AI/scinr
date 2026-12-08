"""
graph/_catalog_guard.py — The checks every write of a catalog node or edge goes through.

Engine-neutral (no SQL or Neo4j imports): both backends call it so a catalog write never
lands under a tenant by accident. A catalog node has a tenant (``'__global__'`` or an
organization) that the caller must name; it is never defaulted and never changed after
the node exists. Failures leave as :class:`~scinr.newton.exceptions.GraphConstraintError`.
"""

from __future__ import annotations

from scinr.newton.exceptions import GraphConstraintError
from scinr.newton.graph.identity import (
    GLOBAL_CATALOG_TENANT,
    require_catalog_tenant,
    require_catalog_value,
)

__all__ = [
    "catalog_edge_tenant",
    "checked_catalog_tenant",
    "checked_catalog_value",
    "checked_data_link",
]


def checked_catalog_tenant(tenant_id: str | None) -> str:
    """*tenant_id* as the tenant of a catalog node about to be written.

    Raises:
        GraphConstraintError: It is missing, empty or ``'__public__'``.
    """
    try:
        return require_catalog_tenant(tenant_id)
    except ValueError as exc:
        raise GraphConstraintError(str(exc)) from exc


def checked_catalog_value(label: str, value: str) -> str:
    """The name, label or path of a catalog node about to be written.

    Raises:
        GraphConstraintError: It starts with ``[`` (see :func:`require_catalog_value`).
    """
    try:
        return require_catalog_value(label, value)
    except ValueError as exc:
        raise GraphConstraintError(str(exc)) from exc


def catalog_edge_tenant(src_tenant_id: str | None, tgt_tenant_id: str | None) -> str:
    """The tenant of a relationship from a catalog node to another one.

    It is the tenant of the end that is not global. Two different tenants cannot be joined,
    and a global node cannot point at a tenant's (a global model must not depend on a
    model only one organization has).

    Raises:
        GraphConstraintError: A tenant is invalid, the ends belong to two tenants, or the
            origin is global and the target is not.
    """
    src = checked_catalog_tenant(src_tenant_id)
    tgt = checked_catalog_tenant(tgt_tenant_id)
    if src == tgt:
        return src
    if tgt == GLOBAL_CATALOG_TENANT:
        return src
    if src == GLOBAL_CATALOG_TENANT:
        raise GraphConstraintError(
            f"A global catalog node cannot point at a node of tenant {tgt!r}."
        )
    raise GraphConstraintError(
        f"A catalog relationship cannot join the tenants {src!r} and {tgt!r}."
    )


def checked_data_link(catalog_tenant_id: str | None, data_tenant_id: str) -> str:
    """The catalog tenant of a data node's link to a catalog node.

    Data points only at the global catalog or at the catalog of its own tenant (I6).

    Raises:
        GraphConstraintError: The catalog tenant is invalid, or is neither global nor the
            data's tenant.
    """
    tenant = checked_catalog_tenant(catalog_tenant_id)
    if tenant not in (GLOBAL_CATALOG_TENANT, data_tenant_id):
        raise GraphConstraintError(
            f"Data of tenant {data_tenant_id!r} cannot link to the catalog of tenant {tenant!r}."
        )
    return tenant
