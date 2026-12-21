"""
navigation/base.py — ``GraphNavigator``, the engine-agnostic navigation interface.

A :class:`GraphNavigator` is a **read-only**, fully ``async`` view over the
knowledge graph produced by ``scinr.newton``. Concrete backends translate each
call to their native query language; the only backend today is
``navigation.neo4j.Neo4jGraphNavigator``.

Nothing on this interface mutates the graph. The single non-portable seam is
:meth:`GraphNavigator.execute_raw` (and its one-row sibling): an optional escape
hatch whose query string is written in the backend's own dialect.
:meth:`GraphNavigator.execute_cypher` is its portable sibling: read-only Cypher on
every backend (translated to SQL on the SQL ones) with typed results.

Conventions
-----------
* Every method is ``async``.
* Return types come from ``navigation.models`` and are engine-neutral.
* A *single-get* method returns ``SomeRef | None`` **only** when its arguments
  form a full unique key. Any looser selector returns a list.
* Every method that walks a variable-length path takes ``depth: int | None``.
  ``depth=None`` = "no explicit limit" → the backend applies
  :data:`DEFAULT_MAX_DEPTH` as a runaway-traversal guard (not a hard ceiling).
  ``depth=1`` = direct only. An explicit ``n`` is used verbatim.
* Filter values passed via ``where=`` / key selectors are used **verbatim** —
  the caller is responsible for any normalisation (instance-key values, for
  instance, are stored lower-cased and accent-stripped by ingestion).
* List methods take ``limit: int | None = None`` and ``skip: int = 0`` and order
  deterministically. Dynamic filters are only applied when supplied.

Scope: tenant, user, job
------------------------
Every method except ``list_relationship_types``, ``list_node_labels`` and
``execute_raw`` takes four keyword-only filters::

    tenant_id: str | None = None                            # None = all tenants
    include_public: bool = False                            # add public documents
    created_by_user_id: str | Sequence[str] | None = None   # IN
    job_id: str | Sequence[str] | None = None               # IN

``tenant_id=None`` means **no tenant filter** (every tenant, public and legacy
data included); ``"__public__"`` means only public documents; ``"acme"`` only
that tenant, or ``acme`` plus public with ``include_public=True``. The user /
job filters take one value or several (any-of), combine by AND with the tenant,
and an empty list is an error. The stored tenant is exposed as is — a public
document reports ``tenant_id == "__public__"``. See :mod:`navigation.scope`.

Because the default is "all", an API layer that forgets to pass the tenant
exposes everything: prefer :meth:`GraphNavigator.scoped`, which fixes the scope
once and rejects calls that try to widen it.

The catalogue methods (``list_catalog_models``, ``get_catalog_graph``, ``list_themes`` and
the ones that report the catalogue next to the data) only use ``tenant_id``: ``None`` reads
every catalog, ``"__public__"`` only the global one and ``"acme"`` the global one plus the
catalog of ``acme``, where a model of ``acme`` hides the global one with the same name. Each
ref carries its ``tenant_id`` (``"__global__"`` for the shared catalog) and ``active``.

How the filters apply depends on the method:

* Methods that return a **list** return every match in scope (a path that
  exists in two tenants yields both documents, each ref carrying its tenant).
* Methods that return **one document or tree** (``get_one_document``,
  ``get_latest_version``, ``get_document_tree``, ``get_document_parent``,
  ``get_document_ancestors``, ``get_document_stats``,
  ``get_document_model_profile``, ``get_annotation_coverage``) raise
  ``NavigationError`` when the path exists in several tenants of the scope;
  with ``include_public=True`` a tenant's document shadows the public one.
* By-id lookups (``get_structure_node``, ``get_model_instance``, …) only resolve
  inside the scope: another tenant's id behaves as if it did not exist.
* In nested results (trees, spines) the user/job filters apply to the anchor
  only, so no node is orphaned; flat lists filter every element.
* A ``DocumentRef`` passed as a selector carries its own tenant; an explicit,
  different *tenant_id* raises ``NavigationError``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeAlias

from scinr.newton.exceptions import UnsupportedOperationError
from scinr.newton.navigation.models import (
    AnnotationCoverage,
    CatalogGraph,
    CatalogModelRef,
    CatalogPresence,
    DocumentModelProfile,
    DocumentRef,
    DocumentStats,
    DocumentTree,
    EntityLabelStat,
    EntityRelation,
    ExtractionLink,
    ExtractionResultRef,
    ExtractionResultWithNode,
    GraphNode,
    GraphSummary,
    InfoUnitRef,
    LabeledEntityRef,
    MemoryFingerprint,
    ModelClassStat,
    ModelClassSummary,
    ModelDecisionRef,
    ModelDecisionWithNode,
    ModelInstanceLink,
    ModelInstanceMatch,
    ModelInstanceRef,
    ModelInstanceRelation,
    ModelInstanceTree,
    ModelLinkSummary,
    NodeDescription,
    NodeExpansion,
    NodeMatch,
    NodePath,
    NodeSelector,
    OriginalFile,
    PageImageFile,
    PageImageRef,
    PageText,
    PathResult,
    ProposedModelRef,
    RelationshipCount,
    RelTypeStat,
    RoleStat,
    ScoredInfoUnit,
    SourceSummary,
    StructureNodeRef,
    StructureNodesSourcePages,
    StructureTree,
    Subgraph,
    ThemeRef,
    Triple,
)

if TYPE_CHECKING:
    from scinr.newton.cypher.values import CypherResult

#: Fallback depth applied only when ``depth=None``. Not a hard ceiling — pass an
#: explicit ``depth`` to traverse deeper.
DEFAULT_MAX_DEPTH: int = 10

#: Fallback depth for ``:ExtractionResult``→``HAS_*``→``:ModelInstance``
#: containment walks (nested models can nest a few levels deep).
INSTANCE_CONTAINMENT_DEPTH: int = 12

_Where: TypeAlias = Mapping[str, Any] | None
_Selector: TypeAlias = "str | DocumentRef"


class GraphNavigator(ABC):
    """Engine-agnostic, read-only navigation over the ``scinr.newton`` graph.

    Obtain an instance with
    :func:`scinr.newton.navigation.get_graph_navigator` or the
    :func:`scinr.newton.navigation.graph_navigator` async context manager rather
    than constructing a backend directly.
    """

    #: Native query language of this backend: ``"cypher"``, ``"gremlin"``, … or
    #: ``"none"`` when the backend exposes no raw-query path.
    dialect: ClassVar[str] = "none"

    # -- lifecycle ---------------------------------------------------------

    @abstractmethod
    async def connect(self) -> None:
        """Acquire the backend connection and verify it is reachable.

        Raises:
            GraphConnectionError: If the engine cannot be reached (a ``GraphError``,
                not a ``NavigationError``).
        """

    @abstractmethod
    async def close(self) -> None:
        """Release any resources this navigator owns.

        Never closes a connection handed in from outside (e.g. a shared driver).
        """

    @abstractmethod
    async def ping(self) -> bool:
        """Return ``True`` if the backend answers a trivial read.

        Raises:
            GraphConnectionError: If the engine cannot be reached (a ``GraphError``,
                not a ``NavigationError``).
        """

    async def __aenter__(self) -> GraphNavigator:
        await self.connect()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    def scoped(
        self,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> Any:
        """Return a view of this navigator with the scope fixed once.

        Every scope-aware method of the returned object gets the given filters
        filled in; a call that passes a *different* ``tenant_id``, asks for
        ``include_public`` when the view does not, or names user / job values
        outside the view's raises ``NavigationError`` (it can narrow, never
        widen). ``execute_raw`` and ``execute_cypher`` are refused. Lifecycle (``connect`` / ``close``)
        is shared with this navigator.

        Recommended for any multi-user API layer: the unscoped default is
        "all tenants", so forgetting a filter would expose everything.
        """
        from scinr.newton.navigation.scoped import ScopedNavigator

        return ScopedNavigator(
            self,
            tenant_id=tenant_id,
            include_public=include_public,
            created_by_user_id=created_by_user_id,
            job_id=job_id,
        )

    # -- raw escape hatch (optional capability) ---------------------------

    async def execute_raw(
        self,
        query: str,
        params: Mapping[str, Any] | None = None,
        *,
        dialect: str | None = None,
        timeout_seconds: float | None = None,
        max_rows: int | None = None,
    ) -> list[dict[str, Any]]:
        """Run a raw, engine-native **read** query and return raw records.

        NON-PORTABLE: *query* is written in :attr:`dialect` (SQL on the SQL
        backends, Cypher on Neo4j). Prefer a typed method, or
        :meth:`execute_cypher` for portable Cypher; reach for this only for
        one-off queries the typed API cannot express.

        Args:
            query: An engine-native read query.
            params: Query parameters (values are always sent parameterised).
            dialect: If given and it does not equal :attr:`dialect`, the call
                fails immediately.
            timeout_seconds: Abort the query after this many seconds
                (:class:`~scinr.newton.exceptions.QueryTimeoutError`). Postgres:
                ``statement_timeout`` of the read-only transaction; Neo4j: the
                transaction timeout; SQLite: a progress handler stops the statement at
                the deadline (and the ``REGEXP`` operator checks it too). ``None`` = no
                limit.
            max_rows: Row cap. The result has **at most** ``max_rows + 1`` rows, so
                a caller knows the result was truncated when it receives more than
                ``max_rows``. ``None`` = no cap.

        Returns:
            A list of plain dict records (never ``*Ref`` models).

        Raises:
            UnsupportedOperationError: If this backend has no raw-query path.
            QueryTimeoutError: If the query exceeded *timeout_seconds*.
            NavigationError: If *query* contains a write clause, *dialect* does not
                match, an argument is invalid or the engine rejects the query; in the
                last case :attr:`~scinr.newton.exceptions.NavigationError.code` holds
                the engine's error code (Postgres ``SQLSTATE``, Neo4j ``code``).
        """
        raise UnsupportedOperationError(
            f"{type(self).__name__} (dialect={self.dialect!r}) has no execute_raw"
        )

    async def execute_cypher(
        self,
        query: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout_seconds: float | None = None,
        max_rows: int | None = None,
    ) -> CypherResult:
        """Run a read-only **Cypher** query on any backend and return typed values.

        On Neo4j the query runs as written. On the SQL backends it is translated to
        SQL (``scinr.newton.cypher``), run in a read-only transaction and its
        nodes, relationships and paths are rebuilt from the database in the same
        transaction. Either way the result has the same shape: nodes, relationships
        and paths come back as :class:`~scinr.newton.cypher.values.CypherNode`,
        :class:`~scinr.newton.cypher.values.CypherRelationship` and
        :class:`~scinr.newton.cypher.values.CypherPath`; ``result.data()`` converts
        them like ``neo4j.Record.data()``.

        Args:
            query: A read-only Cypher query (an optional ``"CYPHER 25 "`` prefix is
                accepted by the SQL backends).
            params: Query parameters (always bound, never interpolated).
            timeout_seconds: As in :meth:`execute_raw`. On the SQL backends it is one
                deadline for the whole call (a ``SHORTEST`` search runs several
                statements); on SQLite it also interrupts the statement. ``None``: on
                the SQL backends, the configured default
                (``cypher_default_timeout_seconds`` / ``CYPHER_DEFAULT_TIMEOUT_SECONDS``,
                60 s; ``0`` disables it); on Neo4j, no client deadline (the server's
                ``db.transaction.timeout`` applies).
            max_rows: As in :meth:`execute_raw`: at most ``max_rows + 1`` rows.

        Returns:
            A :class:`~scinr.newton.cypher.values.CypherResult`. Its ``missing``
            lists the entities that disappeared between the query and the rebuild
            (SQL only; their values are ``None``).

        Raises:
            UnsupportedOperationError: If this backend cannot run Cypher.
            CypherSyntaxError: The query does not parse (SQL backends).
            CypherUnsupportedError: The SQL translator rejects the query, with the
                ``reason`` (``"write"``, ``"unsupported"``, ``"phase_b"``,
                ``"limits"``) and a hint to rewrite it (SQL backends).
            QueryTimeoutError: If the query exceeded *timeout_seconds* (or the default
                deadline).
            NavigationError: Invalid arguments, a write clause, or an engine error.
        """
        raise UnsupportedOperationError(
            f"{type(self).__name__} (dialect={self.dialect!r}) has no execute_cypher"
        )

    async def execute_raw_one(
        self,
        query: str,
        params: Mapping[str, Any] | None = None,
        *,
        dialect: str | None = None,
        timeout_seconds: float | None = None,
        max_rows: int | None = None,
    ) -> dict[str, Any] | None:
        """Like :meth:`execute_raw` (same arguments) but return the first record or ``None``."""
        rows = await self.execute_raw(
            query,
            params,
            dialect=dialect,
            timeout_seconds=timeout_seconds,
            max_rows=max_rows,
        )
        return rows[0] if rows else None

    # ===================================================================
    # A. Documents & folder hierarchy
    # ===================================================================

    @abstractmethod
    async def list_root_documents(
        self,
        *,
        latest_only: bool = True,
        only_folders: bool = False,
        only_leaves: bool = False,
        frozen: bool | None = None,
        limit: int | None = None,
        skip: int = 0,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[DocumentRef]:
        """List "parent" documents — those with no incoming ``IS_COMPOSED_OF``.

        Args:
            latest_only: Keep only ``latest=true`` documents (default).
            only_folders: Restrict to folder-parents (``is_folder = true``).
            only_leaves: Restrict to leaf documents (``is_folder = false``).
                Mutually exclusive with *only_folders*.
            frozen: ``True`` keeps only frozen documents, ``False`` only the
                rest (documents never frozen included); ``None`` (default)
                does not filter. A frozen document inside a folder is not a
                root: use :meth:`get_documents` to find it.
        """

    @abstractmethod
    async def count_root_documents(
        self,
        *,
        latest_only: bool = True,
        only_folders: bool = False,
        only_leaves: bool = False,
        frozen: bool | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> int:
        """Count the documents :meth:`list_root_documents` would return."""

    @abstractmethod
    async def get_one_document(
        self,
        path: str,
        version: int,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> DocumentRef | None:
        """Return the document with exactly this ``(path, version)`` composite key.

        Both arguments are mandatory — this is the unique key. No "latest"
        resolution happens here.

        Returns:
            The document, or ``None`` if that exact pair does not exist.
        """

    @abstractmethod
    async def get_documents(
        self,
        *,
        path: str | None = None,
        name_contains: str | None = None,
        version: int | None = None,
        latest_only: bool = True,
        is_folder: bool | None = None,
        frozen: bool | None = None,
        path_prefix: str | None = None,
        where: _Where = None,
        limit: int | None = None,
        skip: int = 0,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[DocumentRef]:
        """Find documents by any combination of filters. **Always** a list.

        Only the filters you pass are applied. Anything looser than the full
        ``(path, version)`` key can match more than one node.

        Args:
            frozen: ``True`` keeps only frozen documents, ``False`` only the
                rest (documents never frozen included); ``None`` (default)
                does not filter.
            where: Property filters on the ``:Document`` node, as
                ``{property_name: value | Op}``. A bare value means equality; the
                operator objects (``Eq``, ``In``, ``Gte``, ``Contains``,
                ``IsNotNull``, …) cover the rest. Values are matched verbatim and
                always parameterised, and are ANDed with the other arguments and
                with ``latest_only``.

        Examples:
            A bare value is an equality test::

                await nav.get_documents(where={"tenant_id": "acme"})

            Operator objects for anything else::

                from scinr.newton.navigation import In, IsNotNull, StartsWith

                await nav.get_documents(where={
                    "job_id": In(["job-1", "job-2"]),
                    "created_by_user_id": IsNotNull(),
                    "raw_file_id": StartsWith("s3://bucket/"),
                })

        See Also:
            :mod:`scinr.newton.navigation.filters` — the full operator set and
            the ``where=`` contract (property-name rules, verbatim values).
        """

    @abstractmethod
    async def document_exists(
        self,
        path: str,
        *,
        version: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> bool:
        """Return whether a document exists at *path* (any version, or a specific one)."""

    @abstractmethod
    async def get_child_documents(
        self,
        path: str,
        *,
        depth: int | None = 1,
        version: int | None = None,
        is_folder: bool | None = None,
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[DocumentRef]:
        """Walk ``IS_COMPOSED_OF`` downward from *path* — **child documents only**.

        Flat, deduplicated. ``depth=1`` returns the immediate children.
        """

    @abstractmethod
    async def get_document_tree(
        self,
        path: str,
        *,
        depth: int | None = None,
        version: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> DocumentTree | None:
        """Return the nested ``IS_COMPOSED_OF`` subtree rooted at *path*."""

    @abstractmethod
    async def get_document_parent(
        self,
        path: str,
        *,
        version: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> DocumentRef | None:
        """Return the immediate folder-parent of *path*, or ``None`` for a root."""

    @abstractmethod
    async def get_document_ancestors(
        self,
        path: str,
        *,
        version: int | None = None,
        depth: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> DocumentTree | None:
        """Return the ancestor lineage of *path* as a single-spine tree.

        The result is the root folder-parent, its ``children`` a chain leading
        down to (but not including) *path*. Flatten it for a plain list; keep it
        to render the hierarchy. ``None`` when *path* is itself a root.
        """

    @abstractmethod
    async def get_document_leaves(
        self,
        path: str,
        *,
        version: int | None = None,
        depth: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[DocumentRef]:
        """Return descendants of *path* with no outgoing ``IS_COMPOSED_OF``."""

    @abstractmethod
    async def list_document_versions(
        self,
        path: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[DocumentRef]:
        """Return every version at *path*, ascending by ``version``."""

    @abstractmethod
    async def get_latest_version(
        self,
        path: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> DocumentRef | None:
        """Return the ``latest=true`` document at *path*, or ``None``."""

    @abstractmethod
    async def get_version_chain(
        self,
        path: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[DocumentRef]:
        """Return the versions at *path* ordered by the ``HAS_NEWER_VERSION`` chain."""

    @abstractmethod
    async def get_document_stats(
        self,
        path: str,
        *,
        version: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> DocumentStats | None:
        """Return aggregate counts (nodes by role, instances by class, …) for a document."""

    # ===================================================================
    # B. StructureNodes & the document tree
    # ===================================================================

    @abstractmethod
    async def get_structure_nodes(
        self,
        document: _Selector,
        *,
        version: int | None = None,
        roles: Sequence[str] | None = None,
        title_contains: str | None = None,
        theme: str | None = None,
        where: _Where = None,
        depth: int | None = None,
        limit: int | None = None,
        skip: int = 0,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[StructureNodeRef]:
        """Return structure nodes of *document*, flat, ordered by appearance.

        ``depth`` bounds how deep into the ``HAS_CHILD`` tree to descend
        (``None`` = whole tree). ``title_contains`` is a convenience substring
        filter on ``title``; ``where=`` covers the rest — a
        ``{property_name: value | Op}`` mapping on the node, e.g.
        ``where={"appearance_order": Gte(3)}`` (see
        :mod:`scinr.newton.navigation.filters`).
        """

    @abstractmethod
    async def count_structure_nodes(
        self,
        document: _Selector,
        *,
        version: int | None = None,
        roles: Sequence[str] | None = None,
        depth: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> int:
        """Count the structure nodes :meth:`get_structure_nodes` would return."""

    @abstractmethod
    async def get_root_structure_nodes(
        self,
        document: _Selector,
        *,
        version: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[StructureNodeRef]:
        """Return only the ``HAS_STRUCTURE`` (top-level) nodes of *document*."""

    @abstractmethod
    async def get_structure_node(
        self,
        node_id: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> StructureNodeRef | None:
        """Return the structure node with this composite ``id``, or ``None``."""

    @abstractmethod
    async def get_structure_nodes_by_ids(
        self,
        node_ids: Sequence[str],
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[StructureNodeRef]:
        """Return the structure nodes with these composite ``id`` s, in one lookup.

        Only the nodes found in the scope are returned, without duplicates and
        in request order (an empty list does not query). Use
        ``StructureNodeRef.source_page_ids`` for a node's page ids without
        reading storage.
        """

    @abstractmethod
    async def get_child_nodes(
        self,
        node_id: str,
        *,
        depth: int | None = 1,
        roles: Sequence[str] | None = None,
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[StructureNodeRef]:
        """Walk ``HAS_CHILD`` downward from *node_id*. Flat list."""

    @abstractmethod
    async def get_structure_subtree(
        self,
        node_id: str,
        *,
        depth: int | None = None,
        include_info_units: bool = False,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> StructureTree | None:
        """Return the nested ``HAS_CHILD`` subtree rooted at *node_id*."""

    @abstractmethod
    async def get_parent_node(
        self,
        node_id: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> StructureNodeRef | None:
        """Return the ``HAS_CHILD`` parent of *node_id*, or ``None`` for a root node."""

    @abstractmethod
    async def get_node_ancestors(
        self,
        node_id: str,
        *,
        depth: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[StructureNodeRef]:
        """Return the ancestors of *node_id*, ordered root → immediate parent."""

    @abstractmethod
    async def get_node_path(
        self,
        node_id: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> NodePath | None:
        """Return the document plus the node chain from its root down to *node_id*."""

    @abstractmethod
    async def get_document_of_node(
        self,
        node_id: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> DocumentRef | None:
        """Return the document that owns *node_id* (by traversal, not id-parsing)."""

    @abstractmethod
    async def get_sibling_nodes(
        self,
        node_id: str,
        *,
        include_self: bool = False,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[StructureNodeRef]:
        """Return the nodes sharing a parent with *node_id*."""

    @abstractmethod
    async def find_structure_nodes(
        self,
        *,
        title_contains: str | None = None,
        node_id: str | None = None,
        role: str | None = None,
        theme: str | None = None,
        document: _Selector | None = None,
        where: _Where = None,
        limit: int | None = None,
        skip: int = 0,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[StructureNodeRef]:
        """Search structure nodes across all documents.

        ``where=`` takes ``{property_name: value | Op}`` filters on the node —
        e.g. ``where={"role": In(["section", "subsection"])}``. See
        :mod:`scinr.newton.navigation.filters`.
        """

    @abstractmethod
    async def get_nodes_by_theme(
        self,
        theme: str,
        *,
        document: _Selector | None = None,
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[StructureNodeRef]:
        """Return structure nodes carrying ``theme``."""

    @abstractmethod
    async def describe_node(
        self,
        node_id: str,
        *,
        include_source_text: bool = False,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> NodeDescription | None:
        """Return an aggregate view of *node_id*: info units, decision, extraction, …."""

    # ===================================================================
    # C. InfoUnits
    # ===================================================================

    @abstractmethod
    async def get_info_units(
        self,
        node_id: str,
        *,
        order_by: str = "order",
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[InfoUnitRef]:
        """Return the info units of one structure node."""

    @abstractmethod
    async def count_info_units(
        self,
        document: _Selector,
        *,
        version: int | None = None,
        depth: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> int:
        """Count the info units of *document*."""

    @abstractmethod
    async def search_info_units(
        self,
        text: str,
        *,
        field: Literal["title", "description", "both"] = "both",
        document: _Selector | None = None,
        limit: int = 25,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ScoredInfoUnit]:
        """Relevance-search info units by ``title`` / ``description``."""

    @abstractmethod
    async def get_info_unit(
        self,
        uid: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> InfoUnitRef | None:
        """Return the info unit with this ``uid``, or ``None``."""

    @abstractmethod
    async def get_node_for_info_unit(
        self,
        uid: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> StructureNodeRef | None:
        """Return the structure node that owns info unit *uid*."""

    # ===================================================================
    # D. Annotation (ModelDecision)
    # ===================================================================

    @abstractmethod
    async def get_model_decision(
        self,
        node_id: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> ModelDecisionRef | None:
        """Return the model decision for *node_id*, or ``None`` if unannotated."""

    @abstractmethod
    async def get_document_model_decisions(
        self,
        document: _Selector,
        *,
        version: int | None = None,
        matched_only: bool | None = None,
        depth: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ModelDecisionWithNode]:
        """Return the model decisions of *document*, each carrying its node."""

    @abstractmethod
    async def get_document_model_profile(
        self,
        document: _Selector,
        *,
        version: int | None = None,
        depth: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> DocumentModelProfile | None:
        """Return how *document* was semantically catalogued — a roll-up of the
        ``matched`` and ``complementary`` model classes across all its
        decisions, with per-class counts, **without** the individual decisions.
        """

    @abstractmethod
    async def get_nodes_by_annotated_model(
        self,
        model_class: str,
        *,
        document: _Selector | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[StructureNodeRef]:
        """Return structure nodes whose decision matched ``model_class``."""

    @abstractmethod
    async def get_unannotated_nodes(
        self,
        document: _Selector,
        *,
        version: int | None = None,
        depth: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[StructureNodeRef]:
        """Return structure nodes of *document* with no ``HAS_MODEL_DECISION``."""

    @abstractmethod
    async def get_proposed_models(
        self,
        *,
        document: _Selector | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ProposedModelRef]:
        """Return proposed (new) models with their fields and source node."""

    @abstractmethod
    async def get_annotation_coverage(
        self,
        document: _Selector,
        *,
        version: int | None = None,
        depth: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> AnnotationCoverage | None:
        """Return annotated / unannotated / matched / proposed counts and ratio."""

    # ===================================================================
    # E. Extraction & model instances
    # ===================================================================

    @abstractmethod
    async def get_extraction_result(
        self,
        node_id: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> ExtractionResultRef | None:
        """Return the extraction result for *node_id*, or ``None``."""

    @abstractmethod
    async def get_document_extraction_results(
        self,
        document: _Selector,
        *,
        version: int | None = None,
        model_class: str | None = None,
        depth: int | None = None,
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ExtractionResultWithNode]:
        """Return the extraction results of *document*, each carrying its node."""

    @abstractmethod
    async def get_node_model_instances(
        self,
        node_id: str,
        *,
        model_class: str | None = None,
        where: _Where = None,
        depth: int | None = None,
        direct_only: bool = False,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ModelInstanceRef]:
        """Return the ``:ModelInstance`` nodes extracted at *node_id*.

        Reached via ``HAS_EXTRACTION`` then ``HAS_*`` containment edges — this is
        the "belongs to this node" set, not arbitrary cross-references.

        ``where=`` filters the instances by property
        (``{property_name: value | Op}``, values matched verbatim); see
        :mod:`scinr.newton.navigation.filters`.

        The scope filters act on the instance's own denormalized provenance
        (``tenant_id`` scalar; user / job match its accumulated
        ``created_by_user_ids`` / ``job_ids`` arrays) — no traversal back up to
        ``:Document`` is performed, so this stays cheap regardless of corpus
        size. See ``entity_extraction/graph_mapper.py`` for how these are
        written at ingestion time.
        """

    @abstractmethod
    async def get_document_model_instances(
        self,
        document: _Selector,
        *,
        version: int | None = None,
        model_class: str | None = None,
        where: _Where = None,
        depth: int | None = None,
        limit: int | None = None,
        skip: int = 0,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ModelInstanceRef]:
        """Return every ``:ModelInstance`` extracted anywhere in *document* (deduped).

        ``where=`` filters the instances by property
        (``{property_name: value | Op}``, values matched verbatim) — e.g.
        ``where={"status": "active"}``. See
        :mod:`scinr.newton.navigation.filters`.

        The scope filters act on the instance's own provenance — see
        :meth:`get_node_model_instances`.
        """

    @abstractmethod
    async def count_document_model_instances(
        self,
        document: _Selector,
        *,
        version: int | None = None,
        model_class: str | None = None,
        where: _Where = None,
        depth: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> int:
        """Count the instances :meth:`get_document_model_instances` would return.

        Accepts the same ``where=`` property filter (see
        :mod:`scinr.newton.navigation.filters`) and the same scope filters.
        """

    @abstractmethod
    async def get_model_instances_by_class(
        self,
        model_class: str,
        *,
        where: _Where = None,
        document: _Selector | None = None,
        order_by: str | None = None,
        limit: int | None = None,
        skip: int = 0,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ModelInstanceRef]:
        """Return ``:ModelInstance`` nodes of ``model_class``, filtered by ``where=``.

        Args:
            where: Property filters on the instance, as
                ``{property_name: value | Op}``. A bare value means equality.
                Values are matched **verbatim** — normalise them yourself
                (instance-key / entity values are stored lower-cased &
                accent-stripped by ingestion; see
                :func:`scinr.newton.utils.uid.normalize_key`).
            tenant_id: Tenant scope (see the module docstring). It is a scalar
                per instance — folded into the ``uid`` at ingestion, see
                :func:`scinr.newton.utils.uid.make_instance_uid`. A plain indexed
                property match, **not** a traversal up to ``:Document`` — unlike
                *document*, its cost does not depend on corpus size.
            include_public: Add the public instances to *tenant_id*'s.
            created_by_user_id: One user or several; matched against the
                instance's accumulated ``created_by_user_ids`` array (a
                dedup-merged instance can carry several).
            job_id: One job or several; matched against the accumulated
                ``job_ids`` array, same semantics as *created_by_user_id*.
            order_by: Instance property to sort by (validated as an identifier);
                defaults to ``uid``.

        Examples:
            ::

                from scinr.newton.navigation import In, Gte

                await nav.get_model_instances_by_class(
                    "VariationCodeModel",
                    where={"procedure_type": In(["ia", "ib"]), "confidence": Gte(0.8)},
                    order_by="procedure_type",
                    limit=50,
                )

            Use :meth:`get_model_properties` to discover which property names a
            class actually carries.

        See Also:
            :mod:`scinr.newton.navigation.filters` — the full operator set and
            the ``where=`` contract.
        """

    @abstractmethod
    async def count_model_instances_by_class(
        self,
        model_class: str,
        *,
        where: _Where = None,
        document: _Selector | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> int:
        """Count the instances :meth:`get_model_instances_by_class` would return.

        Accepts the same ``where=`` property filter (see
        :mod:`scinr.newton.navigation.filters`) and the same scope filters.
        """

    @abstractmethod
    async def get_model_instance(
        self,
        uid: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> ModelInstanceRef | None:
        """Return the ``:ModelInstance`` with this ``uid``, or ``None``."""

    @abstractmethod
    async def get_model_instance_by_key(
        self,
        model_class: str,
        key_fields: Mapping[str, str],
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> ModelInstanceRef | None:
        """Return the instance whose deterministic ``instance_key`` uid matches.

        *key_fields* maps each ``instance_key`` field name to its value. Values
        are normalised (NFKD, accent-stripped, lower-cased, whitespace-collapsed)
        before the uid is rebuilt — same as ingestion. The uid embeds the tenant
        (see :func:`scinr.newton.utils.uid.make_instance_uid`), so the lookup
        cannot span "all tenants": pass a concrete *tenant_id* (or
        ``"__public__"``); ``tenant_id=None`` raises ``NavigationError``. With
        ``include_public=True`` the tenant's instance is tried first, then the
        public one.
        """

    @abstractmethod
    async def get_structure_nodes_for_model_instance(
        self,
        uid: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[StructureNodeRef]:
        """Return the structure node(s) that own instance *uid* via containment.

        Always a list: a deduplicated ``instance_key`` instance can belong to
        several nodes; a shell instance belongs to none (``[]``).
        """

    @abstractmethod
    async def get_documents_for_model_instance(
        self,
        uid: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[DocumentRef]:
        """Return the document(s) that contain instance *uid*. Always a list."""

    @abstractmethod
    async def get_extraction_results_for_model_instance(
        self,
        uid: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ExtractionResultRef]:
        """Return the extraction result(s) that reach instance *uid*. Always a list."""

    @abstractmethod
    async def get_incoming_model_instances(
        self,
        uid: str,
        *,
        rel_type: str | None = None,
        depth: int | None = 1,
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ModelInstanceRef]:
        """Return ``:ModelInstance`` nodes with an edge **into** *uid* (any rel type).

        Each carries ``via_rel`` and ``direction="in"``.
        """

    @abstractmethod
    async def get_outgoing_model_instances(
        self,
        uid: str,
        *,
        rel_type: str | None = None,
        depth: int | None = 1,
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ModelInstanceRef]:
        """Return ``:ModelInstance`` nodes reached by an edge **out of** *uid* (any rel type).

        Each carries ``via_rel`` and ``direction="out"``.
        """

    @abstractmethod
    async def get_model_instance_subtree(
        self,
        uid: str,
        *,
        depth: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> ModelInstanceTree | None:
        """Return the outgoing-edge subtree rooted at instance *uid*."""

    @abstractmethod
    async def get_model_instance_relationships(
        self,
        uid: str,
        *,
        direction: Literal["out", "in", "both"] = "both",
        rel_type: str | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ModelInstanceRelation]:
        """Return every edge between *uid* and another ``:ModelInstance``.

        No relationship-type filtering by default — containment (``HAS_*``) and
        typed cross-references alike, each with its ``rel_type`` and
        ``direction``.
        """

    @abstractmethod
    async def get_related_model_instances(
        self,
        uid: str,
        rel_type: str,
        *,
        direction: Literal["out", "in"] = "out",
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ModelInstanceRef]:
        """Return instances linked to *uid* by ``rel_type`` in ``direction``."""

    @abstractmethod
    async def find_shell_model_instances(
        self,
        *,
        model_class: str | None = None,
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ModelInstanceRef]:
        """Return likely "shell" instances (only key properties populated)."""

    @abstractmethod
    async def list_model_instance_relationship_types(
        self,
        *,
        document: _Selector | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[RelTypeStat]:
        """Return distinct ``(source model, rel_type, target model, count)`` triples
        for **non-containment** edges between model instances.
        """

    # ===================================================================
    # F. Entities (LabeledEntity, Entity, triples)
    # ===================================================================

    @abstractmethod
    async def get_model_instance_entities(
        self,
        uid: str,
        *,
        label: str | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[LabeledEntityRef]:
        """Return labeled entities that instance *uid* ``REFERENCES``."""

    @abstractmethod
    async def get_node_entities(
        self,
        node_id: str,
        *,
        label: str | None = None,
        depth: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[LabeledEntityRef]:
        """Return labeled entities referenced by any model instance under *node_id*.

        ``REFERENCES`` always originates from a ``:ModelInstance``; the walk is
        ``node → HAS_EXTRACTION → (HAS_* )* → ModelInstance → REFERENCES``.
        """

    @abstractmethod
    async def get_document_entities(
        self,
        document: _Selector,
        *,
        label: str | None = None,
        version: int | None = None,
        depth: int | None = None,
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[LabeledEntityRef]:
        """Return labeled entities referenced anywhere in *document*.

        *created_by_user_id* / *job_id* further narrow by the entity's own
        accumulated provenance arrays (an entity reached from this document can
        still have been touched by other jobs/users within the same tenant — see
        :meth:`get_labeled_entities`).
        """

    @abstractmethod
    async def list_entity_labels(
        self,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[EntityLabelStat]:
        """Return each distinct ``:LabeledEntity`` label with its node count."""

    @abstractmethod
    async def get_labeled_entities(
        self,
        *,
        label: str | None = None,
        value: str | None = None,
        normalized_value: str | None = None,
        where: _Where = None,
        limit: int | None = None,
        skip: int = 0,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[LabeledEntityRef]:
        """Find labeled entities by label / value / normalised value / ``where=``.

        ``where=`` takes ``{property_name: value | Op}`` filters on the
        ``:LabeledEntity`` node — e.g.
        ``where={"label": In(["Country", "ProcedureType"])}``. See
        :mod:`scinr.newton.navigation.filters`.

        The scope filters act on the entity's own denormalized provenance —
        same semantics as :meth:`get_model_instances_by_class`; no traversal
        to ``:Document``.
        """

    @abstractmethod
    async def get_labeled_entity(
        self,
        uid: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> LabeledEntityRef | None:
        """Return the labeled entity with this ``uid``, or ``None``."""

    @abstractmethod
    async def get_model_instances_referencing_entity(
        self,
        uid: str,
        *,
        model_class: str | None = None,
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ModelInstanceRef]:
        """Return instances that ``REFERENCES`` labeled entity *uid* (reverse lookup)."""

    @abstractmethod
    async def get_nodes_referencing_entity(
        self,
        uid: str,
        *,
        depth: int | None = None,
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[StructureNodeRef]:
        """Return structure nodes whose model instances reference entity *uid*.

        Walk: ``LabeledEntity ← REFERENCES ← ModelInstance ← (HAS_*)* ←
        ExtractionResult ← HAS_EXTRACTION ← StructureNode``.
        """

    @abstractmethod
    async def get_entity_relationships(
        self,
        uid: str,
        *,
        direction: Literal["out", "in", "both"] = "both",
        rel_type: str | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[EntityRelation]:
        """Return Level-2 ``field_relationships`` edges of labeled entity *uid*.

        Discriminated by both endpoints being ``:LabeledEntity`` — some of these
        types happen to start with ``HAS_``.
        """

    @abstractmethod
    async def get_related_entities(
        self,
        uid: str,
        rel_type: str,
        *,
        direction: Literal["out", "in"] = "out",
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[LabeledEntityRef]:
        """Return labeled entities linked to *uid* by ``rel_type``."""

    @abstractmethod
    async def get_triples(
        self,
        node_id: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[Triple]:
        """Return subject–predicate–object triples extracted from *node_id*.

        The predicate edge is optional: a subject entity with no predicate edge
        to an object of the same extraction result yields a partial ``Triple``
        (``predicate``/``object`` ``None``).
        """

    @abstractmethod
    async def get_entity_triples(
        self,
        value_or_uid: str,
        *,
        direction: Literal["out", "in", "both"] = "both",
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[Triple]:
        """Return triples touching the ``:Entity`` identified by value or uid."""

    # ===================================================================
    # G. Catalogue / schema introspection
    # ===================================================================

    @abstractmethod
    async def list_catalog_models(
        self,
        *,
        include_fields: bool = False,
        include_inactive: bool = False,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[CatalogModelRef]:
        """Return the registered ``:CatalogModel`` nodes.

        Only ``tenant_id`` of the scope applies (see the module docstring). The models (and
        fields) a newer version of their theme dropped are hidden unless *include_inactive*.
        """

    @abstractmethod
    async def get_catalog_graph(
        self,
        *,
        include_fields: bool = True,
        include_relationships: bool = True,
        include_inactive: bool = False,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> CatalogGraph:
        """Return the model catalogue the scope reads — ``:CatalogModel`` / ``:EntityLabel``
        nodes plus the declared relationships between them (``AGGREGATES`` and the
        domain relationship declarations with their ``join_via`` / ``via_field``
        metadata). Inactive models are hidden, with the relationships that touch them,
        unless *include_inactive*.
        """

    @abstractmethod
    async def list_model_classes_in_use(
        self,
        *,
        document: _Selector | None = None,
        include_descendants: bool = False,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ModelClassStat]:
        """Return each distinct ``model_class`` of ``:ModelInstance`` and
        ``:ExtractionResult`` nodes in the scope, with ``count`` (both) and the
        breakdown ``model_instances`` / ``extraction_results``.

        A primary model whose fields are all scalars only has ``:ExtractionResult``
        nodes, so it appears with ``model_instances=0``.

        With *include_descendants* the counts of *document* also cover the ``latest``
        documents below it (``IS_COMPOSED_OF``, any depth), in one query. A record
        reachable from several of those documents is counted once. Without *document* it
        has no effect.
        """

    @abstractmethod
    async def list_model_classes_present(
        self,
        *,
        model_classes: Sequence[str] | None = None,
        presence: CatalogPresence = "both",
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[str]:
        """Return the ``:CatalogModel`` names present in the scope.

        What makes a model present depends on *presence*:

        * ``"model_instances"``: extracted data — at least one ``:ModelInstance``
          **or** one ``:ExtractionResult`` in the scope has it as ``model_class`` (a
          primary model whose fields are all scalars only has ``:ExtractionResult``
          nodes).
        * ``"annotated"``: a ``:ModelDecision`` in the scope matched it, as primary
          model (``MATCHED_MODEL``) or complementary model (``ComplementaryMatch``).
        * ``"both"`` (default): either of the two.

        An existence check per catalogue model (it stops at the first node), so its
        cost depends on the size of the catalogue, not of the tenant. It does not
        count: use :meth:`list_model_classes_in_use` for counts. ``tenant_id`` /
        ``include_public`` / ``created_by_user_id`` / ``job_id`` are the scope (see
        the module docstring).

        Args:
            model_classes: Only check these catalogue models. ``None`` checks the
                whole catalogue; an empty list returns ``[]`` without a query.
            presence: ``"model_instances"`` (extracted data), ``"annotated"`` (a
                model decision) or ``"both"``.

        Returns:
            The names, sorted. A ``model_class`` with nodes but no
            ``:CatalogModel`` (e.g. ``GenericTabularRow``) is not listed.

        Raises:
            NavigationError: *presence* is not one of the three values.
        """

    @abstractmethod
    async def get_catalog_graph_in_use(
        self,
        *,
        include_fields: bool = True,
        include_relationships: bool = True,
        presence: CatalogPresence = "both",
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> CatalogGraph:
        """Return the part of the model catalogue that is present in the scope.

        The same :class:`CatalogGraph` as :meth:`get_catalog_graph`, keeping only:

        * the ``:CatalogModel`` nodes present in the scope according to *presence*
          (extracted data, a model decision or either, see
          :meth:`list_model_classes_present`);
        * the ``:EntityLabel`` values with at least one ``:LabeledEntity`` in the scope
          — whatever *presence* is, since a label only has data once extracted;
        * the declared relationships whose source **and** target are kept.

        Existence checks, not counts (see :meth:`list_model_classes_present`).

        Args:
            presence: ``"model_instances"`` (extracted data), ``"annotated"`` (a
                model decision) or ``"both"``.

        Raises:
            NavigationError: *presence* is not one of the three values.
        """

    @abstractmethod
    async def get_model_properties(
        self,
        model_class: str,
        *,
        document: _Selector | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> dict[str, list[str]]:
        """Return ``{"declared": [...], "observed": [...]}`` property names for
        ``model_class`` — the catalog-declared ``:ModelField`` names and the
        names actually seen on a sample of its instances.
        """

    @abstractmethod
    async def list_node_roles(
        self,
        *,
        document: _Selector | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[RoleStat]:
        """Return each distinct ``StructureNode.role`` with its count."""

    @abstractmethod
    async def list_themes(
        self,
        *,
        include_inactive: bool = False,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ThemeRef]:
        """Return the themes present in the graph (the ones the scope reads; inactive ones
        only with *include_inactive*)."""

    @abstractmethod
    async def list_relationship_types(self, *, structural_only: bool = True) -> list[str]:
        """Return relationship-type names.

        ``structural_only=True`` (default) returns the curated set the pipeline
        writes structurally; ``False`` returns every type in the graph (can be
        thousands — mostly unique normalised ``Triple`` predicates).
        """

    @abstractmethod
    async def list_node_labels(self) -> list[str]:
        """Return the engine-native node-type names in the graph."""

    @abstractmethod
    async def get_graph_summary(
        self,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> GraphSummary:
        """Return whole-graph counts by node type and (structural) relationship type."""

    # ===================================================================
    # H. Generic navigation / power tools
    # ===================================================================

    @abstractmethod
    async def neighbors(
        self,
        selector: NodeSelector,
        *,
        edge_types: Sequence[str] | None = None,
        direction: Literal["out", "in", "both"] = "both",
        target_types: Sequence[str] | None = None,
        depth: int | None = 1,
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[GraphNode]:
        """Return nodes adjacent to *selector* along the given edges."""

    @abstractmethod
    async def shortest_path(
        self,
        from_selector: NodeSelector,
        to_selector: NodeSelector,
        *,
        max_hops: int = 6,
        edge_types: Sequence[str] | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> PathResult | None:
        """Return a shortest path between two nodes, or ``None``."""

    @abstractmethod
    async def subgraph(
        self,
        selector: NodeSelector,
        *,
        depth: int = 2,
        edge_types: Sequence[str] | None = None,
        max_nodes: int = 500,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> Subgraph:
        """Return a bounded neighbourhood of *selector* as ``{nodes, edges}``."""

    # --- Node browsing (portable identity: label + key) ---------------------
    #
    # A node is named by ``(label, key)``: its primary label and its business key encoded as
    # text (``GraphNode.label`` / ``GraphNode.key``), the same on every backend. The four
    # methods below follow the scope rules of the walks above: a node outside the scope is
    # ``None`` / empty, a catalogue node is always visible, and the neighbours of a node are
    # only those inside the scope (or in the catalogue).

    @abstractmethod
    async def get_node(
        self,
        label: str,
        key: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> GraphNode | None:
        """Return the node with primary *label* and encoded *key*, or ``None``.

        ``None`` too for a malformed *key* and for a node outside the scope.

        Raises:
            NavigationError: *label* is not a primary label of the graph.
        """

    @abstractmethod
    async def count_node_relationships(
        self,
        label: str,
        key: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[RelationshipCount]:
        """Count the direct relationships of a node by type, direction and neighbour label.

        Only relationships whose neighbour is inside the scope (or in the catalogue) count; a
        relationship from the node to itself counts once as ``"out"`` and once as ``"in"``.
        Ordered by ``count`` descending, ``type``, ``direction``, ``neighbor_label``. A missing
        or out-of-scope node gives ``[]``.
        """

    @abstractmethod
    async def expand_node(
        self,
        label: str,
        key: str,
        *,
        direction: Literal["out", "in", "both"] = "both",
        edge_types: Sequence[str] | None = None,
        neighbor_labels: Sequence[str] | None = None,
        skip: int = 0,
        limit: int | None = 100,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> NodeExpansion:
        """Return one page of the direct neighbours of a node and their relationships.

        Neighbours are the distinct nodes one hop away (never the node itself) that are
        inside the scope or in the catalogue, reached in *direction* through relationships of
        *edge_types* and whose label (primary, or the role label of a structure node) is in
        *neighbor_labels*. They are ordered by primary label and key (code point order);
        ``skip`` / ``limit`` page that order (``limit=None``: all) and ``total`` counts every
        page. ``edges`` holds every relationship of the requested *edge_types* between the node
        and the neighbours of this page, whatever its direction, with both ends named.

        Raises:
            NavigationError: Invalid label, type, ``skip`` or ``limit``.
        """

    @abstractmethod
    async def search_nodes(
        self,
        text: str,
        *,
        labels: Sequence[str] | None = None,
        limit: int = 20,
        skip: int = 0,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[NodeMatch]:
        """Find nodes by exact key or by text, in the primary *labels* given (default: all).

        Per label: the node whose key is *text* (``field="key"``); for ``InfoUnit`` the full
        text search of :meth:`search_info_units` (``field="text"``); for ``ModelInstance``
        :meth:`search_model_instances` (the field that holds the text); for the rest the first
        field of ``navigation._search_fields.SEARCH_FIELDS`` whose value contains *text*,
        ignoring case. Key matches come first, then by label and key. A *text* shorter than
        two characters finds nothing.

        For ``InfoUnit`` and ``ModelInstance`` the candidates of a page are the best
        ``skip + limit`` of their own search, so a page is stable only while the data is.
        """

    # ===================================================================
    # I. Source text & original files (graph + storage backend)
    # ===================================================================
    #
    # Concrete: they only combine the public graph methods above with the
    # storage repositories (``navigation.pages``), so graph backends need not
    # implement them. On a ``ScopedNavigator`` they receive the view's scope.

    async def get_structure_nodes_source_pages(
        self,
        node_ids: Sequence[str],
        *,
        include_images: bool = False,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> StructureNodesSourcePages:
        """Return the verbatim converted markdown pages behind structure nodes
        *node_ids* (``StructureNodeRef.id``, not the short local ``node_id``).

        One graph lookup for all nodes and one storage read per stored tenant
        of the nodes; a page shared by several nodes is returned once, in
        ``pages``. Missing / out-of-scope nodes, nodes without pages and
        pages not found (or of another tenant) are reported in the envelope's
        status groups instead of raising. See
        :func:`scinr.newton.navigation.pages.get_structure_nodes_source_pages`.

        *include_images*: fill each page's ``images`` with its stored images
        (one storage read per ``(tenant, raw_file_id)``, in the node's tenant).

        Raises:
            StorageError: If there are pages to read and no persistent storage
                backend is configured.
        """
        from scinr.newton.navigation import pages

        return await pages.get_structure_nodes_source_pages(
            self,
            node_ids,
            include_images=include_images,
            tenant_id=tenant_id,
            include_public=include_public,
            created_by_user_id=created_by_user_id,
            job_id=job_id,
        )

    async def get_info_unit_source_text(
        self,
        uid: str,
        *,
        include_images: bool = False,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[PageText]:
        """Return the source pages behind the structure node owning info unit *uid*.

        *include_images*: fill each page's ``images`` with its stored images.

        Raises:
            StorageError: If no persistent storage backend is configured.
        """
        from scinr.newton.navigation import pages

        return await pages.get_info_unit_source_text(
            self,
            uid,
            include_images=include_images,
            tenant_id=tenant_id,
            include_public=include_public,
            created_by_user_id=created_by_user_id,
            job_id=job_id,
        )

    async def get_document_source_text(
        self,
        document: _Selector,
        *,
        version: int | None = None,
        include_images: bool = False,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[PageText]:
        """Return every converted page of *document* (latest, or *version*),
        ordered by page index.

        *include_images*: fill each page's ``images`` with its stored images
        (one storage read, in the document's tenant).

        Raises:
            StorageError: If no persistent storage backend is configured.
        """
        from scinr.newton.navigation import pages

        return await pages.get_document_source_text(
            self,
            document,
            version=version,
            include_images=include_images,
            tenant_id=tenant_id,
            include_public=include_public,
            created_by_user_id=created_by_user_id,
            job_id=job_id,
        )

    async def get_document_original(
        self,
        document: _Selector,
        *,
        version: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> OriginalFile | None:
        """Return the original uploaded file of *document* (latest, or *version*):
        its ``RawFileRecord`` plus a single-use stream of the binary.

        ``None`` when the document is not found in the scope, has no stored
        original, or its original does not belong to the document's tenant.

        Raises:
            StorageError: If no persistent storage backend is configured, or
                the binary is missing from the backend.
        """
        from scinr.newton.navigation import pages

        return await pages.get_document_original(
            self,
            document,
            version=version,
            tenant_id=tenant_id,
            include_public=include_public,
            created_by_user_id=created_by_user_id,
            job_id=job_id,
        )

    async def get_document_images(
        self,
        document: _Selector,
        *,
        version: int | None = None,
        page_indexes: Sequence[int] | None = None,
        kind: Literal["embedded", "frame"] | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[PageImageRef]:
        """Return the stored images of *document* (latest, or *version*),
        ordered by ``(page_index, image_index)``; optionally only some
        *page_indexes* or one *kind* (``"embedded"`` / ``"frame"``).

        ``[]`` when the document is not found in the scope or has no stored
        original. See :func:`scinr.newton.navigation.pages.get_document_images`.

        Raises:
            StorageError: If no persistent storage backend is configured.
        """
        from scinr.newton.navigation import pages

        return await pages.get_document_images(
            self,
            document,
            version=version,
            page_indexes=page_indexes,
            kind=kind,
            tenant_id=tenant_id,
            include_public=include_public,
            created_by_user_id=created_by_user_id,
            job_id=job_id,
        )

    async def get_page_image(
        self,
        image_id: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> PageImageFile | None:
        """Open the stored image *image_id* (``PageImageRef.image_id``): its
        ``PageImageRecord`` plus a single-use stream of the bytes.

        The storage read applies the call's full scope (no graph node to
        resolve); an image outside it returns ``None``, like a missing one.
        See :func:`scinr.newton.navigation.pages.get_page_image`.

        Raises:
            StorageError: If no persistent storage backend is configured, or
                the record exists but its binary is missing.
        """
        from scinr.newton.navigation import pages

        return await pages.get_page_image(
            self,
            image_id,
            tenant_id=tenant_id,
            include_public=include_public,
            created_by_user_id=created_by_user_id,
            job_id=job_id,
        )

    # ===================================================================
    # J. Memory summaries, explore & label keys
    # ===================================================================
    #
    # A record's *fields* are the keys of ``ModelInstanceRef.properties`` (``uid`` and
    # ``model_class`` are not properties; neither are the internal keys) whose value is not
    # null, minus ``ignore_keys``. A record is *empty* when it has no fields and a
    # *placeholder* when it has exactly one field and no ``:ExtractionResult`` has a
    # relationship to it. Only ``:ModelInstance`` nodes with a ``model_class`` inside the scope
    # count.

    @abstractmethod
    async def summarize_model_classes(
        self,
        *,
        ignore_keys: Sequence[str] = (),
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
        include_entities: bool = False,
    ) -> list[ModelClassSummary]:
        """Count the records of each ``model_class``: real, empty and placeholders.

        ``records`` is the total minus ``empty`` and ``placeholders``. ``extracted`` is the
        number of records some ``:ExtractionResult`` points at (of any kind). ``selectable``
        is ``CatalogModel.selectable`` of the class (``None`` without a catalogue entry).
        With *include_entities*, one extra row per ``label`` of the ``:LabeledEntity`` nodes
        in the scope is added with ``kind="entity"``: ``records`` is the number of entities,
        ``empty``, ``placeholders`` and ``extracted`` are ``0`` and ``selectable`` is ``None``.
        *ignore_keys* are bookkeeping keys that do not count as fields (for example
        ``tenant_id``, ``job_ids``, ``created_by_user_ids``, ``embedding``). Ordered by
        ``records`` descending, then ``model_class``.
        """

    @abstractmethod
    async def summarize_model_instance_links(
        self,
        *,
        ignore_keys: Sequence[str] = (),
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
        include_entities: bool = False,
    ) -> list[ModelLinkSummary]:
        """Aggregate the relationships between ``:ModelInstance`` nodes.

        One row per ``(from_class, rel_type, to_class)`` with the number of relationships
        (``links``), how many end at an empty record or a placeholder (``to_empty``) and
        from how many distinct records they start (``from_to_empty``). Both ends must be
        inside the scope. Ordered by ``links`` descending, then ``from_class``,
        ``rel_type``, ``to_class``.

        With *include_entities*, one extra row per ``(from_class, field_name, label)`` of the
        ``REFERENCES`` relationships to ``:LabeledEntity`` nodes is added: ``rel_type`` is
        ``"REFERENCES"``, ``to_class`` the entity label, ``to_kind="entity"``, ``field_name``
        the referencing field, ``links`` the number of relationships, ``to_empty`` and
        ``from_to_empty`` are ``0`` and ``shared`` is the number of entities of that row
        referenced by two or more distinct ``model_class`` es.
        """

    @abstractmethod
    async def memory_fingerprint(
        self,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> MemoryFingerprint:
        """A cheap fingerprint of the memory in the scope, to detect that it changed.

        Counts the ``latest`` documents and all their versions, the greatest ``load_date``,
        the frozen documents, the greatest ``frozen_at`` and the ``:ModelInstance`` nodes
        with a ``model_class``. It aggregates in the database and does not load nodes.
        """

    @abstractmethod
    async def summarize_sources(
        self,
        *,
        ignore_keys: Sequence[str] = (),
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[SourceSummary]:
        """Describe the latest version of every source document and what it added.

        Documents are the ``latest`` ones that are not folders. A record belongs to a
        source through its job ids (``job_ids``, else ``[job_id]``), across every version of
        the same path, so records a newer version did not touch still count.
        ``SourceSummary.job_ids`` lists the latest version's job id and then the job id of
        every version, newest first, without nulls or repeats. ``contributions`` has one
        entry per ``(job id list, model_class)`` of the records that share a job id with
        the source, counting only real records (``records`` can be ``0``). Ordered by
        ``added_at`` descending (no date last), then ``path``.
        """

    @abstractmethod
    async def get_model_instance_links(
        self,
        uids: Sequence[str],
        *,
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ModelInstanceLink]:
        """Direct relationships between ``:ModelInstance`` nodes that touch any of *uids*.

        A relationship is returned when one of *uids* is its source or its target and both
        ends are inside the scope. No duplicates; ordered by ``source.uid``, ``rel_type``,
        ``target.uid``.
        """

    @abstractmethod
    async def get_extraction_links(
        self,
        *,
        document_paths: Sequence[str] | None = None,
        include_descendants: bool = False,
        field_contains: Sequence[tuple[str, str]] = (),
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ExtractionLink]:
        """Relationships from extraction results to records, below some documents.

        Walks the ``latest`` documents (those of *document_paths*, or all) down the structure
        tree (``HAS_STRUCTURE`` / ``HAS_CHILD``, any depth) to ``HAS_EXTRACTION`` and on to
        ``:ExtractionResult -[r]-> :ModelInstance``. Each ``(key, value)`` of *field_contains*
        is an AND condition: property *key* of the extraction result **or** of the record
        contains *value* (case sensitive, strings only); keys must be identifiers. No
        duplicates; ordered by ``source`` uid, ``rel_type``, ``target.uid``.

        With *include_descendants* the ``latest`` documents below each of them
        (``IS_COMPOSED_OF``, any depth) are walked too, so a folder or an archive can be
        passed instead of its leaf documents.
        """

    @abstractmethod
    async def list_extraction_field_keys(
        self,
        *,
        document_paths: Sequence[str] | None = None,
        include_descendants: bool = False,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[str]:
        """Sorted union of the property keys of the extraction results and records that
        :meth:`get_extraction_links` walks (same documents, *include_descendants*, no field
        filter).
        """

    @abstractmethod
    async def get_model_instances_in_documents(
        self,
        model_class: str,
        *,
        document_paths: Sequence[str] | None = None,
        include_descendants: bool = False,
        where: _Where = None,
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ModelInstanceRef]:
        """Records of *model_class* extracted from the documents, plus their neighbours.

        The records the extraction results of the ``latest`` documents (those of
        *document_paths*, or all) point at, **and** their direct ``:ModelInstance``
        neighbours (either direction), keeping those of *model_class* that satisfy
        ``where=`` (same contract as :meth:`get_model_instances_by_class`). Ordered by ``uid``.
        *include_descendants* adds the ``latest`` documents below *document_paths*
        (``IS_COMPOSED_OF``, any depth), as in :meth:`get_extraction_links`.
        """

    @abstractmethod
    async def search_model_instances(
        self,
        text: str,
        *,
        ignore_keys: Sequence[str] = (),
        limit: int | None = None,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[ModelInstanceMatch]:
        """Find records by ``uid`` or by the text of one of their fields.

        A record matches when its ``uid`` equals *text* (``field="uid"``) or when a field
        (keys in alphabetical order, ``ignore_keys`` left out) has a value whose text,
        lower-cased, contains *text* lower-cased (``field`` is the first such key; lists and
        maps are never matched). Ordered with the ``uid`` matches first, then by ``uid``.
        Scans every record of the scope.

        Raises:
            NavigationError: *text* is not a non-empty string.
        """

    @abstractmethod
    async def list_model_instance_field_keys(
        self,
        model_class: str,
        *,
        ignore_keys: Sequence[str] = (),
        sample_limit: int = 200,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[str]:
        """Sorted field keys that have a value in the first *sample_limit* records of a class.

        Takes the first *sample_limit* records of *model_class* by ``uid`` and returns the
        keys (``ignore_keys`` left out) with a non-null value that, when it is text, is not
        blank.
        """

    @abstractmethod
    async def get_node_property_keys(
        self,
        label: str,
        *,
        tenant_id: str | None = None,
        include_public: bool = False,
        created_by_user_id: str | Sequence[str] | None = None,
        job_id: str | Sequence[str] | None = None,
    ) -> list[str]:
        """Sorted property keys of **one** node of *label* inside the scope.

        The node is the first one by its natural key (``path`` for ``Document``, ``id`` for
        ``StructureNode`` and its role labels, ``uid`` for the other nodes, the catalogue
        key for catalogue nodes, which have no scope). ``[]`` when there is none.

        Raises:
            NavigationError: *label* is not a node label of the graph.
        """
