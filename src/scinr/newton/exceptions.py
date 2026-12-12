"""
exceptions.py — scinr-ingest exception hierarchy.

All exceptions raised by the public API inherit from ScinrError,
allowing callers to catch the entire family with a single except clause.
"""

from typing import Any


class ScinrError(Exception):
    """Base class for all scinr-ingest exceptions."""


class ConfigurationError(ScinrError):
    """
    Raised when the library is misconfigured.

    Examples: LLM not set, invalid storage backend, models directory not found,
    invalid catalog.py.
    """


class GraphConfigurationError(ConfigurationError):
    """
    Raised when the graph backend is not configured.

    Example: Neo4j credentials missing (``neo4j_user`` / ``neo4j_password``).
    """


class PreconditionError(ScinrError):
    """
    Raised when a pipeline function is called out of order.

    Examples: run_entity_extraction called without prior run_annotation,
    document not found in the graph database.
    """


class ExtractionError(ScinrError):
    """
    Raised when LLM extraction fails after all retries are exhausted.
    """


class IngestionError(ScinrError):
    """
    Raised when ingesting a document fails.

    Examples: a version conflict (until the graph store translates it to
    :class:`DocumentVersionConflict`), a raw file that cannot be verified.
    Graph-engine failures are :class:`GraphError` subclasses.
    """


class ModelError(ScinrError):
    """
    Raised when a Pydantic extraction model cannot be resolved or is invalid.

    Examples: class name not found in registry, catalog.py defines a non-BaseModel class.
    """


class StorageError(ScinrError):
    """
    Raised when the storage backend (MongoDB, Postgres or SQLite) is unavailable or misconfigured.
    """


class ImageStorageError(StorageError):
    """
    Raised when a described image or video frame cannot be stored.

    A described image is never kept without its original (decision D5 of
    ``plans/stored-images-implementation-plan.md``): a storage failure fails
    the document being converted, whatever the ``media_error_strategy``.
    """


class FreezeError(ScinrError):
    """
    Raised when a document cannot be frozen, restored or snapshotted.

    Examples: freezing a document that is already frozen, restoring a document
    that is not frozen, a snapshot missing from the freeze backend, or a
    snapshot whose tenant does not match the document it is restored into.
    """


class ConversionError(ScinrError):
    """
    Raised when a file converter fails to process a source file.

    This is the canonical ConversionError. converters/base.py re-exports it
    via multiple inheritance (ConverterError, ScinrError) for backward compatibility.
    """


class TabularFileError(ScinrError):
    """
    Raised by ``dry_run_tabular`` when a tabular file cannot be read.

    Examples: binary content in a ``.csv``, a broken ``.xlsx``, an Excel 97-2003 ``.xls``
    (not supported by the tabular pipeline), an extension that is not tabular. The message
    names the file and the kind of failure, never its content; the original exception is
    the ``__cause__``.
    """


class NavigationError(ScinrError):
    """
    Raised for invalid graph-navigation input or misuse.

    Examples: a malformed identifier or property key, a malformed ``where=``
    selector, a write statement passed to ``execute_raw``, a ``dialect=``
    mismatch, or a ``strict=True`` single-get that found nothing.

    Attributes:
        code: The database's own error code when the error comes from the engine
            (the Postgres ``SQLSTATE``, the Neo4j ``code``), else ``None``. It lets a
            caller report the failure without exposing the engine's message.
    """

    def __init__(self, *args: object, code: str | None = None) -> None:
        super().__init__(*args)
        self.code = code


CYPHER_REASONS = frozenset({"syntax", "write", "unsupported", "phase_b", "limits"})


class CypherSyntaxError(NavigationError):
    """
    Raised when a Cypher query does not parse (lexical or syntax error, or an
    unsupported ``CYPHER``/``EXPLAIN``/``PROFILE`` prefix).

    Attributes:
        reason: Always ``"syntax"``.
    """

    def __init__(self, *args: object, code: str | None = None) -> None:
        super().__init__(*args, code=code)
        self.reason = "syntax"


class CypherUnsupportedError(NavigationError):
    """
    Raised when a Cypher query uses a construct the SQL translator rejects.

    The message suggests a rewrite when one exists.

    Attributes:
        reason: One of ``"syntax"``, ``"write"``, ``"unsupported"``
            (never supported), ``"phase_b"`` (not supported yet) or
            ``"limits"`` (size or nesting limit exceeded).
    """

    def __init__(self, *args: object, reason: str = "unsupported", code: str | None = None) -> None:
        if reason not in CYPHER_REASONS:
            raise ValueError(f"unknown Cypher rejection reason: {reason!r}")
        super().__init__(*args, code=code)
        self.reason = reason


class GraphError(ScinrError):
    """
    Base class for every error that comes from the graph engine.

    Graph stores translate the engine's own exceptions (for Neo4j,
    ``neo4j.exceptions.*``) to this hierarchy at their boundary, keeping the
    original message and chaining the original exception in ``__cause__``.
    """


class GraphConnectionError(GraphError):
    """
    Raised when the configured graph engine is unreachable.

    Surfaced by the graph store (write path), by
    :func:`scinr.newton.navigation.get_graph_navigator` and by
    ``GraphNavigator.ping()``. Mirrors :class:`StorageError` for the storage
    layer.
    """


class GraphAuthenticationError(GraphConnectionError):
    """
    Raised when the graph engine rejects the configured credentials.
    """


class TransientGraphError(GraphError):
    """
    Raised when a transient graph-engine error persists after all retries
    have been exhausted (deadlock, lost leader, defunct connection, ...).
    """


class GraphResourceError(GraphError):
    """
    Raised when the graph engine runs out of resources for the operation
    (for Neo4j, ``MemoryPoolOutOfMemoryError``).

    Retrying the same operation will not help: reduce the size of the batch or
    of the transaction.
    """


class GraphConstraintError(GraphError):
    """
    Raised when a write violates a constraint of the graph schema.
    """


class DocumentVersionConflict(GraphConstraintError):
    """
    Raised when the version of a document being inserted was already ingested,
    typically by a concurrent process. Retry the ingestion.
    """


class GraphQueryError(GraphError):
    """
    Raised for a query the graph engine rejects (syntax, client errors, ...).

    These are programming errors, not conditions to retry.
    """


class QueryTimeoutError(NavigationError):
    """
    Raised when a raw query exceeds its ``timeout_seconds`` (``execute_raw``).

    Postgres: ``SQLSTATE 57014`` (``statement_timeout``). Neo4j: a
    ``Neo.ClientError.Transaction.TransactionTimedOut*`` code. The engine's code is
    in :attr:`NavigationError.code`.
    """


class UnsupportedOperationError(NavigationError):
    """
    Raised when an optional navigator capability is not implemented by the
    active backend.

    The canonical case is calling ``execute_raw`` / ``execute_raw_one`` on a
    backend that exposes no raw-query path.
    """


class ScopeError(NavigationError, StorageError):
    """
    Raised for an invalid read scope (``tenant_id`` / ``include_public`` /
    ``created_by_user_id`` / ``job_id``): an empty ``tenant_id`` or an empty
    list filter.

    The same scope is accepted by the graph navigation API and by the storage
    repositories, so it is both a :class:`NavigationError` and a
    :class:`StorageError` — callers of either layer can keep catching their
    own error type.
    """


class TenantAccessError(GraphError, StorageError):
    """The database refused the operation for the tenant (Row-Level Security)."""


class SpecError(ScinrError):
    """
    Raised when a theme specification (``ThemeSpec``) or one of its parts is invalid.

    Examples: a normalization chain that does not fit the field it is declared on.
    """


class SpecFormatError(SpecError):
    """
    Raised when a theme specification document cannot be read.

    Examples: text that is neither JSON nor YAML, a document that is not a mapping,
    or one that does not match the ``ThemeSpec`` schema.

    Attributes:
        errors: The problems found, each a dict with ``loc`` (path inside the
            document) and ``msg``.
    """

    def __init__(self, message: str, errors: list[dict] | None = None) -> None:
        super().__init__(message)
        self.errors: list[dict] = errors or []


class SpecValidationError(SpecError):
    """
    Raised when a theme specification has validation errors and cannot be built.

    Attributes:
        issues: The problems found (``scinr.newton.spec.SpecIssue``), warnings included.
    """

    def __init__(self, message: str, issues: list[Any] | None = None) -> None:
        super().__init__(message)
        self.issues: list[Any] = issues or []
