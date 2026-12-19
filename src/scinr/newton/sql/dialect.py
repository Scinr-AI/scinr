"""
sql/dialect.py — The only place that knows how Postgres and SQLite differ.

:class:`Dialect` groups every engine-specific decision of the SQL backends: driver URLs,
connection setup, ``INSERT ... ON CONFLICT``, JSON and list columns, text matching and
ordering, full-text search, read-only transactions, error classification and the
migration lock. The rest of the SQL code is written once, with SQLAlchemy Core, and asks
the dialect whenever the engines disagree. Asking ``dialect.name`` outside this module is
a design error: add a method here instead.

Use :func:`get_dialect` to obtain the instance for a ``sql_url``.

SQL engine differences that are deliberately **not** hidden (documented in the plan):
regular expressions (Python ``re`` in SQLite, POSIX in Postgres, Java in Neo4j) and the
score of the full-text search.
"""

from __future__ import annotations

import asyncio
import json
import re
import secrets
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager, nullcontext
from functools import partial
from typing import Any, ClassVar, Literal

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, REGCONFIG
from sqlalchemy.sql.elements import ClauseElement, ColumnElement, Grouping, TypeCoerce
from sqlalchemy.sql.expression import Insert, Select
from sqlalchemy.sql.schema import Table
from sqlalchemy.types import TypeEngine

from scinr.newton.exceptions import (
    ConfigurationError,
    CypherUnsupportedError,
    UnsupportedOperationError,
)

__all__ = [
    "Dialect",
    "ErrorKind",
    "FulltextField",
    "PostgresDialect",
    "SqliteDialect",
    "get_dialect",
]

ErrorKind = Literal[
    "transient", "unique_violation", "access_denied", "connection", "authentication", "resource"
]
FulltextField = Literal["title", "description"]

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

#: Oldest SQLite that has everything the backend needs (``json_*`` functions, FTS5,
#: ``RETURNING``, ``NULLS FIRST/LAST``).
_MIN_SQLITE_VERSION = (3, 35)

#: Oldest SQLite that runs translated Cypher (the ``->`` JSON operator; D22).
_MIN_SQLITE_CYPHER_VERSION = (3, 38)

#: Oldest SQLite with ``ORDER BY`` inside an aggregate (``json_group_array(x ORDER BY y)``; D13).
_MIN_SQLITE_ORDERED_AGGREGATE_VERSION = (3, 44)

#: Tags of the JSON references of entities (00-maestro 4.6.1): node, relationship, path.
_REFERENCE_TAGS = frozenset({"$n", "$r", "$p"})

#: Bound parameter of the key of each reference tag. The key of a reference is not the bare
#: tag but ``tag:<nonce>`` (:func:`reference_key`), with a nonce drawn for every execution:
#: stored data (a ``props`` map shaped like ``{"$n": [label, key]}``) cannot carry it, so it
#: is never read as a reference, neither by the SQL (:meth:`Dialect.reference_text`...) nor
#: by the hydration. The keys are parameters: the SQL text is the same for every execution
#: (D21, the translation cache).
_REFERENCE_KEY_PARAMS = {"$n": "ref_n", "$r": "ref_r", "$p": "ref_p"}

#: Positions of a reference read by the SQL (``[label, key]`` / ``[tbl, id]``): SQLite reads
#: them with a JSON path, which is bound too (``$."<key>"[i]``).
_REFERENCE_POSITIONS = (0, 1)

_NONCE_RE = re.compile(r"^[0-9a-f]{32}$")


def new_reference_nonce() -> str:
    """A fresh nonce for the reference keys of one execution (128 random bits, hex)."""
    return secrets.token_hex(16)


def reference_key(tag: str, nonce: str) -> str:
    """The JSON key of a reference with *tag* (``"$n"``, ``"$r"``, ``"$p"``) for *nonce*."""
    if tag not in _REFERENCE_TAGS:
        raise ValueError(f"not a reference tag: {tag!r}")
    if not _NONCE_RE.match(nonce):
        raise ValueError("a reference nonce is 32 lowercase hex digits")
    return f"{tag}:{nonce}"


def reference_parameters(nonce: str) -> dict[str, str]:
    """The values of the bound parameters of the reference keys for *nonce* (both engines:
    the parameters a statement does not use are ignored when it runs)."""
    values: dict[str, str] = {}
    for tag, name in _REFERENCE_KEY_PARAMS.items():
        key = reference_key(tag, nonce)
        values[name] = key
        values[f"{name}_path"] = f'$."{key}"'
        for position in _REFERENCE_POSITIONS:
            values[f"{name}_{position}"] = f'$."{key}"[{position}]'
    return values


#: Names of the bound parameters of :func:`reference_parameters`.
REFERENCE_PARAMETER_NAMES = frozenset(reference_parameters("0" * 32))


def reference_nonce(params: Any) -> str | None:
    """The nonce of the reference keys bound in *params* (``None`` when there is none)."""
    key = params.get(_REFERENCE_KEY_PARAMS["$n"]) if params else None
    if not isinstance(key, str) or not key.startswith("$n:"):
        return None
    nonce = key[3:]
    return nonce if _NONCE_RE.match(nonce) else None


#: Kinds of :meth:`Dialect.to_json_value`.
JsonScalarKind = Literal["string", "integer", "float", "boolean"]

#: Rank of each JSON kind in the global ordering of Cypher (``ORDER BY`` of mixed types):
#: map < list < string < boolean < number; ``null`` last (00-maestro 4.7).
_KIND_RANK = (("object", 0), ("array", 3), ("string", 5), ("boolean", 6), ("number", 7))

#: SQLAlchemy precedence of the JSON operators (``->``, ``->>``, ``#>>``) of the translator:
#: above every other operator, so their operands are parenthesized (``v -> ('$."' || k || '"')``).
#: In both engines these operators bind like ``||``, left to right.
_JSON_OP_PRECEDENCE = 100


class _EachElement(TypeCoerce):
    """The JSON value of an element of a SQLite ``json_each`` (``SqliteDialect.json_elements``).

    Rendered as the plain ``type_coerce`` it is; it also keeps the ``json_each`` it reads, so
    the kind and the native value of the element are read from the ``type`` and ``value``
    columns of the scan instead of parsing the JSON text it was rebuilt into (WP14: the same
    values; that text was written out again for every kind test, the bulk of the SQL of the
    list predicates of the guard).
    """

    inherit_cache = True

    def __init__(self, expression: Any, type_: Any, items: Any) -> None:
        super().__init__(expression, type_)
        self.items = items


def _json_op(value: Any, operator: str, return_type: Any, operand: Any) -> ColumnElement:
    """``(value <operator> operand)`` for the JSON operators, always parenthesized.

    Both engines give ``->``, ``->>`` and ``#>>`` the precedence of ``||`` (left to right), which
    SQLAlchemy does not know: the operands and the result are grouped explicitly.
    """
    applied = value.op(operator, precedence=_JSON_OP_PRECEDENCE, return_type=return_type)(operand)
    return Grouping(applied)


#: Arguments per ``json_build_array`` / ``json_array`` call (Postgres allows 100).
_JSON_ARGS_PER_CALL = 100

#: Name of the FTS5 virtual table that indexes ``info_units`` in SQLite.
_SQLITE_FTS_TABLE = "info_units_fts"

#: Execution option that makes a SQLite transaction start with a plain ``BEGIN`` instead of
#: ``BEGIN IMMEDIATE`` (read-only work that must not queue behind the single writer).
SQLITE_DEFERRED_OPTION = "sqlite_deferred"

#: Bound parameter that every Postgres ``execute_raw`` text carries in a trailing comment, so
#: that psycopg uses the extended protocol (one statement only): see ``single_statement``.
_PG_SINGLE_STATEMENT_PARAM = "_newton_single_statement"

_PG_TRANSIENT_STATES = frozenset({"40001", "40P01", "55P03"})
#: PgBouncer answers a client that waited ``query_wait_timeout`` for a server connection with
#: SQLSTATE 08P01 (the generic protocol violation) and this message. Only that message is
#: transient (the pool had no free connection in time); any other 08P01 is a real protocol error.
_PG_PROTOCOL_VIOLATION = "08P01"
_PG_QUERY_WAIT_TIMEOUT = "query_wait_timeout"
_PG_AUTH_STATES = frozenset({"28P01", "28000"})
_PG_CONNECTION_STATES = frozenset({"57P01", "57P02", "57P03"})
#: Messages of libpq for a connect rejected by authentication (no SQLSTATE is available).
_PG_AUTH_MESSAGES = (
    "password authentication failed",
    "authentication failed for user",
    "no pg_hba.conf entry",
)

_FTS5_TOKEN_RE = re.compile(r'"([^"]*)"|(\S+)')


def _is_clause(value: Any) -> bool:
    return isinstance(value, ClauseElement) or hasattr(value, "__clause_element__")


def _expr(value: Any, type_: TypeEngine | type[TypeEngine] = sa.Text) -> Any:
    """Return *value* if it is already a SQL expression, else a typed bound parameter."""
    return value if _is_clause(value) else sa.literal(value, type_)


def _unwrap(exc: BaseException) -> BaseException:
    """The driver exception behind a SQLAlchemy ``DBAPIError`` (or *exc* itself)."""
    orig = getattr(exc, "orig", None)
    return orig if isinstance(orig, BaseException) else exc


def _mro_names(exc: BaseException) -> set[str]:
    return {c.__name__ for c in type(exc).__mro__}


def _validated_json_keys(keys: Sequence[str]) -> list[str]:
    return [Dialect.validate_identifier(k) for k in keys]


def _fts5_query(query: str) -> str | None:
    """Translate a web-search style query into a safe FTS5 expression.

    Words and ``"quoted phrases"`` become quoted FTS5 phrases (so punctuation never reaches
    the FTS5 syntax parser) and are AND-ed; a bare ``or`` between two terms becomes ``OR``.
    Negated terms (``-word``) are dropped: FTS5 has no unary NOT. Returns ``None`` when no
    term is left.
    """
    parts: list[str] = []
    pending_or = False
    for phrase, word in _FTS5_TOKEN_RE.findall(query):
        if word:
            if word.lower() == "or":
                pending_or = bool(parts)
                continue
            if word.startswith("-"):
                continue
            text = word
        else:
            text = phrase
        if not text.strip():
            continue
        quoted = '"' + text.replace('"', '""') + '"'
        if pending_or:
            parts.append("OR")
            pending_or = False
        parts.append(quoted)
    return " ".join(parts) if parts else None


class Dialect(ABC):
    """Everything that changes between SQL engines. See the module docstring."""

    name: ClassVar[str]
    """``"postgres"`` or ``"sqlite"``."""

    json_type: TypeEngine
    """Column type of the ``props`` documents."""

    list_type: TypeEngine
    """Column type of a list of texts."""

    recursive_branches: ClassVar[bool]
    """Whether the recursive part of a ``WITH RECURSIVE`` may be several ``UNION``-ed
    ``SELECT``s that each read the CTE.

    SQLite (3.34+) allows it, and needs it to search an index per edge direction: it cannot
    push the join of the CTE into a ``UNION ALL`` subquery, so it scans the subquery for every
    queued row. Postgres allows the CTE only once in the recursive part, but it does push the
    join into a ``UNION ALL`` subquery (an index scan per branch). See
    ``navigation/sql/_walk.py``.
    """

    fence_rejoined_unions: ClassVar[bool]
    """Whether the Cypher translator ends with ``OFFSET 0`` the ``UNION ALL`` of node tables it
    joins by identity after a ``WITH`` (``cypher/compile/scope.py`` rule 3).

    SQLite flattens a ``UNION ALL`` subquery of a join by copying the outer query into each
    branch; with a layered query and 16 candidate labels that is 10 million VM opcodes and
    30 s of statement preparation for a query that reads nothing (WP12). ``OFFSET 0`` stops
    the flattening (rule 14 of its flattener). Postgres pushes the join into each branch
    instead, so it gets no fence.
    """

    raw_refused_keywords: ClassVar[frozenset[str]]
    """First keywords (upper case) of the statements ``execute_raw`` refuses before sending
    them: statements that are not queries and act on the transaction, the session, the
    connection or the engine's files, which the read-only guarantee of :meth:`read_only` does
    not stop (``COMMIT``, ``SET ROLE``, ``PRAGMA``, ...). A defence in depth: the guarantee
    itself is :meth:`single_statement` plus :meth:`read_only`.
    """

    nested_comments: ClassVar[bool] = False
    """Whether ``/* ... */`` comments nest (Postgres) or end at the first ``*/`` (SQLite);
    used to find the first keyword of an ``execute_raw`` statement."""

    # ── URLs and connections ──────────────────────────────────────────────────

    @staticmethod
    def _with_driver(url: str, driver_scheme: str) -> str:
        _, sep, rest = url.partition("://")
        if not sep:
            raise ConfigurationError(f"Invalid sql_url: missing '://' ({url.split(':')[0]!r}).")
        return f"{driver_scheme}://{rest}"

    @abstractmethod
    def sync_url(self, url: str) -> str:
        """URL for the synchronous driver (any driver named in *url* is replaced)."""

    @abstractmethod
    def async_url(self, url: str) -> str:
        """URL for the asynchronous driver (any driver named in *url* is replaced)."""

    @abstractmethod
    def engine_kwargs(self, pool_size: int) -> dict[str, Any]:
        """Keyword arguments of ``create_engine`` / ``create_async_engine``."""

    @abstractmethod
    def on_connect(self, dbapi_connection: Any) -> None:
        """Set up a new DBAPI connection (SQLite: PRAGMAs and registered functions)."""

    @abstractmethod
    def on_begin(self, connection: Any) -> None:
        """React to the start of a transaction (SQLite: ``BEGIN IMMEDIATE``)."""

    @abstractmethod
    def schema_translate_map(self, schema: str) -> dict[str | None, str | None]:
        """Value of the ``schema_translate_map`` execution option of the engines."""

    # ── Writes ────────────────────────────────────────────────────────────────

    @abstractmethod
    def insert(self, table: Table) -> Insert:
        """An ``INSERT`` that supports this engine's ``on_conflict_do_*``."""

    @abstractmethod
    def append_unique(self, column: Any, value: Any) -> ColumnElement:
        """List expression: *column* with *value* appended unless already present.

        A ``NULL`` column counts as an empty list and a ``NULL`` *value* appends nothing.
        *value* may be a Python string or a SQL expression (``stmt.excluded.col``).
        """

    @abstractmethod
    def json_set_keys(self, column: Any, values: dict[str, Any]) -> ColumnElement:
        """JSON expression: *column* with the given top-level keys set.

        Raises:
            ValueError: If a key is not a plain identifier or a value is ``None`` (a null
                property does not exist: use :meth:`json_remove_keys`).
        """

    @abstractmethod
    def json_remove_keys(self, column: Any, keys: Sequence[str]) -> ColumnElement:
        """JSON expression: *column* without the given top-level keys."""

    # ── Reads ─────────────────────────────────────────────────────────────────

    @abstractmethod
    def json_get(self, column: Any, key: str) -> ColumnElement:
        """The value of a top-level JSON key (Postgres: ``jsonb``; SQLite: native value).

        To compare in Postgres use ``json_get(col, k) == func.to_jsonb(value)``.
        """

    @abstractmethod
    def json_text(self, column: Any, key: str) -> ColumnElement:
        """The value of a top-level JSON key as text; ``NULL`` when the key is absent.

        Comparing it with a string behaves like Cypher: an absent key is ``NULL``, so both
        ``=`` and ``<>`` filter the row out.
        """

    @abstractmethod
    def instance_key_index_sql(self, prop: str, *, schema: str) -> str:
        """DDL of the ``(tenant_id, <prop>)`` index of ``model_instances`` (decision P3).

        ``CREATE INDEX IF NOT EXISTS model_instances_key_<prop>``; the only DDL outside
        the migrations. *prop* and *schema* are validated identifiers.

        Raises:
            ValueError: If *prop* or *schema* is not a plain identifier.
        """

    @abstractmethod
    def json_kind(self, column: Any, key: str) -> ColumnElement:
        """JSON type of a top-level key as text: ``string``, ``number``, ``boolean``,
        ``array``, ``object`` or ``null``; SQL ``NULL`` when the key is absent."""

    @abstractmethod
    def json_number(self, column: Any, key: str) -> ColumnElement:
        """The value of a top-level key when it is a JSON number, else ``NULL``."""

    @abstractmethod
    def json_bool(self, column: Any, key: str) -> ColumnElement:
        """The value of a top-level key when it is a JSON boolean, else ``NULL``."""

    @abstractmethod
    def list_contains(self, column: Any, value: Any) -> ColumnElement:
        """Predicate: the list column contains *value*."""

    @abstractmethod
    def list_overlaps(self, column: Any, values: Sequence[str]) -> ColumnElement:
        """Predicate: the list column shares at least one element with *values*."""

    @abstractmethod
    def contains_ci(self, column: Any, needle: Any) -> ColumnElement:
        """Predicate: *column* contains *needle*, ignoring case (Unicode aware)."""

    @abstractmethod
    def regex_match(self, column: Any, pattern: Any) -> ColumnElement:
        """Predicate: *column* matches the regular expression (search, not full match)."""

    @abstractmethod
    def regex_full_match(self, column: Any, pattern: Any) -> ColumnElement:
        """Predicate: the whole of *column* matches the (Java-style) regular expression
        *pattern*, as Cypher ``=~``: ``$`` and the end are the end of the text (not before a
        final newline), ``.`` does not match a newline unless ``(?s)``, and a leading inline
        flag group (``(?i)``, ``(?s)``, ``(?m)``, ``(?x)``) applies to the whole pattern."""

    @abstractmethod
    def text_cmp(self, column: Any) -> ColumnElement:
        """*column* as text compared by code point (``<``, ``>``…), like Cypher strings."""

    @abstractmethod
    def order_text(self, column: Any, *, desc: bool = False) -> ColumnElement:
        """ORDER BY element for text: by code point, nulls last (asc) / first (desc)."""

    def order_value(self, column: Any, *, desc: bool = False) -> ColumnElement:
        """ORDER BY element for non-text values: nulls last (asc) / first (desc), like Neo4j."""
        return column.desc().nulls_first() if desc else column.asc().nulls_last()

    @abstractmethod
    def fulltext_match(self, field: FulltextField, query: str) -> ColumnElement:
        """Predicate: ``info_units.<field>`` matches the full-text *query*."""

    @abstractmethod
    def fulltext_score(self, field: FulltextField, query: str) -> ColumnElement:
        """Relevance of ``info_units.<field>`` for *query* (higher is better; engine-specific)."""

    @abstractmethod
    def fulltext_units(self, field: FulltextField, query: str) -> Select:
        """``SELECT uid, score`` of the ``info_units`` whose *field* matches *query*."""

    # ── Utilities ─────────────────────────────────────────────────────────────

    @abstractmethod
    def read_only(self, connection: Any) -> AbstractContextManager[None]:
        """Make the current transaction read-only for the duration of the block.

        Postgres: ``SET TRANSACTION READ ONLY``, which must be the first statement of the
        transaction. SQLite: ``PRAGMA query_only`` on, back to off on exit.
        """

    @abstractmethod
    def single_statement(self, query: str, params: dict[str, Any]) -> str:
        """Return the text of the raw *query* such that the driver runs it as ONE statement.

        A script (``COMMIT; BEGIN READ WRITE; INSERT ...``) must be refused by the engine, not
        run: its first statement would end the read-only transaction of :meth:`read_only`.
        May add a bound parameter to *params* (the returned text then refers to it).

        Postgres: psycopg sends a statement *without* parameters with the simple query
        protocol, which runs every statement of a script; with at least one bound parameter
        it uses the extended protocol, whose ``Parse`` message the server only accepts with
        one command (``42601``). So a typed, unused parameter is appended in a comment of its
        own line. SQLite: unchanged; ``sqlite3`` refuses a second statement itself.
        """

    @abstractmethod
    def in_transaction(self, connection: Any) -> bool:
        """Whether the driver connection behind *connection* is still inside its transaction.

        Read on the client (no round trip): ``execute_raw`` checks after the statement that it
        did not end the read-only transaction.
        """

    @abstractmethod
    def use_schema(self, connection: Any, schema: str) -> None:
        """Make unqualified table names of raw SQL resolve in *schema* for the transaction.

        Postgres: ``SET LOCAL search_path``; SQLite: nothing (one schema per file).

        Raises:
            ValueError: If *schema* is not a plain identifier.
        """

    def set_statement_timeout(self, connection: Any, milliseconds: int) -> None:
        """Abort a statement of the current transaction that runs longer than *milliseconds*.

        Postgres: ``SET LOCAL statement_timeout``. SQLite has no server-side timeout: the
        default does nothing.
        """
        return None

    def cypher_plan_settings(self, connection: Any) -> None:
        """Planner settings of the transaction of a translated Cypher call (WP14).

        Postgres, ``SET LOCAL``:

        * ``jit = off``: the planner's estimates for the statements of the translator
          (recursive CTEs, JSON functions) pass ``jit_above_cost`` easily, and compiling their
          large expressions took seconds: a guarded ``subgraph`` of 454 rows ran in 4.6 s,
          4.56 s of them in JIT, and in 4 ms without it.
        * ``cursor_tuple_fraction = 1``: the statement is read through a server-side cursor
          (``stream``), which Postgres plans for the first 10 % of the rows by default; the
          call reads all of them (up to ``max_rows + 1``), so plan for the whole result. With
          the default, the 1-row estimate of a recursive CTE whose start is correlated (option
          A (c), ``compile/paths.py``) led to nested loops with join filters: 172 ms instead
          of 47 ms on the synthetic graph of ``scripts/cypher_bench``.

        Scope: ``SET LOCAL`` lasts only for the transaction of this call. The server
        configuration, other transactions and ``execute_raw`` are not affected.

        Trade-off of ``cursor_tuple_fraction = 1``: it applies to every translated Cypher
        call, not only to the queries that motivated it. A call with a small ``max_rows``
        over a statement that could return very many rows would be better served by a
        fast-start plan; that case has not been measured. A ``LIMIT`` written in the query
        is not affected (the planner sees it). Revisit it if such calls turn out to be slow,
        and measure with ``scripts/cypher_bench`` before changing it.

        SQLite: nothing.
        """
        return None

    @abstractmethod
    def classify_error(self, exc: BaseException) -> ErrorKind | None:
        """Classify a driver (or SQLAlchemy-wrapped) exception; ``None`` if unrecognised."""

    @abstractmethod
    def migration_lock(self, connection: Any, *, schema: str = "") -> AbstractContextManager[None]:
        """Serialise concurrent migrations inside the caller's open transaction."""

    def max_concurrent_writes(self, requested: int) -> int:
        """How many write transactions of one operation may run at once (restore batches).

        Postgres runs what is asked; SQLite has a single writer, so one.
        """
        return max(1, requested)

    @abstractmethod
    def verbatim(self, statement: str) -> str:
        """Escape *statement* so ``exec_driver_sql`` sends it to the driver unchanged.

        Used by the migration runner: migration files are plain SQL, and some drivers
        (psycopg) interpret ``%`` in a statement even when no parameters are passed.
        """

    @staticmethod
    def validate_identifier(name: str) -> str:
        """Return *name* if it is a plain SQL identifier.

        Raises:
            ValueError: If it does not match ``^[A-Za-z_][A-Za-z0-9_]*$``.
        """
        if not isinstance(name, str) or not _IDENTIFIER_RE.match(name):
            raise ValueError(f"Invalid SQL identifier: {name!r}")
        return name

    # ── Cypher translator (cypher/compile/expressions.py) ────────────────────
    #
    # A Cypher value whose type is only known at run time (``DYNAMIC``: a property in
    # ``props``, a list element, a map value) is a JSON value: ``jsonb`` in Postgres, JSON
    # *text* in SQLite, always taken with ``->`` (never ``json_extract`` / ``->>``, which return
    # native SQL values; 00-maestro 4.1 rule 4). Cypher ``null`` is SQL ``NULL``. The helpers
    # below take and return SQL expressions only: nothing depends on the value of a bound
    # parameter (D21). Keys are validated identifiers or SQL expressions.

    supports_postgres_only_cypher: ClassVar[bool] = False
    """Whether the Cypher constructs the plan keeps to Postgres compile here (``reduce()``,
    00-maestro 4.4; ``LATERAL`` joins for ``OPTIONAL MATCH``, 4.3)."""

    @asynccontextmanager
    async def async_read_only(self, connection: Any) -> AsyncIterator[None]:
        """:meth:`read_only` for an ``AsyncConnection`` (same SQL, run through ``run_sync``)."""
        holder: list[AbstractContextManager[None]] = []

        def enter(sync_connection: Any) -> None:
            manager = self.read_only(sync_connection)
            manager.__enter__()
            holder.append(manager)

        def exit_(sync_connection: Any, exc_info: Any) -> None:
            holder[0].__exit__(*exc_info)

        await connection.run_sync(enter)
        try:
            yield
        except BaseException:
            await connection.run_sync(exit_, sys.exc_info())
            raise
        else:
            await connection.run_sync(exit_, (None, None, None))

    @asynccontextmanager
    async def async_call_guard(self, connection: Any, deadline: float | None) -> AsyncIterator[Any]:
        """Bound the work of one ``execute_cypher`` call on *connection* (an
        ``AsyncConnection``) by *deadline* (``time.monotonic()``; ``None``: no deadline).

        Yields an object with ``expired`` (the deadline stopped the work) and ``costly`` (a
        ``=~`` refused as too costly: its message, or ``None``), read by ``cypher/run.py`` to
        report the engine error as a timeout or a ``limits`` error. Postgres: nothing to do
        (``statement_timeout`` and the cancellation of the call bound it).
        """
        yield _NO_CALL_STATE

    def check_cypher_support(self) -> None:
        """Raise if this engine cannot run translated Cypher (D22). Postgres: always can.

        Raises:
            UnsupportedOperationError: SQLite older than 3.38.
        """
        return None

    def cypher_ordered_aggregates(self) -> bool:
        """Whether an aggregate may carry ``ORDER BY`` (D13; SQLite 3.44+)."""
        return True

    def meets_sqlite_version(self, version: tuple[int, int]) -> bool:
        """Whether this engine has what SQLite *version* has (Postgres: always)."""
        return True

    @abstractmethod
    def list_column_json(self, column: Any) -> ColumnElement:
        """A list column (``list_type``) as a JSON array."""

    @abstractmethod
    def json_null(self) -> ColumnElement:
        """A typed SQL ``NULL`` usable wherever a JSON value is expected."""

    @abstractmethod
    def json_value(self, value: Any, key: str | ColumnElement) -> ColumnElement:
        """The JSON value of a top-level *key* of the JSON object *value* (``NULL`` if absent).

        *key* is a validated identifier (``str``) or a text SQL expression (dynamic key).
        Postgres ``value -> key``; SQLite ``value -> '$."key"'``.
        """

    @abstractmethod
    def json_nullif(self, value: Any) -> ColumnElement:
        """*value* with a JSON ``null`` turned into SQL ``NULL`` (Cypher has one null)."""

    @abstractmethod
    def value_kind(self, value: Any) -> ColumnElement:
        """Kind of a JSON value: ``string``, ``number``, ``boolean``, ``array``, ``object``,
        ``null``; SQL ``NULL`` for SQL ``NULL``."""

    @abstractmethod
    def value_text(self, value: Any) -> ColumnElement:
        """The text of a JSON string, else ``NULL``."""

    @abstractmethod
    def value_number(self, value: Any) -> ColumnElement:
        """The value of a JSON number (integer or float), else ``NULL``."""

    @abstractmethod
    def value_integer(self, value: Any) -> ColumnElement:
        """The value of a JSON number written as an integer (``2``, not ``2.0``), else ``NULL``."""

    @abstractmethod
    def value_bool(self, value: Any) -> ColumnElement:
        """The value of a JSON boolean, else ``NULL``."""

    @abstractmethod
    def to_json_value(self, value: Any, kind: JsonScalarKind) -> ColumnElement:
        """The JSON value of a native SQL value of *kind* (SQL ``NULL`` stays ``NULL``)."""

    def json_embed(self, value: Any) -> ColumnElement:
        """*value* (a JSON value) ready to be an element of a JSON array or object."""
        return value

    @abstractmethod
    def _json_array_call(self, items: Sequence[Any]) -> ColumnElement:
        """One ``json_build_array`` / ``json_array`` call (at most 100 items)."""

    def json_array(self, items: Sequence[Any]) -> ColumnElement:
        """A JSON array of the JSON values *items*, in order."""
        chunks = [
            self._json_array_call(items[i : i + _JSON_ARGS_PER_CALL])
            for i in range(0, len(items), _JSON_ARGS_PER_CALL)
        ] or [self._json_array_call(())]
        result = chunks[0]
        for chunk in chunks[1:]:
            result = self.json_concat(result, chunk)
        return result

    @abstractmethod
    def json_object(self, pairs: Sequence[tuple[str, Any]]) -> ColumnElement:
        """A JSON object of ``(validated key, JSON value)`` pairs, in order."""

    @abstractmethod
    def json_set_key(self, obj: Any, key: str, value: Any) -> ColumnElement:
        """The JSON object *obj* with *key* (validated) set to the JSON *value* (``null`` kept)."""

    @staticmethod
    def _reference_tag(tag: str, suffix: str = "") -> ColumnElement:
        """The bound parameter of the key of *tag* (``tag:<nonce>``, see
        ``_REFERENCE_KEY_PARAMS``); with *suffix*, of a SQLite JSON path into it."""
        if tag not in _REFERENCE_TAGS:
            raise ValueError(f"not a reference tag: {tag!r}")
        return sa.bindparam(f"{_REFERENCE_KEY_PARAMS[tag]}{suffix}", type_=sa.Text)

    @staticmethod
    def _reference_path(tag: str, position: int | None) -> ColumnElement:
        """The bound JSON path ``$."<key of tag>"`` (``[position]``) of a reference."""
        if position is None:
            return Dialect._reference_tag(tag, "_path")
        if position not in _REFERENCE_POSITIONS:
            raise ValueError(f"no bound path for reference position {position!r}")
        return Dialect._reference_tag(tag, f"_{position}")

    @abstractmethod
    def json_reference(self, tag: str, items: Sequence[Any]) -> ColumnElement:
        """``{tag:<nonce>: [items...]}``: the JSON reference of an entity (00-maestro 4.6.1).

        *tag* is one of ``"$n"``, ``"$r"``, ``"$p"`` (a fixed key of the translator, never a
        property name: those are validated identifiers); the key is bound with the nonce of
        the execution (``reference_parameters``); *items* are JSON values.
        """

    @abstractmethod
    def reference_item(self, value: Any, tag: str, position: int) -> ColumnElement:
        """Item *position* (a constant of the translator) of the JSON reference *value*
        (``{tag: [...]}``, :meth:`json_reference`), as a JSON value; ``NULL`` when *value* is
        not such a reference."""

    @abstractmethod
    def reference_text(self, value: Any, tag: str, position: int) -> ColumnElement:
        """Item *position* of the JSON reference *value* as text: the label / key of a node
        reference, the ``_tbl`` of a relationship (always JSON strings); ``NULL`` when *value*
        is not such a reference. ``value_text(reference_item(...))`` in one operator (WP14:
        it is read once per candidate table of a list element)."""

    @abstractmethod
    def reference_items(self, value: Any, tag: str) -> ColumnElement:
        """The array of the JSON reference *value* (``{tag: [...]}``: the elements of a path
        ``{"$p": [...]}``), as a JSON value; ``NULL`` when *value* is not such a reference."""

    def _document_pairs(self, table: Any) -> list[tuple[str, ColumnElement]]:
        """``(property, JSON value)`` of every typed property column of a node table (alias)."""
        from scinr.newton.sql.tables import TYPED_COLUMNS  # tables never imports the dialect

        base = table if isinstance(table, Table) else table.element
        properties = TYPED_COLUMNS[base.name]
        pairs: list[tuple[str, ColumnElement]] = []
        for column in base.columns:  # table order: the SQL does not depend on set order
            if column.name not in properties:
                continue
            value, column_type = table.c[column.name], column.type
            if isinstance(column_type, sa.JSON):  # a list column (JsonList)
                pairs.append((column.name, self.list_column_json(value)))
                continue
            kind: JsonScalarKind
            if isinstance(column_type, sa.Boolean):
                kind = "boolean"
            elif isinstance(column_type, sa.Integer):
                kind = "integer"
            elif isinstance(column_type, sa.Float):
                kind = "float"
            elif isinstance(column_type, sa.String):
                kind = "string"
            else:
                raise TypeError(f"column {base.name}.{column.name} has no JSON kind")
            pairs.append((column.name, self.to_json_value(value, kind)))
        return pairs

    @abstractmethod
    def node_document(self, table: Any) -> ColumnElement:
        """JSON object with **every** property of the node of a row of *table* (a node table
        or an alias of one): its non-null typed property columns, then ``props``.

        Postgres ``jsonb_strip_nulls(jsonb_build_object('col', col, ...)) || props``; SQLite
        ``json_patch(json_patch('{}', json_object('col', col, ...)), props)`` (the inner
        patch drops the nulls). 00-maestro 4.2, ``any_node``.
        """

    @abstractmethod
    def json_equal(self, left: Any, right: Any) -> ColumnElement:
        """Equality of two JSON values (lists, maps)."""

    @abstractmethod
    def json_array_length(self, value: Any) -> ColumnElement:
        """Number of elements of a JSON array."""

    @abstractmethod
    def json_concat(self, left: Any, right: Any) -> ColumnElement:
        """Concatenation of two JSON arrays."""

    @abstractmethod
    def json_append(self, array: Any, items: Sequence[Any]) -> ColumnElement:
        """The JSON array *array* with the JSON values *items* appended, in order (the step of
        a recursive CTE that accumulates a path, 00-maestro 4.5)."""

    @abstractmethod
    def json_tagged(self, tag: str, array: Any) -> ColumnElement:
        """``{tag: array}`` for a JSON array computed in SQL (:meth:`json_reference` with the
        items already in an array): ``{"$p": [...]}`` of a path."""

    @abstractmethod
    def trail_empty(self) -> ColumnElement:
        """An empty list of text tokens (the relationships a path has used, 00-maestro 4.5):
        Postgres ``text[]``, SQLite a JSON array."""

    @abstractmethod
    def trail_add(self, trail: Any, token: Any) -> ColumnElement:
        """*trail* (:meth:`trail_empty`) with the text *token* appended."""

    @abstractmethod
    def trail_has(self, trail: Any, token: Any) -> ColumnElement:
        """Whether the text *token* is in *trail* (two-valued for non-null operands). The
        tokens never hold a double quote or a backslash (``<tbl>:<id>``)."""

    @abstractmethod
    def json_index(self, value: Any, index: Any) -> ColumnElement:
        """Element *index* (SQL integer; negative counts from the end) of a JSON array, as JSON;
        ``NULL`` out of range. A JSON ``null`` element is SQL ``NULL``."""

    @abstractmethod
    def json_elements(self, value: Any, name: str) -> tuple[Any, ColumnElement, ColumnElement]:
        """``(from_clause, element, position)`` of the elements of the JSON array *value*.

        *element* is the JSON value of each element (JSON ``null`` -> SQL ``NULL``),
        *position* its 0-based index. *name* is the (unique) alias of the FROM item. *value*
        must be an array or ``NULL``.
        """

    @abstractmethod
    def json_agg_ordered(self, select: Select, value: Any, *order: Any) -> ColumnElement:
        """Scalar subquery: JSON array of *value* over the rows of *select*, ordered by *order*.

        *select* carries the FROM and WHERE; its columns are replaced. ``[]`` when no row.
        Nulls are kept (list comprehension semantics). No *order*: the rows in any order
        (``COLLECT {}`` without ``ORDER BY``).
        """

    @abstractmethod
    def json_agg(
        self, value: Any, *, distinct: bool = False, order_by: Sequence[Any] = ()
    ) -> ColumnElement:
        """Aggregate (``collect``): JSON array of the non-null JSON *value*; ``[]`` when none.

        Raises:
            CypherUnsupportedError: ``order_by`` without :meth:`cypher_ordered_aggregates`.
        """

    @abstractmethod
    def json_keys(self, value: Any) -> ColumnElement:
        """JSON array of the keys of the JSON object *value*."""

    @abstractmethod
    def json_member_count(self, value: Any, ignore: Sequence[str] = ()) -> ColumnElement:
        """Scalar subquery: how many members of the JSON object *value* are not a JSON
        ``null`` and whose key is not in *ignore*. Correlated with the row of *value*."""

    @abstractmethod
    def json_number_text(self, value: Any) -> ColumnElement:
        """A JSON number as text, as written (``1`` / ``1.5`` / ``2.0``)."""

    @abstractmethod
    def float_text(self, value: Any) -> ColumnElement:
        """A float as Cypher ``toString`` writes it (``1.0``, ``1.5``, ``Infinity``)."""

    @abstractmethod
    def text_lower(self, value: Any) -> ColumnElement:
        """Lower case, Unicode aware."""

    @abstractmethod
    def text_upper(self, value: Any) -> ColumnElement:
        """Upper case, Unicode aware."""

    @abstractmethod
    def text_reverse(self, value: Any, name: str) -> ColumnElement:
        """The characters of a text in reverse order (*name*: unique alias for a CTE)."""

    @abstractmethod
    def text_split(self, value: Any, delimiter: Any, name: str) -> ColumnElement:
        """JSON array of the parts of *value* split on *delimiter*; ``NULL`` for an empty
        delimiter. *name*: unique alias for a CTE."""

    @abstractmethod
    def round_to(self, value: Any, digits: Any) -> ColumnElement:
        """*value* rounded to *digits* decimals, half away from zero, as a float."""

    def str_starts_with(self, text: Any, prefix: Any) -> ColumnElement:
        """Predicate: *text* starts with *prefix* (case sensitive; ``''`` always matches)."""
        return sa.func.substr(text, 1, sa.func.length(prefix)) == prefix

    def str_ends_with(self, text: Any, suffix: Any) -> ColumnElement:
        """Predicate: *text* ends with *suffix* (case sensitive; ``''`` always matches)."""
        start = sa.func.length(text) - sa.func.length(suffix) + 1
        return sa.and_(
            sa.func.length(text) >= sa.func.length(suffix),
            sa.func.substr(text, start) == suffix,
        )

    @abstractmethod
    def str_contains(self, text: Any, needle: Any) -> ColumnElement:
        """Predicate: *text* contains *needle* (case sensitive; ``''`` always matches)."""

    def kind_rank(self, value: Any) -> ColumnElement:
        """Rank of a JSON value in the global ordering of Cypher (``NULL`` for null)."""
        kind = self.value_kind(value)
        return sa.case(*((kind == k, sa.literal(r, sa.Integer)) for k, r in _KIND_RANK))

    def order_dynamic(self, value: Any, *, desc: bool = False) -> tuple[ColumnElement, ...]:
        """ORDER BY elements for a JSON value: by type rank (00-maestro 4.7), then by value.

        Strings by code point, numbers by value, ``false < true``; nulls last (asc) / first
        (desc). Two lists or two maps are not ordered among themselves.
        """
        return (
            self.order_value(self.kind_rank(value), desc=desc),
            self.order_text(self.value_text(value), desc=desc),
            self.order_value(self.value_number(value), desc=desc),
            self.order_value(self.value_bool(value), desc=desc),
        )


class PostgresDialect(Dialect):
    """Postgres 14+ through psycopg 3. No extension is required."""

    name = "postgres"
    json_type = JSONB(none_as_null=True)
    list_type = ARRAY(sa.Text())
    recursive_branches = False
    fence_rejoined_unions = False
    nested_comments = True
    raw_refused_keywords = frozenset(
        {
            # transaction control
            "ABORT", "BEGIN", "COMMIT", "END", "PREPARE", "RELEASE", "ROLLBACK", "SAVEPOINT",
            "START",
            # session state (SET ROLE, SET SESSION AUTHORIZATION, search_path, ...)
            "DEALLOCATE", "DISCARD", "EXECUTE", "LISTEN", "LOAD", "RESET", "SET", "UNLISTEN",
            # cursors, procedural code, COPY, explicit locks
            "CALL", "CLOSE", "COPY", "DECLARE", "DO", "FETCH", "LOCK", "MOVE",
        }
    )  # fmt: skip

    def __init__(self, fulltext_config: str = "simple") -> None:
        self.fulltext_config = self.validate_identifier(fulltext_config)

    def sync_url(self, url: str) -> str:
        return self._with_driver(url, "postgresql+psycopg")

    def async_url(self, url: str) -> str:
        return self._with_driver(url, "postgresql+psycopg")

    def engine_kwargs(self, pool_size: int) -> dict[str, Any]:
        return {"pool_size": pool_size, "max_overflow": pool_size, "pool_pre_ping": True}

    def on_connect(self, dbapi_connection: Any) -> None:
        return None

    def on_begin(self, connection: Any) -> None:
        return None

    def schema_translate_map(self, schema: str) -> dict[str | None, str | None]:
        return {None: schema}

    def insert(self, table: Table) -> Insert:
        return postgresql.insert(table)

    def append_unique(self, column: Any, value: Any) -> ColumnElement:
        empty = sa.cast(sa.literal("{}"), self.list_type)
        current = sa.func.coalesce(column, empty)
        item = _expr(value, sa.Text)
        return sa.case(
            (item.is_(None), current),
            (item == sa.any_(current), column),
            else_=sa.func.array_append(current, item),
        )

    def json_set_keys(self, column: Any, values: dict[str, Any]) -> ColumnElement:
        _validated_json_keys(list(values))
        if any(v is None for v in values.values()):
            raise ValueError("json_set_keys cannot store null: use json_remove_keys")
        empty = sa.cast(sa.literal("{}"), self.json_type)
        patch = sa.cast(sa.literal(json.dumps(values)), self.json_type)
        return sa.func.coalesce(column, empty).op("||", return_type=self.json_type)(patch)

    def json_remove_keys(self, column: Any, keys: Sequence[str]) -> ColumnElement:
        if not keys:
            return column
        names = sa.literal(_validated_json_keys(keys), ARRAY(sa.Text()))
        return column.op("-", return_type=self.json_type)(names)

    def json_get(self, column: Any, key: str) -> ColumnElement:
        key = self.validate_identifier(key)
        return column.op("->", return_type=self.json_type)(sa.literal(key, sa.Text))

    def json_text(self, column: Any, key: str) -> ColumnElement:
        key = self.validate_identifier(key)
        return column.op("->>", return_type=sa.Text)(sa.literal(key, sa.Text))

    def json_kind(self, column: Any, key: str) -> ColumnElement:
        return sa.func.jsonb_typeof(self.json_get(column, key), type_=sa.Text)

    def json_number(self, column: Any, key: str) -> ColumnElement:
        kind = self.json_kind(column, key)
        return sa.case((kind == "number", sa.cast(self.json_text(column, key), sa.Float)))

    def json_bool(self, column: Any, key: str) -> ColumnElement:
        kind = self.json_kind(column, key)
        return sa.case((kind == "boolean", sa.cast(self.json_text(column, key), sa.Boolean)))

    def instance_key_index_sql(self, prop: str, *, schema: str) -> str:
        prop = self.validate_identifier(prop)
        schema = self.validate_identifier(schema)
        return (
            f'CREATE INDEX IF NOT EXISTS "model_instances_key_{prop}" '
            f"ON \"{schema}\".model_instances (tenant_id, (props->>'{prop}'))"
        )

    def list_contains(self, column: Any, value: Any) -> ColumnElement:
        return _expr(value, sa.Text) == sa.any_(column)

    def list_overlaps(self, column: Any, values: Sequence[str]) -> ColumnElement:
        return column.op("&&", return_type=sa.Boolean)(sa.literal(list(values), self.list_type))

    def contains_ci(self, column: Any, needle: Any) -> ColumnElement:
        return sa.func.strpos(sa.func.lower(column), sa.func.lower(_expr(needle, sa.Text))) > 0

    def regex_match(self, column: Any, pattern: Any) -> ColumnElement:
        return column.op("~", return_type=sa.Boolean)(_expr(pattern, sa.Text))

    def regex_full_match(self, column: Any, pattern: Any) -> ColumnElement:
        # An ARE takes its embedded options only at its very start, so a leading Java flag
        # group moves before the anchors (and maps to them): Java's default (``.`` without
        # newline, ``^``/``$`` at the ends) is ARE ``p``; ``(?s)`` is ``s``; ``(?m)`` is
        # ``n``; both are ``w``; ``i`` and ``x`` stay. ``\A``/``\Z`` anchor the whole text
        # whatever the mode. Built in SQL: the pattern may be a parameter (D21).
        pattern = _expr(pattern, sa.Text)
        flags = sa.func.coalesce(
            sa.func.substring(pattern, sa.literal(r"^\(\?([a-zA-Z]+)\)", sa.Text)),
            sa.literal("", sa.Text),
        )
        length = sa.func.length(flags)
        body = sa.case(
            (length == 0, pattern), else_=sa.func.substr(pattern, length + 4, type_=sa.Text)
        )

        def has(flag: str) -> Any:
            return sa.func.strpos(flags, sa.literal(flag, sa.Text)) > 0

        mode = sa.case(
            (sa.and_(has("m"), has("s")), sa.literal("w", sa.Text)),
            (has("m"), sa.literal("n", sa.Text)),
            (has("s"), sa.literal("s", sa.Text)),
            else_=sa.literal("p", sa.Text),
        )

        # The body is checked on its own too: wrapped, an unbalanced body such as ``a)|(b``
        # would balance and escape the anchors (``\A(?:a)|(b)\Z``: "axyz" matched), where
        # Neo4j (and SQLite) report a syntax error. ``substring('' from body)`` compiles the
        # body alone (an invalid one raises) and is always ``''`` or ``NULL``: appended
        # through coalesce it adds nothing to the regex, and it is evaluated whenever the
        # regex is (a string concatenation evaluates all its operands).
        def concat(*parts: Any) -> Any:
            joined = parts[0]
            for part in parts[1:]:
                joined = joined.op("||", return_type=sa.Text)(part)
            return joined

        expanded = sa.case((has("x"), sa.literal("(?x)", sa.Text)), else_=sa.literal("", sa.Text))
        check = sa.func.coalesce(  # only (?x) changes what is balanced (comments, spaces)
            sa.func.substring(sa.literal("", sa.Text), concat(expanded, body), type_=sa.Text),
            sa.literal("", sa.Text),
        )
        full = concat(
            sa.literal("(?", sa.Text),
            mode,
            sa.case((has("i"), sa.literal("i", sa.Text)), else_=sa.literal("", sa.Text)),
            sa.case((has("x"), sa.literal("x", sa.Text)), else_=sa.literal("", sa.Text)),
            sa.literal(r")\A(?:", sa.Text),
            body,  # NULL pattern: NULL regex (|| propagates it; concat() would drop it)
            sa.literal(r")\Z", sa.Text),
            check,
        )
        return column.op("~", return_type=sa.Boolean)(full)

    def text_cmp(self, column: Any) -> ColumnElement:
        return sa.collate(column, "C")

    def order_text(self, column: Any, *, desc: bool = False) -> ColumnElement:
        return self.order_value(sa.collate(column, "C"), desc=desc)

    def _tsquery(self, query: str) -> ColumnElement:
        config = sa.cast(sa.literal(self.fulltext_config), REGCONFIG)
        return sa.func.websearch_to_tsquery(config, sa.literal(query, sa.Text))

    @staticmethod
    def _tsvector(field: FulltextField) -> ColumnElement:
        return sa.column(f"_fts_{Dialect.validate_identifier(field)}", postgresql.TSVECTOR)

    def fulltext_match(self, field: FulltextField, query: str) -> ColumnElement:
        return self._tsvector(field).op("@@", return_type=sa.Boolean)(self._tsquery(query))

    def fulltext_score(self, field: FulltextField, query: str) -> ColumnElement:
        return sa.func.ts_rank(self._tsvector(field), self._tsquery(query), type_=sa.Float)

    def fulltext_units(self, field: FulltextField, query: str) -> Select:
        from scinr.newton.sql.tables import info_units

        return sa.select(
            info_units.c.uid.label("uid"), self.fulltext_score(field, query).label("score")
        ).where(self.fulltext_match(field, query))

    def verbatim(self, statement: str) -> str:
        return statement.replace("%", "%%")

    @contextmanager
    def read_only(self, connection: Any) -> Iterator[None]:
        connection.exec_driver_sql("SET TRANSACTION READ ONLY")
        yield

    def single_statement(self, query: str, params: dict[str, Any]) -> str:
        # An int is dumped with a type (int2), so the server accepts the parameter although
        # no expression uses it; a str would be sent as "unknown" and refused. The newline
        # keeps the marker out of a trailing "--" comment of the query (it would still count:
        # psycopg finds the placeholder anywhere in the text).
        params[_PG_SINGLE_STATEMENT_PARAM] = 1
        return f"{query}\n-- :{_PG_SINGLE_STATEMENT_PARAM}"

    def in_transaction(self, connection: Any) -> bool:
        from psycopg.pq import TransactionStatus

        info = connection.connection.driver_connection.info
        return bool(info.transaction_status == TransactionStatus.INTRANS)

    def use_schema(self, connection: Any, schema: str) -> None:
        connection.exec_driver_sql(f'SET LOCAL search_path TO "{self.validate_identifier(schema)}"')

    def set_statement_timeout(self, connection: Any, milliseconds: int) -> None:
        # An int formatted by us: never text from the caller.
        connection.exec_driver_sql(f"SET LOCAL statement_timeout = {int(milliseconds)}")

    def cypher_plan_settings(self, connection: Any) -> None:
        connection.exec_driver_sql("SET LOCAL jit = off")
        connection.exec_driver_sql("SET LOCAL cursor_tuple_fraction = 1")

    def classify_error(self, exc: BaseException) -> ErrorKind | None:
        orig = _unwrap(exc)
        state = getattr(orig, "sqlstate", None)
        if isinstance(state, str) and state:
            if state in _PG_TRANSIENT_STATES:
                return "transient"
            if state == _PG_PROTOCOL_VIOLATION and _PG_QUERY_WAIT_TIMEOUT in str(orig):
                return "transient"
            if state == "23505":
                return "unique_violation"
            if state == "42501":
                return "access_denied"
            if state in _PG_AUTH_STATES:
                return "authentication"
            if state.startswith("53"):
                return "resource"
            if state.startswith("08") or state in _PG_CONNECTION_STATES:
                return "connection"
            return None
        is_psycopg = type(orig).__module__.startswith("psycopg")
        if is_psycopg and "OperationalError" in _mro_names(orig):
            # A failed connect has no SQLSTATE: libpq only reports the server's message.
            message = str(orig).lower()
            if any(marker in message for marker in _PG_AUTH_MESSAGES):
                return "authentication"
            return "connection"
        return None

    @contextmanager
    def migration_lock(self, connection: Any, *, schema: str = "") -> Iterator[None]:
        key = sa.literal("newton:", sa.Text) + sa.literal(schema, sa.Text)
        connection.execute(sa.select(sa.func.pg_advisory_xact_lock(sa.func.hashtext(key))))
        yield  # transaction-level lock: released by the caller's commit or rollback

    # ── Cypher translator ────────────────────────────────────────────────────

    supports_postgres_only_cypher = True

    def _jsonb(self, text: str) -> ColumnElement:
        return sa.cast(sa.literal(text, sa.Text), self.json_type)

    def _scalar_text(self, value: Any) -> ColumnElement:
        """``value #>> '{}'``: the text of a scalar ``jsonb``."""
        empty_path = sa.cast(sa.literal("{}", sa.Text), ARRAY(sa.Text()))
        return _json_op(value, "#>>", sa.Text, empty_path)

    def list_column_json(self, column: Any) -> ColumnElement:
        return sa.func.to_jsonb(column, type_=self.json_type)

    def json_null(self) -> ColumnElement:
        return sa.cast(sa.null(), self.json_type)

    def json_value(self, value: Any, key: str | ColumnElement) -> ColumnElement:
        if isinstance(key, str):
            key = sa.literal(self.validate_identifier(key), sa.Text)
        return _json_op(value, "->", self.json_type, sa.cast(key, sa.Text))

    def json_nullif(self, value: Any) -> ColumnElement:
        return sa.func.nullif(value, self._jsonb("null"), type_=self.json_type)

    def value_kind(self, value: Any) -> ColumnElement:
        return sa.func.jsonb_typeof(value, type_=sa.Text)

    def value_text(self, value: Any) -> ColumnElement:
        return sa.case((self.value_kind(value) == "string", self._scalar_text(value)))

    def value_number(self, value: Any) -> ColumnElement:
        return sa.case(
            (self.value_kind(value) == "number", sa.cast(self._scalar_text(value), sa.Float))
        )

    def value_integer(self, value: Any) -> ColumnElement:
        text = self._scalar_text(value)
        integral = sa.func.scale(sa.cast(text, sa.Numeric)) == 0
        # Nested CASE: the cast to numeric must never run on a non-number.
        return sa.case(
            (
                self.value_kind(value) == "number",
                sa.case((integral, sa.cast(text, sa.BigInteger))),
            )
        )

    def value_bool(self, value: Any) -> ColumnElement:
        return sa.case(
            (self.value_kind(value) == "boolean", sa.cast(self._scalar_text(value), sa.Boolean))
        )

    def to_json_value(self, value: Any, kind: JsonScalarKind) -> ColumnElement:
        sql_type = {
            "string": sa.Text,
            "integer": sa.BigInteger,
            "float": sa.Float,
            "boolean": sa.Boolean,
        }[kind]
        cast = sa.cast(value, sql_type)
        jsonb = sa.func.to_jsonb(cast, type_=self.json_type)
        if kind != "float":
            return jsonb
        # to_jsonb(2.0::float8) is 2, which reads back as an integer: an integral finite float
        # is written with ".0" (jsonb keeps the scale, so value_integer still says "not integer").
        finite = sa.func.abs(cast) < sa.literal(float("inf"), sa.Float)
        integral = sa.and_(finite, cast == sa.func.trunc(cast))
        # float8 -> text is the shortest exact form (extra_float_digits >= 1, the default);
        # float8 -> numeric directly would keep only 15 digits.
        digits = sa.cast(sa.cast(sa.cast(cast, sa.Text), sa.Numeric), sa.Text)
        text = digits + sa.literal(".0", sa.Text)
        return sa.case((integral, sa.cast(text, self.json_type)), else_=jsonb)

    def _json_array_call(self, items: Sequence[Any]) -> ColumnElement:
        return sa.func.jsonb_build_array(*items, type_=self.json_type)

    def json_object(self, pairs: Sequence[tuple[str, Any]]) -> ColumnElement:
        half = _JSON_ARGS_PER_CALL // 2
        chunks = [pairs[i : i + half] for i in range(0, len(pairs), half)] or [()]
        result: ColumnElement | None = None
        for chunk in chunks:
            args: list[Any] = []
            for key, value in chunk:
                args.extend((sa.literal(self.validate_identifier(key), sa.Text), value))
            built = sa.func.jsonb_build_object(*args, type_=self.json_type)
            result = built if result is None else result.op("||", return_type=self.json_type)(built)
        assert result is not None
        return result

    def json_set_key(self, obj: Any, key: str, value: Any) -> ColumnElement:
        return obj.op("||", return_type=self.json_type)(self.json_object([(key, value)]))

    def json_reference(self, tag: str, items: Sequence[Any]) -> ColumnElement:
        return sa.func.jsonb_build_object(
            self._reference_tag(tag), self.json_array(items), type_=self.json_type
        )

    def reference_item(self, value: Any, tag: str, position: int) -> ColumnElement:
        items = _json_op(value, "->", self.json_type, self._reference_tag(tag))
        return _json_op(items, "->", self.json_type, sa.literal(int(position), sa.Integer))

    def reference_text(self, value: Any, tag: str, position: int) -> ColumnElement:
        items = _json_op(value, "->", self.json_type, self._reference_tag(tag))
        return _json_op(items, "->>", sa.Text, sa.literal(int(position), sa.Integer))

    def reference_items(self, value: Any, tag: str) -> ColumnElement:
        items = _json_op(value, "->", self.json_type, self._reference_tag(tag))
        return sa.case((sa.func.jsonb_typeof(items) == "array", items))

    def node_document(self, table: Any) -> ColumnElement:
        typed = sa.func.jsonb_strip_nulls(
            self.json_object(self._document_pairs(table)), type_=self.json_type
        )
        return typed.op("||", return_type=self.json_type)(table.c.props)

    def json_equal(self, left: Any, right: Any) -> ColumnElement:
        # jsonb ``=`` is Cypher equality (numbers by value, keys in any order) except for a
        # null inside: Cypher gives null for ``[1, null] = [1, null]`` (WP12), so two equal
        # values holding a null give NULL. Two different values give false even when Cypher
        # would give null (``[1, null] = [1, 2]``): a listed difference of WP12.
        same = left.op("=", return_type=sa.Boolean)(right)
        has_null = sa.func.jsonb_path_exists(
            left,
            sa.cast(sa.literal("strict $.** ? (@ == null)", sa.Text), postgresql.JSONPATH),
            type_=sa.Boolean,
        )
        return sa.case(
            (same, sa.case((has_null, sa.null()), else_=sa.true())),
            (sa.not_(same), sa.false()),
        )

    def json_array_length(self, value: Any) -> ColumnElement:
        return sa.func.jsonb_array_length(value, type_=sa.BigInteger)

    def json_concat(self, left: Any, right: Any) -> ColumnElement:
        return left.op("||", return_type=self.json_type)(right)

    def json_append(self, array: Any, items: Sequence[Any]) -> ColumnElement:
        return self.json_concat(array, self.json_array(items))

    def json_tagged(self, tag: str, array: Any) -> ColumnElement:
        return sa.func.jsonb_build_object(self._reference_tag(tag), array, type_=self.json_type)

    def trail_empty(self) -> ColumnElement:
        return sa.cast(sa.literal("{}", sa.Text), ARRAY(sa.Text()))

    def trail_add(self, trail: Any, token: Any) -> ColumnElement:
        return trail.op("||", return_type=ARRAY(sa.Text()))(sa.cast(token, sa.Text))

    def trail_has(self, trail: Any, token: Any) -> ColumnElement:
        return sa.cast(token, sa.Text) == sa.any_(trail)

    def json_index(self, value: Any, index: Any) -> ColumnElement:
        element = _json_op(value, "->", self.json_type, sa.cast(index, sa.Integer))
        return self.json_nullif(element)

    def json_elements(self, value: Any, name: str) -> tuple[Any, ColumnElement, ColumnElement]:
        items = (
            sa.func.jsonb_array_elements(value)
            .table_valued(sa.column("value", self.json_type), with_ordinality="ord")
            .render_derived()
            .alias(self.validate_identifier(name))
        )
        return items, self.json_nullif(items.c.value), items.c.ord - 1

    def json_agg_ordered(self, select: Select, value: Any, *order: Any) -> ColumnElement:
        aggregate = sa.func.jsonb_agg(value, type_=self.json_type)
        if order:
            aggregate = aggregate.aggregate_order_by(*order)
        result = sa.func.coalesce(aggregate, self._jsonb("[]"), type_=self.json_type)
        return select.with_only_columns(result).scalar_subquery()

    def json_agg(
        self, value: Any, *, distinct: bool = False, order_by: Sequence[Any] = ()
    ) -> ColumnElement:
        if distinct and order_by:
            raise CypherUnsupportedError(
                "collect(DISTINCT ...) after ORDER BY is not supported yet.", reason="phase_b"
            )
        argument = sa.distinct(value) if distinct else value
        aggregate = sa.func.jsonb_agg(argument, type_=self.json_type)
        if order_by:
            aggregate = aggregate.aggregate_order_by(*order_by)
        filtered = aggregate.filter(value.is_not(None))
        return sa.func.coalesce(filtered, self._jsonb("[]"), type_=self.json_type)

    def json_keys(self, value: Any) -> ColumnElement:
        keys = (
            sa.func.jsonb_object_keys(value)
            .table_valued(sa.column("k", sa.Text))
            .render_derived()
            .alias("__keys")
        )
        aggregate = sa.func.jsonb_agg(keys.c.k, type_=self.json_type)
        result = sa.func.coalesce(aggregate, self._jsonb("[]"), type_=self.json_type)
        return sa.select(result).select_from(keys).scalar_subquery()

    def json_member_count(self, value: Any, ignore: Sequence[str] = ()) -> ColumnElement:
        members = (
            sa.func.jsonb_each(value)
            .table_valued(sa.column("key", sa.Text), sa.column("value", self.json_type))
            .render_derived()
            .alias("__members")
        )
        conditions = [sa.func.jsonb_typeof(members.c.value) != "null"]
        if ignore:
            conditions.append(members.c.key.not_in(list(ignore)))
        return sa.select(sa.func.count()).select_from(members).where(*conditions).scalar_subquery()

    def json_number_text(self, value: Any) -> ColumnElement:
        return self._scalar_text(value)

    def float_text(self, value: Any) -> ColumnElement:
        integral = sa.and_(
            value == sa.func.trunc(value), sa.func.abs(value) < sa.literal(1e15, sa.Float)
        )
        whole = sa.cast(sa.cast(value, sa.BigInteger), sa.Text) + sa.literal(".0", sa.Text)
        return sa.case((integral, whole), else_=sa.cast(value, sa.Text))

    def text_lower(self, value: Any) -> ColumnElement:
        return sa.func.lower(value, type_=sa.Text)

    def text_upper(self, value: Any) -> ColumnElement:
        return sa.func.upper(value, type_=sa.Text)

    def text_reverse(self, value: Any, name: str) -> ColumnElement:
        return sa.func.reverse(value, type_=sa.Text)

    def text_split(self, value: Any, delimiter: Any, name: str) -> ColumnElement:
        parts = sa.func.to_jsonb(sa.func.string_to_array(value, delimiter), type_=self.json_type)
        return sa.case(
            (delimiter == "", self.json_null()),
            (value == "", sa.func.jsonb_build_array(sa.literal("", sa.Text))),
            else_=parts,
        )

    def round_to(self, value: Any, digits: Any) -> ColumnElement:
        rounded = sa.func.round(sa.cast(value, sa.Numeric), sa.cast(digits, sa.Integer))
        return sa.cast(rounded, sa.Float)

    def str_contains(self, text: Any, needle: Any) -> ColumnElement:
        return sa.func.strpos(text, needle) > 0


def _regexp(state: _SqliteCallState | None, pattern: Any, value: Any) -> int | None:
    """SQLite ``regexp(pattern, value)`` (the ``REGEXP`` operator): ``re.search`` with Python
    syntax, bounded by ``sql/_regex.py`` ``search`` (``re`` while its worst case is small, a
    non-backtracking automaton otherwise) and by the deadline of the call (*state*: the call
    state of the connection; ``None``: no deadline)."""
    from scinr.newton.sql._regex import RegexTimeout, RegexTooCostly, search

    if pattern is None or value is None:
        return None
    try:
        return 1 if search(pattern, str(value), state.deadline if state else None) else 0
    except RegexTimeout:
        if state is not None:
            state.expired = True
        raise
    except RegexTooCostly as exc:
        if state is not None:
            state.costly = str(exc)
        raise


def _cypher_equal(a: Any, b: Any) -> bool | None:
    """Cypher ``=`` of two decoded JSON values: numbers by value (``1 = 1.0``), maps whatever
    the order of their keys, a boolean never equal to a number, values of different types
    unequal; ``null`` when the result depends on a ``null`` (``[1, null] = [1, null]``)."""
    if a is None or b is None:
        return None
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b if isinstance(a, bool) and isinstance(b, bool) else False
    if isinstance(a, int | float) and isinstance(b, int | float):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        pairs = list(zip(a, b, strict=True))
    elif isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        pairs = [(a[k], b[k]) for k in a]
    else:
        return a == b if type(a) is type(b) else False
    result: bool | None = True
    for x, y in pairs:
        same = _cypher_equal(x, y)
        if same is False:
            return False
        if same is None:
            result = None
    return result


def _json_equal(left: Any, right: Any) -> int | None:
    """SQLite ``newton_json_equal(a, b)``: :func:`_cypher_equal` of two JSON texts (``NULL``
    for SQL ``NULL``). The JSON text of SQLite keeps ``1.0`` apart from ``1`` and the order of
    the keys of an object, so comparing the texts is not Cypher equality (WP12)."""
    if left is None or right is None:
        return None
    same = _cypher_equal(json.loads(left), json.loads(right))
    return None if same is None else int(same)


class _SqliteCallState:
    """What one call of ``execute_cypher`` tells the functions of a SQLite connection, and
    what they report back (``SqliteDialect.async_call_guard``)."""

    __slots__ = ("costly", "deadline", "expired")

    def __init__(self) -> None:
        self.deadline: float | None = None  # time.monotonic() after which work stops
        self.expired = False  # the deadline stopped a statement or a function
        self.costly: str | None = None  # why =~ refused a pattern / value pair

    def progress(self) -> int:
        """SQLite progress handler: non-zero interrupts the statement."""
        if self.deadline is not None and time.monotonic() > self.deadline:
            self.expired = True
            return 1
        return 0


#: Attribute of a DBAPI connection (``aiosqlite`` adapter) that holds its call state.
_CALL_STATE_ATTRIBUTE = "_newton_call_state"

#: SQLite virtual-machine steps between two calls of the progress handler (a deadline check
#: costs a ``time.monotonic()``; SQLite runs ~10^7-10^8 steps per second).
_PROGRESS_STEPS = 10_000


class _NoCallState:
    """The call state of an engine that needs none: nothing expires, nothing is refused."""

    expired = False
    costly: str | None = None


_NO_CALL_STATE = _NoCallState()


def _regex_full(state: _SqliteCallState, pattern: Any, value: Any) -> int | None:
    """Cypher ``=~`` (Java regular expressions): the whole value matches, with the bounds of
    ``sql/_regex.py`` (``re`` only when its worst case is small, a non-backtracking
    automaton otherwise, the deadline of the call; a long or unboundable pattern is
    refused: ``RegexTooCostly``)."""
    from scinr.newton.sql._regex import RegexTimeout, RegexTooCostly, full_match

    if pattern is None or value is None:
        return None
    try:
        return 1 if full_match(str(pattern), str(value), state.deadline) else 0
    except RegexTimeout:
        state.expired = True
        raise
    except RegexTooCostly as exc:
        state.costly = str(exc)
        raise


def _newton_lower(value: Any) -> Any:
    return value.lower() if isinstance(value, str) else value


def _newton_upper(value: Any) -> Any:
    return value.upper() if isinstance(value, str) else value


class SqliteDialect(Dialect):
    """SQLite 3.35+ through ``sqlite3`` (sync) and ``aiosqlite`` (async)."""

    name = "sqlite"
    json_type = sa.JSON(none_as_null=True)
    list_type = sa.JSON(none_as_null=True)
    recursive_branches = True
    fence_rejoined_unions = True
    # PRAGMA / ATTACH work under ``query_only`` and last beyond the transaction: a PRAGMA
    # changes the pooled connection (``query_only = OFF``, ``foreign_keys``) or the file
    # (``journal_mode``), ATTACH creates a file. Read a pragma with its table-valued
    # function instead (``SELECT * FROM pragma_table_info('documents')``).
    raw_refused_keywords = frozenset(
        {"ATTACH", "BEGIN", "COMMIT", "DETACH", "END", "PRAGMA", "RELEASE", "ROLLBACK",
         "SAVEPOINT", "VACUUM"}
    )  # fmt: skip

    def sync_url(self, url: str) -> str:
        return self._with_driver(url, "sqlite+pysqlite")

    def async_url(self, url: str) -> str:
        return self._with_driver(url, "sqlite+aiosqlite")

    def engine_kwargs(self, pool_size: int) -> dict[str, Any]:
        # isolation_level=None: the driver never opens transactions on its own, so the
        # ``begin`` event is the only place that starts one (SQLAlchemy's documented
        # recipe for ``BEGIN IMMEDIATE`` with pysqlite and aiosqlite).
        return {"connect_args": {"isolation_level": None}}

    def on_connect(self, dbapi_connection: Any) -> None:
        import sqlite3

        if sqlite3.sqlite_version_info < _MIN_SQLITE_VERSION:
            raise ConfigurationError(
                f"SQLite {sqlite3.sqlite_version} is too old: the SQL backend needs "
                f"{'.'.join(map(str, _MIN_SQLITE_VERSION))} or newer."
            )
        cursor = dbapi_connection.cursor()
        try:
            for pragma in (
                "PRAGMA journal_mode=WAL",
                "PRAGMA busy_timeout=30000",
                "PRAGMA synchronous=NORMAL",
                "PRAGMA foreign_keys=OFF",
            ):
                cursor.execute(pragma)
        finally:
            cursor.close()
        state = _SqliteCallState()
        dbapi_connection.create_function("regexp", 2, partial(_regexp, state), deterministic=True)
        # Kept on the aiosqlite connection (``driver_connection`` of the pool; the SQLAlchemy
        # adapter has __slots__). The synchronous engine (plain sqlite3) takes no attribute
        # and needs none: it never runs execute_cypher.
        driver = getattr(dbapi_connection, "_connection", None)
        try:
            setattr(driver, _CALL_STATE_ATTRIBUTE, state)
        except (AttributeError, TypeError):
            pass
        dbapi_connection.create_function(
            "newton_regex_full", 2, partial(_regex_full, state), deterministic=True
        )
        dbapi_connection.create_function("newton_json_equal", 2, _json_equal, deterministic=True)
        dbapi_connection.create_function("newton_lower", 1, _newton_lower, deterministic=True)
        dbapi_connection.create_function("newton_upper", 1, _newton_upper, deterministic=True)

    def on_begin(self, connection: Any) -> None:
        deferred = connection.get_execution_options().get(SQLITE_DEFERRED_OPTION, False)
        connection.exec_driver_sql("BEGIN" if deferred else "BEGIN IMMEDIATE")

    def schema_translate_map(self, schema: str) -> dict[str | None, str | None]:
        return {None: None}

    def insert(self, table: Table) -> Insert:
        return sqlite.insert(table)

    @staticmethod
    def _json_items(column: Any) -> Any:
        return sa.func.json_each(column).table_valued("value")

    def append_unique(self, column: Any, value: Any) -> ColumnElement:
        current = sa.func.coalesce(column, sa.literal("[]", sa.String))
        item = _expr(value, sa.Text)
        present = sa.exists().where(self._json_items(current).c.value == item)
        return sa.case(
            (item.is_(None), current),
            (present, column),
            else_=sa.func.json_insert(current, "$[#]", item),
        )

    def json_set_keys(self, column: Any, values: dict[str, Any]) -> ColumnElement:
        keys = _validated_json_keys(list(values))
        if any(v is None for v in values.values()):
            raise ValueError("json_set_keys cannot store null: use json_remove_keys")
        args: list[Any] = []
        for key in keys:
            args.append(f'$."{key}"')
            args.append(sa.func.json(json.dumps(values[key])))
        return sa.func.json_set(sa.func.coalesce(column, sa.literal("{}", sa.String)), *args)

    def json_remove_keys(self, column: Any, keys: Sequence[str]) -> ColumnElement:
        if not keys:
            return column
        paths = [f'$."{k}"' for k in _validated_json_keys(keys)]
        return sa.func.json_remove(column, *paths)

    def json_get(self, column: Any, key: str) -> ColumnElement:
        key = self.validate_identifier(key)
        return sa.func.json_extract(column, f'$."{key}"')

    def json_text(self, column: Any, key: str) -> ColumnElement:
        key = self.validate_identifier(key)
        return sa.func.json_extract(column, f'$."{key}"', type_=sa.Text)

    def _json_type(self, column: Any, key: str) -> ColumnElement:
        key = self.validate_identifier(key)
        return sa.func.json_type(column, f'$."{key}"', type_=sa.Text)

    def json_kind(self, column: Any, key: str) -> ColumnElement:
        native = self._json_type(column, key)
        return sa.case(
            (native.in_(("integer", "real")), "number"),
            (native.in_(("true", "false")), "boolean"),
            (native == "text", "string"),
            else_=native,
        )

    def json_number(self, column: Any, key: str) -> ColumnElement:
        native = self._json_type(column, key)
        return sa.case((native.in_(("integer", "real")), self.json_get(column, key)))

    def json_bool(self, column: Any, key: str) -> ColumnElement:
        native = self._json_type(column, key)
        return sa.case((native == "true", sa.true()), (native == "false", sa.false()))

    def instance_key_index_sql(self, prop: str, *, schema: str) -> str:
        prop = self.validate_identifier(prop)
        self.validate_identifier(schema)  # one schema per file: nothing to qualify
        return (
            f'CREATE INDEX IF NOT EXISTS "model_instances_key_{prop}" '
            f"ON model_instances (tenant_id, json_extract(props, '$.\"{prop}\"'))"
        )

    def list_contains(self, column: Any, value: Any) -> ColumnElement:
        return sa.exists().where(self._json_items(column).c.value == _expr(value, sa.Text))

    def list_overlaps(self, column: Any, values: Sequence[str]) -> ColumnElement:
        if not values:
            return sa.false()
        return sa.exists().where(self._json_items(column).c.value.in_(list(values)))

    def contains_ci(self, column: Any, needle: Any) -> ColumnElement:
        return sa.func.instr(sa.func.newton_lower(column), sa.func.newton_lower(_expr(needle))) > 0

    def regex_match(self, column: Any, pattern: Any) -> ColumnElement:
        return sa.func.regexp(_expr(pattern), column, type_=sa.Boolean)

    def regex_full_match(self, column: Any, pattern: Any) -> ColumnElement:
        return sa.func.newton_regex_full(_expr(pattern), column, type_=sa.Boolean)

    def text_cmp(self, column: Any) -> ColumnElement:
        return column  # SQLite compares text by bytes (BINARY collation)

    def order_text(self, column: Any, *, desc: bool = False) -> ColumnElement:
        return self.order_value(column, desc=desc)

    @staticmethod
    def _fts_table() -> ColumnElement:
        return sa.column(_SQLITE_FTS_TABLE)

    def fulltext_match(self, field: FulltextField, query: str) -> ColumnElement:
        expression = _fts5_query(query)
        if expression is None:
            return sa.false()
        column = self.validate_identifier(field)
        match = f"{{{column}}}: ({expression})"
        return self._fts_table().match(sa.literal(match, sa.Text))

    def fulltext_score(self, field: FulltextField, query: str) -> ColumnElement:
        self.validate_identifier(field)
        return -sa.func.bm25(self._fts_table(), type_=sa.Float)

    def fulltext_units(self, field: FulltextField, query: str) -> Select:
        from scinr.newton.sql.tables import info_units

        fts = sa.table(_SQLITE_FTS_TABLE, sa.column("rowid"))
        return (
            sa.select(
                info_units.c.uid.label("uid"), self.fulltext_score(field, query).label("score")
            )
            .select_from(info_units.join(fts, fts.c.rowid == sa.literal_column("info_units.rowid")))
            .where(self.fulltext_match(field, query))
        )

    def verbatim(self, statement: str) -> str:
        return statement

    def max_concurrent_writes(self, requested: int) -> int:
        # One writer: concurrent write transactions would only queue on the database lock.
        return 1

    @contextmanager
    def read_only(self, connection: Any) -> Iterator[None]:
        connection.exec_driver_sql("PRAGMA query_only = ON")
        try:
            yield
        finally:
            connection.exec_driver_sql("PRAGMA query_only = OFF")

    def single_statement(self, query: str, params: dict[str, Any]) -> str:
        # sqlite3 compiles one statement and refuses a non-empty tail before running anything
        # ("You can only execute one statement at a time").
        return query

    def in_transaction(self, connection: Any) -> bool:
        return bool(connection.connection.driver_connection.in_transaction)

    def use_schema(self, connection: Any, schema: str) -> None:
        self.validate_identifier(schema)  # one schema per file: nothing to select

    def classify_error(self, exc: BaseException) -> ErrorKind | None:
        import sqlite3

        orig = _unwrap(exc)
        if not isinstance(orig, sqlite3.Error):
            return None
        message = str(orig).lower()
        if isinstance(orig, sqlite3.IntegrityError) and "unique constraint failed" in message:
            return "unique_violation"
        if isinstance(orig, sqlite3.OperationalError):
            if "database is locked" in message or "table is locked" in message or "busy" in message:
                return "transient"
            if "unable to open database" in message:
                return "connection"
        return None

    def migration_lock(self, connection: Any, *, schema: str = "") -> AbstractContextManager[None]:
        # The migration transaction is already ``BEGIN IMMEDIATE``: the single writer lock.
        return nullcontext()

    # ── Cypher translator ────────────────────────────────────────────────────

    @asynccontextmanager
    async def async_call_guard(self, connection: Any, deadline: float | None) -> AsyncIterator[Any]:
        """SQLite has no ``statement_timeout``: a progress handler (every
        ``_PROGRESS_STEPS`` virtual-machine steps, also while preparing) interrupts the
        statement once *deadline* passes, and the ``=~`` function stops at it too. Both are
        removed when the call ends (the connection goes back to the pool)."""
        driver = (await connection.get_raw_connection()).driver_connection
        state = getattr(driver, _CALL_STATE_ATTRIBUTE, None)
        if state is None:  # not a connection of on_connect (cannot happen for the engine)
            raise RuntimeError("this SQLite connection was not prepared by newton")
        state.deadline, state.expired, state.costly = deadline, False, None
        if deadline is not None:
            await driver.set_progress_handler(state.progress, _PROGRESS_STEPS)
        try:
            yield state
        except asyncio.CancelledError:
            # The call was cancelled (its overall deadline, or its caller) while a statement
            # may still run in the aiosqlite thread: stop it now (sqlite3_interrupt is
            # thread safe), or closing the connection would wait for it.
            state.expired = deadline is not None and time.monotonic() > deadline
            await driver.interrupt()
            raise
        finally:
            state.deadline = None
            if deadline is not None:
                await driver.set_progress_handler(None, 0)

    def check_cypher_support(self) -> None:
        import sqlite3

        if sqlite3.sqlite_version_info < _MIN_SQLITE_CYPHER_VERSION:
            raise UnsupportedOperationError(
                f"execute_cypher needs SQLite {'.'.join(map(str, _MIN_SQLITE_CYPHER_VERSION))} "
                f"or newer (the JSON '->' operator); found {sqlite3.sqlite_version}."
            )

    def cypher_ordered_aggregates(self) -> bool:
        return self.meets_sqlite_version(_MIN_SQLITE_ORDERED_AGGREGATE_VERSION)

    def meets_sqlite_version(self, version: tuple[int, int]) -> bool:
        import sqlite3

        return sqlite3.sqlite_version_info >= version

    def _arrow(self, value: Any, path: Any) -> ColumnElement:
        """``value -> path``: JSON text of the element at *path* (00-maestro 4.1 rule 4)."""
        return _json_op(value, "->", self.json_type, path)

    @staticmethod
    def _native_type(value: Any) -> ColumnElement:
        """``json_type(value)`` (``NULL`` for SQL ``NULL``)."""
        if isinstance(value, _EachElement):
            # The type json_each read, as json_type() gives it for the element rebuilt from
            # it: ``NULL`` for a JSON null (the element is SQL NULL) and ``real`` for an
            # integer outside 64 bits (json_each reads it as a real value).
            kind, native = value.items.c.type, value.items.c.value
            return sa.case(
                (sa.func.typeof(native) == "real", sa.literal("real", sa.Text)),
                else_=sa.func.nullif(kind, sa.literal("null", sa.Text)),
            )
        return sa.func.json_type(value, type_=sa.Text)

    @staticmethod
    def _native(value: Any, type_: Any) -> ColumnElement:
        """``value ->> '$'``: the native SQL value of a JSON scalar."""
        if isinstance(value, _EachElement):
            # json_each's own value: the one ``->> '$'`` gives back from the element (1 / 0
            # for true / false), without the round trip through json_quote(), which writes
            # a real with 15 significant digits only.
            return sa.type_coerce(value.items.c.value, type_)
        return _json_op(value, "->>", type_, sa.literal("$", sa.Text))

    def list_column_json(self, column: Any) -> ColumnElement:
        return sa.type_coerce(column, self.json_type)  # already JSON text

    def json_null(self) -> ColumnElement:
        return sa.type_coerce(sa.null(), self.json_type)

    def json_value(self, value: Any, key: str | ColumnElement) -> ColumnElement:
        if isinstance(key, str):
            path = sa.literal(f'$."{self.validate_identifier(key)}"', sa.Text)
            return self._arrow(value, path)
        key = sa.cast(key, sa.Text)
        dynamic_path = sa.literal('$."', sa.Text) + key + sa.literal('"', sa.Text)
        # A key with a double quote, a backslash (an escape in the path: "\" alone is a "bad
        # JSON path" error) or a NUL (the path ends there: an error too) cannot be written in a
        # path before SQLite 3.45 (checked in SQL, D21; WP11): those keys are looked up among
        # the members of the object instead (json_each, exact on every version; WP12, Neo4j
        # reads any key). Only those keys pay for the scan: CASE evaluates one branch.
        writable = sa.and_(
            sa.func.instr(key, sa.literal('"', sa.Text)) == 0,
            sa.func.instr(key, sa.literal("\\", sa.Text)) == 0,
            sa.func.instr(sa.cast(key, sa.LargeBinary), sa.literal(b"\x00", sa.LargeBinary)) == 0,
        )
        return sa.case((writable, self._arrow(value, dynamic_path)), else_=self._member(value, key))

    def _member(self, value: Any, key: Any) -> ColumnElement:
        """JSON text of the member *key* of the JSON object *value*, by a scan of its members
        (``NULL`` if absent): ``(SELECT json(<member as JSON>) FROM json_each(value) WHERE
        key = :k)``. The JSON text is rebuilt from ``type`` and ``value`` (the native value of
        a scalar, the JSON text of an object or array; ``type`` itself for ``true``, ``false``
        and ``null``). An array has integer keys, which a text key never equals."""
        members = sa.func.json_each(value).table_valued("key", "type", "value").alias()
        kind, native = members.c.type, members.c.value
        text = sa.case(
            (kind.in_(("true", "false", "null")), kind),
            (kind.in_(("object", "array")), native),
            else_=sa.func.json_quote(native),
        )
        member = (
            sa.select(sa.func.json(text, type_=self.json_type))
            .select_from(members)
            .where(members.c.key == key)
            .correlate_except(members)
            .scalar_subquery()
        )
        return sa.type_coerce(member, self.json_type)

    def json_nullif(self, value: Any) -> ColumnElement:
        return sa.case((self._native_type(value) == "null", self.json_null()), else_=value)

    def value_kind(self, value: Any) -> ColumnElement:
        native = self._native_type(value)
        # ``CASE json_type(v) WHEN ...``: *value* written twice, not four times (WP14).
        kinds = {
            "text": "string",
            "integer": "number",
            "real": "number",
            "true": "boolean",
            "false": "boolean",
        }
        whens = {native_kind: sa.literal(kind, sa.Text) for native_kind, kind in kinds.items()}
        return sa.case(whens, value=native, else_=native)

    def value_text(self, value: Any) -> ColumnElement:
        return sa.case((self._native_type(value) == "text", self._native(value, sa.Text)))

    def value_number(self, value: Any) -> ColumnElement:
        native = self._native_type(value)
        return sa.case((native.in_(("integer", "real")), self._native(value, sa.Float)))

    def value_integer(self, value: Any) -> ColumnElement:
        native = self._native_type(value)
        return sa.case((native == "integer", self._native(value, sa.BigInteger)))

    def value_bool(self, value: Any) -> ColumnElement:
        native = self._native_type(value)
        return sa.case((native == "true", sa.true()), (native == "false", sa.false()))

    def to_json_value(self, value: Any, kind: JsonScalarKind) -> ColumnElement:
        if kind == "boolean":
            boolean = sa.case(
                (value.is_(True), sa.literal("true", sa.Text)),
                (value.is_(False), sa.literal("false", sa.Text)),
            )
            return sa.type_coerce(boolean, self.json_type)
        if kind == "float":
            value = sa.cast(value, sa.Float)  # REAL: json_quote then writes 2.0, not 2
        quoted = sa.case((value.is_not(None), sa.func.json_quote(value)))
        return sa.type_coerce(quoted, self.json_type)

    def json_embed(self, value: Any) -> ColumnElement:
        # json() parses JSON text and marks it as JSON: without it, json_array() and friends
        # would embed the text as a string (the mark is lost through subquery columns).
        return sa.func.json(value, type_=self.json_type)

    def _json_array_call(self, items: Sequence[Any]) -> ColumnElement:
        return sa.func.json_array(*(self.json_embed(i) for i in items), type_=self.json_type)

    def json_object(self, pairs: Sequence[tuple[str, Any]]) -> ColumnElement:
        half = _JSON_ARGS_PER_CALL // 2
        first: list[Any] = []
        for key, value in pairs[:half]:
            first.extend(
                (sa.literal(self.validate_identifier(key), sa.Text), self.json_embed(value))
            )
        result = sa.func.json_object(*first, type_=self.json_type)
        for i in range(half, len(pairs), half):
            args: list[Any] = []
            for key, value in pairs[i : i + half]:
                path = f'$."{self.validate_identifier(key)}"'
                args.extend((sa.literal(path, sa.Text), self.json_embed(value)))
            result = sa.func.json_set(result, *args, type_=self.json_type)
        return result

    def json_set_key(self, obj: Any, key: str, value: Any) -> ColumnElement:
        path = sa.literal(f'$."{self.validate_identifier(key)}"', sa.Text)
        return sa.func.json_set(obj, path, self.json_embed(value), type_=self.json_type)

    def json_reference(self, tag: str, items: Sequence[Any]) -> ColumnElement:
        array = self.json_embed(self.json_array(items))
        return sa.func.json_object(self._reference_tag(tag), array, type_=self.json_type)

    def reference_item(self, value: Any, tag: str, position: int) -> ColumnElement:
        return self._arrow(value, self._reference_path(tag, position))

    def reference_text(self, value: Any, tag: str, position: int) -> ColumnElement:
        return _json_op(value, "->>", sa.Text, self._reference_path(tag, position))

    def reference_items(self, value: Any, tag: str) -> ColumnElement:
        items = self._arrow(value, self._reference_path(tag, None))
        return sa.type_coerce(sa.case((sa.func.json_type(items) == "array", items)), self.json_type)

    def node_document(self, table: Any) -> ColumnElement:
        empty = sa.literal("{}", sa.Text)
        typed = sa.func.json_patch(
            empty, self.json_object(self._document_pairs(table)), type_=self.json_type
        )
        return sa.func.json_patch(typed, self.json_embed(table.c.props), type_=self.json_type)

    def json_equal(self, left: Any, right: Any) -> ColumnElement:
        # Cypher equality, not text equality (``_json_equal``); json() gives the JSON text of
        # a value marked as JSON or of a scalar subquery column alike.
        return sa.func.newton_json_equal(
            self.json_embed(left), self.json_embed(right), type_=sa.Boolean
        )

    def json_array_length(self, value: Any) -> ColumnElement:
        return sa.func.json_array_length(value, type_=sa.BigInteger)

    def json_concat(self, left: Any, right: Any) -> ColumnElement:
        # No derived table (it could not see the columns of the outer query): the elements of
        # [left, right], then the elements of each, joined like a LATERAL in SQLite.
        sides = (
            sa.func.json_each(self._json_array_call((left, right)))
            .table_valued("value", sa.column("key", sa.BigInteger))
            .alias("__concat_side")
        )
        items, item, position = self.json_elements(sides.c.value, "__concat_item")
        rows = sa.select().select_from(sides.join(items, sa.true()))
        joined = self.json_agg_ordered(rows, item, sides.c.key, position)
        both_present = sa.and_(left.is_not(None), right.is_not(None))
        return sa.type_coerce(sa.case((both_present, joined)), self.json_type)

    def json_append(self, array: Any, items: Sequence[Any]) -> ColumnElement:
        args: list[Any] = []
        for item in items:
            args.extend((sa.literal("$[#]", sa.Text), self.json_embed(item)))
        return sa.func.json_insert(array, *args, type_=self.json_type)

    def json_tagged(self, tag: str, array: Any) -> ColumnElement:
        return sa.func.json_object(
            self._reference_tag(tag), self.json_embed(array), type_=self.json_type
        )

    def trail_empty(self) -> ColumnElement:
        return sa.literal("[]", sa.Text)

    def trail_add(self, trail: Any, token: Any) -> ColumnElement:
        return sa.func.json_insert(
            trail, sa.literal("$[#]", sa.Text), sa.cast(token, sa.Text), type_=sa.Text
        )

    def trail_has(self, trail: Any, token: Any) -> ColumnElement:
        # The tokens are ``<tbl>:<id>`` (no quote, no backslash): each one is ``"token"`` in
        # the compact JSON text of the array, and a closing quote cannot match a longer one.
        quoted = sa.literal('"', sa.Text) + sa.cast(token, sa.Text) + sa.literal('"', sa.Text)
        return sa.func.instr(trail, quoted) > 0

    def json_index(self, value: Any, index: Any) -> ColumnElement:
        position = sa.cast(index, sa.Text)
        path = sa.case(
            (
                index >= 0,
                sa.literal("$[", sa.Text) + position + sa.literal("]", sa.Text),
            ),
            else_=sa.literal("$[#", sa.Text) + position + sa.literal("]", sa.Text),
        )
        return self.json_nullif(self._arrow(value, path))

    def json_elements(self, value: Any, name: str) -> tuple[Any, ColumnElement, ColumnElement]:
        items = (
            sa.func.json_each(value)
            .table_valued("value", "type", sa.column("key", sa.BigInteger))
            .alias(self.validate_identifier(name))
        )
        kind = items.c.type
        quoted = sa.func.json_quote(items.c.value)
        element = sa.case(
            (kind == "null", self.json_null()),
            (kind == "true", sa.literal("true", sa.Text)),
            (kind == "false", sa.literal("false", sa.Text)),
            (kind.in_(("text", "integer", "real")), quoted),
            else_=items.c.value,  # array or object: already JSON text
        )
        return items, _EachElement(element, self.json_type, items), items.c.key

    def json_agg_ordered(self, select: Select, value: Any, *order: Any) -> ColumnElement:
        aggregate = sa.func.json_group_array(self.json_embed(value), type_=self.json_type)
        if order and self.cypher_ordered_aggregates():
            aggregate = aggregate.aggregate_order_by(*order)
        # Before 3.44 an aggregate has no ORDER BY: it reads the rows in scan order, which for
        # json_each and a recursive CTE is the order of *order* (no derived table: it could not
        # see the columns of the outer query).
        return select.with_only_columns(aggregate).scalar_subquery()

    def json_agg(
        self, value: Any, *, distinct: bool = False, order_by: Sequence[Any] = ()
    ) -> ColumnElement:
        if order_by and not self.cypher_ordered_aggregates():
            import sqlite3

            raise CypherUnsupportedError(
                f"collect() after ORDER BY needs SQLite 3.44 or newer (found "
                f"{sqlite3.sqlite_version}); sort the list afterwards instead.",
                reason="unsupported",
            )
        if distinct and order_by:
            raise CypherUnsupportedError(
                "collect(DISTINCT ...) after ORDER BY is not supported yet.", reason="phase_b"
            )
        embedded = self.json_embed(value)
        argument = sa.distinct(embedded) if distinct else embedded
        aggregate = sa.func.json_group_array(argument, type_=self.json_type)
        if order_by:
            aggregate = aggregate.aggregate_order_by(*order_by)
        return aggregate.filter(value.is_not(None))

    def json_keys(self, value: Any) -> ColumnElement:
        keys = sa.func.json_each(value).table_valued("key").alias("__keys")
        aggregate = sa.func.json_group_array(keys.c.key)
        return (
            sa.select(sa.type_coerce(aggregate, self.json_type)).select_from(keys).scalar_subquery()
        )

    def json_member_count(self, value: Any, ignore: Sequence[str] = ()) -> ColumnElement:
        members = sa.func.json_each(value).table_valued("key", "type").alias("__members")
        conditions = [members.c.type != "null"]
        if ignore:
            conditions.append(members.c.key.not_in(list(ignore)))
        return sa.select(sa.func.count()).select_from(members).where(*conditions).scalar_subquery()

    def json_number_text(self, value: Any) -> ColumnElement:
        return sa.cast(self._native(value, sa.Float), sa.Text)

    def float_text(self, value: Any) -> ColumnElement:
        infinity = sa.literal(float("inf"), sa.Float)
        return sa.case(
            (value == infinity, sa.literal("Infinity", sa.Text)),
            (value == -infinity, sa.literal("-Infinity", sa.Text)),
            else_=sa.cast(sa.cast(value, sa.Float), sa.Text),
        )

    def text_lower(self, value: Any) -> ColumnElement:
        return sa.func.newton_lower(value, type_=sa.Text)

    def text_upper(self, value: Any) -> ColumnElement:
        return sa.func.newton_upper(value, type_=sa.Text)

    def text_reverse(self, value: Any, name: str) -> ColumnElement:
        name = self.validate_identifier(name)
        # A CTE is never auto-correlated: correlate explicitly with the outer query.
        start = sa.select(sa.func.length(value).label("i"), sa.literal("", sa.Text).label("acc"))
        steps = start.correlate_except(None).cte(name, recursive=True, nesting=True)
        steps = steps.union_all(
            sa.select(steps.c.i - 1, steps.c.acc.op("||")(sa.func.substr(value, steps.c.i, 1)))
            .where(steps.c.i > 0)
            .correlate_except(steps)
        )
        return sa.select(steps.c.acc).where(steps.c.i == 0).scalar_subquery()

    def text_split(self, value: Any, delimiter: Any, name: str) -> ColumnElement:
        name = self.validate_identifier(name)
        found = sa.func.instr
        start = sa.select(
            sa.literal(0, sa.Integer).label("i"),
            sa.literal("", sa.Text).label("part"),
            value.op("||", return_type=sa.Text)(delimiter).label("rest"),
        ).where(delimiter != "")
        # A CTE is never auto-correlated: correlate explicitly with the outer query.
        steps = start.correlate_except(None).cte(name, recursive=True, nesting=True)
        cut = found(steps.c.rest, delimiter)
        steps = steps.union_all(
            sa.select(
                steps.c.i + 1,
                sa.func.substr(steps.c.rest, 1, cut - 1),
                sa.func.substr(steps.c.rest, cut + sa.func.length(delimiter)),
            )
            .where(steps.c.rest != "")
            .correlate_except(steps)
        )
        parts = sa.select().select_from(steps).where(steps.c.i > 0)
        listed = self.json_agg_ordered(parts, self.to_json_value(steps.c.part, "string"), steps.c.i)
        return sa.case((delimiter != "", listed), else_=self.json_null())

    def round_to(self, value: Any, digits: Any) -> ColumnElement:
        return sa.cast(sa.func.round(value, digits), sa.Float)

    def str_contains(self, text: Any, needle: Any) -> ColumnElement:
        return sa.func.instr(text, needle) > 0


def get_dialect(url: str, *, fulltext_config: str = "simple") -> Dialect:
    """Return the dialect for the scheme of *url*.

    Args:
        url: A ``sql_url`` (``postgresql://…``, ``postgres://…`` or ``sqlite:///…``; a
            ``+driver`` suffix is ignored).
        fulltext_config: Postgres text-search configuration (ignored by SQLite).

    Raises:
        ConfigurationError: If the scheme is not supported.
    """
    scheme = url.partition("://")[0].partition("+")[0].lower()
    if scheme in ("postgresql", "postgres"):
        return PostgresDialect(fulltext_config)
    if scheme == "sqlite":
        return SqliteDialect()
    raise ConfigurationError(
        f"Unsupported sql_url scheme {scheme!r}: use 'postgresql://' or 'sqlite:///'."
    )
