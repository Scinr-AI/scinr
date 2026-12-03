"""
cypher/run.py — Run a translated query on one ``AsyncConnection`` (00-maestro 5.3, D18; WP10).

:func:`run_compiled` opens one connection and one read-only transaction (the same protection as
``execute_raw``: Postgres ``READ ONLY``, SQLite ``query_only``) and on it:

1. runs the ``SHORTEST`` search of the plan, when the query has one (``compiled.shortest``):
   ``find_paths`` streams the end pairs (at most ``cypher_max_shortest_pairs``) and runs
   ``_bfs.shortest_path`` per pair, and the paths go to the statement as the parameter
   ``plan.param``;
2. runs the statement, reading at most ``max_rows + 1`` rows;
3. hydrates the entity references of the rows (``cypher/hydrate.py``).

Everything shares the connection and transaction, so ``READ COMMITTED`` (Postgres) is the only
isolation there is (D19). ``execute_raw`` is not touched. Nothing here runs text: the statement
is a SQLAlchemy ``Select`` (5.1), so it cannot hold a second statement or end the transaction.

Every execution binds a new nonce for the keys of the entity references (``Dialect.
reference_parameters``): the hydration only reads references with that key, so a map stored in
the data can never pass for one (hardening after the review of WP10-WP12).

``timeout_seconds`` is one deadline for the whole call (the ``SHORTEST`` search runs many
statements: per-statement timeouts alone could add up); without it, the navigator passes the
configured default (``cypher_default_timeout_seconds``, 60 s; ``0``: none). Postgres also sets
``statement_timeout``; SQLite, which has none, gets a progress handler and a ``=~`` that stop
at the deadline (``Dialect.async_call_guard``); and the call is cancelled shortly after it.

Engine errors go through ``raise_engine_error``; neither the message nor the SQL leaves in them
(5.5), and the SQL is logged only at ``DEBUG``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import TYPE_CHECKING, Any

from ..exceptions import CypherUnsupportedError, NavigationError, QueryTimeoutError
from ..navigation.sql._power import raise_engine_error
from ..sql.dialect import (
    REFERENCE_PARAMETER_NAMES,
    SQLITE_DEFERRED_OPTION,
    new_reference_nonce,
    reference_parameters,
)
from ..sql.engine import get_async_engine
from .hydrate import hydrate
from .limits import MAX_SQL_PARAMETERS, current_limits
from .values import CypherResult

if TYPE_CHECKING:
    from ..sql.dialect import Dialect
    from .compile import CompiledQuery

__all__ = ["run_compiled"]

logger = logging.getLogger(__name__)

#: Seconds the cancellation of the whole call waits after the deadline, so that the engine
#: (``statement_timeout``, the SQLite progress handler) usually stops the statement first and
#: the connection goes back to the pool clean.
DEADLINE_GRACE_SECONDS = 0.25

_OPERATION = "execute_cypher"


def check_sql_parameters(dl: Dialect, compiled: CompiledQuery, values: dict[str, Any]) -> None:
    """Reject a statement with more bound parameters than the engine takes (5.4).

    The fixed parameters count one each and an expanding ``IN`` list counts its elements, so
    this is checked with the values of the call. The keys of the references
    (``REFERENCE_PARAMETER_NAMES``) do not count: they are bound wherever they appear.

    Raises:
        CypherUnsupportedError: ``reason="limits"``.
    """
    limit = MAX_SQL_PARAMETERS.get(dl.name)
    if limit is None:
        return
    total = 0
    for name, value in values.items():
        if name in REFERENCE_PARAMETER_NAMES:
            continue
        if name in compiled.expanding and isinstance(value, list | tuple):
            total += len(value)
        else:
            total += 1
    if total > limit:
        raise CypherUnsupportedError(
            f"The query binds {total} parameters; {dl.name} accepts {limit}. "
            "Use shorter lists in IN, or UNWIND a list parameter.",
            reason="limits",
        )


def _timeout_error(default: bool, code: str | None = None) -> QueryTimeoutError:
    if default:
        return QueryTimeoutError(
            f"{_OPERATION} exceeded the default deadline (cypher_default_timeout_seconds / "
            "CYPHER_DEFAULT_TIMEOUT_SECONDS; pass timeout_seconds to choose another); the "
            "query was stopped.",
            code=code,
        )
    return QueryTimeoutError(
        f"{_OPERATION} exceeded timeout_seconds; the query was stopped.", code=code
    )


async def run_compiled(
    dl: Dialect,
    compiled: CompiledQuery,
    *,
    schema: str,
    timeout_ms: int | None,
    max_rows: int | None,
    default_timeout: bool = False,
) -> CypherResult:
    """Run *compiled* on one connection and return its hydrated rows.

    Args:
        dl: The engine's dialect.
        compiled: The translation, bound to the values of the call (``CompiledQuery.bind``).
        schema: The SQL schema (``sql_schema``); Postgres puts it first in ``search_path``.
        timeout_ms: Deadline of the whole call in milliseconds (also the per-statement timeout
            of Postgres); ``None``: none.
        default_timeout: *timeout_ms* is the configured default
            (``cypher_default_timeout_seconds``), not the caller's: only the message of the
            timeout error changes.
        max_rows: At most ``max_rows + 1`` rows are read; ``None``: all of them.

    Raises:
        CypherUnsupportedError: ``reason="limits"`` for a query with too many parameters, one
            whose SQL nests too deeply for SQLAlchemy, a ``SHORTEST`` pattern with more end
            pairs than ``cypher_max_shortest_pairs``, or a ``=~`` that SQLite cannot evaluate
            within its bounds; ``reason="phase_b"`` for a ``SHORTEST`` pattern whose ends
            coincide at run time.
        QueryTimeoutError: The call exceeded *timeout_ms*.
        NavigationError: The engine refused the statement, or the ``SHORTEST`` search failed.
    """
    nonce = new_reference_nonce()  # one per execution, whatever the translation cache holds
    values = {**compiled.params, **reference_parameters(nonce)}
    check_sql_parameters(dl, compiled, values)
    limits = current_limits()
    engine = get_async_engine().execution_options(**{SQLITE_DEFERRED_OPTION: True})
    plan = compiled.shortest
    seconds = timeout_ms / 1000 if timeout_ms is not None else None
    deadline = time.monotonic() + seconds if seconds is not None else None
    overall = (
        asyncio.timeout(seconds + DEADLINE_GRACE_SECONDS)
        if seconds is not None
        else contextlib.nullcontext()
    )
    try:
        async with overall:
            async with engine.connect() as conn:
                async with dl.async_read_only(conn):
                    await conn.run_sync(lambda c: dl.use_schema(c, schema))
                    # Postgres: no JIT, and plan for reading the whole result of the cursor
                    # (see Dialect.cypher_plan_settings for the reasons and the trade-off).
                    await conn.run_sync(dl.cypher_plan_settings)
                    if timeout_ms is not None:
                        await conn.run_sync(lambda c: dl.set_statement_timeout(c, timeout_ms))
                    async with dl.async_call_guard(conn, deadline) as guard:
                        try:
                            hydrated, missing = await _run(
                                conn, compiled, values, plan, nonce, limits, max_rows
                            )
                        except Exception as exc:
                            if guard.expired:
                                raise _timeout_error(default_timeout) from exc
                            if guard.costly is not None:
                                raise CypherUnsupportedError(
                                    f"A regular expression (=~) is too costly to evaluate "
                                    f"on SQLite: {guard.costly}",
                                    reason="limits",
                                ) from exc
                            raise
    except TimeoutError:
        raise _timeout_error(default_timeout) from None
    except RecursionError:
        raise CypherUnsupportedError(
            "The Cypher query nests expressions too deeply for the SQL it needs. "
            "Flatten it (for example with WITH or UNWIND).",
            reason="limits",
        ) from None
    except Exception as exc:
        try:
            raise_engine_error(exc, dl, operation=_OPERATION)
        except QueryTimeoutError as timeout:  # Postgres: statement_timeout (57014)
            if not default_timeout:
                raise
            raise _timeout_error(True, timeout.code) from exc
        raise
    return CypherResult(compiled.columns, hydrated, missing)


async def _run(
    conn: Any,
    compiled: CompiledQuery,
    values: dict[str, Any],
    plan: Any,
    nonce: str,
    limits: Any,
    max_rows: int | None,
) -> tuple[list[tuple[Any, ...]], tuple[str, ...]]:
    """Steps 1-3 of the module docstring on *conn*."""
    if plan is not None:
        try:
            values[plan.param] = await plan.find_paths(
                conn, values, max_pairs=limits.max_shortest_pairs
            )
        except RecursionError:
            raise
        except (RuntimeError, AssertionError, LookupError, TypeError, ValueError) as exc:
            # Not the engine's: an invariant of the search did not hold.
            raise NavigationError(
                f"{_OPERATION}: the SHORTEST search failed ({type(exc).__name__})."
            ) from exc
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("cypher SQL: %s", compiled.statement.compile(dialect=conn.dialect))
    result = await conn.stream(compiled.statement, values)
    try:
        fetched = await (result.all() if max_rows is None else result.fetchmany(max_rows + 1))
    finally:
        await result.close()
    rows = [tuple(row) for row in fetched]
    return await hydrate(conn, rows, compiled.hydration, compiled.references, nonce=nonce)
