"""
graph/neo4j/retry.py — Two-phase retry wrapper for transient Neo4j errors.

Neo4j can raise transient errors (e.g. DeadlockDetected, LockClientStopped,
ServiceUnavailable / defunct connection) under write contention or parallel
read overload.  Without a retry mechanism, concurrent document ingestion would
fail immediately on the first lock conflict or socket reset.

Public API
----------
    result = await with_neo4j_retry(lambda: session.run(...))
    result = with_neo4j_retry_sync(lambda: session.run(...))  # sync mirror,
        # for use inside asyncio.to_thread() worker threads

The wrapper uses a two-phase retry strategy:

  Phase 1 — Exponential backoff with full jitter, capped at 60 s (7 attempts).
  Phase 2 — Fixed 60 s plateau, 5 additional attempts.

Total: 12 retry attempts maximum (~6.8 min worst-case wait).
Non-transient exceptions are re-raised immediately without retrying.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

# ── Tuneable constants ────────────────────────────────────────────────────────

EXP_RETRIES: int = 7
"""Number of exponential-backoff attempts (attempts 0–6, delays 1 s → 60 s)."""

PLATEAU_RETRIES: int = 5
"""Number of fixed-plateau attempts after the exponential phase (60 s each)."""

TOTAL_RETRIES: int = EXP_RETRIES + PLATEAU_RETRIES
"""Maximum total retry attempts after the initial failure (12)."""

BASE_DELAY: float = 1.0
"""Initial wait in seconds; doubles each exponential attempt."""

MAX_DELAY_EXP: float = 60.0
"""Upper cap on the exponential back-off delay and fixed plateau delay (seconds)."""

TABULAR_RETRY_BUDGET: float = 300.0
"""``max_elapsed`` of the tabular writer's retries (seconds in total, attempts included).

A row is written in one transaction and repeated whole when it fails with a transient error
(a deadlock with another row over a shared node). Retries go on within this budget, so a row
that keeps losing is given up in minutes rather than after the twelve attempts of the default."""

T = TypeVar("T")


# ── Transient-error detection ─────────────────────────────────────────────────


def _is_transient_error(exc: Exception) -> bool:
    """Return True if *exc* represents a transient Neo4j error worth retrying.

    Covers:
    - ``Neo.TransientError`` (DeadlockDetected, LockClientStopped,
      MemoryPoolOutOfMemoryError, etc.)
    - ``DeadlockDetected`` (re-wrapped by some driver versions)
    - ``ServiceUnavailable`` (defunct connection, connection reset, socket errors)
      which manifests as "Failed to read/write from/to defunct connection"
    - ``SessionExpired`` (the server stopped being reachable, or stopped being
      the leader, while the session was open — a cluster role change)
    - whatever else the driver itself declares retryable (``is_retryable()``):
      ``NotALeader`` / ``ForbiddenOnReadOnlyDatabase`` (a write routed to a
      member that just lost the leader role) and ``AuthorizationExpired``.
      Their codes are ``Neo.ClientError.*``, so the message check misses them.
    - ``TransientGraphError``: one of the errors above already translated by a store
      method. A caller that repeats a whole unit of work (a tabular row written in one
      transaction) sees the translated error, not the driver's. Every other translated
      error is not transient: ``GraphConnectionError`` (the server is unreachable: a
      row that retried it would wait out the whole budget, row after row, during an
      outage), ``GraphAuthenticationError`` and ``GraphResourceError`` (whose message
      still says ``Neo.TransientError``, but which a retry does not cure).
    """
    import neo4j.exceptions as _neo4j_exc

    from scinr.newton.exceptions import ScinrError, TransientGraphError

    if isinstance(exc, ScinrError):
        return isinstance(exc, TransientGraphError)
    if isinstance(exc, (_neo4j_exc.ServiceUnavailable, _neo4j_exc.SessionExpired)):
        return True
    if isinstance(exc, (_neo4j_exc.Neo4jError, _neo4j_exc.DriverError)) and exc.is_retryable():
        return True
    msg = str(exc)
    return (
        "Neo.TransientError" in msg
        or "DeadlockDetected" in msg
        or "defunct connection" in msg
        or "Failed to read from" in msg
        or "Failed to write to" in msg
    )


# ── Shared retry-loop helpers ─────────────────────────────────────────────────


def _delay_for(attempt: int, exp_retries: int, base_delay: float, max_delay_exp: float) -> float:
    """Compute the wait time for a given retry attempt (exp backoff + jitter, then plateau)."""
    if attempt < exp_retries:
        return random.uniform(0, min(base_delay * (2**attempt), max_delay_exp))
    return max_delay_exp


def _check_retry_or_raise(exc: Exception, attempt: int, total_retries: int) -> None:
    """Raise *exc* immediately if it's non-transient, or if retries are exhausted.

    Otherwise returns normally, signalling the caller should sleep and retry.
    """
    if not _is_transient_error(exc):
        raise exc  # non-transient errors propagate immediately
    if attempt == total_retries:
        logger.error(
            "Neo4j transient error: all %d retry attempts exhausted. Re-raising last exception: %s",
            total_retries,
            exc,
        )
        raise exc


def _give_up_if_over_budget(
    exc: Exception, started: float, delay: float, max_elapsed: float | None
) -> None:
    """Raise *exc* if *max_elapsed* seconds since the first attempt are used up, or would be by *delay*."""
    if max_elapsed is None:
        return
    elapsed = time.monotonic() - started
    if elapsed >= max_elapsed or elapsed + delay > max_elapsed:
        logger.error(
            "Neo4j transient error: the %.0fs retry budget is used up (%.0fs elapsed). "
            "Re-raising last exception: %s",
            max_elapsed,
            elapsed,
            exc,
        )
        raise exc


def _log_retry_warning(attempt: int, total_retries: int, delay: float, exc: Exception) -> None:
    logger.warning(
        "Neo4j transient error (attempt %d/%d) — waiting %.1fs before retry. Error: %s",
        attempt + 1,
        total_retries,
        delay,
        exc,
    )


# ── Public API ────────────────────────────────────────────────────────────────


async def with_neo4j_retry(
    coro_fn: Callable[[], Coroutine[Any, Any, T]],
    *,
    exp_retries: int = EXP_RETRIES,
    plateau_retries: int = PLATEAU_RETRIES,
    base_delay: float = BASE_DELAY,
    max_delay_exp: float = MAX_DELAY_EXP,
    max_elapsed: float | None = None,
) -> T:
    """Await *coro_fn()* with two-phase retry on transient Neo4j errors.

    Parameters
    ----------
    coro_fn:
        A zero-argument callable that returns an awaitable (e.g.
        ``lambda: session.run(...)``).  It is called fresh on every attempt
        so that a new coroutine object is created each time.
    exp_retries:
        Number of exponential-backoff retry attempts (Phase 1).
    plateau_retries:
        Number of fixed-plateau retry attempts after the exponential phase
        (Phase 2).
    base_delay:
        Base wait time in seconds for the exponential phase.
    max_delay_exp:
        Cap on the exponential delay and the fixed plateau delay (seconds).
    max_elapsed:
        Total time budget in seconds, counted from the first attempt and
        including the time the attempts themselves take: the last exception
        is raised when it is used up or when the next wait would pass it.
        ``None`` (the default) = no budget, the retry counts alone decide.

    Returns
    -------
    T
        Whatever *coro_fn()* returns on success.

    Raises
    ------
    Exception
        Re-raises the last transient exception once all retries are exhausted
        (or the budget is), or immediately re-raises any non-transient exception.
    """
    total_retries = exp_retries + plateau_retries
    started = time.monotonic()

    for attempt in range(total_retries + 1):
        try:
            return await coro_fn()
        except Exception as exc:  # noqa: BLE001
            _check_retry_or_raise(exc, attempt, total_retries)
            delay = _delay_for(attempt, exp_retries, base_delay, max_delay_exp)
            _give_up_if_over_budget(exc, started, delay, max_elapsed)
            _log_retry_warning(attempt, total_retries, delay, exc)
            await asyncio.sleep(delay)

    # Unreachable — satisfies type checker
    raise RuntimeError("with_neo4j_retry: unexpected exit from retry loop")


def with_neo4j_retry_sync(
    fn: Callable[[], T],
    *,
    exp_retries: int = EXP_RETRIES,
    plateau_retries: int = PLATEAU_RETRIES,
    base_delay: float = BASE_DELAY,
    max_delay_exp: float = MAX_DELAY_EXP,
) -> T:
    """Synchronous mirror of with_neo4j_retry(): uses time.sleep() instead of
    asyncio.sleep(). Designed to run inside an asyncio.to_thread() worker
    thread (no event loop of its own) — must never await.

    Parameters
    ----------
    fn:
        A zero-argument callable that returns a value synchronously (e.g.
        ``lambda: session.run(...)``). It is called fresh on every attempt.
    exp_retries:
        Number of exponential-backoff retry attempts (Phase 1).
    plateau_retries:
        Number of fixed-plateau retry attempts after the exponential phase
        (Phase 2).
    base_delay:
        Base wait time in seconds for the exponential phase.
    max_delay_exp:
        Cap on the exponential delay and the fixed plateau delay (seconds).

    Returns
    -------
    T
        Whatever *fn()* returns on success.

    Raises
    ------
    Exception
        Re-raises the last transient exception once all retries are exhausted,
        or immediately re-raises any non-transient exception.
    """
    total_retries = exp_retries + plateau_retries

    for attempt in range(total_retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            _check_retry_or_raise(exc, attempt, total_retries)
            delay = _delay_for(attempt, exp_retries, base_delay, max_delay_exp)
            _log_retry_warning(attempt, total_retries, delay, exc)
            time.sleep(delay)

    # Unreachable — satisfies type checker
    raise RuntimeError("with_neo4j_retry_sync: unexpected exit from retry loop")
