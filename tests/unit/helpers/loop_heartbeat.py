"""
tests/unit/helpers/loop_heartbeat.py -- measure how long a piece of work stalls the event loop.

``max_heartbeat_gap(work)`` runs a heartbeat coroutine that records ``loop.time()`` every
``interval`` seconds while *work* runs; the result is the largest gap between two beats. A loop
that is never blocked shows a gap close to ``interval``; a synchronous call made from a coroutine
shows a gap at least as long as the call.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable

HEARTBEAT_INTERVAL = 0.01


async def max_heartbeat_gap(work: Awaitable[object], interval: float = HEARTBEAT_INTERVAL) -> float:
    """Await *work* while a heartbeat runs on the same loop; return the largest gap in seconds."""
    loop = asyncio.get_running_loop()
    beats: list[float] = [loop.time()]
    stop = asyncio.Event()

    async def heartbeat() -> None:
        while not stop.is_set():
            await asyncio.sleep(interval)
            beats.append(loop.time())

    task = asyncio.create_task(heartbeat())
    await asyncio.sleep(0)  # let the first beat start before the work
    try:
        await work
    finally:
        stop.set()
        await task
    beats.append(loop.time())
    return max(b - a for a, b in zip(beats, beats[1:], strict=False))
