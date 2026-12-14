"""
tests/unit/test_event_loop_heartbeat.py -- the heartbeat helper itself
(``tests/unit/helpers/loop_heartbeat.py``): it must tell a blocked event loop from a free one.
"""

from __future__ import annotations

import asyncio
import time

from tests.unit.helpers.loop_heartbeat import max_heartbeat_gap

BLOCK_SECONDS = 0.5


def _create_tabular_document_stub() -> None:
    time.sleep(BLOCK_SECONDS)


async def test_a_synchronous_call_in_a_coroutine_stalls_the_loop():
    async def blocking() -> None:
        _create_tabular_document_stub()

    gap = await max_heartbeat_gap(blocking())

    assert gap >= BLOCK_SECONDS * 0.9


async def test_the_same_call_in_a_thread_leaves_the_loop_free():
    async def threaded() -> None:
        await asyncio.to_thread(_create_tabular_document_stub)

    gap = await max_heartbeat_gap(threaded())

    assert gap < 0.1
