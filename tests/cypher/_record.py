"""
tests/cypher/_record.py -- Opt-in pytest plugin that records the Cypher the Neo4j navigator runs.

Loaded with ``-p tests.cypher._record``. It does nothing unless ``SCINR_CYPHER_RECORD`` names
an output file. With it, every call to ``Neo4jGraphNavigator._read`` (``_read_one`` goes through
it) appends one JSON line ``{"query", "params", "method", "methods", "scenario"}`` to that file, in the
order the queries run:

* ``method``: the public ``GraphNavigator`` method the caller invoked (the outermost one in the
  call stack); ``methods``: every public method in the stack, outermost first (a method that
  delegates to another one, e.g. ``get_model_instance_by_key`` -> ``get_model_instance``, lists
  both);
* ``scenario``: the golden scenario of the test (the ``scenario`` parameter), or ``null``.

Queries issued outside a public navigator method (the scenarios' own set-up) are not recorded.
``scripts/cypher_corpus/build_library.py`` turns the raw file into ``library.jsonl``.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

RECORD_ENV = "SCINR_CYPHER_RECORD"


def pytest_configure(config: pytest.Config) -> None:
    """Start each recording session with an empty file."""
    target = os.environ.get(RECORD_ENV)
    if target:
        out = Path(target)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("", encoding="utf-8")


def _public_methods() -> list[str]:
    """Public methods of a ``GraphNavigator`` in the call stack, outermost first."""
    from scinr.newton.navigation import GraphNavigator

    found: list[str] = []
    frame = sys._getframe(2)
    while frame is not None:
        name = frame.f_code.co_name
        owner = frame.f_locals.get("self")
        if isinstance(owner, GraphNavigator) and not name.startswith("_"):
            found.append(name)
        frame = frame.f_back
    found.reverse()
    return found


@pytest.fixture(autouse=True)
def _cypher_record(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    target = os.environ.get(RECORD_ENV)
    if not target:
        yield
        return

    from scinr.newton.navigation.neo4j._common import _Neo4jRuntime

    original = _Neo4jRuntime._read
    callspec = getattr(request.node, "callspec", None)
    scenario = callspec.params.get("scenario") if callspec is not None else None
    out = Path(target)
    out.parent.mkdir(parents=True, exist_ok=True)

    async def recording_read(self: Any, cypher: str, /, **params: Any) -> list[dict[str, Any]]:
        methods = _public_methods()
        if methods:
            line = json.dumps(
                {
                    "query": cypher,
                    "params": params,
                    "method": methods[0],
                    "methods": methods,
                    "scenario": scenario,
                },
                sort_keys=True,
                ensure_ascii=False,
            )
            with out.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return await original(self, cypher, **params)

    monkeypatch.setattr(_Neo4jRuntime, "_read", recording_read)
    yield
