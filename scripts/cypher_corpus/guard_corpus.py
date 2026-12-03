"""
Builds ``guard.jsonl`` and ``guard_rejected.jsonl``: the library corpus run through the
tenant guard of graphApi.

Run it with the Python of graphApi (this script imports only the guard, nothing from scinr)::

    $GRAPH_API/.venv/bin/python \\
        scripts/cypher_corpus/guard_corpus.py

Every query of ``library.jsonl`` is rewritten with
``TenantCypherGuard().rewrite(query, params, tenants=[tenant, "__public__"])``, once per tenant
of the golden scenarios it was recorded in (the ``tenant_id`` of the Documents of
``tests/golden/<scenario>/graph.json``, ``__public__`` excluded: ``golden-a`` and ``golden-b``
in ``s8_tenants``). The library is deduplicated by text, so a query keeps the params of the first
scenario that ran it and is scoped to the tenants of all of them. The ones the guard accepts go to ``guard.jsonl``; the rest, with the guard's
message and reason, to ``guard_rejected.jsonl`` (one line per query, not per tenant).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# GRAPH_API: checkout of graphApi (default: the sibling of this repository).
GRAPH_API_SRC = Path(os.environ.get("GRAPH_API", REPO.parent / "pocs/services/graphApi")) / "src"
sys.path.insert(0, str(GRAPH_API_SRC))

from utils.cypher_guard import CypherGuardError, TenantCypherGuard  # noqa: E402

CORPUS_DIR = REPO / "tests" / "cypher" / "corpus"
GOLDEN_DIR = REPO / "tests" / "golden"
PUBLIC = "__public__"

_TENANTS: dict[str, list[str]] = {}


def scenario_tenants(scenario: str) -> list[str]:
    """Tenants that own Documents in the golden scenario (``__public__`` excluded), sorted."""
    if scenario not in _TENANTS:
        dump = json.loads((GOLDEN_DIR / scenario / "graph.json").read_text(encoding="utf-8"))
        found = {
            node["props"].get("tenant_id")
            for node in dump["nodes"]
            if node["key"].startswith("Document|")
        }
        _TENANTS[scenario] = sorted(t for t in found if t and t != PUBLIC)
    return _TENANTS[scenario]


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def build() -> tuple[int, int]:
    guard = TenantCypherGuard()
    accepted: list[dict] = []
    rejected: list[dict] = []
    for line in (CORPUS_DIR / "library.jsonl").read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        scenario = entry["scenarios"][0]
        tenants = sorted({t for name in entry["scenarios"] for t in scenario_tenants(name)})
        failure: CypherGuardError | None = None
        for tenant in tenants:
            try:
                guarded = guard.rewrite(entry["query"], entry["params"], [tenant, PUBLIC])
            except CypherGuardError as exc:
                failure = exc
                break
            accepted.append(
                {
                    "query": guarded.query,
                    "params": guarded.params,
                    "tenant": tenant,
                    "scenario": scenario,
                    "method": entry["method"],
                    "methods": entry["methods"],
                    "source_query": entry["query"],
                }
            )
        if failure is not None:
            # drop the tenants already accepted for this query: it is rejected as a whole
            accepted = [a for a in accepted if a["source_query"] != entry["query"]]
            rejected.append(
                {
                    "query": entry["query"],
                    "params": entry["params"],
                    "scenario": scenario,
                    "method": entry["method"],
                    "methods": entry["methods"],
                    "reason": failure.reason,
                    "message": str(failure),
                }
            )
    write(CORPUS_DIR / "guard.jsonl", accepted)
    write(CORPUS_DIR / "guard_rejected.jsonl", rejected)
    return len(accepted), len(rejected)


if __name__ == "__main__":
    n_ok, n_rej = build()
    print(f"guard={n_ok} rejected={n_rej}")
