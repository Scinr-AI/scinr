"""
Parity of the aggregated Neo4j memory summaries with the Python oracle (``class_summaries`` /
``link_summaries``), with the simulated driver.

The simulated driver cannot evaluate Cypher, so these tests do not prove that the aggregate query
computes the right numbers (that needs a real Neo4j: ``tests/equivalence``, container). They prove
the Python side of the contract: given the rows the aggregate queries of
``fases/03-scinr-agregados.md`` return -- one row per ``model_class`` (``model_class``, ``records``,
``empty``, ``placeholders``, ``extracted``) and per ``(from_type, link, to_type)`` (``links``,
``to_empty``, ``from_to_empty``) -- the navigator returns what the oracle returns on the same
records, and it does not load the nodes. The canned rows are computed from the oracle's inputs.
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from _navigation_fakes import FakeAsyncDriver, make_fake_llm  # noqa: E402

from scinr.newton.config import configure  # noqa: E402
from scinr.newton.navigation._records import (  # noqa: E402
    NON_FIELD_KEYS,
    class_summaries,
    link_summaries,
    record_kind_of,
)
from scinr.newton.navigation.neo4j.navigator import Neo4jGraphNavigator  # noqa: E402

BOOKKEEPING = [
    "uid",
    "tenant_id",
    "job_id",
    "job_ids",
    "created_by_user_id",
    "created_by_user_ids",
    "model_class",
    "embedding",
]
IGNORES = [(), BOOKKEEPING]
LIMITS = [None, 2]


def _mi(uid: str, model_class: str, extracted: bool, **props: Any) -> tuple[dict[str, Any], bool]:
    node = {"uid": uid, "model_class": model_class, "tenant_id": "t", "job_ids": ["j1"], **props}
    return node, extracted


RECORDS = {
    "e0": _mi("e0", "Drug", False),  # 0 fields (before bookkeeping)
    "x1": _mi("x1", "Drug", True, name="Aspirin"),  # 1 field, extracted -> real
    "p1": _mi("p1", "Company", False, name="Bayer"),  # 1 field, not extracted -> placeholder
    "k1": _mi("k1", "Batch", False, code="B1", line="L1"),  # 2-field key -> real
    "r1": _mi("r1", "Report", True, title="R", year=2026),
    "s1": _mi("s1", "Dose", False, amount="1 mg"),  # nested submodel, placeholder
    "s2": _mi("s2", "Dose", True, amount="2 mg", unit="mg"),
    "m1": _mi("m1", "Drug", False, name="Two jobs", job_ids=["j1", "j2"]),
}
EDGES = [  # (from uid, rel type, to uid)
    ("x1", "MADE_BY", "p1"),
    ("e0", "MADE_BY", "p1"),
    ("x1", "MADE_BY", "e0"),
    ("r1", "HAS_BATCH", "k1"),
    ("r1", "HAS_DOSE", "s1"),
    ("r1", "HAS_DOSE", "s2"),
    ("m1", "MADE_BY", "p1"),
]


def _mk(responder) -> tuple[Neo4jGraphNavigator, FakeAsyncDriver]:
    configure(neo4j_user="neo4j", neo4j_password="pw", llm=make_fake_llm())
    drv = FakeAsyncDriver(responder)
    return Neo4jGraphNavigator(driver=drv), drv


def _class_rows(ignore: list[str]) -> list[dict[str, Any]]:
    counts: dict[str, Counter] = defaultdict(Counter)
    for node, extracted in RECORDS.values():
        c = counts[node["model_class"]]
        c[record_kind_of(node, extracted, set(ignore) | NON_FIELD_KEYS)] += 1
        c["extracted"] += extracted
    return [
        {
            "model_class": cls,
            "records": c["real"],
            "empty": c["empty"],
            "placeholders": c["placeholder"],
            "extracted": c["extracted"],
        }
        for cls, c in counts.items()
    ]


def _link_rows(ignore: list[str]) -> list[dict[str, Any]]:
    ignored = set(ignore) | NON_FIELD_KEYS
    groups: dict[tuple[str, str, str], dict[str, Any]] = {}
    for src, rel, dst in EDGES:
        a, (b, b_ext) = RECORDS[src][0], RECORDS[dst]
        g = groups.setdefault(
            (a["model_class"], rel, b["model_class"]),
            {"links": 0, "to_empty": 0, "sources": set()},
        )
        g["links"] += 1
        if record_kind_of(b, b_ext, ignored) != "real":
            g["to_empty"] += 1
            g["sources"].add(src)
    return [
        {
            "from_type": f,
            "link": rel,
            "to_type": t,
            "links": g["links"],
            "to_empty": g["to_empty"],
            "from_to_empty": len(g["sources"]),
        }
        for (f, rel, t), g in groups.items()
    ]


def _responder(rows: list[dict[str, Any]], limit: int | None, *, ordered_by):
    """The aggregate rows ordered like the oracle; trimmed only if the query has its own LIMIT."""
    ordered = sorted(rows, key=ordered_by)

    def respond(cypher: str, params: dict[str, Any]):
        if "MATCH (cm:CatalogModel)" in cypher:
            return [{"name": "Drug", "selectable": True}]
        if "ModelInstance" in cypher:
            return ordered[:limit] if "LIMIT" in cypher and limit is not None else ordered
        return []

    return respond


def _dump(rows: list[Any]) -> list[dict[str, Any]]:
    return [r.model_dump(exclude={"raw"}) for r in rows]


@pytest.mark.parametrize("limit", LIMITS, ids=["nolimit", "limit2"])
@pytest.mark.parametrize("ignore", IGNORES, ids=["ignore-none", "ignore-bookkeeping"])
async def test_summarize_model_classes_matches_the_oracle(ignore, limit) -> None:
    oracle = class_summaries(list(RECORDS.values()), {"Drug": True}, ignore, None)
    extracted = Counter()
    for node, ext in RECORDS.values():
        extracted[node["model_class"]] += ext
    expected = [s.model_copy(update={"extracted": extracted[s.model_class]}) for s in oracle]
    expected = expected[:limit] if limit is not None else expected
    nav, drv = _mk(
        _responder(_class_rows(ignore), limit, ordered_by=lambda r: (-r["records"], r["model_class"]))
    )

    got = await nav.summarize_model_classes(ignore_keys=ignore, limit=limit, tenant_id="t")

    assert _dump(got) == _dump(expected)
    cypher, params = drv.last_queries[0]
    assert "RETURN mi," not in cypher, "the nodes must not be loaded"
    assert params["scope_tenant"] == "t"


@pytest.mark.parametrize("limit", LIMITS, ids=["nolimit", "limit2"])
@pytest.mark.parametrize("ignore", IGNORES, ids=["ignore-none", "ignore-bookkeeping"])
async def test_summarize_model_instance_links_matches_the_oracle(ignore, limit) -> None:
    links = [
        (src, RECORDS[src][0]["model_class"], rel, RECORDS[dst][0], RECORDS[dst][1])
        for src, rel, dst in EDGES
    ]
    expected = link_summaries(links, ignore, limit)
    nav, drv = _mk(
        _responder(
            _link_rows(ignore),
            limit,
            ordered_by=lambda r: (-r["links"], r["from_type"], r["link"], r["to_type"]),
        )
    )

    got = await nav.summarize_model_instance_links(ignore_keys=ignore, limit=limit, tenant_id="t")

    assert _dump(got) == _dump(expected)
    cypher, params = drv.last_queries[0]
    assert "RETURN a.uid AS from_uid" not in cypher, "the target nodes must not be loaded"
    assert params["scope_tenant"] == "t"
