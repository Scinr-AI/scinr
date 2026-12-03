"""tests/unit/cypher/test_parser.py — Cypher 25 parser (WP1)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scinr.newton.cypher import _generated, parser
from scinr.newton.cypher.parser import parse
from scinr.newton.exceptions import CypherSyntaxError, NavigationError

CATALOG = "CatalogModel|EntityLabel|ModelField|Theme"

# Examples of section 12 of the master plan: the user query and the guard output.
EXAMPLE_1 = """MATCH (d:Document {latest: true})-[:HAS_STRUCTURE]->(s:StructureNode)
WHERE s.title CONTAINS 'riesgo'
RETURN d.name AS doc, count(s) AS n ORDER BY n DESC LIMIT 10"""

EXAMPLE_1_GUARDED = """CYPHER 25 MATCH (d:Document {latest: true} WHERE d.tenant_id IN $__scope_tenants)
  -[:HAS_STRUCTURE]->(s:StructureNode WHERE s.tenant_id IN $__scope_tenants)
WHERE s.title CONTAINS $__scope_s0
RETURN d.name AS doc, count(s) AS n ORDER BY n DESC LIMIT 10"""

EXAMPLE_2 = (
    "MATCH (s:StructureNode)(()-[:IS_COMPOSED_OF]->()){1,3}(c) RETURN s.title, c.title LIMIT 5"
)

_PRED = f"(x.tenant_id IN $__scope_tenants OR (x.tenant_id IS NULL AND x:{CATALOG}))"
EXAMPLE_2_GUARDED = (
    "CYPHER 25 MATCH (s:StructureNode WHERE s.tenant_id IN $__scope_tenants)"
    f"((x WHERE {_PRED})-[:IS_COMPOSED_OF]->(y WHERE {_PRED.replace('x.', 'y.').replace('x:', 'y:')}))"
    "{1,3}"
    f"(c WHERE {_PRED.replace('x.', 'c.').replace('x:', 'c:')}) "
    "RETURN s.title, c.title LIMIT 5"
)

EXAMPLE_3 = (
    "MATCH (mi:ModelInstance)-[:HAS_ENTITY]->(e) WHERE toLower(e.value) = 'acme' RETURN mi.uid"
)

EXAMPLE_3_GUARDED = """CYPHER 25 MATCH (mi:ModelInstance WHERE mi.tenant_id IN $__scope_tenants)
  -[:HAS_ENTITY]->(e WHERE (e.tenant_id IN $__scope_tenants OR (e.tenant_id IS NULL AND e:`CatalogModel`|`EntityLabel`|`ModelField`|`Theme`)))
WHERE CASE WHEN (e IS NULL OR (e.tenant_id IN $__scope_tenants OR (e.tenant_id IS NULL AND e:`CatalogModel`|`EntityLabel`|`ModelField`|`Theme`)))
           THEN (toLower(e.value) = $__scope_s0) ELSE false END
RETURN mi.uid"""


@pytest.mark.parametrize(
    "query",
    [
        EXAMPLE_1,
        EXAMPLE_1_GUARDED,
        EXAMPLE_2,
        EXAMPLE_2_GUARDED,
        EXAMPLE_3,
        EXAMPLE_3_GUARDED,
    ],
    ids=["1", "1-guarded", "2", "2-guarded", "3", "3-guarded"],
)
def test_parse_accepts_plan_examples(query: str) -> None:
    tree = parse(query)
    assert len(tree.statement()) == 1


def test_cypher_25_prefix_is_removed() -> None:
    assert parse("CYPHER 25 RETURN 1").getText() == parse("RETURN 1").getText()


@pytest.mark.parametrize(
    "query",
    [
        "EXPLAIN MATCH (n) RETURN n",
        "PROFILE MATCH (n) RETURN n",
        "explain MATCH (n) RETURN n",
        "CYPHER 5 MATCH (n) RETURN n",
        "CYPHER 25 EXPLAIN MATCH (n) RETURN n",
        "CYPHER 25 CYPHER 25 MATCH (n) RETURN n",
        "CYPHER runtime=slotted MATCH (n) RETURN n",
        "  CYPHER 25 MATCH (n) RETURN n",
        "CYPHER 25\nMATCH (n) RETURN n",
    ],
)
def test_parse_rejects_prefixes(query: str) -> None:
    with pytest.raises(CypherSyntaxError):
        parse(query)


@pytest.mark.parametrize(
    "query",
    ["MATCH (n RETURN n", "MATCH (n) RETRUN n", "RETURN 'unterminated", ""],
)
def test_parse_rejects_syntax_errors(query: str) -> None:
    with pytest.raises(CypherSyntaxError) as info:
        parse(query)
    assert info.value.reason == "syntax"


def test_syntax_error_is_a_navigation_error() -> None:
    assert issubclass(CypherSyntaxError, NavigationError)


def test_grammar_sha_is_pinned() -> None:
    assert _generated.GRAMMAR_SHA == "ceac3d9133aed29954155c9b54abd2b54b8eea80"


def test_antlr_is_imported_lazily() -> None:
    code = (
        "import sys\n"
        "import scinr.newton.cypher.parser\n"
        "assert 'antlr4' not in sys.modules\n"
        "assert not any(m.startswith('scinr.newton.cypher._generated.Cypher25') "
        "for m in sys.modules)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ── Two-stage parse (WP14): SLL first, LL on any error ─────────────────────────

_CORPUS = Path(__file__).resolve().parents[2] / "cypher" / "corpus"


def _corpus_queries(step: int) -> list[str]:
    """Every *step*-th distinct query of the corpora (the guard's prefix removed)."""
    queries: dict[str, None] = {}
    for name in ("library", "guard", "fuzz", "guard_rejected", "library_excluded"):
        for line in (_CORPUS / f"{name}.jsonl").read_text().splitlines():
            query = json.loads(line)["query"]
            if query.startswith(parser.CYPHER_25_PREFIX):
                query = query[len(parser.CYPHER_25_PREFIX) :]
            queries.setdefault(query)
    return list(queries)[::step]


def test_sll_builds_the_tree_of_ll() -> None:
    """SLL either builds the tree LL builds or gives up (ANTLR's guarantee for a grammar
    without predicates). Checked on every distinct query of the corpora when WP14 introduced it (
    identical trees, no fallback; 4614 distinct queries); here a sample."""
    checked = 0
    for query in _corpus_queries(step=50):
        sll = parser._parse_sll(query)
        assert sll is not None, query  # no corpus query needs the LL stage
        assert sll.toStringTree() == parser._parse_ll(query).toStringTree(), query
        checked += 1
    assert checked > 80


@pytest.mark.parametrize(
    "query",
    [
        "MATCH (n RETURN n",
        "MATCH (n) RETRUN n",
        "RETURN 'unterminated",
        "",
        "MATCH (n) WHERE n.x = RETURN n",
        "RETURN 1 +",
        "MATCH (n)-[:R*1..]->(m RETURN m",
        "RETURN `unclosed",
    ],
)
def test_syntax_errors_come_from_the_ll_stage(query: str) -> None:
    """SLL gives up on an error; the message is the one LL gives (the same as before WP14)."""
    assert parser._parse_sll(query) is None
    with pytest.raises(CypherSyntaxError) as direct:
        parser._parse_ll(query)
    with pytest.raises(CypherSyntaxError) as through_parse:
        parse(query)
    assert str(through_parse.value) == str(direct.value)


def test_ll_stage_parses_what_sll_gives_up_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """A query SLL cannot decide is parsed by LL (none in the corpora: forced here)."""
    expected = parser._parse_ll(EXAMPLE_1_GUARDED[len("CYPHER 25 ") :]).toStringTree()
    monkeypatch.setattr(parser, "_parse_sll", lambda text: None)
    assert parse(EXAMPLE_1_GUARDED).toStringTree() == expected
