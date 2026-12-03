"""
tests/cypher/test_corpus_files.py -- Shape and coverage of the Cypher corpus files.

The corpus in ``tests/cypher/corpus/`` is generated (see its ``README.md``); these tests check
that the committed files are well formed and that no query D16 excludes slipped into the
library. They need no service.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from scinr.newton.navigation import GraphNavigator
from tests.equivalence._calls import LIFECYCLE, NOT_COMPARED

CORPUS = Path(__file__).parent / "corpus"
BUILD_LIBRARY = Path(__file__).parents[2] / "scripts" / "cypher_corpus" / "build_library.py"

PUBLIC = "__public__"
GUARD_PREFIX = "CYPHER 25 "
FUZZ_SIZE = 2000

#: Methods of ``GraphNavigator`` with no query in ``library.jsonl``: every query they run uses a
#: construct D16 excludes (``CALL db.*``, ``CALL apoc.*``, ``shortestPath(``). Keep in sync with
#: the README.
UNCOVERED_BY_D16 = frozenset({"list_node_labels", "search_info_units", "shortest_path"})


def read(name: str) -> list[dict[str, Any]]:
    rows = []
    for number, line in enumerate((CORPUS / f"{name}.jsonl").read_text("utf-8").splitlines(), 1):
        assert line.strip(), f"{name}.jsonl line {number} is blank"
        row = json.loads(line)
        assert isinstance(row, dict), f"{name}.jsonl line {number} is not an object"
        rows.append(row)
    return rows


def _build_library_module():
    spec = importlib.util.spec_from_file_location("cypher_corpus_build_library", BUILD_LIBRARY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def library() -> list[dict[str, Any]]:
    return read("library")


@pytest.mark.parametrize("name", ["library", "library_excluded", "guard", "guard_rejected", "fuzz"])
def test_files_are_jsonl_with_the_expected_fields(name: str) -> None:
    required = {
        "library": {"query", "params", "method", "methods", "scenarios"},
        "library_excluded": {"query", "params", "method", "methods", "scenarios", "reasons"},
        "guard": {"query", "params", "tenant", "scenario", "method", "methods", "source_query"},
        "guard_rejected": {"query", "params", "scenario", "method", "methods", "reason", "message"},
        "fuzz": {"query", "params", "tenant", "source_query"},
    }[name]
    rows = read(name)
    assert rows, f"{name}.jsonl is empty"
    for row in rows:
        assert required <= set(row), (
            f"{name}: {sorted(required - set(row))} missing in {row!r:.200}"
        )
        assert isinstance(row["query"], str) and row["query"].strip()
        assert isinstance(row["params"], dict)


def test_library_has_no_duplicate_queries(library: list[dict[str, Any]]) -> None:
    texts = [row["query"] for row in library]
    assert len(texts) == len(set(texts))


def test_library_covers_every_navigator_method(library: list[dict[str, Any]]) -> None:
    expected = set(GraphNavigator.__abstractmethods__) - LIFECYCLE - NOT_COMPARED
    covered = {method for row in library for method in row["methods"]}
    assert expected - covered == UNCOVERED_BY_D16, (
        f"methods without queries: {sorted(expected - covered)}"
    )
    excluded = {method for row in read("library_excluded") for method in row["methods"]}
    assert UNCOVERED_BY_D16 <= excluded, (
        "an uncovered method must have its queries in the excluded file"
    )


def test_no_d16_exclusion_in_the_library(library: list[dict[str, Any]]) -> None:
    reasons = _build_library_module().exclusion_reasons
    leaked = [row["query"][:120] for row in library if reasons(row["query"])]
    assert not leaked, f"queries D16 excludes are in library.jsonl: {leaked[:3]}"


def test_excluded_queries_have_a_matching_reason() -> None:
    reasons = _build_library_module().exclusion_reasons
    library_texts = {row["query"] for row in read("library")}
    for row in read("library_excluded"):
        assert row["reasons"] and row["reasons"] == reasons(row["query"])
        assert row["query"] not in library_texts


def test_library_keeps_variable_length_relationships(library: list[dict[str, Any]]) -> None:
    """D15: the length-variable queries stay in the library."""
    assert any("*" in row["query"] and ".." in row["query"] for row in library)


def test_guard_entries_are_scoped_to_their_tenant() -> None:
    rows = read("guard")
    for row in rows:
        assert row["query"].startswith(GUARD_PREFIX)
        assert row["params"]["__scope_tenants"] == [row["tenant"], PUBLIC]
        assert row["tenant"] != PUBLIC
    assert {row["tenant"] for row in rows} == {"golden-a", "golden-b"}
    sources = {row["query"] for row in read("library")}
    assert {row["source_query"] for row in rows} <= sources


def test_guard_rejected_are_library_queries_with_the_guards_message() -> None:
    sources = {row["query"] for row in read("library")}
    accepted = {row["source_query"] for row in read("guard")}
    for row in read("guard_rejected"):
        assert row["query"] in sources
        assert row["query"] not in accepted
        assert row["reason"] and row["message"]


def test_fuzz_corpus_is_guarded_and_unique() -> None:
    rows = read("fuzz")
    assert len(rows) == FUZZ_SIZE
    assert len({row["query"] for row in rows}) == FUZZ_SIZE
    for row in rows:
        assert row["query"].startswith(GUARD_PREFIX)
        assert row["params"]["__scope_tenants"] == [row["tenant"], PUBLIC]


def test_fuzz_corpus_uses_only_newton_names() -> None:
    """No label, property or type that does not exist in the SQL schema (Note, Private_*, secret_*)."""
    text = "\n".join(row["source_query"] for row in read("fuzz"))
    for forbidden in (":Note", "Private_", "secret_", ":Seed", "PRIVATE_", "db.labels", "db.index"):
        assert forbidden not in text, forbidden
