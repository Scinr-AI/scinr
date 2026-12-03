#!/usr/bin/env python
"""
Lists and checks the classification of the Cypher 25 grammar rules.

Without arguments it prints every ``*Context`` class of the generated parser with its current
kind; the unclassified ones are printed as ``"Name": Kind.???`` lines, ready to paste into
``src/scinr/newton/cypher/inventory.py`` and classify by hand (00-maestro 4.8).

``--check`` exits with status 1 if the parser has a class missing from ``CLASSIFICATION`` or
``CLASSIFICATION`` names a class the parser does not have (and also if ``WRITE_CLASSES`` is not
a subset of the ``UNSUPPORTED`` classes).

``--docs-check`` exits with status 1 if the generated tables of the user guide
``docs/user-guides/cypher-sql.md`` (the blocks between ``<!-- BEGIN GENERATED: name -->`` and
``<!-- END GENERATED: name -->``) differ from what ``inventory.py`` and ``functions.py`` say, and
``--docs-write`` rewrites those blocks. A rule that is ``PHASE_B`` or ``UNSUPPORTED`` (and not a
write rule) must have a line in ``RULE_NOTES``: adding one to ``inventory.py`` without
describing it fails the check.

Usage::

    .venv/bin/python scripts/cypher_inventory.py [--check | --docs-check | --docs-write]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from scinr.newton.cypher.functions import FUNCTIONS
from scinr.newton.cypher.inventory import (
    CLASSIFICATION,
    WRITE_CLASSES,
    Kind,
    parser_context_names,
)

GUIDE = Path(__file__).resolve().parent.parent / "docs" / "user-guides" / "cypher-sql.md"

#: What each ``PHASE_B`` / ``UNSUPPORTED`` (not write) grammar rule is, for the user guide.
RULE_NOTES: dict[str, str] = {
    # PHASE_B
    "AllReduceExpression": "`allReduce(...)` (prefix-scan reduce)",
    "AllReduceExpressionInvalidArguments": "`allReduce(...)` (prefix-scan reduce)",
    "AllReduceExpressionValidArguments": "`allReduce(...)` (prefix-scan reduce)",
    "AnyPath": "`ANY k` path selectors (use `ANY SHORTEST` or `SHORTEST 1`)",
    "DynamicAnyAllExpression": "dynamic labels `$any(...)` / `$all(...)`",
    "DynamicExpression": "dynamic labels `$(expr)`",
    "DynamicLabel": "dynamic labels `:$(expr)`",
    "DynamicLabelType": "dynamic relationship types `:$(expr)`",
    "ElseBranch": "conditional queries `WHEN ... THEN ... ELSE`",
    "ForClause": "`FOR` clause",
    "ForListClause": "`FOR` clause",
    "InterpolatedElementDouble": "interpolated string literals",
    "InterpolatedElementSingle": "interpolated string literals",
    "InterpolatedStringLiteral": "interpolated string literals",
    "InterpolatedStringLiteralDouble": "interpolated string literals",
    "InterpolatedStringLiteralSingle": "interpolated string literals",
    "MatchMode": "match modes (`DIFFERENT RELATIONSHIPS`, `REPEATABLE ELEMENTS`)",
    "NormalForm": "`NORMALIZE` and `IS ... NORMALIZED`",
    "NormalFormComparison": "`NORMALIZE` and `IS ... NORMALIZED`",
    "NormalizeFunction": "`normalize(...)`",
    "PathMode": "path modes (`WALK`, `TRAIL`, `ACYCLIC`)",
    "PropertyExistsPredicate": "`property_exists(v, k)` (write `v.k IS NOT NULL`)",
    "When": "conditional queries `WHEN ... THEN`",
    "WhenBranch": "conditional queries `WHEN ... THEN`",
    # UNSUPPORTED
    "AnalyzerClause": "`SEARCH` clause (full-text / vector search)",
    "CallClause": "`CALL proc(...)`: procedures (`CALL { ... }` subqueries are supported)",
    "CommandNameExpression": "administration commands",
    "ExpressionBody": "`DEFINE FUNCTION` / `DEFINE PROCEDURE`",
    "GraphReference": "`USE` clause (other graph or database)",
    "GroupBy": "`RETURN ... GROUP BY` (group with aggregates)",
    "IndexSpecificationClause": "`SEARCH` clause (full-text / vector search)",
    "LocalDefinition": "`DEFINE FUNCTION` / `DEFINE PROCEDURE`",
    "LocalFunctionBody": "`DEFINE FUNCTION` / `DEFINE PROCEDURE`",
    "LocalFunctionDefinition": "`DEFINE FUNCTION` / `DEFINE PROCEDURE`",
    "LocalInputFieldsSignature": "`DEFINE FUNCTION` / `DEFINE PROCEDURE`",
    "LocalMandatoryFieldSignature": "`DEFINE FUNCTION` / `DEFINE PROCEDURE`",
    "LocalOptionalFieldSignature": "`DEFINE FUNCTION` / `DEFINE PROCEDURE`",
    "LocalOutputFieldsSignature": "`DEFINE FUNCTION` / `DEFINE PROCEDURE`",
    "LocalProcedureDefinition": "`DEFINE FUNCTION` / `DEFINE PROCEDURE`",
    "ObfuscatedLiteral": "obfuscated literals",
    "ProcedureArgument": "`CALL proc(...)`: procedures",
    "ProcedureName": "`CALL proc(...)`: procedures",
    "ProcedureResultItem": "`CALL proc(...) YIELD ...`: procedures",
    "ScoreClause": "`SEARCH` clause (full-text / vector search)",
    "SearchClause": "`SEARCH` clause (full-text / vector search)",
    "ShortestGroup": "`SHORTEST k GROUPS`",
    "ShortestPathExpression": "`shortestPath(...)` / `allShortestPaths(...)`",
    "ShortestPathPattern": "`shortestPath(...)` / `allShortestPaths(...)`",
    "SymbolicAliasName": "`USE` clause (other graph or database)",
    "Typed": "administration commands",
    "UseClause": "`USE` clause (other graph or database)",
    "VectorCoordinateType": "vector types and functions",
    "VectorDistanceFunction": "`vector.similarity` / `vector_distance(...)`",
    "VectorDistanceMetric": "vector types and functions",
    "VectorFunction": "`vector(...)`",
    "VectorNormDistanceMetric": "vector types and functions",
    "VectorNormFunction": "`vector_norm(...)`",
    "YieldClause": "`CALL proc(...) YIELD ...`: procedures",
    "YieldItem": "`CALL proc(...) YIELD ...`: procedures",
    "YieldLimit": "`CALL proc(...) YIELD ...`: procedures",
    "YieldSkip": "`CALL proc(...) YIELD ...`: procedures",
}


def check() -> list[str]:
    """Return the problems found; empty if the table matches the parser."""
    parser = parser_context_names()
    known = set(CLASSIFICATION)
    problems = [f"not classified: {n}" for n in sorted(parser - known)]
    problems += [f"not in the parser: {n}" for n in sorted(known - parser)]
    problems += [
        f"in WRITE_CLASSES but not UNSUPPORTED: {n}"
        for n in sorted(WRITE_CLASSES)
        if CLASSIFICATION.get(n) is not Kind.UNSUPPORTED
    ]
    return problems


def _rejected(kind: Kind) -> list[str]:
    return sorted(n for n, k in CLASSIFICATION.items() if k is kind and n not in WRITE_CLASSES)


def _rule_table(kind: Kind) -> list[str]:
    """Rows ``| construct | grammar rules |`` of the non-write rules of *kind*."""
    groups: dict[str, list[str]] = {}
    for name in _rejected(kind):
        groups.setdefault(RULE_NOTES.get(name, f"?? {name}"), []).append(name)
    rows = ["| Construct | Grammar rules |", "|---|---|"]
    for note in sorted(groups):
        rows.append(f"| {note} | {', '.join(f'`{n}`' for n in groups[note])} |")
    return rows


def _arity(low: int, high: int | None) -> str:
    if high is None:
        return f"{low}+"
    return str(low) if low == high else f"{low}-{high}"


def _function_table(rows: list[tuple[str, str]]) -> list[str]:
    out = ["| Function | Arguments |", "|---|---|"]
    out += [f"| `{name}` | {arity} |" for name, arity in rows]
    return out


def render_blocks() -> dict[str, str]:
    """The generated blocks of the user guide, by name."""
    count = {kind: sum(1 for k in CLASSIFICATION.values() if k is kind) for kind in Kind}
    writes = len(WRITE_CLASSES)
    other_unsupported = count[Kind.UNSUPPORTED] - writes
    summary = [
        "| Classification | Grammar rules | What happens |",
        "|---|---|---|",
        f"| Supported | {count[Kind.SUPPORTED]} | Accepted by the validator. The binder or "
        "the compiler can still reject a particular use (see below). |",
        f"| Lexical | {count[Kind.LEXICAL]} | Names and keyword fragments: no meaning "
        "of their own. |",
        f'| Planned (`phase_b`) | {count[Kind.PHASE_B]} | Rejected with `reason="phase_b"`. |',
        f'| Writes and administration | {writes} | Rejected with `reason="write"`: '
        "`CREATE`, `MERGE`, `SET`, `DELETE`, `REMOVE`, `INSERT`, `FOREACH`, `LOAD CSV`, "
        "`CALL ... IN TRANSACTIONS` and every administration command. |",
        f'| Never supported | {other_unsupported} | Rejected with `reason="unsupported"`. |',
        f"| Total | {len(CLASSIFICATION)} | One entry per `*Context` class of the generated "
        "parser. |",
    ]
    supported = ", ".join(
        f"`{n}`" for n, k in sorted(CLASSIFICATION.items()) if k is Kind.SUPPORTED
    )
    aggregates = [
        (s.name, _arity(s.min_args, s.max_args))
        for s in FUNCTIONS.values()
        if s.phase == "A" and s.aggregate
    ]
    scalars = [
        (s.name, _arity(s.min_args, s.max_args))
        for s in FUNCTIONS.values()
        if s.phase == "A" and not s.aggregate
    ]
    planned = [
        (s.name, _arity(s.min_args, s.max_args)) for s in FUNCTIONS.values() if s.phase == "B"
    ]
    blocks = {
        "inventory-summary": "\n".join(summary),
        "inventory-supported": supported,
        "inventory-planned": "\n".join(_rule_table(Kind.PHASE_B)),
        "inventory-unsupported": "\n".join(_rule_table(Kind.UNSUPPORTED)),
        "functions-aggregates": "\n".join(_function_table(sorted(aggregates))),
        "functions-scalars": "\n".join(_function_table(sorted(scalars))),
        "functions-planned": "\n".join(_function_table(sorted(planned))),
    }
    return blocks


_BLOCK = re.compile(
    r"(<!-- BEGIN GENERATED: (?P<name>[\w-]+) -->\n)(?P<body>.*?)(\n<!-- END GENERATED: (?P=name) -->)",
    re.DOTALL,
)


def docs_problems(*, write: bool = False) -> list[str]:
    """Compare (or, with *write*, rewrite) the generated blocks of the user guide."""
    blocks = render_blocks()
    problems = [
        f"RULE_NOTES has no description for {name}"
        for kind in (Kind.PHASE_B, Kind.UNSUPPORTED)
        for name in _rejected(kind)
        if name not in RULE_NOTES
    ]
    problems += [
        f"RULE_NOTES describes a rule that is not rejected: {n}"
        for n in sorted(
            set(RULE_NOTES) - set(_rejected(Kind.PHASE_B)) - set(_rejected(Kind.UNSUPPORTED))
        )
    ]
    if not GUIDE.exists():
        return [*problems, f"missing: {GUIDE}"]
    text = GUIDE.read_text(encoding="utf-8")
    found: set[str] = set()

    def replace(match: re.Match[str]) -> str:
        name = match.group("name")
        found.add(name)
        if name not in blocks:
            problems.append(f"unknown generated block: {name}")
            return match.group(0)
        if match.group("body") != blocks[name]:
            problems.append(f"block {name} is out of date")
        return match.group(1) + blocks[name] + match.group(4)

    new_text = _BLOCK.sub(replace, text)
    problems += [f"block {n} is missing from the guide" for n in sorted(set(blocks) - found)]
    if write and new_text != text:
        GUIDE.write_text(new_text, encoding="utf-8")
    return problems


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("--check", action="store_true", help="exit 1 if the table and parser differ")
    cli.add_argument(
        "--docs-check",
        action="store_true",
        help="exit 1 if the generated tables of docs/user-guides/cypher-sql.md are out of date",
    )
    cli.add_argument(
        "--docs-write",
        action="store_true",
        help="rewrite the generated tables of docs/user-guides/cypher-sql.md",
    )
    args = cli.parse_args(argv)

    if args.docs_check or args.docs_write:
        problems = docs_problems(write=args.docs_write)
        if args.docs_write:
            problems = docs_problems()
        for line in problems:
            print(line, file=sys.stderr)
        if problems:
            return 1
        print(f"OK: {GUIDE.name} matches inventory.py and functions.py")
        return 0

    if args.check:
        problems = check()
        for line in problems:
            print(line, file=sys.stderr)
        if problems:
            return 1
        print(f"OK: {len(CLASSIFICATION)} classes classified")
        return 0

    for name in sorted(parser_context_names() | set(CLASSIFICATION)):
        kind = CLASSIFICATION.get(name)
        if kind is None:
            print(f'    "{name}": Kind.???,')
        else:
            write = " (write)" if name in WRITE_CLASSES else ""
            print(f"{name}: {kind.name}{write}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
