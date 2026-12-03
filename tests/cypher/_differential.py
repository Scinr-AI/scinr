"""
tests/cypher/_differential.py -- The differential oracle of the Cypher -> SQL translator
(plans/cypher-sql-translator WP12; 00-maestro 4.6, 4.7, 4.3.2).

Every query of the WP0 corpora (``library.jsonl``, ``guard.jsonl``, ``fuzz.jsonl``) runs through
``execute_cypher`` on Neo4j and on each SQL engine with the same golden scenario loaded; the
results are normalized and compared here. ``test_differential.py`` drives the engines; this
module holds what does not need them:

* :func:`load_cases`: the queries and the scenarios each one runs on;
* :func:`classify`: what the IR says about how to compare (rows in order, ``LIMIT`` without
  ``ORDER BY``, ``collect`` after an ``ORDER BY``) and whether a fuzz query is out of scope;
* :class:`Normalizer`: values to a comparable form (entities by their portable identity, D12;
  ``elementId`` strings by the entity they name; timestamps and ObjectIds by placeholders);
* :func:`compare`: the verdict for one query on one scenario;
* :func:`write_report`: ``tests/cypher/report.md``.

Comparison rules (05-verificacion-cierre WP12 point 1):

* nodes by ``(label, key)`` plus their labels and properties; relationships by
  ``(type, start, end, properties)``; paths by their nodes and relationships; never by
  ``element_id``;
* rows as a multiset; when the last ``RETURN`` has an ``ORDER BY`` whose keys are returned
  columns, the sequence of keys must be the same too (rows that tie may come in any order);
* lists compared in order; when only the order of some list differs the verdict is
  ``equal_unordered`` (accepted: ``collect`` has no defined order) unless the query has a
  ``collect`` right after an ``ORDER BY`` (4.3.2), where order counts;
* a query with ``SKIP``/``LIMIT`` and no ``ORDER BY`` in the same projection is not
  deterministic (4.7): only the number of rows is compared;
* ``CypherResult.missing`` must be empty.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scinr.newton.cypher import ir
from scinr.newton.cypher.values import CypherNode, CypherPath, CypherRelationship

CORPUS_DIR = Path(__file__).parent / "corpus"
REPORT_PATH = Path(__file__).parent / "report.md"

#: The main scenario (two tenants, ``__public__`` and the catalog): every query runs on it.
PRINCIPAL = "s8_tenants"

CORPORA = ("library", "guard", "fuzz")

#: Grammar rules the plan leaves for Phase B (00-maestro 4.2, 4.8) that only the fuzz
#: generator writes: dynamic labels / types / properties (``$(expr)``, ``$any(...)``) and
#: conditional queries (``WHEN ... THEN``), plus ``ALL SHORTEST`` (Phase B by the owner's
#: decision of 2026-12-02: ``_bfs.shortest_path`` returns one shortest path per pair). Neither
#: the library nor the guard output has them (checked by :func:`out_of_scope_counts`); fuzz
#: queries with them are not in the denominator of the 90 % threshold (owner's decisions of
#: 2026-12-01 and 2026-12-02, verified in progreso.md WP12).
OUT_OF_SCOPE_RULES = frozenset(
    {
        "DynamicLabel",
        "DynamicLabelType",
        "DynamicExpression",
        "DynamicAnyAllExpression",
        "When",
        "WhenBranch",
        "ElseBranch",
        "AllShortestPath",
    }
)

_TIMESTAMP_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
)
_OBJECT_ID_RE = re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{24}(?![0-9a-fA-F])")


# ── Cases ────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Case:
    """One distinct query of a corpus and the scenarios it runs on."""

    corpus: str
    index: int  # line of the corpus file (0-based)
    query: str
    params: dict[str, Any]
    scenarios: tuple[str, ...]
    method: str | None = None

    @property
    def ident(self) -> str:
        return f"{self.corpus}:{self.index}"


def load_cases(corpora: Sequence[str] = CORPORA, all_scenarios: Sequence[str] = ()) -> list[Case]:
    """The cases of *corpora*.

    Scenarios: a library query runs on the scenarios that recorded it (its parameters are those
    of the first one) plus :data:`PRINCIPAL`; a guard query on its scenario plus
    :data:`PRINCIPAL`; a fuzz query (fixed tenants, no anchors) on every scenario of
    *all_scenarios* (or only :data:`PRINCIPAL` when it is empty).
    """
    cases: list[Case] = []
    for corpus in corpora:
        lines = (CORPUS_DIR / f"{corpus}.jsonl").read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            entry = json.loads(line)
            if corpus == "library":
                scenarios = [*entry["scenarios"], PRINCIPAL]
            elif corpus == "guard":
                scenarios = [entry["scenario"], PRINCIPAL]
            else:
                scenarios = list(all_scenarios) or [PRINCIPAL]
            cases.append(
                Case(
                    corpus=corpus,
                    index=index,
                    query=entry["query"],
                    params=entry["params"],
                    scenarios=tuple(dict.fromkeys(scenarios)),
                    method=entry.get("method"),
                )
            )
    return cases


# ── What the IR says about the comparison ────────────────────────────────────


@dataclass(frozen=True)
class Shape:
    """How to compare the result of one query (from its IR)."""

    #: Indexes of the returned columns that hold the keys of the last ``ORDER BY`` (``None``
    #: when there is no top-level ``ORDER BY`` or one of its keys is not a returned column).
    order_columns: tuple[int, ...] | None = None
    #: ``SKIP``/``LIMIT`` without ``ORDER BY`` in the same projection somewhere (4.7).
    nondeterministic: bool = False
    #: A ``collect`` right after a projection with ``ORDER BY`` (4.3.2): list order counts.
    ordered_collect: bool = False
    #: Rules of :data:`OUT_OF_SCOPE_RULES` in the parse tree.
    out_of_scope: tuple[str, ...] = ()
    #: The query does not parse / bind here (the SQL side reports why).
    unbound: bool = False


def _rule_names(tree: Any) -> set[str]:
    names: set[str] = set()
    stack = [tree]
    while stack:
        node = stack.pop()
        if not hasattr(node, "getRuleIndex"):
            continue
        name = type(node).__name__
        names.add(name.removesuffix("Context"))
        stack.extend(getattr(node, "children", None) or [])
    return names


def _walk(node: Any) -> Iterable[Any]:
    stack = [node]
    seen: set[int] = set()
    while stack:
        item = stack.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        yield item
        stack.extend(ir.children(item))


def _has_collect(node: Any) -> bool:
    return any(isinstance(n, ir.Func) and n.name.lower() == "collect" for n in _walk(node))


def classify(query: str) -> Shape:
    """The :class:`Shape` of *query* (parsed and bound without any engine)."""
    from scinr.newton.cypher.binder import bind
    from scinr.newton.cypher.parser import parse
    from scinr.newton.cypher.validate import validate

    try:
        tree = parse(query)
    except Exception:  # noqa: BLE001 - the engines report the error
        return Shape(unbound=True)
    out_of_scope = tuple(sorted(_rule_names(tree) & OUT_OF_SCOPE_RULES))
    try:
        validate(tree)
        plan = bind(tree)
    except Exception:  # noqa: BLE001
        return Shape(out_of_scope=out_of_scope, unbound=True)

    nondeterministic = False
    ordered_collect = False
    queries = [n for n in _walk(plan) if isinstance(n, ir.Query)]
    for q in queries:
        previous_ordered = False
        for part in q.parts:
            if isinstance(part, ir.With | ir.Return):
                if (part.skip is not None or part.limit is not None) and not part.order:
                    nondeterministic = True
                if previous_ordered and any(_has_collect(item.expr) for item in part.items):
                    ordered_collect = True
                previous_ordered = bool(part.order)
            elif not isinstance(part, ir.Match):
                previous_ordered = previous_ordered and isinstance(part, ir.Unwind)
    order_columns: tuple[int, ...] | None = None
    if isinstance(plan, ir.Query) and isinstance(plan.parts[-1], ir.Return):
        ret = plan.parts[-1]
        if ret.order:
            names = [item.name for item in ret.items]
            found: list[int] = []
            for sort in ret.order:
                expr = sort.expr
                if isinstance(expr, ir.Var) and expr.name in names:
                    found.append(names.index(expr.name))
                else:
                    match = [i for i, item in enumerate(ret.items) if item.expr == expr]
                    if not match:
                        found = []
                        break
                    found.append(match[0])
            order_columns = tuple(found) if found else None
    return Shape(
        order_columns=order_columns,
        nondeterministic=nondeterministic,
        ordered_collect=ordered_collect,
        out_of_scope=out_of_scope,
    )


# ── Normalization ────────────────────────────────────────────────────────────


def _number(value: float) -> Any:
    if math.isnan(value):
        return ["f", "nan"]
    if math.isinf(value):
        return ["f", "inf" if value > 0 else "-inf"]
    return ["f", float(f"{value:.12g}")]


@dataclass
class Normalizer:
    """Values of one engine and scenario to a JSON-able comparable form.

    ``element_ids`` maps the ``element_id`` of every node and relationship of the scenario on
    this engine to its normalized identity, so a string returned by ``elementId(x)`` compares
    by the entity it names; ``object_ids`` numbers the ObjectIds of the scenario in ascending
    order (each engine generates its own, in creation order).
    """

    element_ids: dict[str, Any] = field(default_factory=dict)
    object_ids: dict[str, str] = field(default_factory=dict)

    def text(self, value: str) -> Any:
        if value in self.element_ids:
            return ["eid", self.element_ids[value]]
        value = _TIMESTAMP_RE.sub("<ts>", value)
        return _OBJECT_ID_RE.sub(lambda m: self.object_ids.get(m.group(0), "<oid>"), value)

    def node(self, node: CypherNode) -> Any:
        if node.label is not None:
            return ["N", node.label, node.key, sorted(node.labels), self.props(node.properties)]
        return ["N?", sorted(node.labels), self.props(node.properties)]

    def node_identity(self, node: CypherNode) -> Any:
        if node.label is not None:
            return [node.label, node.key]
        return [sorted(node.labels), self.props(node.properties)]

    def relationship(self, rel: CypherRelationship) -> Any:
        return [
            "R",
            rel.type,
            self.node_identity(rel.start_node),
            self.node_identity(rel.end_node),
            self.props(rel.properties),
        ]

    def props(self, properties: Mapping[str, Any]) -> Any:
        return {str(k): self.value(v) for k, v in sorted(properties.items())}

    def value(self, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, bool):
            return ["b", value]
        if isinstance(value, int):
            return ["i", value]
        if isinstance(value, float):
            return _number(value)
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, CypherNode):
            return self.node(value)
        if isinstance(value, CypherRelationship):
            return self.relationship(value)
        if isinstance(value, CypherPath):
            return [
                "P",
                [self.node_identity(n) for n in value.nodes],
                [self.relationship(r) for r in value.relationships],
            ]
        if isinstance(value, Mapping):
            return {"map": {str(k): self.value(v) for k, v in sorted(value.items())}}
        if isinstance(value, list | tuple):
            return ["L", [self.value(v) for v in value]]
        if hasattr(value, "isoformat"):
            return self.text(value.isoformat())
        if isinstance(value, bytes):
            return ["bytes", value.hex()]
        return ["?", type(value).__name__, str(value)]

    def rows(self, rows: Sequence[Sequence[Any]]) -> list[Any]:
        return [[self.value(v) for v in row] for row in rows]


def unordered(value: Any) -> Any:
    """*value* with every list sorted (by JSON text), recursively."""
    if isinstance(value, dict):
        return {k: unordered(v) for k, v in value.items()}
    if isinstance(value, list):
        if len(value) == 2 and value[0] == "L" and isinstance(value[1], list):
            items = [unordered(v) for v in value[1]]
            return ["L", sorted(items, key=_dump)]
        return [unordered(v) for v in value]
    return value


def _dump(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


# ── Outcomes and verdicts ────────────────────────────────────────────────────


@dataclass
class Outcome:
    """What one engine answered for one query on one scenario."""

    kind: str  # "ok" | "rejected" | "error" | "timeout" | "skipped"
    columns: tuple[str, ...] = ()
    rows: list[Any] = field(default_factory=list)  # normalized
    missing: tuple[str, ...] = ()
    truncated: bool = False
    reason: str = ""  # rejection reason / error class
    message: str = ""
    seconds: float = 0.0


#: Verdicts that count as "same result".
EQUAL = frozenset({"equal", "equal_unordered", "equal_count"})

#: Runs ``(case ident, scenario)`` whose result differs from Neo4j only because Neo4j does not
#: define the order of the elements of some list and the query turns that order into rows
#: (a pattern comprehension as a grouping key): the groups of the two engines differ although
#: both are right. They are listed in the report as ``known_difference`` instead of
#: ``different`` (owner's rule of 2026-12-02: listed differences are accepted and documented in
#: progreso.md WP12, difference 4).
KNOWN_DIFFERENCES: dict[tuple[str, str], str] = {
    (
        "fuzz:1556",
        "s7_freeze_restore",
    ): "pattern comprehension (no ORDER BY) used as grouping key: list order differs",
}


def judge(case: Case, scenario: str, neo: Outcome, sql: Outcome, shape: Shape) -> tuple[str, str]:
    """:func:`compare`, with the runs of :data:`KNOWN_DIFFERENCES` as ``known_difference``."""
    verdict, detail = compare(neo, sql, shape)
    reason = KNOWN_DIFFERENCES.get((case.ident, scenario))
    if verdict == "different" and reason is not None:
        return "known_difference", f"{reason}; {detail}"
    return verdict, detail


def compare(neo: Outcome, sql: Outcome, shape: Shape) -> tuple[str, str]:
    """``(verdict, detail)`` for one query on one scenario.

    Verdicts: ``neo4j_error`` (excluded, 4.1 rule 8), ``rejected`` (the translator refused:
    ``reason`` says why), ``equal``, ``equal_unordered``, ``equal_count``, ``different``,
    ``sql_error``, ``timeout``, ``skipped``.
    """
    if neo.kind != "ok":
        return "neo4j_error", f"{neo.reason}: {neo.message[:200]}"
    if sql.kind == "rejected":
        return "rejected", f"{sql.reason}: {sql.message[:200]}"
    if sql.kind in ("timeout", "skipped"):
        return sql.kind, sql.message[:200]
    if sql.kind != "ok":
        return "sql_error", f"{sql.reason}: {sql.message[:300]}"
    if sql.missing:
        return "different", f"missing references: {sql.missing[:5]}"
    if tuple(neo.columns) != tuple(sql.columns):
        return "different", f"columns neo4j={neo.columns} sql={sql.columns}"
    if neo.truncated or sql.truncated:
        if neo.truncated and sql.truncated:
            return "equal_count", "both truncated at max_rows"
        return "different", f"rows neo4j={len(neo.rows)} sql={len(sql.rows)} (one truncated)"
    if shape.nondeterministic:
        if len(neo.rows) == len(sql.rows):
            return "equal_count", "SKIP/LIMIT without ORDER BY: row count only"
        return "different", f"rows neo4j={len(neo.rows)} sql={len(sql.rows)}"
    strict = _rows_verdict(neo.rows, sql.rows, shape.order_columns, lambda v: v)
    if strict is None:
        return "equal", ""
    lax = _rows_verdict(neo.rows, sql.rows, shape.order_columns, unordered)
    if lax is None and not shape.ordered_collect:
        return "equal_unordered", strict
    return "different", lax or strict


def _rows_verdict(
    neo: list[Any], sql: list[Any], order: tuple[int, ...] | None, form: Any
) -> str | None:
    """``None`` if the rows match under *form*, else where they differ."""
    if len(neo) != len(sql):
        return f"rows neo4j={len(neo)} sql={len(sql)}; " + _first_extra(neo, sql, form)
    if order is not None:
        keys_neo = [_dump(form([row[i] for i in order])) for row in neo]
        keys_sql = [_dump(form([row[i] for i in order])) for row in sql]
        if keys_neo != keys_sql:
            at = next(i for i, (a, b) in enumerate(zip(keys_neo, keys_sql, strict=True)) if a != b)
            return f"ORDER BY keys differ at row {at}: neo4j={keys_neo[at][:300]} sql={keys_sql[at][:300]}"
    if Counter(_dump(form(r)) for r in neo) != Counter(_dump(form(r)) for r in sql):
        return _first_extra(neo, sql, form)
    return None


def _first_extra(neo: list[Any], sql: list[Any], form: Any) -> str:
    a = Counter(_dump(form(r)) for r in neo)
    b = Counter(_dump(form(r)) for r in sql)
    only_neo = list((a - b).elements())[:2]
    only_sql = list((b - a).elements())[:2]
    return f"only neo4j: {[x[:400] for x in only_neo]} only sql: {[x[:400] for x in only_sql]}"


# ── Report ───────────────────────────────────────────────────────────────────


@dataclass
class Record:
    """The verdict of one case on one scenario and one SQL engine."""

    case: Case
    scenario: str
    engine: str
    verdict: str
    detail: str
    neo_seconds: float = 0.0
    sql_seconds: float = 0.0


def summarize(records: Sequence[Record], shapes: Mapping[str, Shape]) -> dict[str, Any]:
    """Per corpus and engine: query-level support and run-level verdicts.

    A query is **supported** on an engine when the translator accepted it (no ``rejected``
    verdict on any scenario); it counts in the denominator unless Neo4j failed on every
    scenario it ran on (4.1 rule 8) or, for fuzz, it uses a rule of
    :data:`OUT_OF_SCOPE_RULES`. It is **equal** when every comparable run is equal.
    """
    by_query: dict[tuple[str, str, str], list[Record]] = defaultdict(list)
    for record in records:
        by_query[(record.case.corpus, record.engine, record.case.ident)].append(record)
    summary: dict[str, Any] = {}
    for (corpus, engine, ident), runs in sorted(by_query.items()):
        entry = summary.setdefault(
            (corpus, engine),
            {
                "queries": 0,
                "out_of_scope": 0,
                "neo4j_error": 0,
                "denominator": 0,
                "supported": 0,
                "rejected": Counter(),
                "equal": 0,
                "known": 0,
                "different": 0,
                "sql_error": 0,
                "timeout": 0,
                "skipped": 0,
                "runs": Counter(),
            },
        )
        entry["queries"] += 1
        for run in runs:
            entry["runs"][run.verdict] += 1
        shape = shapes.get(ident, Shape())
        if corpus == "fuzz" and shape.out_of_scope:
            entry["out_of_scope"] += 1
            continue
        verdicts = {run.verdict for run in runs}
        if verdicts == {"neo4j_error"}:
            entry["neo4j_error"] += 1
            continue
        entry["denominator"] += 1
        rejected = [run for run in runs if run.verdict == "rejected"]
        if rejected:
            entry["rejected"][rejected[0].detail.split(":", 1)[0]] += 1
            continue
        entry["supported"] += 1
        if verdicts & {"different"}:
            entry["different"] += 1
        elif verdicts & {"sql_error"}:
            entry["sql_error"] += 1
        elif verdicts & {"timeout"}:
            entry["timeout"] += 1
        elif verdicts & {"skipped"}:
            entry["skipped"] += 1
        elif verdicts & {"known_difference"}:
            entry["known"] += 1
        else:
            entry["equal"] += 1
    return summary


def write_report(
    records: Sequence[Record],
    shapes: Mapping[str, Shape],
    *,
    scenarios: Sequence[str],
    engines: Sequence[str],
    path: Path = REPORT_PATH,
) -> dict[str, Any]:
    """Write ``report.md`` and return :func:`summarize`."""
    summary = summarize(records, shapes)
    lines = [
        "# Cypher -> SQL: differential report against Neo4j (WP12)",
        "",
        "Generated by `tests/cypher/test_differential.py`; do not edit by hand. Plan:",
        "`plans/cypher-sql-translator/05-verificacion-cierre.md` (WP12).",
        "",
        f"Scenarios: {', '.join(scenarios)} (principal `{PRINCIPAL}`). Engines: {', '.join(engines)}.",
        "",
        "A *query* is one line of a corpus; a *run* is a query on one scenario. A query is",
        "supported when the translator accepted it; its denominator leaves out the queries Neo4j",
        "fails on every scenario (00-maestro 4.1 rule 8) and, for fuzz, those with dynamic labels",
        "or conditional queries (`$(…)`, `WHEN … THEN`: Phase B, written only by the fuzz",
        "generator) or `ALL SHORTEST` (Phase B by the owner's decision of 2026-12-02).",
        "",
        "## Summary",
        "",
        "| Corpus | Engine | Queries | Out of scope | Neo4j error | Denominator | Supported | % | Equal | Known difference | Different | SQL error | Timeout | Skipped |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (corpus, engine), e in summary.items():
        pct = 100.0 * e["supported"] / e["denominator"] if e["denominator"] else 100.0
        lines.append(
            f"| {corpus} | {engine} | {e['queries']} | {e['out_of_scope']} | {e['neo4j_error']} | "
            f"{e['denominator']} | {e['supported']} | {pct:.1f} | {e['equal']} | {e['known']} | {e['different']} | "
            f"{e['sql_error']} | {e['timeout']} | {e['skipped']} |"
        )
    lines += ["", "## Runs by verdict", "", "| Corpus | Engine | Verdicts |", "|---|---|---|"]
    for (corpus, engine), e in summary.items():
        verdicts = ", ".join(f"{k} {v}" for k, v in sorted(e["runs"].items()))
        lines.append(f"| {corpus} | {engine} | {verdicts} |")
    lines += ["", "## Rejections by reason (queries)", ""]
    for (corpus, engine), e in summary.items():
        if e["rejected"]:
            reasons = ", ".join(f"`{k}` {v}" for k, v in sorted(e["rejected"].items()))
            lines.append(f"- {corpus} / {engine}: {reasons}")
    lines += ["", "## Rejected queries (first run of each, with the message)", ""]
    seen: set[tuple[str, str]] = set()
    by_message: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for r in records:
        if r.verdict == "rejected" and (r.case.ident, r.engine) not in seen:
            seen.add((r.case.ident, r.engine))
            shape = shapes.get(r.case.ident, Shape())
            if r.case.corpus == "fuzz" and shape.out_of_scope:
                continue
            by_message[(r.case.corpus, r.engine, r.detail[:160])].append(r.case.ident)
    for (corpus, engine, message), idents in sorted(by_message.items()):
        lines.append(f"- {corpus} / {engine} ({len(idents)}): {message}")
        lines.append(f"  - e.g. {', '.join(idents[:5])}")
    lines += ["", "## Known differences (accepted, progreso.md WP12)", ""]
    known = [r for r in records if r.verdict == "known_difference"]
    if not known:
        lines.append("None.")
    for r in known[:200]:
        lines.append(f"- `{r.case.ident}` {r.engine} {r.scenario}: {r.detail[:300]}")
    lines += ["", "## Differences, SQL errors, timeouts", ""]
    bad = [r for r in records if r.verdict in ("different", "sql_error", "timeout", "skipped")]
    if not bad:
        lines.append("None.")
    for r in bad[:200]:
        lines.append(
            f"- `{r.case.ident}` {r.engine} {r.scenario}: **{r.verdict}** {r.detail[:400]}"
        )
    lines += ["", "## Queries Neo4j fails on (excluded), by error", ""]
    neo_errors: Counter[str] = Counter()
    for r in records:
        if r.verdict == "neo4j_error" and r.engine == engines[0]:
            neo_errors[(r.case.corpus, r.detail.split(":", 1)[0][:120])] += 1  # type: ignore[index]
    for (corpus, code), n in sorted(neo_errors.items()):  # type: ignore[misc]
        lines.append(f"- {corpus}: {code} ({n} runs)")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return summary


def out_of_scope_counts(corpus: str) -> Counter[str]:
    """How many queries of *corpus* use each rule of :data:`OUT_OF_SCOPE_RULES`."""
    from scinr.newton.cypher.parser import parse

    counts: Counter[str] = Counter()
    for line in (CORPUS_DIR / f"{corpus}.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            names = _rule_names(parse(json.loads(line)["query"]))
        except Exception:  # noqa: BLE001
            continue
        counts.update(names & OUT_OF_SCOPE_RULES)
    return counts
