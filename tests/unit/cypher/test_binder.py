"""tests/unit/cypher/test_binder.py — IR and binder (WP4, 02-ir-expresiones.md).

Snapshot files (``snapshots/*.txt``) hold a query and the expected :func:`ir_debug` output::

    # <where the query comes from>
    query: "<the query, as a JSON string>"
    ---
    <ir_debug output>

They were reviewed by hand. If one changes, review the new output by hand and edit the file:
there is deliberately no option to regenerate them.
"""

from __future__ import annotations

import dataclasses
import difflib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from scinr.newton.cypher import ir
from scinr.newton.cypher.binder import bind
from scinr.newton.cypher.ir import (
    Case,
    CountSub,
    ExistsSub,
    Func,
    Index,
    LabelAnd,
    LabelAny,
    LabelName,
    LabelNot,
    LabelOr,
    Lit,
    Match,
    NodeP,
    Param,
    PathP,
    Prop,
    Quantified,
    Query,
    RelP,
    Return,
    UnionQuery,
    Var,
    VarKind,
    With,
    ir_debug,
)
from scinr.newton.cypher.parser import parse
from scinr.newton.cypher.validate import validate
from scinr.newton.exceptions import CypherSyntaxError, CypherUnsupportedError

SNAPSHOTS = Path(__file__).parent / "snapshots"
SNAPSHOT_FILES = sorted(SNAPSHOTS.glob("*.txt"))


def _bind(query: str) -> Query | UnionQuery:
    tree = parse(query)
    validate(tree)
    return bind(tree)


def _read_snapshot(path: Path) -> tuple[str, str]:
    head, sep, expected = path.read_text(encoding="utf-8").partition("\n---\n")
    assert sep, f"{path.name}: missing '---' separator"
    lines = [line for line in head.splitlines() if line.startswith("query: ")]
    assert len(lines) == 1, f"{path.name}: expected one 'query:' line"
    return json.loads(lines[0][len("query: ") :]), expected


def _vars(plan: object, name: str) -> list[Var]:
    return [n for n in ir.walk(plan) if isinstance(n, Var) and n.name == name]


def _first(plan: object, cls: type) -> object:
    return next(n for n in ir.walk(plan) if isinstance(n, cls))


def _quantified(query: str) -> Quantified:
    return _first(_bind(query), Quantified)  # type: ignore[return-value]


# ---------------------------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------------------------


def test_snapshot_set_is_complete() -> None:
    names = {p.stem for p in SNAPSHOT_FILES}
    s12 = {f"s12_ex{i}_{kind}" for i in (1, 2, 3) for kind in ("input", "guard")}
    assert s12 <= names
    assert "plan_wp4_example" in names
    corpus = [n for n in names if n.startswith("corpus_")]
    assert len(corpus) == 50
    assert sum("_library_" in n for n in corpus) >= 25
    assert sum("_guard_" in n for n in corpus) >= 15


def test_snapshots_cover_the_required_forms() -> None:
    """Variable length (normalized to Quantified) and CALL { WITH ... } are in the corpus sample."""
    corpus = [p for p in SNAPSHOT_FILES if p.stem.startswith("corpus_")]
    queries = [_read_snapshot(p)[0] for p in corpus]
    assert any("*1.." in q for q in queries)
    assert any("CALL { WITH d" in q for q in queries)
    assert any(q.startswith("CYPHER 25 ") for q in queries)
    outputs = [_read_snapshot(p)[1] for p in corpus]
    assert any("Quantified min=" in o for o in outputs)
    assert any("CallSubquery imports=(d)" in o for o in outputs)


@pytest.mark.parametrize("path", SNAPSHOT_FILES, ids=lambda p: p.stem)
def test_snapshot(path: Path) -> None:
    query, expected = _read_snapshot(path)
    actual = ir_debug(_bind(query))
    if actual != expected:
        diff = "\n".join(
            difflib.unified_diff(
                expected.splitlines(), actual.splitlines(), "expected", "actual", lineterm=""
            )
        )
        pytest.fail(f"IR of {path.name} changed (review by hand, do not regenerate):\n{diff}")


def test_plan_example_verbatim() -> None:
    """The ir_debug example of 02-ir-expresiones.md, WP4 point 3, character for character."""
    expected = (
        "Match optional=False\n"
        "  Path var=None selector=None\n"
        "    Node var=d labels=(Document) props={} where=None\n"
        "    Rel var=__r0 types=(HAS_STRUCTURE) dir=out props={} where=None\n"
        "    Node var=s labels=* props={} where=None\n"
        "  where=(CONTAINS (Prop (Var s) title) (Param q))\n"
        "Return distinct=False order=() skip=None limit=None\n"
        "  doc = (Prop (Var d) name)\n"
        "  n = (Func count (Var s))\n"
    )
    query = (
        "MATCH (d:Document)-[:HAS_STRUCTURE]->(s) WHERE s.title CONTAINS $q "
        "RETURN d.name AS doc, count(s) AS n"
    )
    assert ir_debug(_bind(query)) == expected


# ---------------------------------------------------------------------------------------------
# IR invariants
# ---------------------------------------------------------------------------------------------


def test_ir_is_immutable_and_hashable() -> None:
    plan = _bind("MATCH (a:A {k: 1})-[r:T]->(b) WHERE a.x IN [1, 2] RETURN a, count(b) AS c")
    hash(plan)
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.parts = ()  # type: ignore[misc]


def test_static_type_is_unset_and_ignored_by_equality() -> None:
    plan = _bind("MATCH (n) WHERE n.x = $p RETURN n.y + 1 AS z")
    exprs = [n for n in ir.walk(plan) if isinstance(n, ir.Expr)]
    assert exprs
    assert all(e.type is None for e in exprs)
    assert dataclasses.replace(Lit(1), type="INTEGER") == Lit(1)


def test_paths_alternate_nodes_and_relationships() -> None:
    queries = [
        "MATCH (a)-->(b)<--(c) RETURN a",
        "MATCH ((a)-->(b)){1,2} RETURN 1 AS x",
        "MATCH (a)((x)-->(y)){1,2}((u)-->(v)){1,2}(b) RETURN a",
        "MATCH (a)-[*]->(b)-[:T]->{2}(c) RETURN a",
    ]
    for query in queries:
        for path in (n for n in ir.walk(_bind(query)) if isinstance(n, PathP)):
            kinds = [type(e) for e in path.elements]
            assert kinds[0] is NodeP and kinds[-1] is NodeP, query
            assert all(k is NodeP for k in kinds[0::2]), query
            assert all(k in (RelP, Quantified) for k in kinds[1::2]), query


def test_binder_does_not_import_sqlalchemy() -> None:
    code = (
        "import sys; import scinr.newton.cypher.binder, scinr.newton.cypher.ir; "
        "print('sqlalchemy' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# ---------------------------------------------------------------------------------------------
# Scopes and variable resolution
# ---------------------------------------------------------------------------------------------


def test_variable_kinds() -> None:
    plan = _bind(
        "MATCH p = (a:A)-[r:T]->(b) WITH a, r AS rel, p, collect(b) AS bs "
        "UNWIND bs AS x RETURN a, rel, p, bs, x"
    )
    ret = plan.parts[-1]
    kinds = {item.name: item.expr.kind for item in ret.items}
    assert kinds == {
        "a": VarKind.NODE,
        "rel": VarKind.RELATIONSHIP,
        "p": VarKind.PATH,
        "bs": VarKind.VALUE,
        "x": VarKind.VALUE,
    }


def test_quantified_where_binds_inner_variables_and_parameters() -> None:
    q = _quantified("MATCH (a)((x)-[r]->(y) WHERE x.v < y.v AND r.w > $min){1,2}(b) RETURN a")
    assert q.where is not None
    assert {v.kind for n in ("x", "y") for v in _vars(q.where, n)} == {VarKind.NODE}
    assert _vars(q.where, "r")[0].kind is VarKind.RELATIONSHIP
    assert any(isinstance(n, ir.Param) and n.name == "min" for n in ir.walk(q.where))
    assert ir.Quantified in {type(n) for n in ir.walk(q)}
    assert q.where in list(ir.children(q))


def test_quantified_without_where_has_none() -> None:
    assert _quantified("MATCH (a)((x)-->(y)){1,2}(b) RETURN a").where is None
    assert _quantified("MATCH (a)-[r:T*1..3]->(b) RETURN a").where is None


@pytest.mark.parametrize(
    "query",
    [
        "MATCH (a)((x)-->(y) WHERE x.v < a.v){1,2}(b) RETURN a",  # outer node
        "MATCH (a) WITH a, 1 AS k MATCH (a)((x)-->(y) WHERE x.v < k){1,2}(b) RETURN a",
        "MATCH (a)((x)-->(y) WHERE y.v < b.v){1,2}(b) RETURN a",  # same-MATCH outer variable
    ],
)
def test_quantified_where_rejects_outer_variables(query: str) -> None:
    with pytest.raises(CypherUnsupportedError) as exc:
        _bind(query)
    assert exc.value.reason == "phase_b"
    assert "variables of that pattern and to parameters" in str(exc.value)


def test_quantified_where_unknown_variable_is_a_syntax_error() -> None:
    with pytest.raises(CypherSyntaxError):
        _bind("MATCH (a)((x)-->(y) WHERE x.v < zz.v){1,2}(b) RETURN a")


def test_quantified_where_rejects_aggregates() -> None:
    with pytest.raises(CypherSyntaxError):
        _bind("MATCH (a)((x)-->(y) WHERE count(x) > 1){1,2}(b) RETURN a")


def test_optional_call_sets_the_flag() -> None:
    plain = _bind("MATCH (a) CALL (a) { MATCH (a)-->(b) RETURN count(b) AS c } RETURN a, c")
    opt = _bind("MATCH (a) OPTIONAL CALL (a) { MATCH (a)-->(b) RETURN b } RETURN a, b")
    legacy = _bind("MATCH (a) OPTIONAL CALL { WITH a MATCH (a)-->(b) RETURN b } RETURN a, b")
    assert plain.parts[1].optional is False
    assert opt.parts[1].optional is True
    assert legacy.parts[1].optional is True
    assert legacy.parts[1].imports == ("a",)


def test_optional_call_in_transactions_is_still_rejected() -> None:
    query = "MATCH (a) OPTIONAL CALL (a) { RETURN 1 AS one } IN TRANSACTIONS RETURN one"
    # The validator stops it first (reason "write"); the binder keeps its own check.
    with pytest.raises(CypherUnsupportedError) as validated:
        validate(parse(query))
    assert validated.value.reason == "write"
    with pytest.raises(CypherUnsupportedError) as bound:
        bind(parse(query))
    assert bound.value.reason == "unsupported"


def test_group_variables_are_singletons_inside_and_lists_outside() -> None:
    plan = _bind(
        "MATCH (a)((x WHERE x.v > 0)-[r WHERE r.w > 1]->(y)){1,3}(b) "
        "WHERE size(x) > 1 RETURN x, r, y"
    )
    match = plan.parts[0]
    q = match.patterns[0].elements[1]
    assert isinstance(q, Quantified)
    assert _vars(q.inner[0].where, "x")[0].kind is VarKind.NODE
    assert _vars(q.inner[1].where, "r")[0].kind is VarKind.RELATIONSHIP
    assert _vars(match.where, "x")[0].kind is VarKind.NODE_GROUP
    kinds = {item.name: item.expr.kind for item in plan.parts[-1].items}
    assert kinds == {
        "x": VarKind.NODE_GROUP,
        "r": VarKind.RELATIONSHIP_GROUP,
        "y": VarKind.NODE_GROUP,
    }


def test_variable_length_relationship_is_a_group_variable() -> None:
    plan = _bind("MATCH (a)-[r:T*1..3]->(b) WHERE all(x IN r WHERE x.k = 1) RETURN r")
    q = plan.parts[0].patterns[0].elements[1]
    assert isinstance(q, Quantified)
    assert q.inner[1].var == "r"
    assert plan.parts[-1].items[0].expr == Var("r", VarKind.RELATIONSHIP_GROUP)


def test_with_opens_a_new_scope() -> None:
    _bind("MATCH (a)-->(b) WITH a RETURN a")
    with pytest.raises(CypherSyntaxError, match="`b` not defined"):
        _bind("MATCH (a)-->(b) WITH a RETURN b")


def test_value_used_as_node_in_a_later_pattern() -> None:
    """``UNWIND nodes AS n MATCH (n)-->()`` is accepted (WP5 types the value)."""
    plan = _bind("MATCH (a) WITH collect(a) AS ns UNWIND ns AS n MATCH (n)-->(m) RETURN m")
    node = plan.parts[3].patterns[0].elements[0]
    assert node.var == "n"


def test_existing_variable_is_a_reference() -> None:
    plan = _bind("MATCH (d:Document) MATCH (d)-[:HAS_STRUCTURE]->(s) RETURN s")
    assert plan.parts[1].patterns[0].elements[0] == NodeP("d", None, (), None)


def test_anonymous_aliases_skip_names_used_by_the_query() -> None:
    plan = _bind("MATCH (__a0)-[__r0]->()-->() RETURN __a0, __r0")
    elements = plan.parts[0].patterns[0].elements
    names = [e.var for e in elements]
    assert names == ["__a0", "__r0", "__a1", "__r1", "__a2"]
    assert len(set(names)) == len(names)


def test_anonymous_aliases_are_not_visible() -> None:
    plan = _bind("MATCH (a)-->() RETURN *")
    assert [item.name for item in plan.parts[-1].items] == ["a"]


def test_star_expands_alphabetically() -> None:
    plan = _bind("MATCH (b)-[r]->(a) RETURN *")
    assert [item.name for item in plan.parts[-1].items] == ["a", "b", "r"]


def test_return_column_names() -> None:
    plan = _bind("MATCH (`a b`) RETURN `a b`, `a b`.x AS alias, `a b`.y  +  1, count( * )")
    names = [item.name for item in plan.parts[-1].items]
    assert names == ["a b", "alias", "`a b`.y  +  1", "count( * )"]


def test_order_by_reuses_projected_expressions() -> None:
    plan = _bind("MATCH (d)-->(s) RETURN d.name, count(*) AS c ORDER BY d.name, count(*) DESC")
    ret = plan.parts[-1]
    assert [s.expr for s in ret.order] == [Var("d.name"), Var("c")]
    assert [s.descending for s in ret.order] == [False, True]


def test_order_by_sees_previous_variables_without_aggregation() -> None:
    plan = _bind("MATCH (a) WITH a.x AS x ORDER BY a.y WHERE a.z = 1 RETURN x")
    with_ = plan.parts[1]
    assert with_.order[0].expr == Prop(Var("a", VarKind.NODE), "y")
    assert with_.where is not None


def test_alias_shadows_previous_variable_in_order_by() -> None:
    plan = _bind("MATCH (n) RETURN n {.*} AS n ORDER BY n.k")
    assert plan.parts[-1].order[0].expr == Prop(Var("n", VarKind.VALUE), "k")


@pytest.mark.parametrize(
    "query",
    [
        "MATCH (a) WITH DISTINCT a.x AS x ORDER BY a.y RETURN x",
        "MATCH (a) RETURN a.x AS x, count(*) AS c ORDER BY a.y",
        "MATCH (a) WITH a.x AS x, count(*) AS c WHERE a.y = 1 RETURN x",
    ],
)
def test_distinct_or_aggregation_hides_previous_variables(query: str) -> None:
    with pytest.raises(CypherSyntaxError, match="not possible to access variables"):
        _bind(query)


def test_comprehension_variable_does_not_match_projected_expression() -> None:
    """A comprehension variable named like an outer one is not replaced by a projected item."""
    plan = _bind("MATCH (x) RETURN x.a AS xa ORDER BY [x IN [1] | x.a]")
    order = plan.parts[-1].order[0].expr
    assert isinstance(order, ir.ListComp)
    assert order.project == Prop(Var("x", VarKind.VALUE), "a")


# ---------------------------------------------------------------------------------------------
# Normalizations
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("length", "bounds"),
    [
        ("*", (1, None)),
        ("*3", (3, 3)),
        ("*2..", (2, None)),
        ("*..4", (1, 4)),
        ("*2..5", (2, 5)),
        ("*0..2", (0, 2)),
        ("*..", (1, None)),
    ],
)
def test_variable_length_to_quantified(length: str, bounds: tuple[int, int | None]) -> None:
    """D15 / 00-maestro 4.5.1."""
    q = _quantified(f"MATCH (a)<-[r:T|U{length} {{k: 1}}]-(b) RETURN a")
    assert (q.min, q.max) == bounds
    a, rel, b = q.inner
    assert rel == RelP("r", ("T", "U"), "in", (("k", Lit(1)),), None)
    assert a.var.startswith("__a") and b.var.startswith("__a")
    assert a.label_expr is None and a.where is None and b.where is None


@pytest.mark.parametrize(
    ("quantifier", "bounds"),
    [
        ("{1,3}", (1, 3)),
        ("{2,}", (2, None)),
        ("{,3}", (0, 3)),
        ("{4}", (4, 4)),
        ("+", (1, None)),
        ("*", (0, None)),
    ],
)
def test_quantifiers(quantifier: str, bounds: tuple[int, int | None]) -> None:
    assert (lambda q: (q.min, q.max))(
        _quantified(f"MATCH (a)((x)-->(y)){quantifier}(b) RETURN a")
    ) == bounds
    rel_q = _quantified(f"MATCH (a)-[r:T]->{quantifier}(b) RETURN a")
    assert (rel_q.min, rel_q.max) == bounds
    assert rel_q.inner[1].var == "r"


def test_let_filter_and_order_by_clause_are_with() -> None:
    plan = _bind(
        "MATCH (n) LET a = 1, b = a + 1 FILTER WHERE b > 1 ORDER BY n.x SKIP 1 LIMIT 2 RETURN n"
    )
    withs = [p for p in plan.parts if isinstance(p, With)]
    assert len(withs) == 4
    let_a, let_b, filt, order = withs
    assert [i.name for i in let_a.items] == ["n", "a"]
    assert [i.name for i in let_b.items] == ["a", "n", "b"]
    assert filt.where is not None and filt.order == () and not filt.distinct
    assert [i.name for i in filt.items] == ["a", "b", "n"]
    assert order.order[0].expr == Prop(Var("n", VarKind.NODE), "x")
    assert (order.skip, order.limit) == (Lit(1), Lit(2))


def test_legacy_call_with_imports() -> None:
    """D17: CALL { WITH x ... } == CALL (x) { ... }, without the importing WITH."""
    legacy = _bind("MATCH (d) CALL { WITH d MATCH (d)-->(n) RETURN count(n) AS c } RETURN d, c")
    scoped = _bind("MATCH (d) CALL (d) { MATCH (d)-->(n) RETURN count(n) AS c } RETURN d, c")
    assert ir_debug(legacy) == ir_debug(scoped)
    call = legacy.parts[1]
    assert call.imports == ("d",)
    assert isinstance(call.query.parts[0], Match)


def test_legacy_call_variants() -> None:
    assert _bind("MATCH (a)-->(b) CALL { WITH * RETURN 1 AS one } RETURN one").parts[1].imports == (
        "a",
        "b",
    )
    no_with = _bind("MATCH (a) CALL { MATCH (x) RETURN count(x) AS c } RETURN a, c").parts[1]
    assert no_with.imports == ()
    with pytest.raises(CypherSyntaxError, match="`a` not defined"):
        _bind("MATCH (a) CALL { MATCH (x) WHERE x = a RETURN count(x) AS c } RETURN c")
    union = _bind("MATCH (a) CALL { WITH a RETURN a.x AS v UNION WITH a RETURN a.y AS v } RETURN v")
    assert union.parts[1].imports == ("a",)
    assert isinstance(union.parts[1].query, UnionQuery)


@pytest.mark.parametrize(
    "first_with",
    [
        "WITH d WHERE d.x > 1",
        "WITH d AS e",
        "WITH d.x AS x",
        "WITH DISTINCT d",
        "WITH d ORDER BY d.x",
        "WITH d LIMIT 1",
    ],
)
def test_legacy_call_with_non_importing_with_is_phase_b(first_with: str) -> None:
    with pytest.raises(CypherUnsupportedError) as exc:
        _bind(f"MATCH (d) CALL {{ {first_with} RETURN 1 AS one }} RETURN one")
    assert exc.value.reason == "phase_b"


def test_scoped_call_imports() -> None:
    plan = _bind("MATCH (b)-->(a) CALL (*) { RETURN a.x AS v } RETURN v")
    assert plan.parts[1].imports == ("a", "b")
    with pytest.raises(CypherSyntaxError, match="`b` not defined"):
        _bind("MATCH (b)-->(a) CALL (a) { RETURN b.x AS v } RETURN v")
    with pytest.raises(CypherSyntaxError, match="already declared"):
        _bind("MATCH (a) CALL (a) { RETURN a } RETURN a")


def test_pattern_predicate_is_exists() -> None:
    plan = _bind("MATCH (d) WHERE NOT ((d)-[:T]->()) RETURN d")
    sub = plan.parts[0].where.expr
    assert isinstance(sub, ExistsSub)
    assert isinstance(sub.query.parts[0], Match)
    with pytest.raises(CypherSyntaxError, match="new variables"):
        _bind("MATCH (d) WHERE (d)-->(x) RETURN d")


def test_exists_and_count_short_forms() -> None:
    plan = _bind("MATCH (n) RETURN EXISTS { (n)-->(m) WHERE m.x = 1 } AS e, COUNT { (n)--() } AS c")
    e, c = (item.expr for item in plan.parts[-1].items)
    assert isinstance(e, ExistsSub) and isinstance(c, CountSub)
    assert e.query.parts[0].where is not None


def test_case_forms() -> None:
    plan = _bind(
        "RETURN CASE $x WHEN 1, 2 THEN 'a' ELSE 'b' END AS simple, "
        "CASE $x WHEN > 5 THEN 'big' WHEN IS NULL THEN 'none' WHEN 3 THEN 'three' END AS ext, "
        "CASE WHEN $x = 1 THEN 1 END AS generic"
    )
    simple, ext, generic = (item.expr for item in plan.parts[-1].items)
    assert simple == Case(Param("x"), ((Lit(1), Lit("a")), (Lit(2), Lit("a"))), Lit("b"))
    assert ext.subject is None and len(ext.whens) == 3
    assert ext.whens[0][0] == ir.Compare((Param("x"), Lit(5)), (">",))
    assert ext.whens[1][0] == ir.IsNull(Param("x"), negated=False)
    assert ext.whens[2][0] == ir.Compare((Param("x"), Lit(3)), ("=",))
    assert generic.subject is None and generic.default is None


def test_trim_forms() -> None:
    plan = _bind(
        "RETURN trim($s) AS a, trim(BOTH 'x' FROM $s) AS b, trim(LEADING FROM $s) AS c, "
        "trim(TRAILING 'y' FROM $s) AS d"
    )
    exprs = [item.expr for item in plan.parts[-1].items]
    assert exprs == [
        Func("trim", (Param("s"),)),
        Func("btrim", (Param("s"), Lit("x"))),
        Func("ltrim", (Param("s"),)),
        Func("rtrim", (Param("s"), Lit("y"))),
    ]


def test_index_property_and_dynamic_property() -> None:
    plan = _bind(
        "MATCH (n)-[r]->() RETURN n['k'] AS a, n[$k] AS b, r[$k] AS c, [1][0] AS d, $m[$k] AS e"
    )
    a, b, c, d, e = (item.expr for item in plan.parts[-1].items)
    assert a == Prop(Var("n", VarKind.NODE), "k")
    assert isinstance(b, ir.DynProp) and isinstance(c, ir.DynProp)
    assert d == Index(ir.ListLit((Lit(1),)), Lit(0))
    assert e == Index(Param("m"), Param("k"))


def test_label_expressions() -> None:
    plan = _bind("MATCH (a:A:B), (b:A|B), (c:!A), (d:%), (e:(A|B)&!C) RETURN 1 AS x")
    labels = [p.elements[0].label_expr for p in plan.parts[0].patterns]
    assert labels == [
        LabelAnd((LabelName("A"), LabelName("B"))),
        LabelOr((LabelName("A"), LabelName("B"))),
        LabelNot(LabelName("A")),
        LabelAny(),
        LabelAnd((LabelOr((LabelName("A"), LabelName("B"))), LabelNot(LabelName("C")))),
    ]


def test_relationship_types_and_directions() -> None:
    plan = _bind("MATCH (a)-[:A|B]->(b)<-[:%]-(c)-[:`X Y`]-(d)<-->(e) RETURN 1 AS x")
    rels = [e for e in plan.parts[0].patterns[0].elements if isinstance(e, RelP)]
    assert [(r.types, r.direction) for r in rels] == [
        (("A", "B"), "out"),
        (None, "in"),
        (("X Y",), "both"),
        (None, "both"),
    ]


def test_selectors() -> None:
    def selector(prefix: str) -> str | None:
        return _first(_bind(f"MATCH p = {prefix} (a)-[:T]->+(b) RETURN p"), PathP).selector

    assert selector("ANY SHORTEST") == "ANY SHORTEST"
    assert selector("SHORTEST 1") == "ANY SHORTEST"
    assert selector("ALL SHORTEST") == "ALL SHORTEST"
    assert selector("ALL") is None


def test_literals() -> None:
    plan = _bind(
        r"RETURN 'a\'b\n\\c\q' AS s, 0x1F AS h, 0o17 AS o, 1.5e3 AS f, -9223372036854775808 AS m, "
        "Infinity AS inf, NaN AS nan, null AS n, true AS t, {k: [1, 2]} AS mp"
    )
    values = {item.name: item.expr for item in plan.parts[-1].items}
    assert values["s"] == Lit("a'b\n\\c\\q")
    assert values["h"] == Lit(31) and values["o"] == Lit(15)
    assert values["f"] == Lit(1500.0) and values["m"] == Lit(-(2**63))
    assert values["inf"] == Lit(math.inf) and math.isnan(values["nan"].value)
    assert values["n"] == Lit(None) and values["t"] == Lit(True)
    assert values["mp"] == ir.MapLit((("k", ir.ListLit((Lit(1), Lit(2)))),))


def test_type_tests_basic_types() -> None:
    plan = _bind(
        "MATCH (n) RETURN n.a IS :: INT AS a, n.b IS NOT :: STRING AS b, n.c :: BOOL AS c, "
        "n IS :: NODE AS d, n.e IS TYPED FLOAT AS e"
    )
    tests = [item.expr for item in plan.parts[-1].items]
    assert [(t.type_name, t.negated) for t in tests] == [
        ("INTEGER", False),
        ("STRING", True),
        ("BOOLEAN", False),
        ("NODE", False),
        ("FLOAT", False),
    ]


def test_function_names_are_lowercase() -> None:
    plan = _bind("MATCH (n) RETURN toLower(n.x) AS a, COUNT(DISTINCT n) AS b, Count(*) AS c")
    a, b, c = (item.expr for item in plan.parts[-1].items)
    assert a.name == "tolower" and (b.name, b.distinct) == ("count", True)
    assert isinstance(c, ir.CountStar)


def test_union() -> None:
    plan = _bind("RETURN 1 AS x UNION ALL RETURN 2 AS x UNION ALL RETURN 3 AS x")
    assert isinstance(plan, UnionQuery) and plan.all and len(plan.branches) == 3
    assert not _bind("RETURN 1 AS x UNION RETURN 2 AS x").all
    assert not _bind("RETURN 1 AS x UNION DISTINCT RETURN 2 AS x").all


def test_hints_are_dropped() -> None:
    plan = _bind("MATCH (n:Document) USING INDEX n:Document(path) WHERE n.path = $p RETURN n")
    assert isinstance(plan.parts[0], Match)


def test_finish() -> None:
    plan = _bind("MATCH (n) FINISH")
    assert isinstance(plan.parts[-1], ir.Finish)
    assert isinstance(_bind("MATCH (n) RETURN n").parts[-1], Return)


# ---------------------------------------------------------------------------------------------
# Restrictions of 00-maestro 4.5 and the other rejections
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "reason"),
    [
        ("MATCH (a)((x)-->(y)-->(z)){1,2}(b) RETURN a", "phase_b"),  # two inner relationships
        ("MATCH (a)((x)){1,2}(b) RETURN a", "phase_b"),  # no inner relationship
        ("MATCH (a)((x)-[*]->(y)){1,2}(b) RETURN a", "phase_b"),  # variable length inside
        ("MATCH (a)((x)-->(y) WHERE x.v < a.v){1,2}(b) RETURN a", "phase_b"),  # outer variable
        ("MATCH ((x)-->(y)) RETURN x", "phase_b"),  # parenthesized path without quantifier
        ("MATCH (a)(p = (x)-->(y)){1,2}(b) RETURN a", "phase_b"),  # path variable inside
        ("MATCH p = SHORTEST 2 (a)-->+(b) RETURN p", "phase_b"),
        ("MATCH p = SHORTEST $k (a)-->+(b) RETURN p", "phase_b"),
        ("MATCH p = SHORTEST 0 (a)-->+(b) RETURN p", "unsupported"),
        ("MATCH (a)-[:A&B]->(b) RETURN a", "phase_b"),
        ("MATCH (a)-[:!A]->(b) RETURN a", "phase_b"),
        ("RETURN [x IN [1] WHERE x > 0] AS l, all(x IN [true]) AS b", "phase_b"),
        ("RETURN 1 IS :: LIST<INTEGER> AS x", "phase_b"),
        ("RETURN 1 IS :: INTEGER NOT NULL AS x", "phase_b"),
        ("RETURN 1 IS :: INTEGER | STRING AS x", "phase_b"),
        ("RETURN 1 IS :: DATE AS x", "phase_b"),
        ("RETURN apoc.text.join(['a'], ',') AS x", "unsupported"),
        ("RETURN '" + chr(92) + "u0041' AS x", "unsupported"),  # a \u escape
        ("RETURN 1 AS a, 2 AS b UNION RETURN 2 AS b, 1 AS a", "phase_b"),
        ("MATCH (a) RETURN a.x AS x, count(*) AS c ORDER BY max(x)", "phase_b"),
    ],
)
def test_unsupported(query: str, reason: str) -> None:
    with pytest.raises(CypherUnsupportedError) as exc:
        _bind(query)
    assert exc.value.reason == reason


@pytest.mark.parametrize(
    ("query", "message"),
    [
        ("MATCH (a) RETURN b", "`b` not defined"),
        ("MATCH (a) MATCH p = (a)-->(b) MATCH p = (b)-->(c) RETURN p", "`p` already declared"),
        ("UNWIND [1] AS x UNWIND [2] AS x RETURN x", "`x` already declared"),
        ("MATCH (a) LET a = 1 RETURN a", "`a` already declared"),
        ("MATCH (a) WITH a.x RETURN 1 AS one", "must be aliased"),
        ("MATCH (a) RETURN a MATCH (b) RETURN b", "RETURN can only be used at the end"),
        ("MATCH (a)", "must conclude with a RETURN clause"),
        ("MATCH (a) CALL (a) { MATCH (a)-->(b) } RETURN a", "must conclude with a RETURN clause"),
        ("MATCH (a) RETURN a, a", "Multiple result columns"),
        ("RETURN 1 AS a UNION RETURN 2 AS b", "same return column names"),
        ("RETURN 1 AS a UNION ALL RETURN 2 AS a UNION RETURN 3 AS a", "UNION and UNION ALL"),
        ("MATCH (a) WHERE a.x != 1 RETURN a", "'<>'"),
        ("RETURN 9223372036854775808 AS x", "integer is too large"),
        ("MATCH (a) WHERE count(a) > 1 RETURN a", "aggregating function in WHERE"),
        ("MATCH (a) RETURN a ORDER BY count(*)", "aggregating function in ORDER BY"),
        ("MATCH (a) RETURN a SKIP a.x", "SKIP cannot reference variables"),
        ("MATCH (a)-[r]->(b), (c)-[r]->(d) RETURN a", "more than one relationship"),
        ("MATCH (a) MATCH (a)-[a]->(b) RETURN a", "Type mismatch"),
        ("MATCH (a)-[r]->(b) MATCH (r) RETURN r", "Type mismatch"),
        ("MATCH (a)-[r]->(b) MATCH (a)-[r*]->(b) RETURN r", "must be new"),
        ("MATCH (x) MATCH (a)((x)-->(y)){1,2}(b) RETURN a", "must be new"),
        ("MATCH (n $props) RETURN n", "Parameter maps cannot be used"),
        ("RETURN COLLECT { MATCH (n) RETURN n.a, n.b } AS x", "exactly one column"),
        ("RETURN *", r"RETURN \* is not allowed"),
        ("MATCH (a)-[*1..2 ]->{1,2}(b) RETURN a", "cannot have a quantifier"),
        ("MATCH (a)-[*3..2]->(b) RETURN a", "lower bound"),
        ("MATCH (a)((x)-->(y)){3,2}(b) RETURN a", "lower bound"),
        ("MATCH (a)(b) RETURN a", "Juxtaposed"),
    ],
)
def test_syntax_errors(query: str, message: str) -> None:
    with pytest.raises(CypherSyntaxError, match=message):
        _bind(query)
