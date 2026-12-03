"""
tests/unit/cypher/test_translate.py -- ``cypher.translate()`` without a database (WP6a-b).

The public pipeline (check_limits -> parse -> validate -> bind -> compile), the shape of
``CompiledQuery`` (00-maestro 3.2), the bound parameter names (4.1 rule 1), D21, the scope of
a closed layer (4.3.1 rule 2) and the constructs that later work packages compile, which
must be rejected (never translated approximately). Results on real engines:
``tests/sql/test_cypher_patterns.py``.
"""

from __future__ import annotations

import re

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite

from scinr.newton.cypher import compile as compile_package
from scinr.newton.cypher import parser as parser_module
from scinr.newton.cypher import translate
from scinr.newton.cypher.compile import ColumnKind, CompiledQuery
from scinr.newton.cypher.compile.expressions import Parameters
from scinr.newton.cypher.compile.scope import Binding, Context, Layer, LayerResolver, Scope
from scinr.newton.cypher.types import StaticType
from scinr.newton.exceptions import CypherSyntaxError, CypherUnsupportedError
from scinr.newton.sql import tables
from scinr.newton.sql.dialect import (
    REFERENCE_PARAMETER_NAMES,
    Dialect,
    PostgresDialect,
    SqliteDialect,
)

DIALECTS = [
    pytest.param(PostgresDialect(), postgresql.dialect(), id="postgres"),
    pytest.param(SqliteDialect(), sqlite.dialect(), id="sqlite"),
]

EXAMPLE_1_GUARD = (
    "CYPHER 25 MATCH (d:Document {latest: true} WHERE d.tenant_id IN $__scope_tenants)\n"
    "  -[:HAS_STRUCTURE]->(s:StructureNode WHERE s.tenant_id IN $__scope_tenants)\n"
    "WHERE s.title CONTAINS $__scope_s0\n"
    "RETURN d.name AS doc, count(s) AS n ORDER BY n DESC LIMIT 10"
)
GUARD_PARAMS = {"__scope_tenants": ["acme", "__public__"], "__scope_s0": "riesgo"}


def _sql(compiled: CompiledQuery, sa_dialect) -> str:
    return str(compiled.statement.compile(dialect=sa_dialect))


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
def test_wp6a_compiled_query_shape(dialect: Dialect, sa_dialect) -> None:
    compiled = translate(EXAMPLE_1_GUARD, GUARD_PARAMS, dialect=dialect)
    assert isinstance(compiled.statement, sa.Select)
    assert compiled.columns == ("doc", "n")
    assert compiled.hydration == (ColumnKind.SCALAR, ColumnKind.SCALAR)
    assert compiled.shortest is None
    assert all(
        re.fullmatch(r"p\d+", name) or name in REFERENCE_PARAMETER_NAMES  # + reference keys
        for name in compiled.params
    )
    assert compiled.params[_param_named(compiled, GUARD_PARAMS["__scope_tenants"])] == [
        "acme",
        "__public__",
    ]


def _param_named(compiled: CompiledQuery, value) -> str:
    (name,) = [k for k, v in compiled.params.items() if v == value]
    return name


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
def test_wp6a_one_pn_per_cypher_parameter_and_one_per_literal(dialect, sa_dialect) -> None:
    """4.1 rule 1: ``$x`` twice is one ``pN``; each literal its own ``pN``."""
    query = "MATCH (d:Document) WHERE d.name = $x OR d.path = $x RETURN 'a' AS a, 'a' AS b"
    compiled = translate(query, {"x": "v"}, dialect=dialect)
    assert [v for v in compiled.params.values() if v == "v"] == ["v"]
    assert [v for v in compiled.params.values() if v == "a"] == ["a", "a"]
    sql = _sql(compiled, sa_dialect)
    x = _param_named(compiled, "v")
    if sa_dialect.name == "postgresql":
        assert sql.count(f"%({x})s") == 2
    # The tenant list of the guard: one expanding pN, used for d and for s.
    compiled = translate(EXAMPLE_1_GUARD, GUARD_PARAMS, dialect=dialect)
    tenants = _param_named(compiled, GUARD_PARAMS["__scope_tenants"])
    assert _sql(compiled, sa_dialect).count(f"POSTCOMPILE_{tenants}]") == 2


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
def test_wp6a_sql_does_not_depend_on_parameter_values(dialect, sa_dialect) -> None:
    """D21: same types, different values -> the same SQL."""
    sqls = {
        _sql(translate(EXAMPLE_1_GUARD, params, dialect=dialect), sa_dialect)
        for params in (
            GUARD_PARAMS,
            {"__scope_tenants": [], "__scope_s0": ""},
            {"__scope_tenants": ["a", "b", "c", "d", "e", "f"], "__scope_s0": "x" * 50},
        )
    }
    assert len(sqls) == 1


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
def test_wp6a_nothing_of_the_query_is_sql_text(dialect, sa_dialect) -> None:
    """Labels, types, roles, literals and variable names never appear in the SQL (5.1)."""
    query = (
        "MATCH (`evil name`:Section {title: 'drop table'})-[`r r`:HAS_CHILD]->(c:Section) "
        "WHERE c.title STARTS WITH 'zz' RETURN `evil name`.id AS `x; --`"
    )
    sql = _sql(translate(query, {}, dialect=dialect), sa_dialect)
    for text in ("evil", "r r", "drop table", "zz", "HAS_CHILD", "section", "Section", "x; --"):
        assert text not in sql


def test_wp6a_recursion_error_is_a_limits_rejection() -> None:
    """Nesting below the bracket limit can still exhaust the parser: reason ``limits``."""
    depth = 99  # check_limits accepts 100
    query = "RETURN " + "(" * depth + "1" + ")" * depth + " AS x"
    with pytest.raises(CypherUnsupportedError) as info:
        translate(query, {}, dialect=SqliteDialect())
    assert info.value.reason == "limits"


def test_wp6a_recursion_error_of_the_parser_is_converted(monkeypatch) -> None:
    def explode(text: str):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(parser_module, "parse", explode)
    with pytest.raises(CypherUnsupportedError) as info:
        translate("RETURN 1 AS x", {}, dialect=SqliteDialect())
    assert info.value.reason == "limits"


def test_wp6a_statement_must_be_a_select(monkeypatch) -> None:
    """5.1.2: ``translate()`` checks the statement type before returning it."""

    def fake(plan, dialect, params):
        return CompiledQuery(sa.delete(tables.documents), {}, (), (), None)

    monkeypatch.setattr(compile_package, "compile_query", fake)
    with pytest.raises(CypherUnsupportedError):
        translate("RETURN 1 AS x", {}, dialect=SqliteDialect())


def test_wp6a_limits_and_syntax_errors() -> None:
    with pytest.raises(CypherUnsupportedError) as info:
        translate("RETURN 1 AS x " + " " * 20_000, {}, dialect=SqliteDialect())
    assert info.value.reason == "limits"
    with pytest.raises(CypherSyntaxError):
        translate("MATCH (n:Document RETURN n", {}, dialect=SqliteDialect())
    with pytest.raises(CypherUnsupportedError) as info:
        translate("MATCH (n:Document) DELETE n", {}, dialect=SqliteDialect())
    assert info.value.reason == "write"
    with pytest.raises(CypherSyntaxError):  # parameter not given
        translate(
            "MATCH (n:Document) WHERE n.name = $missing RETURN n.path", {}, dialect=SqliteDialect()
        )
    with pytest.raises(CypherSyntaxError):
        translate("MATCH (n:Document) RETURN n.path LIMIT 1.5", {}, dialect=SqliteDialect())


#: Constructs of later work packages: rejected with ``phase_b`` until then.
#: Compiled since WP6b (rejected by WP6a).
WP6B = [
    "MATCH (n) RETURN n",
    "MATCH (n:Document|Theme) RETURN n.name",
    "MATCH (n:!Document) RETURN n.name",
    "MATCH (d:Document)-[:HAS_STRUCTURE]->(s) RETURN s.title",
    "MATCH (a:Document)-[:IS_COMPOSED_OF]-(b:Document) RETURN a.path",
    "MATCH (c:CatalogModel)-[:HAS_FIELD]->(f:ModelField) RETURN f.name",
    "MATCH (m:ModelDecision)-[:MATCHED_MODEL]->(c:CatalogModel) RETURN c.name",
    "MATCH (d:Document) RETURN d[$k]",
    "MATCH (d:Document) RETURN labels(d)",
    "MATCH (d:Document) RETURN keys(d)",
]

#: Compiled since WP6c (rejected before).
WP6C = [
    "MATCH (d:Document)-[r:HAS_STRUCTURE]->(s) RETURN startNode(r).path",
    "MATCH (d:Document)-[r:HAS_STRUCTURE]->(s) RETURN labels(endNode(r))",
    "MATCH (d:Document)-[r:HAS_STRUCTURE]->(s) RETURN endNode(r):Section AS x",
    "MATCH (d:Document) WITH d RETURN d.path",
    "MATCH (d:Document) WITH d.path AS p RETURN p",
    "MATCH (d:Document) LET x = 1 RETURN x",
    "MATCH (d:Document) RETURN DISTINCT d ORDER BY d.path",
]

#: Compiled since WP6d (rejected before).
WP6D = [
    "OPTIONAL MATCH (d:Document) RETURN d.path",
    "UNWIND [1, 2] AS x RETURN x",
    "MATCH (d:Document) RETURN d.path AS p UNION RETURN 'x' AS p",
    "MATCH (d:Document) FINISH",
]

#: Compiled since WP7 (rejected before).
WP7 = [
    "MATCH (d:Document) WHERE EXISTS { (d)-[:HAS_STRUCTURE]->(:StructureNode) } RETURN 1",
    "MATCH (d:Document) RETURN COUNT { (d)-[:HAS_STRUCTURE]->(:StructureNode) } AS c",
]

#: Compiled since WP7 on Postgres (LATERAL); rejected on SQLite (not a pure aggregate, D17).
WP7_POSTGRES = ["MATCH (d:Document) CALL (d) { RETURN 1 AS one } RETURN one"]

#: Compiled since WP8 (rejected before).
WP8 = [
    "MATCH (a:Document)-[:IS_COMPOSED_OF*1..3]->(b:Document) RETURN b.path",
    "MATCH (a:Document)(()-[:IS_COMPOSED_OF]->()){1,3}(b:Document) RETURN b.path",
    "MATCH p = (a:Document)-[:IS_COMPOSED_OF]->(b:Document) RETURN p",
    "MATCH ANY SHORTEST (a:Document)-[:IS_COMPOSED_OF]->+(b:Document) RETURN b.path",
]

LATER = [
    ("MATCH (a:Document)-[r:IS_COMPOSED_OF]->(b:Document) MATCH (a)-[r]->(b) RETURN 1", ""),
    # _bfs.shortest_path returns one shortest path per pair (00-maestro 4.5, WP8).
    ("MATCH p = ALL SHORTEST (a:Document)-[:IS_COMPOSED_OF]->+(b:Document) RETURN p", ""),
]


@pytest.mark.parametrize("query", WP6B + WP6C + WP6D + WP7 + WP8)
@pytest.mark.parametrize(
    "dialect", [PostgresDialect(), SqliteDialect()], ids=["postgres", "sqlite"]
)
def test_wp6b_constructs_rejected_by_wp6a_now_compile(query: str, dialect: Dialect) -> None:
    compiled = translate(query, {"k": "path"}, dialect=dialect)
    assert isinstance(compiled.statement, sa.Select | sa.CompoundSelect)


@pytest.mark.parametrize("query", WP7_POSTGRES)
def test_wp7_call_with_imports_compiles_on_postgres_only(query: str) -> None:
    compiled = translate(query, {"k": "path"}, dialect=PostgresDialect())
    assert isinstance(compiled.statement, sa.Select | sa.CompoundSelect)
    with pytest.raises(CypherUnsupportedError) as info:
        translate(query, {"k": "path"}, dialect=SqliteDialect())
    assert info.value.reason == "unsupported"
    assert "LATERAL" in str(info.value)


@pytest.mark.parametrize("query, wp", LATER)
@pytest.mark.parametrize(
    "dialect", [PostgresDialect(), SqliteDialect()], ids=["postgres", "sqlite"]
)
def test_wp6a_later_constructs_are_rejected(query: str, wp: str, dialect: Dialect) -> None:
    with pytest.raises(CypherUnsupportedError) as info:
        translate(query, {"k": "path"}, dialect=dialect)
    assert info.value.reason == "phase_b"
    assert "not supported yet" in str(info.value)
    if wp:
        assert wp in str(info.value)


def test_wp6a_scope_close_and_reopen() -> None:
    """4.3.1 rule 2: only identity columns, generated names, no table in the next layer."""
    ctx = Context(SqliteDialect(), Parameters(SqliteDialect(), {}))
    documents = tables.documents.alias("__n0")
    edges = tables.edges.alias("__e1")
    scope = Scope()
    scope.bind(
        "d",
        Binding(
            "node",
            {"label": ctx.constant("Document"), "key": documents.c._key},
            labels=frozenset({"Document"}),
            table=documents,
            table_label="Document",
        ),
    )
    scope.bind(
        "x y",  # any Cypher name: it is never a SQL name
        Binding(
            "node",
            {"label": documents.c.name, "key": documents.c.path},  # a label column
            labels=frozenset({"Document", "Theme"}),
            table=documents,
        ),
    )
    scope.bind(
        "r", Binding("relationship", {"tbl": ctx.constant("e"), "id": edges.c.id}, table=edges)
    )
    scope.bind(
        "v", Binding("value", {"value": documents.c.version}, static_type=StaticType.INTEGER)
    )
    closed = scope.close(ctx)
    assert {k: tuple(v) for k, v in closed.exposed.items()} == {
        "d": ("key",),  # one candidate label: the label is a constant
        "x y": ("label", "key"),
        "r": ("tbl", "id"),
        "v": ("value",),
    }
    names = [c.name for c in closed.columns]
    assert all(re.fullmatch(r"__v\d+_(key|label|tbl|id|value)", n) for n in names)
    subquery = sa.select(*closed.columns).select_from(documents).subquery("__q9")
    reopened = closed.reopen(subquery)
    assert all(reopened.get(n).table is None for n in ("d", "x y", "r", "v"))
    d = reopened.get("d")
    assert d.columns["key"].table is subquery
    assert d.columns["label"] is scope.get("d").columns["label"]  # the constant
    resolver = LayerResolver(reopened, ctx)
    typed = resolver.variable(sa_var("d"))
    assert typed.type is StaticType.NODE
    with pytest.raises(CypherUnsupportedError) as info:  # rule 3 needs a layer to join in
        resolver.property(typed, "path")
    assert info.value.reason == "unsupported"
    # Rule 3: one join by key per variable and layer; LEFT JOIN for a nullable entity.
    layer = Layer(scope=reopened, from_=subquery)
    resolver = LayerResolver(reopened, ctx, layer=layer)
    resolver.property(resolver.variable(sa_var("d")), "path")
    resolver.property(resolver.variable(sa_var("d")), "name")
    sql = str(sa.select(sa.literal(1)).select_from(layer.from_).compile(dialect=sqlite.dialect()))
    assert sql.count("JOIN documents") == 1 and "LEFT" not in sql
    reopened.get("v")  # values never join
    nullable = reopened.get("x y")
    nullable.nullable = True
    resolver.property(resolver.variable(sa_var("x y")), "path")
    sql = str(sa.select(sa.literal(1)).select_from(layer.from_).compile(dialect=sqlite.dialect()))
    assert "LEFT OUTER JOIN (SELECT" in sql  # any_node of Document|Theme
    relationship = reopened.get("r")
    resolver.entity_function("type", [resolver.variable(sa_var_rel("r"))])
    assert relationship.table is not None and relationship.table.element is tables.edges


def sa_var_rel(name: str):
    from scinr.newton.cypher import ir

    return ir.Var(name, ir.VarKind.RELATIONSHIP)


def sa_var(name: str):
    from scinr.newton.cypher import ir

    return ir.Var(name, ir.VarKind.NODE)


def test_wp6a_reference_tags_are_fixed() -> None:
    for dialect in (PostgresDialect(), SqliteDialect()):
        with pytest.raises(ValueError):
            dialect.json_reference("$x", [])
        with pytest.raises(ValueError):
            dialect.json_reference("name", [])
        with pytest.raises(ValueError):  # property keys never start with '$'
            Dialect.validate_identifier("$n")


# -- WP6b ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query, branches",
    [
        ("MATCH (a), (b), (c), (d) RETURN 1 AS x", 64),  # 16 tables each
        ("MATCH (a)--(b)--(c) RETURN 1 AS x", 3 * 16 + 2 * (2 + 2)),
        ("MATCH (a:Document)--(b:Document) RETURN 1 AS x", 2),  # edges_both only
        ("MATCH (a:CatalogModel)-->(b) RETURN 1 AS x", 16 + 2),  # b any_node, edge_union
        ("MATCH (a:CatalogModel)-[:HAS_FIELD]->(b) RETURN 1 AS x", 0),  # catalog_edges only
        ("MATCH (a:Document)-[:HAS_STRUCTURE]->(b) RETURN 1 AS x", 0),  # b: structure_nodes
    ],
)
def test_wp6b_union_branches_are_counted(query: str, branches: int, monkeypatch) -> None:
    """00-maestro 5.4: one per candidate of each any_node, 2 per edges_both / edge_union."""
    from scinr.newton.cypher.compile import scope

    seen: list[int] = []
    original = scope.Context.add_branches

    def spy(self, count: int) -> None:
        original(self, count)
        seen.append(self.branches)

    monkeypatch.setattr(scope.Context, "add_branches", spy)
    translate(query, {}, dialect=SqliteDialect())
    assert (seen[-1] if seen else 0) == branches


@pytest.mark.parametrize(
    "query",
    [
        # More than DEFAULT_MAX_UNION_BRANCHES (96) since WP12 (it was 64): 7 * 16 = 112, ...
        "MATCH (a), (b), (c), (d), (e), (f), (g) RETURN 1 AS x",
        "MATCH (a)--(b)--(c)--(d)--(e)--(f) RETURN 1 AS x",
        "MATCH (a)--(b)--(c), (d), (e), (f), (g:Document) RETURN 1 AS x",
    ],
)
def test_wp6b_too_many_union_branches(query: str) -> None:
    with pytest.raises(CypherUnsupportedError) as info:
        translate(query, {}, dialect=SqliteDialect())
    assert info.value.reason == "limits"


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
def test_wp6b_nothing_of_the_query_is_sql_text(dialect, sa_dialect) -> None:
    """Labels, types, roles and keys of any_node / edge_union / labels() are bound (5.1)."""
    query = (
        "MATCH (x)-[r:MADE_BY|SUPPLIED_BY]-(y:EntityLabel|CatalogModel) "
        "WHERE x:Section OR x:Theme RETURN labels(x), elementId(r), x[$k], keys(y), r:MADE_BY"
    )
    sql = _sql(translate(query, {"k": "evil key"}, dialect=dialect), sa_dialect)
    for text in (
        "MADE_BY",
        "SUPPLIED_BY",
        "EntityLabel",
        "CatalogModel",
        "Section",
        "'section'",
        "Theme",
        "evil",
        "StructureNode",
        "Document",
    ):
        assert text not in sql, text


@pytest.mark.parametrize("dialect, sa_dialect", DIALECTS)
def test_wp6b_sql_is_deterministic_and_value_free(dialect, sa_dialect) -> None:
    """D21 and no dependence on set order: the same SQL for other values, every time."""
    query = (
        "MATCH (m WHERE m.tenant_id IN $t)-[r]-(e WHERE e:CatalogModel|Theme OR e.v = $v) "
        "RETURN labels(e), m[$k]"
    )
    sqls = {
        _sql(translate(query, params, dialect=dialect), sa_dialect)
        for params in (
            {"t": ["a"], "v": "x", "k": "name"},
            {"t": [], "v": "", "k": ""},
            {"t": ["a", "b", "c"], "v": "y" * 30, "k": "path"},
        )
    }
    assert len(sqls) == 1
