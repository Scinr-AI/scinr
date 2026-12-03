"""
Builds ``fuzz.jsonl``: 2,000 random read queries, rewritten by the tenant guard of graphApi.

Run it with the Python of graphApi (it imports only the guard, nothing from scinr)::

    $GRAPH_API/.venv/bin/python \\
        scripts/cypher_corpus/fuzz_corpus.py

The generator is the query builder of ``graphApi/tests/test_cypher_guard_fuzz.py`` adapted to
newton's real schema and driven by ``random.Random(SEED)`` (the same file every run): patterns,
quantified paths, inline and outer ``WHERE`` aimed at other tenants, subqueries, aggregates,
``UNION``, ``FILTER`` / ``LET`` / ``WHEN``, error side channels. What changed from the original:

* labels are the primary labels of ``sql/names.py`` ``LABEL_TABLE`` plus the role labels of
  ``ingest/nodes.py`` ``ROLE_TO_LABEL``; relationship types are the ones the ingest writes;
  properties are columns of ``sql/tables.py`` ``TYPED_COLUMNS`` (and a few ``props`` keys);
* no ``Note`` / ``Private_*`` / ``Seed`` labels, no ``secret_*`` properties, no ``Document:Theme``
  tenant-data labels (they do not exist in the SQL schema);
* no ``db.*`` procedures (fulltext, vector, metadata) and no ``NEXT``: newton rejects them;
* the temporal ``date()`` / ``duration()`` error probes are left out (not in the function table).

Each query goes through ``TenantCypherGuard().rewrite(query, params, [TENANT, "__public__"])``;
the ones it refuses are skipped (and counted) until ``TARGET`` accepted queries are collected.
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# GRAPH_API: checkout of graphApi (default: the sibling of this repository).
GRAPH_API_SRC = Path(os.environ.get("GRAPH_API", REPO.parent / "pocs/services/graphApi")) / "src"
sys.path.insert(0, str(GRAPH_API_SRC))

from utils.cypher_guard import CypherGuardError, TenantCypherGuard  # noqa: E402

OUT = REPO / "tests" / "cypher" / "corpus" / "fuzz.jsonl"
SEED = 20261124
TARGET = 2000
TENANT = "golden-a"
OTHER = "golden-b"
PUBLIC = "__public__"

# Primary labels (sql/names.py LABEL_TABLE) and role labels (ingest/nodes.py ROLE_TO_LABEL).
LABELS = ["", ":Document", ":StructureNode", ":Entity", ":ModelDecision", ":ModelInstance", ":CatalogModel",
          ":ModelField", ":Theme", ":EntityLabel", ":LabeledEntity", ":ExtractionResult", ":InfoUnit",
          ":StructureNode&Section", ":Section", ":Subsection", ":Table", ":Row", ":Document|CatalogModel",
          ":ModelInstance|EntityLabel", ":!Document", ":!ModelInstance", ":!StructureNode", ":%",
          ":(Document|StructureNode)&!Theme", ":(Theme|CatalogModel)&!Document", ":ProposedModel",
          ":ComplementaryMatch", ":$('Document')", ":$any(['Document', 'Theme'])"]  # fmt: skip
NODE_PROPS = ["", "", "", "", "", "", f" {{tenant_id: '{OTHER}'}}", f" {{tenant_id: '{TENANT}'}}",
              " {latest: true}", " {is_folder: false}", " {role: 'section'}", " {version: 1}",
              " {model_class: 'BatchAnalysis'}", " {label: 'Manufacturer'}",
              " {theme: 'stability'}"]  # fmt: skip
REL_TYPES = ["", ":HAS_STRUCTURE", ":HAS_CHILD", ":HAS_ENTITY", ":HAS_MODEL_DECISION", ":MATCHED_MODEL",
             ":HAS_FIELD", ":IS_COMPOSED_OF", ":HAS_CHILD|HAS_ENTITY", ":HAS_EXTRACTION",
             ":HAS_INFO_UNIT", ":REFERENCES", ":HAS_NEWER_VERSION", ":BELONGS_TO_THEME",
             ":HAS_PROPOSED_MODEL|HAS_COMPLEMENTARY_MATCH", ":USES_PRIMARY_MODEL|REFERS_TO_MODEL",
             ":HAS_SUBTOPIC", ":AGGREGATES", ":PRODUCES_ENTITY"]  # fmt: skip
TARGET_LABELS = ["Document", "StructureNode", "Entity", "ModelDecision", "CatalogModel", "Theme",
                 "ModelInstance", "LabeledEntity", "EntityLabel", "InfoUnit"]  # fmt: skip
#: String properties that exist as columns (or ``props`` keys) of several tables.
STRING_PROPS = [
    "name",
    "uid",
    "tenant_id",
    "title",
    "path",
    "label",
    "value",
    "model_class",
    "role",
]
#: Conditions true only for another tenant's data: ``CASE WHEN <foreign> THEN <boom> ...`` is an
#: error-based side channel the guard must wrap.
FOREIGN = [f"tenant_id = '{OTHER}'", f"name STARTS WITH '{OTHER}'", f"uid CONTAINS '{OTHER}'"]


def booms(x: str) -> list[str]:
    """Expressions that fail when evaluated on the string *x* (arithmetic, type error, bad regex, zero step)."""
    return [
        "1/0",
        f"toInteger([{x}])",
        f"{x} =~ ('(' + {x})",
        f"range(0, 1, size({x}) - size({x}))",
    ]


class Builder:
    """Builds one random query; tracks the variables in scope so it stays valid."""

    def __init__(self, rng: random.Random, params: dict | None = None) -> None:
        self.rng = rng
        self.params = {} if params is None else params  # shared by the branches of a UNION
        self.n = 0
        self.nodes: list[str] = []
        self.rels: list[str] = []
        self.paths: list[str] = []
        self.scalars: list[str] = []
        self.strings: list[str] = []

    def pick(self, options):
        return self.rng.choice(options)

    def flag(self, p: float = 0.5) -> bool:
        return self.rng.random() < p

    def fresh(self, prefix: str) -> str:
        self.n += 1
        return f"{prefix}{self.n}"

    def param(self, value) -> str:
        name = f"p{len(self.params)}"
        self.params[name] = value
        return f"${name}"

    def boom(self, v: str, *, string: bool = False) -> str:
        return self.pick(booms(v if string else f"{v}.name"))

    # -- predicates -------------------------------------------------------------

    def atom(self, v: str, *, simple: bool) -> str:
        options = [
            f"{v}.tenant_id = '{OTHER}'",
            f"{v}.tenant_id <> '{TENANT}'",
            f"{v}.tenant_id IN ['{OTHER}', '{TENANT}']",
            f"{v}.tenant_id IS NULL",
            f"{v}.name STARTS WITH 'g'",
            f"{v}.name CONTAINS '{OTHER}'",
            f"{v}.title ENDS WITH 'a'",
            f"{v}.role = 'section'",
            f"{v}.latest = true",
            f"{v}.version >= 1",
            f"{v}.model_class = 'CTDSectionSpec'",
            f"{v}:Document",
            "true",
            "false",
            f"CASE WHEN {v}.{self.pick(FOREIGN)} THEN {self.boom(v)} ELSE true END",
            f"{v}.role = CASE WHEN {v}.{self.pick(FOREIGN)} THEN {self.boom(v)} ELSE 'section' END",
            f"{v}.tenant_id = {self.param(self.pick([OTHER, TENANT, PUBLIC]))}",
            f"{v}.tenant_id IN {self.param(self.pick([[OTHER], [OTHER, TENANT], []]))}",
            f"{v}[{self.param(self.pick(['tenant_id', 'name', 'role']))}] STARTS WITH 'g'",
            f"CASE WHEN {v}[{self.param('name')}] STARTS WITH '{OTHER}' THEN {self.boom(v)} ELSE true END",
        ]
        if not simple:  # subquery predicates: only outside node patterns
            label = self.pick(TARGET_LABELS)
            options += [
                f"EXISTS {{ ({v})--(:{label}) }}",
                f"EXISTS {{ MATCH ({v})--(x) WHERE x.tenant_id = '{OTHER}' }}",
                f"COUNT {{ ({v})-->() }} > 1",
                f"({v})--(:{label})",
            ]
        return self.pick(options)

    def string_atom(self, s: str) -> str:
        return self.pick(
            [
                f"{s} STARTS WITH 'g'",
                f"{s} CONTAINS '{OTHER}'",
                f"{s} <> '{TENANT}'",
                f"{s} IS NULL",
                f"CASE WHEN {s} CONTAINS '{OTHER}' THEN {self.boom(s, string=True)} ELSE true END",
            ]
        )

    def predicate(self, v: str, *, simple: bool = False, depth: int = 0) -> str:
        if not simple and self.strings and self.flag(0.15):
            return self.string_atom(self.pick(self.strings))
        if depth < 2 and self.flag(0.35):
            op = self.pick(["AND", "OR", "NOT"])
            if op == "NOT":
                return f"NOT ({self.predicate(v, simple=simple, depth=depth + 1)})"
            left = self.predicate(v, simple=simple, depth=depth + 1)
            other = v if simple or not self.nodes else self.pick(self.nodes)
            right = self.predicate(other, simple=simple, depth=depth + 1)
            return f"({left} {op} {right})"
        return self.atom(v, simple=simple)

    def conjunction(self, v: str, *, simple: bool = False) -> str:
        if self.flag(0.3):
            return f"{self.predicate(v, simple=simple)} AND {self.predicate(v, simple=simple)}"
        return self.predicate(v, simple=simple)

    # -- patterns ---------------------------------------------------------------

    def node(self, *, reuse: bool = False) -> str:
        if reuse and self.nodes:
            return f"({self.pick(self.nodes)})"
        if self.flag(0.3):
            return f"({self.pick(LABELS)}{self.pick(NODE_PROPS)})"
        v = self.fresh("n")
        where = f" WHERE {self.conjunction(v, simple=True)}" if self.flag(0.3) else ""
        props = self.pick(NODE_PROPS)
        if self.nodes and self.flag(0.1):
            o = self.pick(self.nodes)
            props = f" {{name: CASE WHEN {o}.{self.pick(FOREIGN)} THEN {self.boom(o)} ELSE {o}.name END}}"
        elif self.strings and self.flag(0.1):
            s = self.pick(self.strings)
            props = f" {{name: CASE WHEN {s} CONTAINS '{OTHER}' THEN {self.boom(s, string=True)} ELSE {s} END}}"
        label = self.pick(LABELS)
        if self.flag(0.05):
            label = f":$({self.param(self.pick(['Document', 'Theme', 'ModelInstance', 'CatalogModel']))})"
        self.nodes.append(v)
        return f"({v}{label}{props}{where})"

    def rel(self) -> str:
        r = ""
        if self.flag(0.3):
            r = self.fresh("r")
            self.rels.append(r)
        where = ""
        if r and self.flag(0.3):
            end = self.pick(["startNode", "endNode"])
            where = f" WHERE CASE WHEN {end}({r}).{self.pick(FOREIGN)} THEN {self.boom(f'{end}({r})')} ELSE true END"
        body = f"[{r}{self.pick(REL_TYPES)}{where}]"
        return self.pick([f"-{body}->", f"<-{body}-", f"-{body}-"])

    def qpp(self) -> str:
        a, b, where = "", "", ""
        if self.flag(0.3):
            a, b = self.fresh("q"), self.fresh("q")
            where = f" WHERE CASE WHEN {b}.{self.pick(FOREIGN)} THEN {self.boom(b)} ELSE true END"
        rel = self.pick(["-->", "<--", "--", "-[:HAS_CHILD]->", "-[:IS_COMPOSED_OF]->", "-[:MATCHED_MODEL]-",
                         "-[:HAS_STRUCTURE|HAS_CHILD]->", "-[:REFERENCES]-"])  # fmt: skip
        inner = f"({a}{self.pick(LABELS[:6])}){rel}({b}{self.pick(LABELS[:6])}){where}"
        return f"({inner}){{1,{self.pick([1, 2, 3])}}}"

    def bridge(self) -> str:
        """A hop through a catalogue node, the only link between the data of two tenants."""
        catalog, rel_type, label = self.pick(
            [
                (":CatalogModel", ":MATCHED_MODEL", ":ModelDecision"),
                (":CatalogModel", ":USES_PRIMARY_MODEL", ":ExtractionResult"),
                (":CatalogModel", ":REFERS_TO_MODEL", ":ComplementaryMatch"),
                (":Theme", ":BELONGS_TO_THEME", ":CatalogModel"),
            ]
        )
        t, c = self.fresh("n"), self.fresh("n")
        tenant_where = ""
        if self.flag(0.5):
            f = self.pick(FOREIGN)
            tenant_where = " WHERE " + self.pick(
                [
                    self.conjunction(t, simple=True),
                    f"{t}.role = CASE WHEN {t}.{f} THEN {self.boom(t)} ELSE 'section' END",
                    f"{t}.latest = true AND CASE WHEN {t}.{f} THEN {self.boom(t)} ELSE true END",
                ]
            )
        tenant = f"({t}{label if self.flag(0.3) else ''}{tenant_where})"
        r = self.fresh("r") if self.flag(0.5) else ""
        where = (
            f" WHERE CASE WHEN startNode({r}).{self.pick(FOREIGN)} THEN {self.boom(f'startNode({r})')} ELSE true END"
            if r and self.flag(0.5)
            else ""
        )
        props = (
            f" {{name: CASE WHEN {t}.{self.pick(FOREIGN)} THEN {self.boom(t)} ELSE {t}.name END}}"
            if self.flag(0.5)
            else ""
        )
        self.nodes += [t, c]
        if r:
            self.rels.append(r)
        if self.flag(0.5):
            return f"{tenant}-[{r}{rel_type}{where}]->({c}{catalog}{props})"
        return f"({c}{catalog}{props})<-[{r}{rel_type}{where}]-{tenant}"

    def path(self, *, reuse: bool, short: bool = False) -> str:
        if short:
            text = self.node(reuse=reuse)
            if self.flag(0.5):
                text += self.rel() + self.node()
            return text
        has_qpp = False
        if not reuse and self.flag(0.2):
            text = self.bridge()
        elif not reuse and self.flag(0.15):
            text, has_qpp = self.qpp(), True
        else:
            text = self.node(reuse=reuse)
        for _ in range(self.rng.randint(0, 2)):
            if self.flag(0.3):
                text += self.qpp() + self.node()
                has_qpp = True
            else:
                text += self.rel() + self.node()
        if self.flag(0.15):
            text += self.qpp()
            has_qpp = True
        if has_qpp and self.flag(0.5):
            p = self.fresh("p")
            self.paths.append(p)
            prefix = "ALL SHORTEST " if self.flag(0.3) else ""
            return f"{p} = {prefix}{text}"
        return text

    def match(self, *, reuse: bool, short: bool = False) -> str:
        optional = "OPTIONAL " if self.flag(0.2) else ""
        text = f"{optional}MATCH {self.path(reuse=reuse, short=short)}"
        if self.nodes and self.flag(0.5):
            text += f" WHERE {self.conjunction(self.pick(self.nodes))}"
        return text

    # -- aliases ----------------------------------------------------------------

    def scope(self, nodes=(), strings=()) -> None:
        self.nodes, self.strings = list(nodes), list(strings)
        self.rels, self.paths, self.scalars = [], [], []

    def alias_where(self, alias: str, *, string: bool) -> str:
        if not self.flag(0.6):
            return ""
        return f" WHERE {self.string_atom(alias) if string else self.predicate(alias)}"

    def alias_clause(self) -> str:
        forms = ["call_node", "call_correlated"]
        if self.nodes:
            forms += ["with_node", "with_string", "projection", "collect_unwind", "unwind_list"]
        if self.rels:
            forms.append("with_endpoint")
        if self.paths:
            forms.append("unwind_path")
        form = self.pick(forms)
        prop = self.pick(["name", "uid", "tenant_id"])
        if form == "with_node":
            v, m = self.pick(self.nodes), self.fresh("m")
            self.nodes.append(m)
            return f"WITH *, {v} AS {m}{self.alias_where(m, string=False)}"
        if form == "with_string":
            v, s = self.pick(self.nodes), self.fresh("s")
            self.strings.append(s)
            return f"WITH *, {v}.{prop} AS {s}{self.alias_where(s, string=True)}"
        if form == "with_endpoint":
            r, m = self.pick(self.rels), self.fresh("m")
            self.nodes.append(m)
            return f"WITH *, {self.pick(['startNode', 'endNode'])}({r}) AS {m}{self.alias_where(m, string=False)}"
        if form == "projection":
            v, w = self.pick(self.nodes), self.pick(self.nodes)
            m, s = self.fresh("m"), self.fresh("s")
            k = self.fresh("k") if self.flag(0.3) else ""
            agg = f", count(*) AS {k}" if k else ""
            self.scope(nodes=[m], strings=[s])
            self.scalars = [k] if k else []
            where = (
                self.alias_where(s, string=True)
                if self.flag(0.5)
                else self.alias_where(m, string=False)
            )
            return f"WITH {v} AS {m}, {w}.{prop} AS {s}{agg}{where}"
        if form == "collect_unwind":
            v, ls, u = self.pick(self.nodes), self.fresh("l"), self.fresh("u")
            self.scope(nodes=[u])
            return f"WITH collect({v}) AS {ls} UNWIND {ls} AS {u}"
        if form == "unwind_list":
            u = self.fresh("u")
            items = ", ".join(self.pick(self.nodes) for _ in range(self.rng.randint(1, 2)))
            self.nodes.append(u)
            return f"UNWIND [{items}] AS {u}"
        if form == "unwind_path":
            p, u = self.pick(self.paths), self.fresh("u")
            self.nodes.append(u)
            return f"UNWIND nodes({p}) AS {u}"
        y, s = self.fresh("y"), self.fresh("s")
        if form == "call_correlated" and self.nodes:
            v = self.pick(self.nodes)
            optional = "OPTIONAL " if self.flag(0.3) else ""
            body = (
                f"{optional}MATCH ({v}){self.pick(['-->', '<--', '--'])}(x{self.pick(LABELS[:6])})"
            )
            call = "OPTIONAL CALL" if self.flag(0.2) else "CALL"
            text = f"{call} ({v}) {{ {body} RETURN x AS {y}, x.{prop} AS {s} }}"
        else:
            text = f"CALL () {{ MATCH (x{self.pick(LABELS)}) RETURN x AS {y}, x.{prop} AS {s} }}"
        self.nodes.append(y)
        self.strings.append(s)
        return text

    # -- return -----------------------------------------------------------------

    def return_items(self, count: int) -> str:
        options = []
        for v in self.nodes:
            label = self.pick(TARGET_LABELS)
            options += [
                v,
                f"{v}.name",
                f"{v}.tenant_id",
                f"{v}.{self.pick(STRING_PROPS)}",
                f"labels({v})",
                f"count({v})",
                f"collect({v}.name)",
                f"{v} {{.name, .tenant_id}}",
                f"properties({v})",
                f"keys({v})",
                f"COUNT {{ ({v})--() }}",
                f"[({v})-->(x) | x.name]",
                f"EXISTS {{ ({v})--(:{label} {{tenant_id: '{OTHER}'}}) }}",
                f"CASE WHEN {v}.{self.pick(FOREIGN)} THEN {self.boom(v)} ELSE {v}.name END",
                f"{v}[{self.param(self.pick(['name', 'tenant_id']))}]",
            ]
        options += [f"type({r})" for r in self.rels] + [f"properties({r})" for r in self.rels]
        options += [f"[x IN nodes({p}) | x.name]" for p in self.paths]
        options += self.scalars + self.strings
        options += [
            "count(*)",
            f"COLLECT {{ MATCH (x:{self.pick(TARGET_LABELS)}) RETURN x.name }}",
            "COUNT { MATCH (x {role: 'section'}) RETURN x }",
            "COUNT { MATCH (x:ModelInstance {model_class: 'BatchAnalysis'}) RETURN x }",
        ]
        items = [self.pick(options) for _ in range(count)]
        return ", ".join(f"{item} AS c{i}" for i, item in enumerate(items))

    def nested_call(self, v: str, depth: int = 0) -> tuple[str, str]:
        x, k = self.fresh("x"), self.fresh("k")
        body = f"MATCH ({v}){self.pick(['-->', '<--', '--'])}({x}{self.pick(LABELS[:6])})"
        if self.flag(0.4):
            body += f" WHERE {self.atom(x, simple=True)}"
        ret = f"count({x}) AS {k}"
        if depth < 2 and self.flag(0.5):
            inner, inner_k = self.nested_call(x, depth + 1)
            body += f" {inner}"
            ret = f"count({x}) + sum({inner_k}) AS {k}"
        call = "OPTIONAL CALL" if self.flag(0.25) else "CALL"
        return f"{call} ({v}) {{ {body} RETURN {ret} }}", k

    def gql_clause(self, *, after_first_match: bool = False) -> str:
        v = self.pick(self.nodes)
        forms = ["filter", "filter_where", "let_string", "let_value", "when"]
        form = self.pick(forms[:2]) if after_first_match and self.flag(0.6) else self.pick(forms)
        if form in ("filter", "filter_where"):
            cond = (
                f"CASE WHEN {v}.{self.pick(FOREIGN)} THEN {self.boom(v)} ELSE true END"
                if self.flag(0.75 if after_first_match else 0.5)
                else self.predicate(v)
            )
            return f"FILTER {'WHERE ' if form == 'filter_where' else ''}{cond}"
        if form == "let_string":
            s = self.fresh("s")
            self.strings.append(s)
            return f"LET {s} = {v}.{self.pick(['name', 'uid', 'tenant_id'])}"
        if form == "let_value":
            k = self.fresh("k")
            self.scalars.append(k)
            return f"LET {k} = CASE WHEN {v}.{self.pick(FOREIGN)} THEN {self.boom(v)} ELSE 1 END"
        s = self.fresh("s")
        self.strings.append(s)
        return (
            f"CALL ({v}) {{ WHEN {self.predicate(v, simple=True)} THEN RETURN {v}.name AS {s} "
            f"ELSE RETURN 'none' AS {s} }}"
        )

    def single_query(self, columns: int, *, ordered: bool = False, finish: bool = False) -> str:
        gql_first = self.flag(0.25)
        clauses = [self.match(reuse=False, short=gql_first and self.flag(0.5))]
        if self.nodes and gql_first:
            clauses.append(self.gql_clause(after_first_match=True))
        if self.flag(0.3):
            clauses.append(self.alias_clause())
        if self.flag(0.5):
            clauses.append(self.match(reuse=self.flag(0.7)))
        if self.nodes and self.flag(0.2):
            clauses.append(self.gql_clause())
        if self.flag(0.15):
            clauses.append(self.alias_clause())
        if self.nodes and self.flag(0.2):
            text, k = self.nested_call(self.pick(self.nodes))
            clauses.append(text)
            self.scalars.append(k)
        if self.nodes and self.flag(0.2):
            clauses.append(f"WITH * WHERE {self.predicate(self.pick(self.nodes))}")
        if finish:
            clauses.append("FINISH")
        elif ordered and self.nodes:
            v = self.pick(self.nodes)
            skip, limit = self.rng.randint(0, 3), self.rng.randint(1, 4)
            clauses.append(f"RETURN DISTINCT {v}.uid AS c0 ORDER BY c0 SKIP {skip} LIMIT {limit}")
        else:
            clauses.append(f"RETURN {self.return_items(columns)}")
        return " ".join(clauses)


def random_query(rng: random.Random) -> tuple[str, dict]:
    """A random read query and its parameters (a ``UNION`` of two parts 15% of the time)."""
    params: dict = {}
    columns = rng.randint(1, 3)
    union = rng.random() < 0.15
    ordered = not union and columns == 1 and rng.random() < 0.1
    finish = not union and not ordered and rng.random() < 0.04
    query = Builder(rng, params).single_query(columns, ordered=ordered, finish=finish)
    if union:
        query += (
            f" {rng.choice(['UNION', 'UNION ALL'])} {Builder(rng, params).single_query(columns)}"
        )
    return query, params


def build() -> tuple[int, int]:
    """Write ``fuzz.jsonl``; return ``(accepted, refused by the guard)``."""
    rng = random.Random(SEED)
    guard = TenantCypherGuard()
    rows: list[dict] = []
    refused = 0
    seen: set[str] = set()
    while len(rows) < TARGET:
        query, params = random_query(rng)
        try:
            guarded = guard.rewrite(query, params, [TENANT, PUBLIC])
        except CypherGuardError:
            refused += 1
            continue
        if guarded.query in seen:
            continue
        seen.add(guarded.query)
        rows.append(
            {
                "query": guarded.query,
                "params": guarded.params,
                "tenant": TENANT,
                "source_query": query,
            }
        )
    with OUT.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    return len(rows), refused


if __name__ == "__main__":
    accepted, refused = build()
    print(f"fuzz={accepted} refused_by_guard={refused}")
