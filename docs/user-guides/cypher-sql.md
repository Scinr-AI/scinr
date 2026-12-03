# Cypher on SQL Backends

`navigator.execute_cypher()` runs **read-only Cypher** on every graph backend and returns the same typed values whichever engine answers:

- On **Neo4j** the query runs as written, in a read transaction.
- On **PostgreSQL and SQLite** newton **translates it to one SQL statement**, runs that statement in a read-only transaction and rebuilds the nodes, relationships and paths of the result from the database, in the same transaction. No Cypher engine is involved: the translator is part of `scinr.newton.cypher`.

The goal is that the SQL backends give **the same result Neo4j would give on the same data**. What the translator cannot do faithfully it **rejects with an error that says why and how to rewrite the query**; it never translates "approximately". Every accepted query of a corpus of 4,962 queries (1,735 from the navigation library, 1,227 from the `graphApi` guard tests and 2,000 generated ones) was compared against a real Neo4j (see [Differences from Neo4j](#differences-from-neo4j)).

This guide is the reference for what is accepted, what is rejected, the limits, and the places where the SQL result can differ from Neo4j's. For the backends themselves read [SQL Graph Backends](sql-graph.md); for the typed navigation methods read [Graph Navigation](graph-navigation.md).

---

## Quick start

```python
from scinr.newton import graph_navigator
from scinr.newton.exceptions import CypherSyntaxError, CypherUnsupportedError

async with graph_navigator() as nav:          # graph_backend = "neo4j", "postgres" or "sqlite"
    result = await nav.execute_cypher(
        "MATCH (d:Document {latest: true})-[:HAS_STRUCTURE]->(s) "
        "RETURN d.path AS path, s ORDER BY path LIMIT $n",
        {"n": 5},
        timeout_seconds=10.0,
        max_rows=1000,
    )

result.columns          # ("path", "s")
result.rows             # [("a.pdf", CypherNode(...)), ...]
result.data()           # [{"path": "a.pdf", "s": {...properties...}}, ...]  like neo4j.Record.data()
result.missing          # () : see "Concurrent deletes" below
```

`execute_cypher` is also reachable through the older entry point: `nav.execute_raw(query, params, dialect="cypher")` runs Cypher on any backend and returns `result.data()` (a list of dicts). On Neo4j that is what `execute_raw` always did (its native dialect is Cypher); on PostgreSQL and SQLite, where `execute_raw` otherwise takes SQL, `dialect="cypher"` now routes to `execute_cypher`.

!!! note "Scoped navigators refuse it"
    `nav.scoped(...)` navigators refuse `execute_raw` and `execute_cypher` (`NavigationError`): an arbitrary query cannot be restricted to a tenant. See [Tenants and security](#tenants-and-security).

### Arguments

| Argument | Meaning |
|---|---|
| `query` | Read-only Cypher. On the SQL backends an optional `"CYPHER 25 "` prefix is accepted and removed; `CYPHER 5`, `EXPLAIN` and `PROFILE` are rejected (`syntax`). Only one statement is allowed. |
| `params` | Query parameters. They are always bound, never interpolated into the SQL. A map that has a key starting with `$` is refused (`unsupported`): those keys are reserved for the references the translator uses internally. |
| `timeout_seconds` | One deadline for the **whole call** (see [Timeouts](#timeouts-and-deadlines)). `None` (default): on the SQL backends the configured default deadline (`cypher_default_timeout_seconds`, 60 s; `0` disables it); on Neo4j no client deadline. Exceeding it raises `QueryTimeoutError`. |
| `max_rows` | At most `max_rows + 1` rows are read, so receiving more than `max_rows` tells you the result was truncated. `None`: no cap. |

### What comes back

`CypherResult` has `columns`, `rows` (tuples) and `missing`. Entities are `CypherNode`, `CypherRelationship` and `CypherPath` (from `scinr.newton.cypher.values`), on **every** backend:

- They give mapping access to the properties (`node["path"]`, `node.get(...)`, `keys()`, `items()`) and the attributes of the Neo4j driver classes (`labels`, `element_id`, `type`, `start_node`, `end_node`, `nodes`, `relationships`).
- `label` and `key` are the portable identity of newton (`graph/identity.py`), the same on every backend; `element_id` is the driver's on Neo4j and a stable token on the SQL backends. A relationship's identity is its type plus the identity of its two ends.
- `result.data()` converts like `neo4j.Record.data()`: a node becomes the dict of its properties, a relationship the tuple `(start properties, type, end properties)` and a path the list `[node, type, node, ...]`.

### Concurrent deletes

On the SQL backends the query and the rebuilding of its nodes are separate statements in one `READ COMMITTED` transaction. An entity that is deleted between the two is returned as `None` and its `element_id` is added to `result.missing`. It is not an error. `missing` is always empty on Neo4j.

---

## How it works

```
query text
  -> size limits -> ANTLR parser (Cypher 25) -> validator -> binder (IR) -> compiler (SQLAlchemy Core)
  -> one SELECT -> read-only transaction -> hydration of nodes, relationships and paths
```

- The parser is the Cypher 25 grammar of Neo4j (see [Regenerating the parser](#regenerating-the-parser)). It needs the `antlr4-python3-runtime` package, which the `postgres` and `sqlite` extras install.
- The **validator** classifies every one of the 480 grammar rules (see the tables below): it rejects writes, administration and everything that is not translated.
- The **binder** resolves variables, scopes and types and rejects what the validator let through but the compiler cannot do (for example `SHORTEST 2`).
- The **compiler** builds the SQL with SQLAlchemy Core. No part of the query text is ever pasted into the SQL: literals and parameters are bound, and table, column and function names come from fixed tables of the translator.
- Translations are cached (LRU of 512). The cache key is the query text, the engine, the parameter **types** and the configured limits, never the parameter values, so the same query with other values reuses the same SQL.

The translator knows the graph schema of newton (labels, tables, relationship types and the node types that each relationship connects). It is not a general Cypher-to-SQL tool: it translates queries over **newton's graph**.

### Requirements

| Backend | Requirement |
|---|---|
| PostgreSQL | None beyond the backend's own. |
| SQLite | **3.38 or newer** (the JSON `->` operator). With an older SQLite `execute_cypher` raises `UnsupportedOperationError` before translating; the rest of the SQLite backend still works from 3.35. |
| SQLite | **3.44 or newer** for `collect()` after an `ORDER BY` and for an ordered `COLLECT { ... }` (aggregates with `ORDER BY`). Older versions reject those queries with `reason="unsupported"`. Everything else works. |
| SQLite | **3.46 or newer** for `reduce()`. Older versions overflow SQLite's parser stack on the nested statements that real queries produce, so they reject it with `reason="unsupported"`. |

---

## What is supported

Supported: reading queries over newton's graph with `MATCH` / `OPTIONAL MATCH` (labels and label expressions, relationship types, properties, direction, `*m..n` variable length, quantified path patterns), `WHERE`, `WITH`, `UNWIND`, `RETURN` (`DISTINCT`, aliases, `ORDER BY`, `SKIP`, `LIMIT`), `UNION` / `UNION ALL`, `LET`, `FILTER`, `FINISH`, `CALL (x) { ... }` subqueries, `EXISTS { }`, `COUNT { }` and `COLLECT { }` subqueries, pattern comprehension, list comprehension, `CASE` (simple and searched), `reduce()`, list predicates (`any`, `all`, `none`, `single`), map projections, parameters, named paths and `ANY SHORTEST` / `SHORTEST 1`. Operators include arithmetic, comparison, `IN`, `IS NULL`, `IS ::` type tests, `STARTS WITH` / `ENDS WITH` / `CONTAINS`, `=~`, label tests (`n:Label`) and list and map indexing and slicing.

Nodes and relationships can be returned, passed through `WITH` and read again afterwards; newton keeps track of which table each variable comes from. A node pattern **without a label** (`MATCH (n) ...`) is expanded to every node table that can match, as one `UNION ALL` branch per candidate label; that is what the [union-branch limit](#limits) bounds.

### Functions

The translator has an explicit table of the functions it compiles (`cypher/functions.py`); a name that is not in it is rejected, and no SQL function name is ever taken from the query text. The tables below are generated from that file.

**Aggregates**

<!-- BEGIN GENERATED: functions-aggregates -->
| Function | Arguments |
|---|---|
| `avg` | 1 |
| `collect` | 1 |
| `count` | 1 |
| `max` | 1 |
| `min` | 1 |
| `sum` | 1 |
<!-- END GENERATED: functions-aggregates -->

**Scalar functions**

<!-- BEGIN GENERATED: functions-scalars -->
| Function | Arguments |
|---|---|
| `abs` | 1 |
| `btrim` | 1-2 |
| `ceil` | 1 |
| `coalesce` | 1+ |
| `elementid` | 1 |
| `endnode` | 1 |
| `floor` | 1 |
| `head` | 1 |
| `isempty` | 1 |
| `keys` | 1 |
| `labels` | 1 |
| `last` | 1 |
| `left` | 2 |
| `length` | 1 |
| `ltrim` | 1-2 |
| `nodes` | 1 |
| `properties` | 1 |
| `range` | 2-3 |
| `relationships` | 1 |
| `replace` | 3 |
| `reverse` | 1 |
| `right` | 2 |
| `round` | 1-3 |
| `rtrim` | 1-2 |
| `sign` | 1 |
| `size` | 1 |
| `split` | 2 |
| `sqrt` | 1 |
| `startnode` | 1 |
| `substring` | 2-3 |
| `tail` | 1 |
| `toboolean` | 1 |
| `tobooleanornull` | 1 |
| `tofloat` | 1 |
| `tofloatornull` | 1 |
| `tointeger` | 1 |
| `tointegerornull` | 1 |
| `tolower` | 1 |
| `tostring` | 1 |
| `tostringornull` | 1 |
| `toupper` | 1 |
| `trim` | 1 |
| `type` | 1 |
<!-- END GENERATED: functions-scalars -->

`count(*)`, `trim(BOTH ... FROM ...)`, `exists()` and the subquery expressions are separate grammar rules and are listed under [Grammar rules](#grammar-rules).

**Known functions that are not translated yet** (`reason="phase_b"`):

<!-- BEGIN GENERATED: functions-planned -->
| Function | Arguments |
|---|---|
| `percentilecont` | 2 |
| `percentiledisc` | 2 |
| `stdev` | 1 |
| `stdevp` | 1 |
<!-- END GENERATED: functions-planned -->

Any other function name (`apoc.*`, `date()`, `point()`, `duration()`, ...) is rejected with `reason="unsupported"`.

### Paths and `SHORTEST`

- **Variable length** (`-[:T*1..3]->`) and quantified path patterns (`(a)((x)-[:T]->(y)){1,3}(b)`) are accepted. Every path is **enumerated** when the query needs the multiplicity (a named path, a used relationship list, `count(*)`); newton uses a cheaper **reachability** search when the result cannot see the difference (`DISTINCT`, `EXISTS`). The enumeration depth is limited (see [Limits](#limits)). Over the parent-child relationship types of the document tree (`IS_COMPOSED_OF`, `HAS_STRUCTURE`, `HAS_CHILD`, `HAS_INFO_UNIT`, ...) the depth limit is higher (64 hops directed), because they form a tree: one path per reached node. Their paths are enumerated too when the rows count, so the result is Neo4j's (one row per path) even if the data breaks the tree (a cycle, a node with two parents). When the first node of a variable-length pattern is already bound (by an earlier `MATCH`, or reached through a relationship), the enumeration starts only from the nodes bound so far, not from every node of the label.
- **`ANY SHORTEST` / `SHORTEST 1`** run a bidirectional breadth-first search per pair of end nodes (the same search as the navigation method `shortest_path`), one path per pair. They must be in the first `MATCH` of the query, alone in it, and have the shape `(a)-[*m..n]-(b)` or `(a)((x)-[r]-(y)){m,n}(b)` with a lower bound of 0 or 1. When several shortest paths have the same length the SQL backends return the one that sorts first by code point; Neo4j returns any of them.
- **`ALL SHORTEST`, `SHORTEST k` (k > 1), `SHORTEST k GROUPS`, `ANY k`, `shortestPath()` and `allShortestPaths()`** are rejected (see [rejected constructs](#what-is-rejected)): the search returns one path per pair.

### Grammar rules

The validator classifies every rule of the generated parser. **Supported** means "the validator lets it through": the binder or the compiler can still reject a particular use of it (the messages say which; examples are in the next section).

<!-- BEGIN GENERATED: inventory-summary -->
| Classification | Grammar rules | What happens |
|---|---|---|
| Supported | 125 | Accepted by the validator. The binder or the compiler can still reject a particular use (see below). |
| Lexical | 16 | Names and keyword fragments: no meaning of their own. |
| Planned (`phase_b`) | 24 | Rejected with `reason="phase_b"`. |
| Writes and administration | 278 | Rejected with `reason="write"`: `CREATE`, `MERGE`, `SET`, `DELETE`, `REMOVE`, `INSERT`, `FOREACH`, `LOAD CSV`, `CALL ... IN TRANSACTIONS` and every administration command. |
| Never supported | 37 | Rejected with `reason="unsupported"`. |
| Total | 480 | One entry per `*Context` class of the generated parser. |
<!-- END GENERATED: inventory-summary -->

Supported rules:

<!-- BEGIN GENERATED: inventory-supported -->
`AllPath`, `AllShortestPath`, `AnonymousPattern`, `AnyLabel`, `AnyShortestPath`, `ArrowLine`, `BooleanLiteral`, `CaseAlternative`, `CaseExpression`, `Clause`, `CollectExpression`, `ComparisonExpression6`, `CountExpression`, `CountStar`, `DynamicProperty`, `EndOfFile`, `ExistsExpression`, `ExpandHintStep`, `Expression`, `Expression1`, `Expression10`, `Expression11`, `Expression2`, `Expression3`, `Expression4`, `Expression5`, `Expression6`, `Expression7`, `Expression8`, `Expression9`, `ExtendedCaseAlternative`, `ExtendedCaseExpression`, `ExtendedWhen`, `FilterClause`, `FinishClause`, `FunctionArgument`, `FunctionInvocation`, `FunctionName`, `Hint`, `IndexPostfix`, `KeywordLiteral`, `LabelComparison`, `LabelExpression`, `LabelExpression1`, `LabelExpression2`, `LabelExpression3`, `LabelExpression4`, `LabelOrRelType`, `LabelType`, `LeftArrow`, `LetClause`, `LetItem`, `Limit`, `ListComprehension`, `ListItemsPredicate`, `ListLiteral`, `Literal`, `Map`, `MapProjection`, `MapProjectionElement`, `MatchClause`, `NextStatement`, `NodePattern`, `NonEmptyNameList`, `NonNegativeIntegerSpecification`, `NullComparison`, `NumberLiteral`, `NumericLiteral`, `OrderBy`, `OrderBySkipLimitClause`, `OrderItem`, `OtherLiteral`, `Parameter`, `ParenthesizedExpression`, `ParenthesizedLabelExpression`, `ParenthesizedPath`, `PathLength`, `PathPatternNonEmpty`, `PathPatternPrefix`, `Pattern`, `PatternComprehension`, `PatternElement`, `PatternExpression`, `PatternList`, `PostFix`, `Properties`, `Property`, `PropertyPostfix`, `Quantifier`, `QueryBody`, `QueryWithLocalDefinitions`, `RangePostfix`, `ReduceExpression`, `RegularQuery`, `RelType`, `RelationshipPattern`, `ReturnBody`, `ReturnClause`, `ReturnItem`, `ReturnItems`, `RightArrow`, `SingleQuery`, `Skip`, `Statement`, `Statements`, `StringAndListComparison`, `StringLiteral`, `StringsLiteral`, `SubqueryClause`, `SubqueryScope`, `TrimFunction`, `Type`, `TypeComparison`, `TypeListSuffix`, `TypeName`, `TypeNullability`, `TypePart`, `Union`, `UnwindClause`, `Variable`, `WhenAdvancedComparison`, `WhenEquals`, `WhenSimpleComparison`, `WhereClause`, `WithClause`
<!-- END GENERATED: inventory-supported -->

---

## What is rejected

Every rejection is an exception with a `reason` that tells you how to react:

| Exception | `reason` | Meaning | What to do |
|---|---|---|---|
| `CypherSyntaxError` | `syntax` | The text is not valid Cypher 25 (including wrong number of arguments, `DISTINCT` on a non-aggregate, a missing parameter, an `UNION` with different columns, and the `EXPLAIN` / `PROFILE` / `CYPHER x` prefixes). | Fix the query. |
| `CypherUnsupportedError` | `write` | A write or administration construct (`CREATE`, `MERGE`, `SET`, `DELETE`, ...). | These backends are read-only for Cypher. |
| `CypherUnsupportedError` | `unsupported` | A construct that is **never** translated, or one that this engine cannot run (see below). | Rewrite as the message suggests. |
| `CypherUnsupportedError` | `phase_b` | A construct that is **planned** but not translated yet. | Rewrite as the message suggests, or wait for a later release. |
| `CypherUnsupportedError` | `limits` | The query exceeds a size or complexity limit. | Make it smaller, or raise the [configurable limit](#limits). |
| `UnsupportedOperationError` | | SQLite older than 3.38. | Upgrade SQLite. |
| `QueryTimeoutError` | | `timeout_seconds` was exceeded. | Raise the timeout or narrow the query. |
| `NavigationError` | | Invalid arguments, an engine error (it carries the `SQLSTATE` in `code` when there is one), or, on Neo4j, a write clause. | |

`CypherSyntaxError` and `CypherUnsupportedError` are in `scinr.newton.exceptions`; both are `NavigationError`s and both have `.reason`. Neither the generated SQL nor the data of the query appears in an error message; the SQL is only logged at `DEBUG` level.

The messages quote what is wrong and suggest a rewrite. For example:

```text
CypherUnsupportedError (write):       CreateClause is a write or administration construct. Only read-only queries are supported (...)
CypherUnsupportedError (phase_b):     SHORTEST 2 is not supported yet; use SHORTEST 1 or ANY SHORTEST.
CypherUnsupportedError (unsupported): function foo() is not supported by the SQL translator.
CypherUnsupportedError (unsupported): CALL of procedures is not supported; express it as a MATCH query (CALL { ... } subqueries are supported).
CypherUnsupportedError (limits):      This quantified path ... has an upper bound of 40; here every path is enumerated, which needs an upper bound of at most 12 hops (...)
CypherSyntaxError:                    CYPHER, EXPLAIN and PROFILE prefixes are not supported; send the bare query (an optional 'CYPHER 25 ' prefix is accepted)
```

### Never translated (`write` and `unsupported`)

Writes and administration: `CREATE`, `MERGE`, `SET`, `DELETE`, `REMOVE`, `INSERT`, `FOREACH`, `LOAD CSV`, `CALL { ... } IN TRANSACTIONS`, and every administration command (users, roles, databases, indexes, constraints, `SHOW`). They are rejected even when nested inside `CALL`, `EXISTS`, `COLLECT` or a `UNION` branch.

The following are rejected with `unsupported` and the rules that implement them are listed here (generated from `inventory.py`). `SHORTEST k GROUPS` and the vector functions are final decisions; procedures are out because the allow-list of procedures is empty. (`REPEATABLE ELEMENTS` is not planned either, but today it is rejected together with the other match modes as `phase_b`.)

<!-- BEGIN GENERATED: inventory-unsupported -->
| Construct | Grammar rules |
|---|---|
| `CALL proc(...) YIELD ...`: procedures | `ProcedureResultItem`, `YieldClause`, `YieldItem`, `YieldLimit`, `YieldSkip` |
| `CALL proc(...)`: procedures | `ProcedureArgument`, `ProcedureName` |
| `CALL proc(...)`: procedures (`CALL { ... }` subqueries are supported) | `CallClause` |
| `DEFINE FUNCTION` / `DEFINE PROCEDURE` | `ExpressionBody`, `LocalDefinition`, `LocalFunctionBody`, `LocalFunctionDefinition`, `LocalInputFieldsSignature`, `LocalMandatoryFieldSignature`, `LocalOptionalFieldSignature`, `LocalOutputFieldsSignature`, `LocalProcedureDefinition` |
| `RETURN ... GROUP BY` (group with aggregates) | `GroupBy` |
| `SEARCH` clause (full-text / vector search) | `AnalyzerClause`, `IndexSpecificationClause`, `ScoreClause`, `SearchClause` |
| `SHORTEST k GROUPS` | `ShortestGroup` |
| `USE` clause (other graph or database) | `GraphReference`, `SymbolicAliasName`, `UseClause` |
| `shortestPath(...)` / `allShortestPaths(...)` | `ShortestPathExpression`, `ShortestPathPattern` |
| `vector(...)` | `VectorFunction` |
| `vector.similarity` / `vector_distance(...)` | `VectorDistanceFunction` |
| `vector_norm(...)` | `VectorNormFunction` |
| administration commands | `CommandNameExpression`, `Typed` |
| obfuscated literals | `ObfuscatedLiteral` |
| vector types and functions | `VectorCoordinateType`, `VectorDistanceMetric`, `VectorNormDistanceMetric` |
<!-- END GENERATED: inventory-unsupported -->

Also `unsupported` (checked after parsing, so they are not grammar rules of their own): more than one statement, `NEXT` between statements, `SHORTEST 0`, a map parameter with a `$`-prefixed key, and any function that is not in the [function tables](#functions).

On **SQLite only** (no `LATERAL` joins) two kinds of query are `unsupported` even though PostgreSQL runs them:

- an `OPTIONAL MATCH` whose condition uses a variable of an earlier clause that is not a node of its own pattern (for example `OPTIONAL MATCH (n)-[]->(s) WHERE s.k = y.k` with `y` outside the pattern): move the condition after the `OPTIONAL MATCH` (`WITH ... WHERE`);
- `CALL (x) { ... }` that imports variables and is not a pure aggregate (only aggregates in its `RETURN`, no grouping keys, `SKIP`, `LIMIT` or `UNION`): use `MATCH` / `OPTIONAL MATCH`, or `collect()` and `UNWIND` afterwards.

On SQLite older than 3.44, `collect()` after an `ORDER BY` and an ordered `COLLECT { }` are `unsupported`; before 3.46 `reduce()` is. A function that only exists on one engine is rejected on the other (`reason="unsupported"`).

### Planned (`phase_b`)

<!-- BEGIN GENERATED: inventory-planned -->
| Construct | Grammar rules |
|---|---|
| `ANY k` path selectors (use `ANY SHORTEST` or `SHORTEST 1`) | `AnyPath` |
| `FOR` clause | `ForClause`, `ForListClause` |
| `NORMALIZE` and `IS ... NORMALIZED` | `NormalForm`, `NormalFormComparison` |
| `allReduce(...)` (prefix-scan reduce) | `AllReduceExpression`, `AllReduceExpressionInvalidArguments`, `AllReduceExpressionValidArguments` |
| `normalize(...)` | `NormalizeFunction` |
| `property_exists(v, k)` (write `v.k IS NOT NULL`) | `PropertyExistsPredicate` |
| conditional queries `WHEN ... THEN ... ELSE` | `ElseBranch` |
| conditional queries `WHEN ... THEN` | `When`, `WhenBranch` |
| dynamic labels `$(expr)` | `DynamicExpression` |
| dynamic labels `$any(...)` / `$all(...)` | `DynamicAnyAllExpression` |
| dynamic labels `:$(expr)` | `DynamicLabel` |
| dynamic relationship types `:$(expr)` | `DynamicLabelType` |
| interpolated string literals | `InterpolatedElementDouble`, `InterpolatedElementSingle`, `InterpolatedStringLiteral`, `InterpolatedStringLiteralDouble`, `InterpolatedStringLiteralSingle` |
| match modes (`DIFFERENT RELATIONSHIPS`, `REPEATABLE ELEMENTS`) | `MatchMode` |
| path modes (`WALK`, `TRAIL`, `ACYCLIC`) | `PathMode` |
<!-- END GENERATED: inventory-planned -->

Other `phase_b` rejections come from the binder and the compiler, with a message that names the construct: `ALL SHORTEST`, `SHORTEST k` with k > 1 or a parameter, `SHORTEST` outside the first `MATCH` or of a node to itself, a relationship variable reused in a later pattern, a computed node, relationship or path in the projection, `ORDER BY` on a list or map, ordering comparisons between lists or maps, `collect(DISTINCT ...)` after `ORDER BY`, `round(x, p, mode)`, `IS ::` with type unions, `NOT NULL` or list types, `percentileCont`, `percentileDisc`, `stdev` and `stdevP`, and aggregates in `ORDER BY` or `WHERE` that are not projected items.

---

## Differences from Neo4j

The translator is checked against a real Neo4j on every query of the corpus. All of the corpus gives the same result, with the exceptions below. The first group is what you can run into in ordinary queries; the second is corner cases.

### Ordinary

- **Order without `ORDER BY`.** Neo4j gives no order, and neither do the SQL backends (a query with `LIMIT` and no `ORDER BY` returns some rows, not necessarily the same ones). `collect()` keeps the order of the rows it reads when the previous clause had an `ORDER BY`; without one the order of the list is unspecified.
- **Strings sort by code point** on every engine (newton's own comparison helpers do it), and `null` sorts last in `ASC` and first in `DESC`, as in Neo4j.
- **Lists and maps in a dynamic position** (a list element or a map value whose type is not known when the query is translated) do not follow Neo4j's global ordering across types. `ORDER BY` on a list or map is rejected when it is known statically; when it is not, `ORDER BY`, `min`, `max` and `<` over lists or maps are not Neo4j-compatible and `min`/`max` of lists or maps give `null`. A grouping key made of a pattern comprehension without `ORDER BY` has the same problem: the order of its elements decides the groups.
- **Type errors become `null`.** Where Neo4j raises an error while evaluating an expression (division of integers by zero, `toInteger([1])`, `reverse(1)`), the SQL backends give `null`; the same for floats (`1.0 / 0` is `null`; Neo4j gives `Infinity` or `NaN`). The comparison of values of different types follows Neo4j: `1 = 'a'` is `false`, `1 <> 'a'` is `true`, only `<`, `>`, `<=`, `>=` give `null`.
- **Catalogue property types.** The properties of the global catalogue tables are typed columns, so `abs(d.path)` or `d.path + true` is rejected when translating (the column is text), while Neo4j only fails if the expression is evaluated for a row.

### Corner cases

1. `replace(s, '', r)`: Neo4j puts `r` between every character; SQL returns `s`.
2. `toString(float)` outside `[1e-3, 1e7)` and `-0.0`: Neo4j uses Java's format (`1.0E20`, `-0.0`); SQL gives `1e+20`, `0.0`.
3. `round(x, precision)` on SQLite rounds the binary value (`round(1.45, 1)` is `1.4`); Neo4j and PostgreSQL give `1.5`.
4. Ordering of lists and maps in dynamic positions, as above.
5. SQLite: `DISTINCT`, `UNION` and grouping tell `1` from `1.0` inside JSON values (`UNWIND [1, 1.0] AS x RETURN DISTINCT x` returns two rows; Neo4j one). Equality (`=`, `IN`) is exact.
6. PostgreSQL: two **different** lists or maps that contain a `null` compare `false` (`[1, null] = [1, 2]`); Neo4j gives `null`.
7. **Regular expressions** (`=~`): the syntax is the engine's, not Java's. Flags in the middle of a pattern (`(?-i)`) fail on both SQL engines; named groups fail on PostgreSQL; `(?i)` at the start is Unicode-aware on PostgreSQL and ASCII on SQLite and Java. A leading `(?i)`, `(?s)`, `(?m)` or `(?x)` is supported on both. `\w`, `\d` and `\s` are ASCII on SQLite, as in Java.
8. The catalogue property types above.
9. Division by zero of floats: `null`.
10. A grouping key made of a pattern comprehension without `ORDER BY`: the elements, and therefore the groups, may be ordered differently (variant of 4).

Smaller points that behave as Neo4j: `labels(n)` returns the label of the table first (`['StructureNode', 'Section']`); `trim` removes the whitespace of Java's `Character.isWhitespace`; an undirected pattern `(a)-[r]-(b)` returns a self-loop once; `data()` of a relationship and of a path has the shape of the driver's.

!!! warning "Not covered by the comparison with Neo4j"
    The corpus has no query that uses dynamic labels, `ALL SHORTEST` or `WHEN ... THEN`; those are rejected, not compared. The comparison used small graphs (nine test scenarios): it proves the semantics, not the speed on a large graph (see [Performance](#performance)).

---

## Limits

All limits reject the query with `CypherUnsupportedError(reason="limits")`.

| Limit | Value | Configurable |
|---|---|---|
| Query text | 20,000 characters | no |
| Nesting of `()` `[]` `{}` | 100 levels | no |
| Nesting of lists and maps in a parameter | 200 levels | no |
| Enumeration depth of quantified paths and variable-length relationships (`*m..n` whose paths are enumerated) | **12** hops (up to 64) | `cypher_max_enumeration_hops` / `CYPHER_MAX_ENUMERATION_HOPS` |
| `UNION ALL` branches the translation of one statement generates (one per candidate label of each unlabelled node, 2 per undirected relationship, 2 per relationship that can be stored in either edge table, one per `UNION` part, plus those of path searches) | **96** (up to 256) | `cypher_max_union_branches` / `CYPHER_MAX_UNION_BRANCHES` |
| End pairs a `SHORTEST` pattern may search (one breadth-first search per pair) | **1000** (up to 100,000) | `cypher_max_shortest_pairs` / `CYPHER_MAX_SHORTEST_PAIRS` |
| Bound parameters of one statement (lists count by element), checked when the query runs | SQLite 32,766; PostgreSQL 65,535 | no |
| Repeated copies of an expression that a `CASE x WHEN ...` expansion would create | 50,000 nodes | no |
| Length of a regex pattern on SQLite | 1,000 characters | no |
| Deadline of a call that passes no `timeout_seconds` (SQL backends) | **60** seconds (`0`: none) | `cypher_default_timeout_seconds` / `CYPHER_DEFAULT_TIMEOUT_SECONDS` |

A larger or unbounded upper limit on a path is not an error when reachability answers the query (see [Paths and SHORTEST](#paths-and-shortest)); it is when the paths have to be enumerated. The limits cannot be lifted above their ceilings by configuration: the ceilings protect the planner of the database. The four settings are described in [Configuration](../configuration.md), where they are validated (`ConfigurationError` outside the range). Other limits of the call are `timeout_seconds` and `max_rows`.

```python
configure(
    graph_backend="postgres",
    sql_url="postgresql://...",
    cypher_max_enumeration_hops=20,
    cypher_max_union_branches=128,
    cypher_max_shortest_pairs=5000,
    cypher_default_timeout_seconds=30,
)
```

---

## Timeouts and deadlines

`timeout_seconds` is **one deadline for the whole `execute_cypher` call**: a `SHORTEST` search runs many statements and per-statement timeouts alone could add up.

| Engine | How it is enforced |
|---|---|
| PostgreSQL | `statement_timeout` for each statement, plus a deadline for the whole call. |
| SQLite | SQLite has no statement timeout, so a progress handler checks the deadline every 10,000 VM steps and interrupts the statement; `=~` checks it too. The call is also cancelled shortly after the deadline. |
| Neo4j | The transaction timeout. |

Without `timeout_seconds`, the SQL backends apply a **default deadline**: `cypher_default_timeout_seconds` / `CYPHER_DEFAULT_TIMEOUT_SECONDS`, **60 seconds** by default, enforced the same way and reported as `QueryTimeoutError` (its message names the setting). Set it to `0` to disable it (then a call without `timeout_seconds` has no deadline), or pass `timeout_seconds` per call to choose another one. Neo4j applies no client deadline when `timeout_seconds` is `None` (the server's `db.transaction.timeout` applies). On SQLite the `=~` operator never runs unbounded even without a deadline: a pattern longer than 1,000 characters, or whose backtracking cost cannot be bounded (backreferences and lookaround on a long value), is rejected with `limits`; others run through a linear-time automaton.

!!! note "`execute_raw` with SQL on SQLite"
    `execute_raw` (SQL) on SQLite enforces `timeout_seconds` the same way (a progress handler interrupts the statement and `QueryTimeoutError` is raised); it has no default deadline (`None` means no limit). Its `REGEXP` operator keeps Python's `re.search` syntax and results but is bounded like `=~`: `re` runs while the worst case of the pattern for the value is small, a linear-time automaton otherwise, the deadline stops it, and a pattern whose cost cannot be bounded (backreferences or lookaround over a long value) is refused with a `NavigationError`. There is no limit on the length of a `REGEXP` pattern.

---

## Tenants and security

**The translator does not inject a tenant.** Tenant isolation is the job of the caller: `graphApi` rewrites every query with its Cypher guard, adding the tenant predicates, *before* calling newton. newton translates faithfully what it receives, including those predicates and the `CASE` expressions the guard adds. The document nodes keep the tenant in their key and in `tenant_id`; the catalogue tables (`ModelClass`, `ModelField`, ...) have no tenant and read as `null` there. On PostgreSQL in [Row-Level Security mode](sql-graph.md#row-level-security-postgres-only) the database still filters rows as for any other query.

What newton guarantees itself, without trusting the caller:

- **Read-only.** The transaction is `READ ONLY` on PostgreSQL and `PRAGMA query_only` on SQLite, on top of the validator that rejects every write rule. On Neo4j the query runs through `execute_read` after a write-keyword check; a write raises `NavigationError`.
- **No SQL injection.** The SQL comes from SQLAlchemy Core with bound parameters; identifiers (tables, columns, property keys) are validated and never come straight from the text; SQL functions that could harm (`pg_sleep`, `set_config`, `pg_read_file`, `dblink*`, `lo_*`, `load_extension`, ...) cannot be emitted.
- **No forged references.** Nodes, relationships and paths travel as JSON references that the translator rebuilds in Python. A reference is only honoured if it carries the random token of **that execution**, so stored data, properties or parameters that imitate a reference cannot make the rebuilding read another tenant's node. Parameter maps with `$`-prefixed keys are refused for the same reason.
- **Bounded work.** The [limits](#limits), `max_rows` and the deadline above.

The scoped navigators do **not** offer Cypher: use the typed methods for tenant-restricted access.

---

## Performance

- **Translation** costs a few milliseconds (p50 about 5 ms, p95 about 22-26 ms without cache; 10-20 microseconds for a cached translation) and the cache is keyed by parameter types, so parameterised queries are translated once. Write values as parameters, not as literals, to profit from it.
- **Execution** on small graphs is of the same order as Neo4j (median 1.3x on SQLite and 2.7x on PostgreSQL of Neo4j's time on the benchmark, mostly fixed costs). It has not been measured on graphs as large as production ones; run `scripts/cypher_bench/run.py` (see its README) on yours.
- **SQL size.** One query can produce a large statement: p50 about 6 KB, p95 about 50-60 KB, the largest of the corpus about 125-145 KB. A node pattern **without a label** is the main cause (one branch per node table). Give labels: they make the SQL smaller and faster, and they are what the [union-branch limit](#limits) bounds.
- **SQLite prepares each statement again** on every call (it has no plan cache across connections). Large statements spend most of their time there: the worst corpus queries take 0.2 to 0.4 s to prepare. PostgreSQL's planner is cheap (below 35 ms in the corpus); newton turns its JIT off inside `execute_cypher`, because the JIT could spend seconds compiling a statement that runs in milliseconds, and asks for plans that read the whole result (`cursor_tuple_fraction = 1`: the rows are read through a server-side cursor, which PostgreSQL otherwise plans for the first 10 %).
- **Variable length.** Paths that must be enumerated are bounded by the depth limit; ask for `DISTINCT` or `EXISTS` when you only need reachability. Unlabelled variable-length patterns over every relationship type are the expensive case.
- **Memory.** Rebuilding is linear in the rows returned: about 2 KB per row of nodes and 4.5 KB per row of paths. Use `max_rows` for queries you do not control.
- The known gaps of the translator, not fixed: on SQLite a node pattern without label that starts a query copies its column list in each branch (up to 0.4 s of preparation), and `OPTIONAL MATCH` / `CALL` correlated beyond what is described above are rejected there.

### Accepted gaps

The performance targets of the translator were not all met. These gaps are known and accepted; no further restructuring of the generated SQL (such as carrying columns across `WITH` instead of joining the node tables again) is planned for them, because none of the slow queries is explained by those joins. All the numbers come from the small graphs of the test scenarios (about 60 nodes) and a synthetic graph of 20,000 nodes, not from production data.

| Gap | Target | Measured | Why |
|---|---|---|---|
| Translation without cache | p95 < 15 ms | p95 21-26 ms (PostgreSQL / SQLite dialect); cached: 0.02 ms | Building the SQL with SQLAlchemy for queries that produce more than 50 KB of SQL (`subgraph`- and `neighbors`-like queries), and the Python ANTLR parser on long queries (1-3 KB of Cypher). The cache hides it for repeated queries. |
| Queries more than 5x slower than Neo4j | none without an explanation | a few hundred of the ~3,000 queries of the corpus, most of them a few milliseconds slower | Fixed costs per call: on these graphs Neo4j answers in about 1 ms with a cached plan, while SQLite prepares the statement again on every call and PostgreSQL plans it every time, and SQLAlchemy compiles statements of 20-120 KB. The ratio is high, the absolute difference small. |
| One cross product with a variable-length pattern (PostgreSQL) | | about 1.3 s against 1 ms in Neo4j | A quantified pattern `{1,3}` multiplied by an independent `MATCH` of an unlabelled node: PostgreSQL estimates one row for the recursive CTE (there are about 2,500) and repeats the 16-table union of the other `MATCH` for each. A query of the fuzzer, with no equivalent among the real queries. |
| Named undirected paths from a highly connected node | | 40-60 ms on PostgreSQL | `MATCH p = (c:CatalogModel)-[*1..2]-(x) WHERE all(m IN nodes(p)[1..-1] ...)`: the paths are enumerated first and filtered afterwards; Neo4j prunes while it expands. |
| `OPTIONAL MATCH` / `CALL` correlated beyond a pure aggregate, on SQLite | supported | rejected (92 queries of the fuzz corpus) | SQLite has no `LATERAL` join; see [What is rejected](#what-is-rejected). Not planned. |

---

## Regenerating the parser

The generated parser in `src/scinr/newton/cypher/_generated/` is the ANTLR 4.13.2 output of the Cypher 25 grammar of [`neo4j/cypher-language-support`](https://github.com/neo4j/cypher-language-support), pinned to one commit (`GRAMMAR_SHA` in `_generated/__init__.py`), under the Apache License 2.0. It is a copy of the one in `graphApi` so that both packages parse the same language; `NOTICE.md` in that folder gives the attribution and the two one-line patches. **Do not edit it by hand.**

To regenerate it (needs Docker; ANTLR runs in a container):

```bash
scripts/generate_cypher_parser.sh
.venv/bin/python scripts/cypher_inventory.py --check        # every new grammar rule must be classified
.venv/bin/python scripts/cypher_inventory.py --docs-write   # refresh the tables of this page
```

A new grammar rule that is not in `inventory.py` is rejected (fail closed) until you classify it; `--check` lists them as `"Name": Kind.???` lines ready to paste into `src/scinr/newton/cypher/inventory.py`. A rule that is `phase_b` or `unsupported` also needs a one-line description in `RULE_NOTES` of `scripts/cypher_inventory.py`.

### Keeping this page in sync

The tables marked `GENERATED` in this page (functions, grammar rules) come from `inventory.py` and `functions.py`. Do not edit between the markers: run

```bash
.venv/bin/python scripts/cypher_inventory.py --docs-write   # rewrite the tables
.venv/bin/python scripts/cypher_inventory.py --docs-check   # exit 1 if the page and the code differ
```

`tests/unit/cypher/test_docs.py` runs the same check, so a change of `inventory.py` or `functions.py` that leaves the page behind fails the unit suite.
