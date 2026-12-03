# Cypher corpus (WP0 of the Cypher -> SQL translator)

Versioned Cypher queries that WP12 runs against Neo4j and against the SQL translator. Plan:
`plans/cypher-sql-translator/` (`00-maestro.md` D15, D16; `01-preparacion.md` WP0). The files are
generated; do not edit them by hand. `tests/cypher/test_corpus_files.py` checks their shape.

| File | Lines | What it is |
|---|---|---|
| `library.jsonl` | 1735 | Queries the Neo4j navigator runs (`_read`), deduplicated by text, D16 exclusions removed. `{query, params, method, methods, scenarios}` |
| `library_excluded.jsonl` | 57 | The queries D16 removed, with `reasons`. For review; they are not tests |
| `guard.jsonl` | 1227 | `library.jsonl` through graphApi's `TenantCypherGuard` (one entry per tenant). `{query, params, tenant, scenario, method, methods, source_query}`; `query` starts with `CYPHER 25 ` |
| `guard_rejected.jsonl` | 912 | Library queries the guard refuses, with its `reason` and `message`. Not a failure of WP0 |
| `fuzz.jsonl` | 2000 | Random queries (seed `20261124`) through the guard, tenant `golden-a`. `{query, params, tenant, source_query}` |

`methods` lists every public `GraphNavigator` method in the call stack of the query, outermost
first (`method` is the outermost, the one the caller invoked): a method that delegates to another
(`get_model_instance_by_key` -> `get_model_instance`) shares its queries. `scenarios` are the
golden scenarios that ran the query; the params are those of the first one.

## Queries excluded by D16

`CALL db.*` (15 queries), `CALL apoc.*` (6) and `shortestPath(` / `allShortestPaths(` (36).
Variable-length relationships (`*1..`) **stay** (D15); the guard refuses them (748 queries of
`guard_rejected.jsonl`, reason `forbidden_clause`), so they are in `library.jsonl` but not in
`guard.jsonl`. The other 164 guard rejections are `elementId()` (`forbidden_function`).

## Methods of `GraphNavigator` without queries in `library.jsonl`

Lifecycle (`connect`, `close`, `ping`) and `execute_raw` / `execute_raw_one` are not covered by
design. By D16 these methods have **no** query in the library, because every query they run is
excluded:

* `list_node_labels` (`CALL db.labels()`)
* `search_info_units` (`CALL db.index.fulltext.queryNodes(...)`)
* `shortest_path` (`shortestPath(...)`)

`get_graph_summary`, `list_relationship_types` and `subgraph` also have excluded queries
(`CALL db.*` / `CALL apoc.*`), but keep other queries in the library.

## Regenerating

Needs the disposable golden containers (`scinr-golden-neo4j` on 7698 and `scinr-golden-mongo` on
27028; recipe in `00-maestro.md` section 13.2). Never `neo4j-test` / `mongodb-test`. Run from the
repository root:

```bash
export SCINR_GOLDEN_ALLOW_WIPE=1 PYTHONHASHSEED=0

# 1. record what the Neo4j navigator runs (about 3-5 minutes; opt-in plugin tests/cypher/_record.py).
#    Writes library.raw.jsonl (git-ignored, about 15 MB).
SCINR_CYPHER_RECORD=tests/cypher/corpus/library.raw.jsonl \
  .venv/bin/python -m pytest -p tests.cypher._record \
  tests/equivalence/test_read_equivalence.py -k sqlite -q

# 2. D16 filter + deduplication -> library.jsonl, library_excluded.jsonl
.venv/bin/python scripts/cypher_corpus/build_library.py

# 3. guard and fuzz corpora: the Python of graphApi (the scripts import only its guard)
export GRAPH_API=../pocs/services/graphApi   # your graphApi checkout
$GRAPH_API/.venv/bin/python scripts/cypher_corpus/guard_corpus.py
$GRAPH_API/.venv/bin/python scripts/cypher_corpus/fuzz_corpus.py

# 4. check
.venv/bin/python -m pytest tests/cypher/test_corpus_files.py -q
```

Steps 2 to 4 are deterministic. The recording runs only the Neo4j side of the suite (`-k sqlite`
selects the SQL engine of the comparison; the Neo4j run is cached per scenario), so the corpus
holds the queries of `Neo4jGraphNavigator`. Without `SCINR_CYPHER_RECORD` the plugin does nothing.
The guard and fuzz scripts depend on the checkout of graphApi at the path above; regenerate them
whenever its guard changes.
