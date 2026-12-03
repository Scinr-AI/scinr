# cypher_bench

Benchmark of the Cypher → SQL translator (`plans/cypher-sql-translator`, WP14). It reports;
it does not assert. The size of the generated SQL is watched by
`tests/sql/test_cypher_budget.py`.

```bash
SCINR_GOLDEN_ALLOW_WIPE=1 PYTHONHASHSEED=0 SCINR_SQL_ALLOW_WIPE=1 \
  SCINR_SQL_PG_URL=postgresql://newton_admin:newton_admin@127.0.0.1:55432/newton_test \
  .venv/bin/python scripts/cypher_bench/run.py --out scripts/cypher_bench/results.json
```

## Phases (`--phases`, all by default)

| Phase | Needs | Measures |
|---|---|---|
| `translate` | nothing | `translate` uncached (median of `--translate-reps`) and cached (`cached_translate` hits), SQLAlchemy compilation, SQL characters and `UNION` count, per query of `tests/cypher/corpus`, both dialects |
| `golden` | golden Neo4j/MongoDB, Postgres | the largest golden scenario (`--scenario`, default `s7_freeze_restore`) on Neo4j, SQLite and Postgres: planning cost of every corpus query (Postgres `EXPLAIN (SUMMARY)` under a statement timeout and below `--pg-max-chars`; SQLite `EXPLAIN` time and VM instructions) and `execute_cypher` time on the three engines with the SQL/Neo4j ratio |
| `synthetic` | golden Neo4j/MongoDB, Postgres | `scripts/sql_bench/corpus.py` (`--synthetic-nodes`) on the three engines and the guard-shaped queries of `SYNTHETIC_QUERIES` |
| `memory` | the synthetic databases | peak Python memory (`tracemalloc`) of `execute_cypher` returning 1 000 to 10 000 nodes / paths with `max_rows=10_000` |
| `plan` | existing databases, read only | planning cost only, on `--plan-sqlite FILE` and/or `--plan-pg-schema SCHEMA` (not part of the default run) |

`--ids corpus:N,...` restricts every phase to those corpus queries; `--sample N` takes every
N-th one. `--worst N` sets the length of the worst-query lists.

## Safety

The `golden` and `synthetic` phases wipe the golden containers (Neo4j 7698, MongoDB 27028)
through the harness guard. Postgres schemas are `newton_test_<pid>_*` in a database whose
name contains `test`, dropped at the end (`--keep` keeps the synthetic one). Never run it
together with the golden, contract or differential suites: they share the databases.

## Reading the results

`results.json` has one key per phase plus `meta` (machine, versions, arguments). The script
prints p50/p95 tables, the worst queries by SQL size, by planning cost and by SQL/Neo4j
ratio, and the queries more than 5× slower than Neo4j (the WP14 target asks for an
explanation of each one).
