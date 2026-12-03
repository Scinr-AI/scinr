"""
Builds ``library.jsonl`` and ``library_excluded.jsonl`` from ``library.raw.jsonl``.

``library.raw.jsonl`` is what the ``tests/cypher/_record.py`` plugin records while the read
equivalence suite runs on Neo4j (see ``tests/cypher/corpus/README.md``). This script:

* drops the queries D16 excludes (``CALL db.``, ``CALL apoc.``, ``shortestPath(``,
  ``allShortestPaths(``) and writes them, with the reason, to ``library_excluded.jsonl``;
* deduplicates by query text (the first occurrence wins and keeps its params; the scenarios and the public methods that
  ran it are merged into ``scenarios`` and ``methods``);
* writes the rest, in recording order, to ``library.jsonl``.

Run from the repository root with ``.venv/bin/python scripts/cypher_corpus/build_library.py``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parents[2] / "tests" / "cypher" / "corpus"
RAW = CORPUS_DIR / "library.raw.jsonl"
LIBRARY = CORPUS_DIR / "library.jsonl"
EXCLUDED = CORPUS_DIR / "library_excluded.jsonl"

#: D16: constructs the translator does not support. ``(reason, pattern)``, case-insensitive.
EXCLUSIONS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("CALL db.* (D16)", re.compile(r"\bCALL\s+db\.", re.IGNORECASE)),
    ("CALL apoc.* (D16)", re.compile(r"\bCALL\s+apoc\.", re.IGNORECASE)),
    ("shortestPath() (D16)", re.compile(r"\bshortestPath\s*\(", re.IGNORECASE)),
    ("allShortestPaths() (D16)", re.compile(r"\ballShortestPaths\s*\(", re.IGNORECASE)),
)


def exclusion_reasons(query: str) -> list[str]:
    """Every D16 reason that applies to *query* (empty: the query stays)."""
    return [reason for reason, pattern in EXCLUSIONS if pattern.search(query)]


def _dump(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def build() -> tuple[int, int, int]:
    """Write both files; return ``(raw lines, library lines, excluded lines)``."""
    raw = [json.loads(line) for line in RAW.read_text(encoding="utf-8").splitlines() if line]
    library: dict[str, dict] = {}
    excluded: dict[str, dict] = {}
    for entry in raw:
        query = entry["query"]
        reasons = exclusion_reasons(query)
        bucket = excluded if reasons else library
        scenario = entry.get("scenario")
        if query in bucket:
            seen = bucket[query]["scenarios"]
            if scenario is not None and scenario not in seen:
                seen.append(scenario)
            known = bucket[query]["methods"]
            known.extend(m for m in entry["methods"] if m not in known)
            continue
        row = {
            "query": query,
            "params": entry["params"],
            "method": entry["method"],
            "methods": list(dict.fromkeys(entry["methods"])),
            "scenarios": [scenario] if scenario is not None else [],
        }
        if reasons:
            row["reasons"] = reasons
        bucket[query] = row
    _dump(LIBRARY, list(library.values()))
    _dump(EXCLUDED, list(excluded.values()))
    return len(raw), len(library), len(excluded)


if __name__ == "__main__":
    n_raw, n_lib, n_exc = build()
    print(f"raw={n_raw} library={n_lib} excluded={n_exc}")
