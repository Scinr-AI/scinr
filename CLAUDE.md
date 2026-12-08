# scinr — library guide for agents

`scinr` is the public (GPL-3.0) Python library behind Scinr; `scinr.newton` is the 5-stage ingestion pipeline that turns
documents into knowledge graphs (Neo4j, PostgreSQL, SQLite). The private cloud product (`scinr-cloud`, service `mdm`)
depends on it, so a breaking change here breaks prod there.

Read before changing: `docs/architecture.md`, the matching `docs/user-guides/*.md`, `src/scinr/newton/README.md`;
for extraction models `src/scinr/newton/model-creation/AGENTS.md` and `skills/scinr-extraction-models/`.

## Verify

```bash
uv sync --frozen
uv run ruff check . && uv run ruff format --check .
uv run pytest -x <the tests you touched>      # full suite before a PR; markers in pyproject.toml need containers
uv run mkdocs build --strict                  # when docs/ or mkdocs.yml change (needs --extra docs)
```

## Rules

- **Public repo:** no client names, client data, internal URLs, credentials or prod details in code, docs, commits or
  PRs. Cloud-specific knowledge belongs in `scinr-cloud`.
- Public API changes (`scinr.newton` exports, `run_pipeline`, `configure`, model base classes): update the user guide and
  API page, and `CHANGELOG.md` (Keep a Changelog, SemVer). Breaking → major/minor bump and a migration note.
- Keep the three graph backends behaving the same; a feature on one needs tests on all or a documented gap.
- Commits: Conventional Commits (`type(scope): …`); the history is in Spanish, user-facing docs in English.

## Team and compounding

The `oss-library` agent (`.claude/agents/`) owns changes here; cloud-side roles (product owner, tech lead, logs,
frontend, backend) live in `scinr-cloud`. Every decision leaves a trace:

| What | Where |
|---|---|
| Design decision with alternatives | `decisions/NNNN-*.md` (template in `decisions/README.md`) |
| Implementation plan for a large change | `plans/` |
| User-visible change | `CHANGELOG.md` and the docs |
| A gotcha an agent hit | the agent's "Learned" section, one line |
