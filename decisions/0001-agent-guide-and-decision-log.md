# An agent guide and a decision log in the repo

2026-12-08, Ramiro. Agents write much of this library's code, and each session re-learned the verify commands, the
backend-parity rule and the public-repo constraints. We add `CLAUDE.md` (loaded automatically by Claude Code), one
`oss-library` subagent, and this `decisions/` log so design choices accumulate next to the code. Larger plans keep
using `plans/`; user-visible changes keep using `CHANGELOG.md`.

## Considered Options

- **Decisions under `docs/`:** would publish internal reasoning on the docs site.
- **Only commit messages and PRs:** not loaded by agents, hard to find later.

## Consequences

- Each decision here must be short; stale entries are superseded, not left to mislead.
