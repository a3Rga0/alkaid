# Alkaid

A Claude Code-like coding agent built on LangGraph + LangChain.

Goal: an agent that reads and edits files, runs commands behind an explicit
permission/approval layer, tracks todos, persists sessions locally, and
streams every step to a web chat interface (FastAPI + SSE backend,
React frontend).

## Status

Early development. Current: project skeleton, provider-agnostic model
configuration (works with any OpenAI-compatible endpoint), structured JSON
run logging, a model healthcheck script, a LangGraph agent loop
(model → permission → executor → context gate → model), a read-only
workspace toolset (file tree listing, windowed file reads, regex content
search, glob matching, git status/diff views over fixed read-only argv),
a file editing toolset (atomic whole-file writes, exact in-place
replacement with unique-match enforcement, atomic multi-edit batches,
unified diffs), a shell tool (PowerShell in the workspace, wall-clock
budgets with whole-tree kills, three-layer UTF-8 handling), background
terminal tasks (start long-running commands that outlive their run, read
them incrementally past a byte cursor, list or stop them by task id,
plus a localhost port probe), a web toolset (Bocha-backed search
with ranked snippets and readable page fetch, public hosts only,
size-capped, three redirects followed), and a language-server toolset
(an offline local basedpyright server driving go-to-definition,
find-references, exact diagnostics, and multi-file symbol renames that
reuse the edit tools' atomic writes and workspace cage) - gated by a
permission layer: read-only tools run free, edits and commands need
approval, dangerous command shapes are refused in every mode, an
interactive approval pauses the graph with one interrupt per batch
("always allow" persists outside every workspace), every execution is
claimed in an intent journal before its side effect, all paths stay caged
to the workspace root, and every failure is a structured JSON error.
Conversations persist locally in SQLite: checkpoints, the intent journal,
and a session registry share one database file, so a thread resumed in a
later process picks up where it left off - a pending approval is asked
again, a run that died mid-execution replays with at-most-once semantics
(a recorded outcome is reused, an unfinished one is refused as
`EXECUTION_UNCERTAIN`), and `alkaid threads list | remove` manages the
recorded sessions. The coding-workflow loop is closed: a full system
prompt with tool discipline, a todo_write task list that survives
context compaction in its own state channel, AGENTS.md project
instructions injected per turn with their source named, a per-turn tool
budget that stops a runaway run gracefully with a progress report, a
repeated-failure nudge that steers the model off identical errors, and
history compaction that trims to a token target while keeping every
tool_call/result pair and the original task message intact. Read-only
research subagents close the delegation gap: one task call compiles a
restricted agent over the same model (read-only tool table, no web, no
nested dispatch, round and wall-clock budgets, two concurrent at most),
runs a batch of calls in parallel, returns only a size-capped conclusion
with the files consulted, streams per-round progress as subagent events,
and folds its token spend into the run's own usage report. Thread-scoped
git worktree isolation gives one thread a private checkout on a
dedicated branch: runs execute rooted in the worktree while the session
registry, project memory, and snapshots stay keyed to the base
workspace, and a human merges or discards the branch from the web UI
(conflict-checked beforehand, dirty work auto-committed on merge).

## Quickstart

```bash
uv sync                                     # create .venv from the lockfile (Python 3.13)
cp .env.example .env                        # fill in your provider key (Windows: copy .env.example .env)
uv run alkaid --version                     # sanity check
uv run python scripts/model_healthcheck.py  # provider scorecard
uv run pytest -q -m "not slow"              # unit + graph tests (scripted fake model)
uv run pytest -q tests/integration          # real-model E2E (needs the API key; slow marker)
uv run python -m alkaid.agent.run_once "Read README.md and summarize it"
uv run python -m alkaid.agent.run_once "Now fix the bug" --thread my-session   # resume later
uv run alkaid threads list                                                    # recorded sessions
uv run python -m alkaid.server                                                # API + SSE on 127.0.0.1:8000
```

The server serves the web UI from the built SPA: a wheel install carries it
inside the package, a source checkout reads `frontend/dist`. Build it once
with `npm --prefix frontend run build` (or run the Vite dev server, see
`frontend/README.md`). Without a built SPA the API still runs - the UI is
simply not served.

The healthcheck probes a provider when its key is available: either as a
real environment variable (`ZHIPUAI_API_KEY` / `MINIMAX_API_KEY`, plus
`GLM_MODEL` / `MINIMAX_MODEL` for the model id), or via your `.env`
(`ALKAI_API_KEY` / `ALKAI_MODEL`) when `ALKAI_BASE_URL` points at that
provider's endpoint.

## Persistence

Local-first by design: all state lives in local SQLite files - no external
database services. Today one session database (default `alkaid.db`, override
with `--db` or `ALKAI_DB_PATH`) holds the conversation checkpoints, the
intent journal that makes crash recovery at-most-once, and the session
registry behind `alkaid threads`. Resuming a thread requires the same
workspace it was created in; run one conversation at a time - concurrent
runs on the same thread are not supported. Run events persist in the same
file too: every run's protocol events (streamed deltas, tool lifecycles,
approval asks, terminal records) survive for replay and reconnection via
`GET /api/threads/{id}/events?after=<seq>`. Long-term memory is live: a
user tier plus one project tier per workspace ride every run's system
prompt (keyed by the base workspace, so isolated worktree runs keep the
same project memory), expire on an optional TTL, and are managed from
the web UI.
