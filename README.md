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
(model → permission → executor → model), a read-only workspace toolset
(file tree listing, windowed file reads, regex content search, glob
matching), a file editing toolset (atomic whole-file writes, exact
in-place replacement with unique-match enforcement, atomic multi-edit
batches, unified diffs), and a shell tool (PowerShell in the workspace,
wall-clock budgets with whole-tree kills, three-layer UTF-8 handling) -
gated by a permission layer: read-only tools run free, edits and commands
need approval, dangerous command shapes are refused in every mode, an
interactive approval pauses the graph with one interrupt per batch
("always allow" persists outside every workspace), every execution is
claimed in an intent journal before its side effect, all paths stay caged
to the workspace root, and every failure is a structured JSON error.

## Quickstart

```bash
uv sync                                     # create .venv from the lockfile (Python 3.13)
cp .env.example .env                        # fill in your provider key (Windows: copy .env.example .env)
uv run alkaid --version                     # sanity check
uv run python scripts/model_healthcheck.py  # provider scorecard
uv run pytest -q                            # unit + graph tests (graph tests use a scripted fake model)
uv run python -m alkaid.agent.run_once "Read README.md and summarize it"
```

The healthcheck probes a provider when its key is available: either as a
real environment variable (`ZHIPUAI_API_KEY` / `MINIMAX_API_KEY`, plus
`GLM_MODEL` / `MINIMAX_MODEL` for the model id), or via your `.env`
(`ALKAI_API_KEY` / `ALKAI_MODEL`) when `ALKAI_BASE_URL` points at that
provider's endpoint.

## Persistence

Local-first by design: all state (sessions, events, tool ledger, memory)
will be stored in local SQLite files - no external database services.
