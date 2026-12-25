# Alkaid frontend

React + TypeScript + Vite chat interface for the Alkaid agent server.

## Develop

Two processes, two terminals (repo root):

```bash
uv run python -m alkaid.server   # backend on 127.0.0.1:8000
cd frontend && npm install && npm run dev   # Vite dev server on 5173
```

The dev server proxies `/api` to the backend on `127.0.0.1:8000`, so the SPA
talks to the API same-origin and needs no CORS setup. Point `VITE_API_BASE`
at a different base URL to bypass the proxy. When the backend runs with
`ALKAI_SERVER_TOKEN` set, export the same value in the Vite process: the
proxy forwards it as `x-alkaid-token`.

## Scripts

- `npm run dev` — Vite dev server
- `npm test` — vitest (reducer and SSE client, node environment)
- `npm run typecheck` — `tsc --noEmit`
- `npm run build` — typecheck + production build into `frontend/dist/`
- `node scripts/probe.mjs [base] [task] [mode]` — drive one real run and
  verify the wire-contract assumptions (needs the backend running)

## Layout

- `src/types/` — wire types mirrored from `alkaid/agent/events.py` and the REST models
- `src/api/` — typed REST wrappers and the reconnecting SSE client
- `src/state/` — pure event reducer plus a minimal external store
- `src/hooks/useApp.ts` — application controller (streams, actions)
- `src/components/` — UI pieces
