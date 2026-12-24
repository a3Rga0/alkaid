# Alkaid frontend

React + TypeScript + Vite chat interface for the Alkaid agent server.

## Develop

Two processes, two terminals (repo root):

```bash
uv run python -m alkaid.server   # backend on 127.0.0.1:8000
cd frontend && npm install && npm run dev   # Vite dev server on 5173
```

The backend's CORS allowlist already covers `http://localhost:5173` and
`http://127.0.0.1:5173`, so the dev server talks to the API directly. Point
`VITE_API_BASE` at a different base URL if needed.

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
