import { build } from 'vite'

// Empty string is intentional: REST and SSE use same-origin relative paths.
process.env.VITE_API_BASE = ''
await build()
