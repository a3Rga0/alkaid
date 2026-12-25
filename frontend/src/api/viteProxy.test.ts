import { describe, expect, it, vi } from 'vitest'
import config from '../../vite.config'

// The config runs in Node, but this project's tsconfig does not pull in
// Node's ambient types; declare the one global these tests read.
declare const process: { env: Record<string, string | undefined> }

/**
 * The dev proxy is what lets the frontend default to same-origin relative
 * paths in dev (resolveApiBase): these tests pin the /api route to the local
 * backend and prove the SSE-specific response handling stays in place.
 */
function apiProxy(cfg: typeof config = config) {
  const entry = cfg.server?.proxy?.['/api']
  expect(typeof entry).toBe('object')
  if (typeof entry !== 'object' || entry === null) throw new Error('expected an object proxy entry')
  return entry
}

/** Import the vite config afresh with ALKAI_SERVER_TOKEN set (or unset). */
async function loadProxyEntryWithToken(token: string | undefined) {
  const previous = process.env.ALKAI_SERVER_TOKEN
  if (token === undefined) delete process.env.ALKAI_SERVER_TOKEN
  else process.env.ALKAI_SERVER_TOKEN = token
  try {
    vi.resetModules()
    const fresh = await import('../../vite.config')
    return apiProxy(fresh.default)
  } finally {
    if (previous === undefined) delete process.env.ALKAI_SERVER_TOKEN
    else process.env.ALKAI_SERVER_TOKEN = previous
    vi.resetModules()
  }
}

describe('vite dev proxy', () => {
  it('routes /api to the local backend with changeOrigin', () => {
    const proxy = apiProxy()
    expect(proxy.target).toBe('http://127.0.0.1:8000')
    expect(proxy.changeOrigin).toBe(true)
  })

  it('SSE responses are marked no-transform and their headers flush at once', () => {
    const proxy = apiProxy()
    const configure = proxy.configure
    expect(configure).toBeDefined()
    if (configure === undefined) return

    type ProxyResListener = (
      proxyRes: { headers: Record<string, string | string[] | undefined> },
      req: unknown,
      res: { setHeader(name: string, value: string): void; flushHeaders(): void },
    ) => void
    const listeners = new Map<string, ProxyResListener>()
    const fakeProxy = {
      on(name: string, listener: ProxyResListener): void {
        listeners.set(name, listener)
      },
    }
    configure(fakeProxy as unknown as Parameters<typeof configure>[0], proxy)

    const onProxyRes = listeners.get('proxyRes')
    expect(onProxyRes).toBeDefined()
    if (onProxyRes === undefined) return

    const headers: Record<string, string> = {}
    let headerCalls = 0
    let flushed = false
    const res = {
      setHeader(name: string, value: string): void {
        headers[name] = value
        headerCalls += 1
      },
      flushHeaders(): void {
        flushed = true
      },
    }

    onProxyRes({ headers: { 'content-type': 'text/event-stream; charset=utf-8' } }, {}, res)
    // no-transform 阻止压缩中间层缓冲 SSE 帧。
    expect(headers['Cache-Control']).toContain('no-transform')
    expect(headers['X-Accel-Buffering']).toBe('no')
    expect(flushed).toBe(true)

    // Ordinary JSON answers pass through untouched.
    headerCalls = 0
    flushed = false
    onProxyRes({ headers: { 'content-type': 'application/json' } }, {}, res)
    expect(headerCalls).toBe(0)
    expect(flushed).toBe(false)
  })

  it('adds the x-alkaid-token header only when ALKAI_SERVER_TOKEN is set', async () => {
    const unset = await loadProxyEntryWithToken(undefined)
    expect('headers' in unset).toBe(false)
    expect(unset.headers).toBeUndefined()

    const set = await loadProxyEntryWithToken('dev-secret')
    expect(set.headers).toEqual({ 'x-alkaid-token': 'dev-secret' })
    // The SSE handling stays attached alongside the token header.
    expect(set.configure).toBeDefined()
  })
})