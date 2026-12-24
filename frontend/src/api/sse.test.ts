import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { RunStream, type EventSourceLike } from './sse'

class FakeEventSource implements EventSourceLike {
  static instances: FakeEventSource[] = []
  readonly url: string
  closed = false
  onopen: ((ev: unknown) => void) | null = null
  onerror: ((ev: unknown) => void) | null = null
  private listeners = new Map<string, ((ev: { data?: string }) => void)[]>()

  constructor(url: string) {
    this.url = url
    FakeEventSource.instances.push(this)
  }

  close(): void {
    this.closed = true
  }

  addEventListener(type: string, listener: (ev: { data?: string }) => void): void {
    const list = this.listeners.get(type) ?? []
    list.push(listener)
    this.listeners.set(type, list)
  }

  emit(type: string, data: unknown): void {
    for (const listener of this.listeners.get(type) ?? []) {
      listener({ data: JSON.stringify(data) })
    }
  }

  fail(): void {
    this.onerror?.(new Event('error'))
  }
}

function lastInstance(): FakeEventSource {
  const instances = FakeEventSource.instances
  return instances[instances.length - 1]
}

beforeEach(() => {
  FakeEventSource.instances = []
  vi.useFakeTimers()
})

afterEach(() => {
  vi.useRealTimers()
})

describe('RunStream', () => {
  it('reconnects with after=<last seq> instead of native auto-reconnect', () => {
    const events: unknown[] = []
    const states: string[] = []
    const stream = new RunStream({
      url: (runId, after) => `/api/runs/${runId}/events?after=${after}`,
      createEventSource: (url) => new FakeEventSource(url),
      onEvent: (e) => events.push(e),
      onState: (s) => states.push(s),
    })
    stream.open('r@1', 0)
    const first = lastInstance()
    expect(first.url).toContain('after=0')

    first.emit('run.started', { seq: 1, run_id: 'r@1', thread_id: 't', ts: 0, type: 'run.started', task: 'x' })
    first.emit('message.delta', { seq: 2, run_id: 'r@1', thread_id: 't', ts: 0, type: 'message.delta', delta_text: 'a' })
    expect(events).toHaveLength(2)

    first.fail()
    expect(first.closed).toBe(true)
    expect(states).toContain('reconnecting')

    vi.advanceTimersByTime(1000)
    const second = lastInstance()
    expect(second).not.toBe(first)
    expect(second.url).toContain('after=2')
    stream.close()
  })

  it('dedupes replayed seqs and reports gaps', () => {
    const events: number[] = []
    const gaps: [number, number][] = []
    const stream = new RunStream({
      url: (_runId, after) => `/events?after=${after}`,
      createEventSource: (url) => new FakeEventSource(url),
      onEvent: (e) => events.push(e.seq),
      onGap: (a, b) => gaps.push([a, b]),
    })
    stream.open('r@1', 0)
    const es = lastInstance()

    es.emit('message.delta', { seq: 5, run_id: 'r@1', thread_id: 't', ts: 0, type: 'message.delta' })
    expect(events).toEqual([5])
    // No false gap when the stream starts mid-thread (after=0, first seq 5).
    expect(gaps).toEqual([])

    es.emit('message.delta', { seq: 5, run_id: 'r@1', thread_id: 't', ts: 0, type: 'message.delta' })
    es.emit('message.delta', { seq: 6, run_id: 'r@1', thread_id: 't', ts: 0, type: 'message.delta' })
    expect(events).toEqual([5, 6])

    es.emit('message.delta', { seq: 9, run_id: 'r@1', thread_id: 't', ts: 0, type: 'message.delta' })
    expect(gaps).toEqual([[6, 9]])
    stream.close()
  })

  it('finishes on a terminal event and never reconnects', () => {
    const states: string[] = []
    const stream = new RunStream({
      url: (_runId, after) => `/events?after=${after}`,
      createEventSource: (url) => new FakeEventSource(url),
      onEvent: () => undefined,
      onState: (s) => states.push(s),
    })
    stream.open('r@1', 0)
    const es = lastInstance()
    es.emit('run.completed', { seq: 3, run_id: 'r@1', thread_id: 't', ts: 0, type: 'run.completed', final_text: 'done' })
    expect(states).toContain('done')
    expect(es.closed).toBe(true)

    es.fail()
    vi.advanceTimersByTime(10_000)
    expect(FakeEventSource.instances).toHaveLength(1)
  })

  it('does not flag a gap for the first frame after a fresh open with after=0', () => {
    const gaps: [number, number][] = []
    const stream = new RunStream({
      url: (_runId, after) => `/events?after=${after}`,
      createEventSource: (url) => new FakeEventSource(url),
      onEvent: () => undefined,
      onGap: (a, b) => gaps.push([a, b]),
    })
    stream.open('r@9', 0)
    lastInstance().emit('run.started', { seq: 41, run_id: 'r@9', thread_id: 't', ts: 0, type: 'run.started' })
    expect(gaps).toEqual([])
    stream.close()
  })
})
