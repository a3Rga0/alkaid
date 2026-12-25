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

    first.emit('run.started', { seq: 1, run_id: 'r@1', thread_id: 't', ts: 0, type: 'run.started', task: 'x', model: null, permission_mode: 'default' })
    first.emit('message.delta', { seq: 2, run_id: 'r@1', thread_id: 't', ts: 0, type: 'message.delta', message_id: null, delta_text: 'a', thinking_text: '', usage: null })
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

    es.emit('message.delta', { seq: 5, run_id: 'r@1', thread_id: 't', ts: 0, type: 'message.delta', message_id: null, delta_text: '', thinking_text: '', usage: null })
    expect(events).toEqual([5])
    // No false gap when the stream starts mid-thread (after=0, first seq 5).
    expect(gaps).toEqual([])

    es.emit('message.delta', { seq: 5, run_id: 'r@1', thread_id: 't', ts: 0, type: 'message.delta', message_id: null, delta_text: '', thinking_text: '', usage: null })
    es.emit('message.delta', { seq: 6, run_id: 'r@1', thread_id: 't', ts: 0, type: 'message.delta', message_id: null, delta_text: '', thinking_text: '', usage: null })
    expect(events).toEqual([5, 6])

    es.emit('message.delta', { seq: 9, run_id: 'r@1', thread_id: 't', ts: 0, type: 'message.delta', message_id: null, delta_text: '', thinking_text: '', usage: null })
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
    es.emit('run.completed', { seq: 3, run_id: 'r@1', thread_id: 't', ts: 0, type: 'run.completed', final_text: 'done', duration_s: 1, usage: null })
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
    lastInstance().emit('run.started', { seq: 41, run_id: 'r@9', thread_id: 't', ts: 0, type: 'run.started', task: 'x', model: null, permission_mode: 'default' })
    expect(gaps).toEqual([])
    stream.close()
  })

  it('delivers thread-level queue and steer events whose run_id is empty', () => {
    const seen: string[] = []
    const stream = new RunStream({
      url: (_runId, after) => `/events?after=${after}`,
      createEventSource: (url) => new FakeEventSource(url),
      onEvent: (e) => seen.push(e.type),
    })
    stream.open('r@1', 0)
    const es = lastInstance()
    es.emit('queue.enqueued', {
      seq: 7, run_id: '', thread_id: 't', ts: 0,
      type: 'queue.enqueued', item_id: 'q-1', task: 'next', kind: 'after_run',
    })
    es.emit('steer.queued', {
      seq: 8, run_id: '', thread_id: 't', ts: 0,
      type: 'steer.queued', item_id: 's-1', target_run_id: 'r@1', task: 'hurry',
    })
    expect(seen).toEqual(['queue.enqueued', 'steer.queued'])
    stream.close()
  })

  it('skips rejected frames in the reducer but advances the reconnect cursor past them', () => {
    const seen: number[] = []
    const gaps: [number, number][] = []
    const stream = new RunStream({
      url: (_runId, after) => `/events?after=${after}`,
      createEventSource: (url) => new FakeEventSource(url),
      onEvent: (e) => seen.push(e.seq),
      onGap: (a, b) => gaps.push([a, b]),
    })
    stream.open('r@1', 0)
    const es = lastInstance()

    // A delta missing delta_text and an unknown type: parseEvent rejects
    // both, so neither reaches the reducer, yet their seqs move the cursor
    // so a reconnect does not replay them forever.
    es.emit('message.delta', { seq: 5, run_id: 'r@1', thread_id: 't', ts: 0, type: 'message.delta' })
    es.emit('message.delta', { seq: 6, run_id: 'r@1', thread_id: 't', ts: 0, type: 'run.exploded' })
    expect(seen).toEqual([])
    expect(gaps).toEqual([])

    es.emit('message.delta', { seq: 7, run_id: 'r@1', thread_id: 't', ts: 0, type: 'message.delta', message_id: null, delta_text: 'ok', thinking_text: '', usage: null })
    expect(seen).toEqual([7])

    es.fail()
    vi.advanceTimersByTime(1000)
    expect(lastInstance().url).toContain('after=7')
    stream.close()
  })

  it('leaves the cursor untouched for rejected frames without a usable seq', () => {
    const seen: number[] = []
    const stream = new RunStream({
      url: (_runId, after) => `/events?after=${after}`,
      createEventSource: (url) => new FakeEventSource(url),
      onEvent: (e) => seen.push(e.seq),
    })
    stream.open('r@1', 0)
    const es = lastInstance()

    es.emit('message.delta', { seq: 2, run_id: 'r@1', thread_id: 't', ts: 0, type: 'message.delta', message_id: null, delta_text: 'ok', thinking_text: '', usage: null })
    expect(seen).toEqual([2])

    // Missing seq, a non-numeric seq, and a stale seq must neither deliver
    // nor move the cursor backwards.
    es.emit('message.delta', { type: 'message.delta' })
    es.emit('message.delta', { seq: '3', type: 'message.delta' })
    es.emit('message.delta', { seq: 1, run_id: 'r@1', thread_id: 't', ts: 0, type: 'run.exploded' })
    expect(seen).toEqual([2])

    es.emit('message.delta', { seq: 3, run_id: 'r@1', thread_id: 't', ts: 0, type: 'message.delta', message_id: null, delta_text: 'ok', thinking_text: '', usage: null })
    expect(seen).toEqual([2, 3])

    es.fail()
    vi.advanceTimersByTime(1000)
    expect(lastInstance().url).toContain('after=3')
    stream.close()
  })
})


describe('RunStream lifecycle races', () => {
  it('close invalidates an already scheduled reconnect', () => {
    const stream = new RunStream({
      url: (_runId, after) => `/events?after=${after}`,
      createEventSource: (url) => new FakeEventSource(url),
      onEvent: () => undefined,
    })
    stream.open('r@1', 0)
    lastInstance().fail()
    stream.close()
    vi.advanceTimersByTime(10_000)
    expect(FakeEventSource.instances).toHaveLength(1)
  })

  it('an old source cannot emit, reopen, or close a replacement run', () => {
    const events: string[] = []
    const states: string[] = []
    const stream = new RunStream({
      url: (runId, after) => `/events/${runId}?after=${after}`,
      createEventSource: (url) => new FakeEventSource(url),
      onEvent: (event) => events.push(event.run_id),
      onState: (state) => states.push(state),
    })
    stream.open('r@1', 0)
    const old = lastInstance()
    stream.open('r@2', 0)
    const current = lastInstance()

    old.onopen?.(new Event('open'))
    old.emit('message.delta', { seq: 1, run_id: 'r@1', thread_id: 't', ts: 0, type: 'message.delta', message_id: null, delta_text: 'stale', thinking_text: '', usage: null })
    old.fail()
    stream.closeRun('r@1')
    vi.advanceTimersByTime(10_000)

    expect(FakeEventSource.instances).toHaveLength(2)
    expect(current.closed).toBe(false)
    expect(events).toEqual([])
    expect(states.filter((state) => state === 'open')).toHaveLength(0)

    current.emit('message.delta', { seq: 2, run_id: 'r@2', thread_id: 't', ts: 0, type: 'message.delta', message_id: null, delta_text: 'fresh', thinking_text: '', usage: null })
    expect(events).toEqual(['r@2'])
    stream.close()
  })
})
