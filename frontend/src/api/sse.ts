/**
 * Managed SSE consumption for one run. The server emits standard
 * `event:`/`data:` frames but no `id:`/`retry:` lines, so the browser's
 * built-in EventSource auto-reconnect would replay a stale URL. This class
 * therefore disables auto-reconnect entirely: on error it closes, waits with
 * exponential backoff, and reopens with `?after=<last seen seq>`. Incoming
 * events are deduplicated by `seq`, and a jump in `seq` is reported through
 * `onGap` so the caller can backfill from the thread-events JSON endpoint.
 */

import { EVENT_TYPES, isTerminalEvent, parseEvent, type AlkaidEvent } from '../types/events'

export type StreamState =
  | 'idle'
  | 'connecting'
  | 'open'
  | 'reconnecting'
  | 'done'
  | 'closed'

/** Minimal surface of EventSource, injectable for tests. */
export interface EventSourceLike {
  close(): void
  onopen: ((ev: Event) => void) | null
  onerror: ((ev: Event) => void) | null
  addEventListener(type: string, listener: (ev: unknown) => void): void
}

export type EventSourceFactory = (url: string) => EventSourceLike

const defaultFactory: EventSourceFactory = (url) => new EventSource(url)

export interface RunStreamOptions {
  url: (runId: string, after: number) => string
  onEvent: (event: AlkaidEvent) => void
  onState?: (state: StreamState) => void
  onGap?: (afterSeq: number, beforeSeq: number) => void
  createEventSource?: EventSourceFactory
  maxBackoffMs?: number
}

export class RunStream {
  private readonly opts: RunStreamOptions & { maxBackoffMs: number }
  private es: EventSourceLike | null = null
  private timer: ReturnType<typeof setTimeout> | null = null
  private runId: string | null = null
  private lastSeq = 0
  private attempts = 0
  private finished = false

  constructor(opts: RunStreamOptions) {
    this.opts = { maxBackoffMs: 5000, ...opts }
  }

  /** Start (or restart after close) streaming `runId` from `after`. */
  open(runId: string, after: number): void {
    this.runId = runId
    this.lastSeq = after
    this.attempts = 0
    this.finished = false
    this.clearTimer()
    this.es?.close()
    this.connect()
  }

  /** Stop for good; no reconnection is scheduled afterwards. */
  close(): void {
    this.clearTimer()
    this.es?.close()
    this.es = null
    this.emit('closed')
  }

  private connect(): void {
    if (this.runId === null || this.finished) return
    this.emit('connecting')
    const es = (this.opts.createEventSource ?? defaultFactory)(this.opts.url(this.runId, this.lastSeq))
    this.es = es
    es.onopen = () => {
      this.emit('open')
    }
    es.onerror = () => {
      es.close()
      if (this.es === es) this.es = null
      if (this.finished) return
      const delay = Math.min(1000 * 2 ** this.attempts, this.opts.maxBackoffMs)
      this.attempts += 1
      this.emit('reconnecting')
      this.timer = setTimeout(() => this.connect(), delay)
    }
    for (const type of EVENT_TYPES) {
      es.addEventListener(type, (ev) => {
        const data = (ev as { data?: string }).data
        if (data === undefined) return
        const event = parseEvent(data)
        if (event === null) return
        this.handle(event)
      })
    }
  }

  private handle(event: AlkaidEvent): void {
    if (event.seq <= this.lastSeq) return
    // A gap only counts mid-stream: with after=0 the first frame can start at
    // any seq because earlier events belong to previous runs of the thread.
    if (this.lastSeq > 0 && event.seq > this.lastSeq + 1) {
      this.opts.onGap?.(this.lastSeq, event.seq)
    }
    this.lastSeq = event.seq
    // Only real progress resets the backoff; a connection that opens and is
    // closed again with no events (terminal run with no terminal event) keeps
    // backing off instead of retrying every second.
    this.attempts = 0
    this.opts.onEvent(event)
    if (isTerminalEvent(event)) {
      this.finished = true
      this.clearTimer()
      this.es?.close()
      this.es = null
      this.emit('done')
    }
  }

  private clearTimer(): void {
    if (this.timer !== null) {
      clearTimeout(this.timer)
      this.timer = null
    }
  }

  private emit(state: StreamState): void {
    this.opts.onState?.(state)
  }
}
