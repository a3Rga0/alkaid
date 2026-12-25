/**
 * Minimal external store shared by every component. One snapshot object,
 * mutated only through the action methods, observed via useSyncExternalStore.
 * Keeping this hand-rolled (instead of a state library) is deliberate: the
 * interesting logic lives in the pure reducer, and this file only wires
 * notifications.
 */

import { useSyncExternalStore } from 'react'
import type { AlkaidEvent, RunStatus } from '../types/events'
import type { RunRow, SnapshotRecord, ThreadSummary } from '../types/api'
import type { PendingQueueItem } from '../types/queue'
import {
  applyEvents,
  applyRunRow,
  backfillEvents,
  forceRunTerminal,
  initialState,
  markSubmitted,
  queueViewFromRows,
  type ThreadViewState,
} from './reducer'

export type ConnectionState =
  | 'idle'
  | 'connecting'
  | 'open'
  | 'reconnecting'
  | 'done'
  | 'closed'

/** An actionable button attached to a banner (e.g. undoing a rollback). */
export interface BannerAction {
  label: string
  run: () => void
}

export interface Banner {
  tone: 'error' | 'info'
  text: string
  action?: BannerAction
}

export interface AppState {
  serverOnline: boolean | null
  threads: ThreadSummary[]
  activeThreadId: string | null
  byThread: Record<string, ThreadViewState>
  connection: ConnectionState
  banner: Banner | null
  /** True while a snapshot restore is in flight; every rollback entry disables. */
  restoreBusy: boolean
}

class Store {
  private state: AppState = {
    serverOnline: null,
    threads: [],
    activeThreadId: null,
    byThread: {},
    connection: 'idle',
    banner: null,
    restoreBusy: false,
  }

  private listeners = new Set<() => void>()

  getState = (): AppState => this.state

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  private set(patch: Partial<AppState> | ((state: AppState) => Partial<AppState>)): void {
    const next = typeof patch === 'function' ? patch(this.state) : patch
    this.state = { ...this.state, ...next }
    for (const listener of this.listeners) listener()
  }

  setServerOnline(online: boolean): void {
    this.set({ serverOnline: online })
  }

  setThreads(threads: ThreadSummary[]): void {
    this.set({ threads })
  }

  setActiveThread(threadId: string | null): void {
    this.set({ activeThreadId: threadId, connection: threadId === null ? 'idle' : this.state.connection })
  }

  setConnection(connection: ConnectionState): void {
    this.set({ connection })
  }

  setBanner(banner: Banner | null): void {
    this.set({ banner })
  }

  setRestoreBusy(busy: boolean): void {
    this.set({ restoreBusy: busy })
  }

  /** Replace one thread's REST-sourced snapshot index (see reducer notes). */
  setSnapshots(threadId: string, snapshots: SnapshotRecord[]): void {
    this.ensureThread(threadId)
    this.set((s) => ({
      byThread: {
        ...s.byThread,
        [threadId]: { ...s.byThread[threadId], snapshots },
      },
    }))
  }

  /**
   * Replace one thread's pending queue with the REST listing. The server
   * owns the queue; the queue.* events keep this view in step live, and
   * this pull is the baseline a fresh page cannot derive from them.
   */
  setQueue(threadId: string, items: PendingQueueItem[]): void {
    this.ensureThread(threadId)
    this.set((s) => ({
      byThread: {
        ...s.byThread,
        [threadId]: { ...s.byThread[threadId], queue: queueViewFromRows(items) },
      },
    }))
  }

  threadState(threadId: string): ThreadViewState {
    return this.state.byThread[threadId] ?? initialState(threadId)
  }

  ensureThread(threadId: string): ThreadViewState {
    if (this.state.byThread[threadId] === undefined) {
      this.set((s) => ({
        byThread: { ...s.byThread, [threadId]: initialState(threadId) },
      }))
    }
    return this.threadState(threadId)
  }

  applyEvents(threadId: string, events: AlkaidEvent[]): void {
    if (events.length === 0) return
    this.ensureThread(threadId)
    this.set((s) => ({
      byThread: { ...s.byThread, [threadId]: applyEvents(s.byThread[threadId], events) },
    }))
  }

  /** Merge gap-backfill events (seqs older than maxSeq) and re-derive the view. */
  backfill(threadId: string, events: AlkaidEvent[]): void {
    if (events.length === 0) return
    this.ensureThread(threadId)
    this.set((s) => ({
      byThread: { ...s.byThread, [threadId]: backfillEvents(s.byThread[threadId], events) },
    }))
  }

  /** Close a run whose terminal event will never arrive (see reducer doc). */
  forceRunTerminal(threadId: string, runId: string, status: RunStatus, note: string): void {
    this.set((s) => {
      const current = s.byThread[threadId]
      if (current === undefined) return {}
      return { byThread: { ...s.byThread, [threadId]: forceRunTerminal(current, runId, status, note) } }
    })
  }

  addUserItem(threadId: string, runId: string, text: string): void {
    const existing = this.threadState(threadId)
    if (existing.transcript.some((i) => i.kind === 'user' && i.runId === runId)) return
    this.set((s) => ({
      byThread: {
        ...s.byThread,
        [threadId]: {
          ...existing,
          transcript: [
            ...existing.transcript,
            { kind: 'user', key: `u-opt-${runId}`, runId, text },
          ],
        },
      },
    }))
  }

  applyRunRow(row: RunRow): void {
    this.set((s) => {
      const current = s.byThread[row.thread_id]
      if (current === undefined) return {}
      return { byThread: { ...s.byThread, [row.thread_id]: applyRunRow(current, row) } }
    })
  }

  markApprovalSubmitted(
    threadId: string,
    runId: string,
    decisions: { tool_call_id: string; decision: 'allow' | 'deny'; remember?: boolean }[],
  ): void {
    this.set((s) => {
      const current = s.byThread[threadId]
      if (current === undefined) return {}
      return { byThread: { ...s.byThread, [threadId]: markSubmitted(current, runId, decisions) } }
    })
  }
}

export const store = new Store()

export function useStore(): AppState {
  return useSyncExternalStore(store.subscribe, store.getState)
}
