/**
 * The transcript-wide index ChatView derives from a thread view: which run
 * each assistant message belongs to, and each run's file changes / rollback
 * snapshot. Kept free of React so the derivation and its reference stability
 * are testable in the node environment.
 *
 * Reference stability is the point of this module. ChatView memoizes the
 * whole context on the four state slices it actually reads (transcript,
 * events, snapshots, runs), and AssistantMessage memoizes on the context
 * object plus runId. The event log is append-only and its event objects are
 * never mutated, so derived objects are cached by source identity: a context
 * rebuild caused by an unrelated message.delta reuses the same DiffInfo and
 * RunSnapshotInfo references, letting the memoized diff/markdown subtrees
 * bail out instead of re-rendering every historical file on every token.
 */

import type { AlkaidEvent } from '../types/events'
import type { DiffInfo, ThreadViewState } from '../state/reducer'

/** What a run can be rolled back to, taken from its snapshot.created event. */
export interface RunSnapshotInfo {
  snapshotId: string
  status: string
}

export interface TranscriptContext {
  /** Assistant item key -> the run whose transcript section contains it. */
  messageRuns: Map<string, string>
  /** Run id -> the key of its final assistant message. */
  finalMessages: Map<string, string>
  /** Run id -> path -> the run's latest change of that path. */
  changes: Map<string, Map<string, DiffInfo>>
  /** Run id -> its rollback snapshot (events first, REST/run rows fill gaps). */
  snapshots: Map<string, RunSnapshotInfo>
}

const diffInfoByEvent = new WeakMap<AlkaidEvent, DiffInfo>()
const snapshotBySource = new WeakMap<object, RunSnapshotInfo>()

function diffInfoOf(event: Extract<AlkaidEvent, { type: 'file.changed' }>): DiffInfo {
  let info = diffInfoByEvent.get(event)
  if (info === undefined) {
    info = {
      path: event.path,
      action: event.action,
      diff: event.diff,
      truncated: event.diff_truncated,
    }
    diffInfoByEvent.set(event, info)
  }
  return info
}

function snapshotOf(source: object, snapshotId: string, status: string): RunSnapshotInfo {
  let info = snapshotBySource.get(source)
  if (info === undefined) {
    info = { snapshotId, status }
    snapshotBySource.set(source, info)
  }
  return info
}

/**
 * Read-only over exactly four state slices: transcript, events, snapshots,
 * runs. Those four references are the useMemo dependency set in ChatView -
 * anything else changing (queue pulls, tool output, banners) must not rebuild
 * this index, or every memoized message downstream re-renders.
 */
export function getTranscriptContext(state: ThreadViewState): TranscriptContext {
  const messageRuns = new Map<string, string>()
  const finalMessages = new Map<string, string>()
  const changes = new Map<string, Map<string, DiffInfo>>()
  const snapshots = new Map<string, RunSnapshotInfo>()
  let currentRun: string | null = null

  for (const item of state.transcript) {
    if (item.kind === 'user') currentRun = item.runId
    if (item.kind === 'assistant' && currentRun !== null) {
      messageRuns.set(item.key, currentRun)
      finalMessages.set(currentRun, item.key)
    }
  }
  for (const event of state.events) {
    if (event.type === 'file.changed') {
      const files = changes.get(event.run_id) ?? new Map<string, DiffInfo>()
      files.set(event.path, diffInfoOf(event))
      changes.set(event.run_id, files)
    } else if (event.type === 'snapshot.created') {
      snapshots.set(event.run_id, snapshotOf(event, event.snapshot_id, event.status))
    }
  }
  // The events stay the primary source; the REST listing and the run rows
  // only fill gaps (a lost snapshot.created event, or runs whose events
  // predate this index).
  for (const row of state.snapshots) {
    if (row.run_id !== null && !snapshots.has(row.run_id)) {
      snapshots.set(row.run_id, snapshotOf(row, row.snapshot_id, row.status))
    }
  }
  for (const run of state.runs) {
    if (run.snapshotId !== null && !snapshots.has(run.runId)) {
      snapshots.set(run.runId, snapshotOf(run, run.snapshotId, run.snapshotStatus ?? 'ok'))
    }
  }
  return { messageRuns, finalMessages, changes, snapshots }
}

/**
 * Shared empty list: a non-final message (or a run without changes) must not
 * allocate a fresh array per render - that alone defeated the message memo.
 */
const NO_CHANGES: DiffInfo[] = []

const changesByFiles = new WeakMap<Map<string, DiffInfo>, DiffInfo[]>()

/**
 * The change list shown under a run's final message. Reference-stable for a
 * given context object, so AssistantMessage's useMemo hands ChangeSummary
 * the same array across every re-render the context did not change.
 */
export function runChanges(
  context: TranscriptContext,
  runId: string | null,
  isFinal: boolean,
): DiffInfo[] {
  if (!isFinal || runId === null) return NO_CHANGES
  const files = context.changes.get(runId)
  if (files === undefined) return NO_CHANGES
  let list = changesByFiles.get(files)
  if (list === undefined) {
    list = [...files.values()]
    changesByFiles.set(files, list)
  }
  return list
}

/** The run's rollback snapshot; null when there is no run or no snapshot. */
export function runSnapshot(
  context: TranscriptContext,
  runId: string | null,
): RunSnapshotInfo | null {
  if (runId === null) return null
  return context.snapshots.get(runId) ?? null
}