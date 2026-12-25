import { describe, expect, it } from 'vitest'
import { applyEvents, initialState, type ThreadViewState } from '../state/reducer'
import type { AlkaidEvent } from '../types/events'
import { getTranscriptContext, runChanges, runSnapshot } from './transcriptContext'

function seqMaker(start = 0): (event: Record<string, unknown>) => AlkaidEvent {
  let seq = start
  return (event) => ({ seq: ++seq, ts: 1_700_000_000, ...event }) as AlkaidEvent
}

const RUN = { run_id: 't@1', thread_id: 't' }

/** One finished run: a snapshot, two paths changed (a.py twice), two messages. */
function baseState(): ThreadViewState {
  const mk = seqMaker()
  return applyEvents(initialState('t'), [
    mk({ ...RUN, type: 'run.started', task: 'edit', model: null, permission_mode: 'default' }),
    mk({ ...RUN, type: 'snapshot.created', snapshot_id: 'snap-1', file_count: 2, total_bytes: 10, status: 'ok', skipped_count: 0 }),
    mk({ ...RUN, type: 'message.delta', message_id: 'm1', delta_text: 'working', thinking_text: '' }),
    mk({ ...RUN, type: 'file.changed', path: 'a.py', action: 'modified', diff: '+1', diff_truncated: false }),
    mk({ ...RUN, type: 'file.changed', path: 'a.py', action: 'modified', diff: '+2', diff_truncated: false }),
    mk({ ...RUN, type: 'file.changed', path: 'b.py', action: 'created', diff: null, diff_truncated: false }),
    mk({ ...RUN, type: 'message.delta', message_id: 'm2', delta_text: 'done', thinking_text: '' }),
    mk({ ...RUN, type: 'run.completed', message_count: 2, duration_s: 1, final_text: 'done', usage: null }),
  ])
}

function assistantKeys(state: ThreadViewState): string[] {
  return state.transcript.filter((item) => item.kind === 'assistant').map((item) => item.key)
}

describe('getTranscriptContext', () => {
  it('indexes assistant messages by run and marks the final one', () => {
    const state = baseState()
    const context = getTranscriptContext(state)
    const keys = assistantKeys(state)
    expect(keys).toHaveLength(2)
    for (const key of keys) expect(context.messageRuns.get(key)).toBe('t@1')
    expect(context.finalMessages.get('t@1')).toBe(keys[1])
  })

  it('collects per-run changes keyed by path, the latest event winning', () => {
    const context = getTranscriptContext(baseState())
    const files = context.changes.get('t@1')
    expect(files?.size).toBe(2)
    expect(files?.get('a.py')).toMatchObject({ path: 'a.py', diff: '+2', truncated: false })
    expect(files?.get('b.py')).toMatchObject({ action: 'created', diff: null })
  })

  it('snapshots: events are primary, REST rows and run rows only fill gaps', () => {
    const mk = seqMaker(100)
    const state = applyEvents(baseState(), [
      mk({ run_id: 't@2', thread_id: 't', type: 'run.started', task: 'two', model: null, permission_mode: 'default' }),
      mk({ run_id: 't@3', thread_id: 't', type: 'run.started', task: 'three', model: null, permission_mode: 'default' }),
      mk({ run_id: 't@3', thread_id: 't', type: 'snapshot.created', snapshot_id: 'snap-3', file_count: 1, total_bytes: 1, status: 'ok', skipped_count: 0 }),
    ])
    const withRest: ThreadViewState = {
      ...state,
      snapshots: [
        // t@1 already has an event snapshot: the REST row must not override it.
        { snapshot_id: 'snap-rest-1', run_id: 't@1', status: 'truncated' } as ThreadViewState['snapshots'][number],
        { snapshot_id: 'snap-rest-2', run_id: 't@2', status: 'ok' } as ThreadViewState['snapshots'][number],
      ],
    }
    const context = getTranscriptContext(withRest)
    expect(context.snapshots.get('t@1')).toEqual({ snapshotId: 'snap-1', status: 'ok' })
    expect(context.snapshots.get('t@2')).toEqual({ snapshotId: 'snap-rest-2', status: 'ok' })
    expect(context.snapshots.get('t@3')).toEqual({ snapshotId: 'snap-3', status: 'ok' })
  })

  it('falls back to the run row when the snapshot event is absent from the log', () => {
    const state = baseState()
    const trimmed: ThreadViewState = {
      ...state,
      events: state.events.filter((event) => event.type !== 'snapshot.created'),
      runs: state.runs.map((run) => ({ ...run, snapshotId: 'snap-run', snapshotStatus: 'ok' })),
    }
    expect(getTranscriptContext(trimmed).snapshots.get('t@1')).toEqual({ snapshotId: 'snap-run', status: 'ok' })
  })

  it('reads only transcript/events/snapshots/runs (the useMemo dependency contract)', () => {
    const state = baseState()
    const unrelated: ThreadViewState = {
      ...state,
      maxSeq: 999,
      eventCount: 999,
      queue: [{ itemId: 'q1', kind: 'after_run', task: 'next', createdAt: 1, blocked: false }],
      toolCalls: {
        c9: { toolCallId: 'c9', name: 'read_file', args: {}, status: 'success', input: null, output: 'x', diff: null },
      },
    }
    expect(getTranscriptContext(unrelated)).toEqual(getTranscriptContext(state))
  })
})

describe('runChanges / runSnapshot: reference stability for the message memo', () => {
  it('the same context yields the identical change-list reference', () => {
    const context = getTranscriptContext(baseState())
    const first = runChanges(context, 't@1', true)
    expect(runChanges(context, 't@1', true)).toBe(first)
    expect(first.map((change) => change.path)).toEqual(['a.py', 'b.py'])
  })

  it('non-final messages and runless items share one stable empty list', () => {
    const context = getTranscriptContext(baseState())
    const empty = runChanges(context, 't@1', false)
    expect(empty).toHaveLength(0)
    expect(runChanges(context, null, true)).toBe(empty)
    expect(runChanges(context, 't@1', false)).toBe(empty)
  })

  it('an unknown run has no changes and no snapshot', () => {
    const context = getTranscriptContext(baseState())
    expect(runChanges(context, 'nope', true)).toHaveLength(0)
    expect(runSnapshot(context, 'nope')).toBeNull()
    expect(runSnapshot(context, null)).toBeNull()
  })

  it('the snapshot reference is stable for a given context', () => {
    const context = getTranscriptContext(baseState())
    const snapshot = runSnapshot(context, 't@1')
    expect(snapshot).toEqual({ snapshotId: 'snap-1', status: 'ok' })
    expect(runSnapshot(context, 't@1')).toBe(snapshot)
  })

  it('a rebuild after an unrelated delta reuses DiffInfo and snapshot references', () => {
    const state = baseState()
    const before = getTranscriptContext(state)
    // A new run streams in: events/transcript change, so the context rebuilds,
    // but the finished run's derived objects must keep their identity.
    const mk = seqMaker(100)
    const next = applyEvents(state, [
      mk({ run_id: 't@2', thread_id: 't', type: 'run.started', task: 'next', model: null, permission_mode: 'default' }),
      mk({ run_id: 't@2', thread_id: 't', type: 'message.delta', message_id: 'm9', delta_text: 'hi', thinking_text: '' }),
    ])
    const after = getTranscriptContext(next)
    expect(after).not.toBe(before)
    expect(after.changes.get('t@1')?.get('a.py')).toBe(before.changes.get('t@1')?.get('a.py'))
    expect(after.changes.get('t@1')?.get('b.py')).toBe(before.changes.get('t@1')?.get('b.py'))
    expect(after.snapshots.get('t@1')).toBe(before.snapshots.get('t@1'))
    expect(runChanges(after, 't@1', true)).toEqual(runChanges(before, 't@1', true))
  })
})