import { describe, expect, it } from 'vitest'
import {
  activeRun,
  applyEvents,
  backfillEvents,
  forceRunTerminal,
  initialState,
  markSubmitted,
  pendingApproval,
  queueViewFromRows,
  queueWatchActive,
} from './reducer'
import type { AlkaidEvent } from '../types/events'
import type { PendingQueueItem } from '../types/queue'

/**
 * Factories that mirror real wire payloads. `seq` is thread-scoped and must
 * be managed by hand across runs of the same thread.
 */
function seqMaker(start = 0): (event: Record<string, unknown>) => AlkaidEvent {
  let seq = start
  return (event) => ({ seq: ++seq, ts: 1_700_000_000, ...event }) as AlkaidEvent
}

const RUN = { run_id: 't@1', thread_id: 't' }

describe('reducer: happy path', () => {
  const mk = seqMaker()
  const events: AlkaidEvent[] = [
    mk({ ...RUN, type: 'run.started', task: '修 bug', model: 'test-model', permission_mode: 'default' }),
    mk({ ...RUN, type: 'message.delta', message_id: 'm1', delta_text: '', thinking_text: 'let me think ' }),
    mk({ ...RUN, type: 'message.delta', message_id: 'm1', delta_text: 'ab', thinking_text: '' }),
    mk({ ...RUN, type: 'message.delta', message_id: 'm1', delta_text: 'cd', thinking_text: '' }),
    mk({ ...RUN, type: 'tool.proposed', tool_call_id: 'c1', name: 'write_file', args: { path: 'a.py', content: 'x' } }),
    mk({ ...RUN, type: 'tool.started', tool_call_id: 'c1', name: 'write_file', input: { path: 'a.py' } }),
    mk({ ...RUN, type: 'tool.output', tool_call_id: 'c1', name: 'write_file', status: 'success', content: 'ok' }),
    mk({ ...RUN, type: 'file.changed', path: 'a.py', action: 'modified', diff: '+x', diff_truncated: false }),
    mk({ ...RUN, type: 'run.completed', message_count: 2, duration_s: 1.5, final_text: 'abcd', usage: null }),
  ]

  it('builds the transcript and reconciles final text', () => {
    const state = applyEvents(initialState('t'), events)
    expect(state.maxSeq).toBe(9)
    expect(state.transcript.map((i) => i.kind)).toEqual(['user', 'assistant', 'tool'])
    const assistant = state.transcript[1]
    expect(assistant.kind).toBe('assistant')
    if (assistant.kind === 'assistant') {
      expect(assistant.text).toBe('abcd')
      expect(assistant.thinking).toBe('let me think ')
      expect(assistant.open).toBe(false)
      expect(assistant.usage).toBeNull()
    }
    expect(state.toolCalls['c1']?.status).toBe('success')
    expect(state.toolCalls['c1']?.diff?.path).toBe('a.py')
    expect(state.runs[0]?.status).toBe('completed')
    expect(state.runs[0]?.durationS).toBe(1.5)
    expect(activeRun(state)).toBeNull()
  })

  it('is idempotent under replay (refresh restore relies on this)', () => {
    const once = applyEvents(initialState('t'), events)
    const twice = applyEvents(once, events)
    expect(twice).toEqual(once)
    expect(twice.eventCount).toBe(once.eventCount)
  })
})

describe('reducer: approval round-trip', () => {
  const mk = seqMaker()
  const upToAsk: AlkaidEvent[] = [
    mk({ ...RUN, type: 'run.started', task: 'do', model: null, permission_mode: 'default' }),
    mk({ ...RUN, type: 'message.delta', message_id: 'm1', delta_text: 'I will edit', thinking_text: '' }),
    mk({ ...RUN, type: 'tool.proposed', tool_call_id: 'c1', name: 'write_file', args: { path: 'a.py' } }),
    mk({ ...RUN, type: 'approval.required', interrupt_id: 'i1', calls: [{ tool_call_id: 'c1', tool: 'write_file', args: { path: 'a.py' }, reason: 'edits need approval' }] }),
  ]

  it('history ending at approval.required restores a pending ask', () => {
    const state = applyEvents(initialState('t'), upToAsk)
    const pending = pendingApproval(state)
    expect(pending).not.toBeNull()
    expect(pending?.calls[0]?.tool).toBe('write_file')
    expect(state.runs[0]?.status).toBe('awaiting_approval')
    expect(activeRun(state)?.runId).toBe('t@1')
  })

  it('any later event proves the ask was answered; allow shows up as tool activity', () => {
    const denied = [
      ...upToAsk,
      mk({ ...RUN, type: 'message.delta', message_id: 'm2', delta_text: 'okay, skipped', thinking_text: '' }),
      mk({ ...RUN, type: 'run.completed', message_count: 2, duration_s: 1, final_text: 'okay, skipped', usage: null }),
    ]
    const stateDenied = applyEvents(initialState('t'), denied)
    expect(pendingApproval(stateDenied)).toBeNull()
    // c1 never started ⇒ denied by inference
    expect(stateDenied.toolCalls['c1']?.status).toBe('proposed')

    const allowed = [
      ...upToAsk,
      mk({ ...RUN, type: 'tool.started', tool_call_id: 'c1', name: 'write_file', input: null }),
      mk({ ...RUN, type: 'tool.output', tool_call_id: 'c1', name: 'write_file', status: 'success', content: 'ok' }),
      mk({ ...RUN, type: 'run.completed', message_count: 2, duration_s: 2, final_text: 'done', usage: null }),
    ]
    const stateAllowed = applyEvents(initialState('t'), allowed)
    expect(stateAllowed.toolCalls['c1']?.status).toBe('success')
    expect(stateAllowed.runs[0]?.status).toBe('completed')
  })
})

describe('reducer: terminals and edges', () => {
  it('run.cancelled closes the run with a system note', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'run.started', task: 'x', model: null, permission_mode: 'default' }),
      mk({ ...RUN, type: 'message.delta', message_id: 'm1', delta_text: 'half', thinking_text: '' }),
      mk({ ...RUN, type: 'run.cancelled', reason: 'cancelled' }),
    ])
    expect(state.runs[0]?.status).toBe('cancelled')
    expect(state.transcript.some((i) => i.kind === 'system')).toBe(true)
  })

  it('run.failed surfaces the error', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'run.started', task: 'x', model: null, permission_mode: 'default' }),
      mk({ ...RUN, type: 'run.failed', error: 'ValueError: boom' }),
    ])
    expect(state.runs[0]?.status).toBe('failed')
    expect(state.runs[0]?.error).toBe('ValueError: boom')
  })

  it('file.changed without a matching tool call becomes a standalone item', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'run.started', task: 'x', model: null, permission_mode: 'default' }),
      mk({ ...RUN, type: 'file.changed', path: 'b.py', action: 'created', diff: '+b', diff_truncated: false }),
    ])
    const item = state.transcript.find((i) => i.kind === 'file-change')
    expect(item).toBeDefined()
  })

  it('a second run in the same thread keeps the seq timeline continuous', () => {
    const mk1 = seqMaker()
    const first = applyEvents(initialState('t'), [
      mk1({ ...RUN, type: 'run.started', task: 'one', model: null, permission_mode: 'default' }),
      mk1({ ...RUN, type: 'run.completed', message_count: 1, duration_s: 1, final_text: 'one done', usage: null }),
    ])
    const run2 = { run_id: 't@2', thread_id: 't' }
    const second = applyEvents(first, [
      mk1({ ...run2, type: 'run.started', task: 'two', model: null, permission_mode: 'default' }),
      mk1({ ...run2, type: 'run.completed', message_count: 1, duration_s: 1, final_text: 'two done', usage: null }),
    ])
    expect(second.runs.map((r) => r.runId)).toEqual(['t@1', 't@2'])
    expect(second.transcript.filter((i) => i.kind === 'user').map((i) => (i.kind === 'user' ? i.text : ''))).toEqual(['one', 'two'])
    expect(second.maxSeq).toBe(4)
  })

  it('thinking and text accumulate in the same assistant message', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'run.started', task: 'x', model: null, permission_mode: 'default' }),
      mk({ ...RUN, type: 'message.delta', message_id: null, delta_text: 'a', thinking_text: 't1' }),
      mk({ ...RUN, type: 'message.delta', message_id: null, delta_text: 'b', thinking_text: 't2' }),
    ])
    const assistant = state.transcript[1]
    if (assistant?.kind === 'assistant') {
      expect(assistant.text).toBe('ab')
      expect(assistant.thinking).toBe('t1t2')
    } else {
      expect.unreachable('expected an assistant item')
    }
  })
})

describe('reducer: gap backfill', () => {
  it('merges late backfill events below maxSeq and re-derives in order', () => {
    const mk = seqMaker()
    const run1 = { run_id: 't@1', thread_id: 't' }
    const run2 = { run_id: 't@2', thread_id: 't' }
    // seq 1-2 land, then a jump to seq 5 (drop-oldest overflow shape).
    const jumped = applyEvents(initialState('t'), [
      mk({ ...run1, type: 'run.started', task: 'one', model: null, permission_mode: 'default' }),
      mk({ ...run1, type: 'message.delta', message_id: 'm1', delta_text: 'a', thinking_text: '' }),
      mk({ ...run2, type: 'run.started', task: 'two', model: null, permission_mode: 'default' }),
    ])
    expect(jumped.maxSeq).toBe(3)

    // The jump: an event from run 2 with seq 5 arrives before the backfill.
    const withJump = applyEvents(jumped, [
      { seq: 5, run_id: 't@2', thread_id: 't', ts: 0, type: 'message.delta', message_id: 'm2', delta_text: 'z', thinking_text: '', tool_call_chunks: [], chunk_position: null, usage: null },
    ])
    expect(withJump.maxSeq).toBe(5)

    // Backfill returns already-seen events plus the missing seq-4 event;
    // known seqs must be dropped, not double-applied.
    const backfilled = backfillEvents(withJump, [
      { seq: 1, run_id: 't@1', thread_id: 't', ts: 0, type: 'run.started', task: 'one', model: null, permission_mode: 'default' },
      { seq: 5, run_id: 't@2', thread_id: 't', ts: 0, type: 'message.delta', message_id: 'm2', delta_text: 'z', thinking_text: '', tool_call_chunks: [], chunk_position: null, usage: null },
      { seq: 4, run_id: 't@2', thread_id: 't', ts: 0, type: 'tool.proposed', tool_call_id: 'c-late', name: 'list_files', args: {} },
    ])
    expect(backfilled.maxSeq).toBe(5)
    expect(backfilled.eventCount).toBe(5)
    expect(backfilled.toolCalls['c-late']).toBeDefined()
    // Idempotent: backfilling the same batch again changes nothing.
    expect(backfillEvents(backfilled, [
      { seq: 4, run_id: 't@2', thread_id: 't', ts: 0, type: 'tool.proposed', tool_call_id: 'c-late', name: 'list_files', args: {} },
    ])).toEqual(backfilled)
  })
})

describe('reducer: forced terminals', () => {
  it('closes an orphaned awaiting run and ends its approval as run-ended', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'run.started', task: 'x', model: null, permission_mode: 'default' }),
      mk({ ...RUN, type: 'tool.proposed', tool_call_id: 'c1', name: 'write_file', args: { path: 'a.py' } }),
      mk({ ...RUN, type: 'approval.required', interrupt_id: 'i1', calls: [{ tool_call_id: 'c1', tool: 'write_file', args: {}, reason: 'r' }] }),
    ])
    const forced = forceRunTerminal(state, 't@1', 'failed', '服务已重启')
    expect(forced.runs[0]?.status).toBe('failed')
    expect(pendingApproval(forced)).toBeNull()
    const card = forced.transcript.find((i) => i.kind === 'approval')
    expect(card && card.kind === 'approval' ? card.end : null).toBe('run-ended')
    expect(forced.transcript.some((i) => i.kind === 'system')).toBe(true)
  })

  it('a cancelled run does not mark its approval as answered', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'run.started', task: 'x', model: null, permission_mode: 'default' }),
      mk({ ...RUN, type: 'approval.required', interrupt_id: 'i1', calls: [{ tool_call_id: 'c1', tool: 'write_file', args: {}, reason: 'r' }] }),
      mk({ ...RUN, type: 'run.cancelled', reason: 'cancelled' }),
    ])
    const card = state.transcript.find((i) => i.kind === 'approval')
    expect(card && card.kind === 'approval' ? card.end : null).toBe('run-ended')
  })
})

describe('reducer: file.changed attribution', () => {
  it('stays within the emitting run and normalizes path spelling', () => {
    const mk = seqMaker()
    const run1 = { run_id: 't@1', thread_id: 't' }
    const run2 = { run_id: 't@2', thread_id: 't' }
    const state = applyEvents(initialState('t'), [
      mk({ ...run1, type: 'run.started', task: 'one', model: null, permission_mode: 'default' }),
      mk({ ...run1, type: 'tool.proposed', tool_call_id: 'old', name: 'write_file', args: { path: 'a.py' } }),
      mk({ ...run1, type: 'run.completed', message_count: 1, duration_s: 1, final_text: 'x', usage: null }),
      mk({ ...run2, type: 'run.started', task: 'two', model: null, permission_mode: 'default' }),
      // Same path, but spelled differently; must not attach to run 1's call.
      mk({ ...run2, type: 'tool.proposed', tool_call_id: 'new', name: 'write_file', args: { path: './a.py' } }),
      mk({ ...run2, type: 'file.changed', path: 'a.py', action: 'modified', diff: '+2', diff_truncated: false }),
    ])
    expect(state.toolCalls['old']?.diff).toBeNull()
    expect(state.toolCalls['new']?.diff?.diff).toBe('+2')
  })

  it('attributes a rename event to the lsp_rename call through its file argument', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'run.started', task: '重构', model: null, permission_mode: 'accept-edits' }),
      mk({
        ...RUN,
        type: 'tool.proposed',
        tool_call_id: 'rn',
        name: 'lsp_rename',
        args: { file: 'lib.py', line: 1, column: 5, new_name: 'assist' },
      }),
      mk({ ...RUN, type: 'tool.started', tool_call_id: 'rn', name: 'lsp_rename', input: {} }),
      mk({ ...RUN, type: 'tool.output', tool_call_id: 'rn', name: 'lsp_rename', status: 'success', content: '{}' }),
      // The rename rewrote two files; the queried one matches the call's
      // `file` argument and attaches to it, the other lands standalone.
      mk({ ...RUN, type: 'file.changed', path: 'app.py', action: 'renamed', diff: null, diff_truncated: false }),
      mk({ ...RUN, type: 'file.changed', path: 'lib.py', action: 'renamed', diff: null, diff_truncated: false }),
      mk({ ...RUN, type: 'run.completed', message_count: 2, duration_s: 1, final_text: 'done', usage: null }),
    ])
    expect(state.toolCalls['rn']?.diff?.path).toBe('lib.py')
    expect(state.toolCalls['rn']?.diff?.action).toBe('renamed')
    const standalone = state.transcript.filter((i) => i.kind === 'file-change')
    expect(standalone).toHaveLength(1)
    expect(standalone[0].kind === 'file-change' ? standalone[0].change.path : null).toBe('app.py')
  })
})

describe('reducer: multi-segment assistant messages', () => {
  it('closes intermediate assistant bubbles separated by tool calls', () => {
    const mk = seqMaker()
    const events: AlkaidEvent[] = [
      mk({ ...RUN, type: 'run.started', task: 'fix', model: null, permission_mode: 'default' }),
      mk({ ...RUN, type: 'message.delta', message_id: 'm1', delta_text: '先看一下环境 `pytest`', thinking_text: '' }),
      mk({ ...RUN, type: 'tool.proposed', tool_call_id: 'c1', name: 'run_command', args: { command: 'pytest' } }),
      mk({ ...RUN, type: 'tool.started', tool_call_id: 'c1', name: 'run_command', input: null }),
      mk({ ...RUN, type: 'tool.output', tool_call_id: 'c1', name: 'run_command', status: 'error', content: 'not found' }),
      mk({ ...RUN, type: 'message.delta', message_id: 'm2', delta_text: '再试 .venv', thinking_text: '' }),
      mk({ ...RUN, type: 'run.completed', message_count: 3, duration_s: 1, final_text: '再试 .venv', usage: null }),
    ]
    const state = applyEvents(initialState('t'), events)
    const assistants = state.transcript.filter((i) => i.kind === 'assistant')
    expect(assistants).toHaveLength(2)
    for (const a of assistants) {
      if (a.kind === 'assistant') expect(a.open).toBe(false)
    }
  })
})

describe('reducer: background terminal tasks', () => {
  const started = { ...RUN, type: 'task.started', task_id: 'k1', name: 'dev server', command: 'npm run dev', pid: 4242 }

  it('folds started → exited into the tasks table and a terminal transcript item', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'run.started', task: 'start a server', model: null, permission_mode: 'yolo' }),
      mk(started),
      mk({ ...RUN, type: 'run.completed', message_count: 1, duration_s: 1, final_text: 'started', usage: null }),
      mk({ ...RUN, type: 'task.exited', task_id: 'k1', exit_code: 3, duration_s: 12.5 }),
    ])
    // The task folds to exited even though its spawning run already ended.
    expect(state.tasks['k1']).toEqual({
      taskId: 'k1',
      name: 'dev server',
      command: 'npm run dev',
      pid: 4242,
      status: 'exited',
      exitCode: 3,
      startedAt: 1_700_000_000,
      endedAt: 1_700_000_000,
      durationS: 12.5,
    })
    const item = state.transcript.find((i) => i.kind === 'task')
    expect(item).toBeDefined()
    expect(item?.kind === 'task' ? item.end : null).toBe('exited')
  })

  it('task.stopped stamps the wait end and keeps the exit code untouched', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'run.started', task: 'x', model: null, permission_mode: 'yolo' }),
      mk(started),
      mk({ ...RUN, type: 'task.stopped', task_id: 'k1', reason: 'requested' }),
    ])
    expect(state.tasks['k1']).toMatchObject({ status: 'stopped', exitCode: null, endedAt: 1_700_000_000 })
    const item = state.transcript.find((i) => i.kind === 'task')
    expect(item?.kind === 'task' ? item.end : null).toBe('stopped')
  })

  it('a terminal event for an unseen task still lands (defensive upsert)', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'task.exited', task_id: 'ghost', exit_code: 0, duration_s: 1 }),
    ])
    expect(state.tasks['ghost']).toMatchObject({ taskId: 'ghost', status: 'exited', exitCode: 0 })
    expect(state.transcript.some((i) => i.kind === 'task' && i.end === 'exited')).toBe(true)
  })

  it('task events never answer a pending approval ask', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'run.started', task: 'x', model: null, permission_mode: 'default' }),
      mk({ ...RUN, type: 'tool.proposed', tool_call_id: 'c1', name: 'write_file', args: { path: 'a.py' } }),
      mk({ ...RUN, type: 'approval.required', interrupt_id: 'i1', calls: [{ tool_call_id: 'c1', tool: 'write_file', args: { path: 'a.py' }, reason: 'r' }] }),
      // A background task from an earlier run exits while the ask waits.
      mk({ ...RUN, type: 'task.exited', task_id: 'k1', exit_code: 0, duration_s: 5 }),
    ])
    expect(pendingApproval(state)).not.toBeNull()
    expect(state.runs[0]?.status).toBe('awaiting_approval')
  })

  it('full log replay is idempotent for task events', () => {
    const mk = seqMaker()
    const events: AlkaidEvent[] = [
      mk({ ...RUN, type: 'run.started', task: 'x', model: null, permission_mode: 'yolo' }),
      mk(started),
      mk({ ...RUN, type: 'task.exited', task_id: 'k1', exit_code: 0, duration_s: 2 }),
    ]
    const folded = applyEvents(initialState('t'), events)
    expect(backfillEvents(folded, events)).toEqual(folded)
    const replayed = applyEvents(initialState('t'), events)
    expect(replayed).toEqual(folded)
  })

  it('an out-of-order backfill never regresses a terminal task', () => {
    // Live: the exit arrives first (delivered on a later run's stream after
    // the task outlived its spawning run); the panel-triggered backfill then
    // brings the earlier task.started the live stream skipped.
    const live = applyEvents(initialState('t'), [
      { seq: 1, ts: 1, ...RUN, type: 'run.started', task: 'x', model: null, permission_mode: 'yolo' },
      { seq: 5, ts: 1, ...RUN, type: 'task.exited', task_id: 'k1', exit_code: 0, duration_s: 9 },
    ])
    expect(live.tasks['k1']?.status).toBe('exited')

    const merged = backfillEvents(live, [
      { seq: 4, ts: 1, ...RUN, type: 'task.started', task_id: 'k1', name: 'dev server', command: 'npm run dev', pid: 4242 },
      { seq: 3, ts: 1, ...RUN, type: 'message.delta', message_id: 'm1', delta_text: 'thinking aloud', thinking_text: '', tool_call_chunks: [], chunk_position: null, usage: null },
    ])
    // started folds in, the terminal state stands, and the task has exactly
    // one transcript entry - not one per arrival order.
    expect(merged.tasks['k1']).toMatchObject({
      name: 'dev server',
      status: 'exited',
      exitCode: 0,
    })
    const entries = merged.transcript.filter((i) => i.kind === 'task' && i.taskId === 'k1')
    expect(entries.length).toBe(1)
    expect(entries[0]?.kind === 'task' ? entries[0].end : null).toBe('exited')
    expect(merged.maxSeq).toBe(5)
  })
})

describe('reducer: queue and steer events', () => {
  it('folds enqueue/dispatch/cancel into the pending queue view', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ run_id: '', thread_id: 't', type: 'queue.enqueued', item_id: 'q1', task: 'first', kind: 'after_run' }),
      mk({ run_id: '', thread_id: 't', type: 'queue.enqueued', item_id: 'q2', task: 'second', kind: 'after_run' }),
      mk({ run_id: '', thread_id: 't', type: 'queue.canceled', item_id: 'q1', task: 'first', kind: 'after_run' }),
      mk({ run_id: '', thread_id: 't', type: 'queue.dispatched', item_id: 'q2', task: 'second', kind: 'after_run' }),
    ])
    expect(state.queue).toEqual([])
    expect(state.eventCount).toBe(4)
    // replay of the same log is idempotent, whatever path delivered it
    const replayed = applyEvents(initialState('t'), state.events)
    expect(replayed).toEqual(state)
    expect(backfillEvents(state, state.events)).toEqual(state)
  })

  it('a duplicate enqueue never doubles the chip', () => {
    const once = applyEvents(initialState('t'), [
      { seq: 3, run_id: '', thread_id: 't', ts: 1, type: 'queue.enqueued', item_id: 'q1', task: 'again', kind: 'after_run' },
    ])
    const twice = backfillEvents(once, [
      { seq: 2, run_id: '', thread_id: 't', ts: 1, type: 'queue.enqueued', item_id: 'q1', task: 'again', kind: 'after_run' },
    ])
    expect(twice.queue).toEqual([{ itemId: 'q1', kind: 'after_run', task: 'again', createdAt: 1, blocked: false }])
  })

  it('steer.queued renders a badged user bubble and delivery flips the badge', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'run.started', task: 'base', model: null, permission_mode: 'yolo' }),
      mk({ run_id: '', thread_id: 't', type: 'steer.queued', item_id: 's1', target_run_id: 't@1', task: '换个思路' }),
    ])
    const bubble = state.transcript.find((i) => i.kind === 'user' && i.text === '换个思路')
    expect(bubble?.kind === 'user' ? bubble.steer : null).toEqual({ itemId: 's1', delivered: false })

    const delivered = applyEvents(state, [
      mk({ ...RUN, type: 'steer.delivered', item_id: 's1' }),
    ])
    const flipped = delivered.transcript.find((i) => i.kind === 'user' && i.text === '换个思路')
    expect(flipped?.kind === 'user' ? flipped.steer : null).toEqual({ itemId: 's1', delivered: true })
    // a steer row never becomes a waiting chip
    expect(state.queue).toEqual([])
  })

  it('queue.dispatched also settles a steer bubble flipped into a queued task', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ run_id: '', thread_id: 't', type: 'steer.queued', item_id: 's1', target_run_id: 't@1', task: 'too late' }),
      // the run ended undelivered: the row flipped to a queued task and dispatched
      mk({ run_id: '', thread_id: 't', type: 'queue.dispatched', item_id: 's1', task: 'too late', kind: 'after_run' }),
    ])
    const bubble = state.transcript.find((i) => i.kind === 'user' && i.steer !== undefined)
    expect(bubble?.kind === 'user' ? bubble.steer?.delivered : null).toBe(true)
  })

  it('a flip-reported enqueue makes the stranded steer visible as a waiting chip', () => {
    // The run ended before delivery: the steer bubble stays, and the
    // queue.enqueued event the flip reports turns the same item into a
    // visible chip - deduplicated by item_id however often it re-arrives.
    const mk = seqMaker()
    const bubbleAndChip = applyEvents(initialState('t'), [
      mk({ run_id: '', thread_id: 't', type: 'steer.queued', item_id: 's1', target_run_id: 't@1', task: 'retry as a task' }),
      mk({ run_id: '', thread_id: 't', type: 'queue.enqueued', item_id: 's1', task: 'retry as a task', kind: 'after_run' }),
    ])
    expect(bubbleAndChip.queue).toEqual([
      { itemId: 's1', kind: 'after_run', task: 'retry as a task', createdAt: 1_700_000_000, blocked: false },
    ])
    const bubble = bubbleAndChip.transcript.find((i) => i.kind === 'user' && i.steer !== undefined)
    expect(bubble?.kind === 'user' ? bubble.steer?.delivered : null).toBe(false)
    // a repeated delivery of the same enqueue event adds nothing
    const again = backfillEvents(bubbleAndChip, [
      { seq: 2, run_id: '', thread_id: 't', ts: 1, type: 'queue.enqueued', item_id: 's1', task: 'retry as a task', kind: 'after_run' },
    ])
    expect(again.queue).toEqual(bubbleAndChip.queue)
  })

  it('steer bubbles survive out-of-order backfill delivery idempotently', () => {
    // Live, the queued event arrived first; the backfill batch then brings
    // the whole window in one piece. Replaying in seq order keeps exactly
    // one bubble and stamps the delivery exactly once.
    const mk = seqMaker()
    const batch: AlkaidEvent[] = [
      mk({ ...RUN, type: 'run.started', task: 'base', model: null, permission_mode: 'yolo' }),
      mk({ run_id: '', thread_id: 't', type: 'steer.queued', item_id: 's1', target_run_id: 't@1', task: '插话' }),
      mk({ ...RUN, type: 'steer.delivered', item_id: 's1' }),
    ]
    const live = applyEvents(initialState('t'), batch.slice(0, 2))
    const merged = backfillEvents(live, batch)
    const steerBubbles = merged.transcript.filter(
      (i) => i.kind === 'user' && i.steer !== undefined,
    )
    expect(steerBubbles.length).toBe(1)
    expect(steerBubbles[0]?.kind === 'user' ? steerBubbles[0].steer?.delivered : null).toBe(true)
    // and merging the same batch again changes nothing
    expect(backfillEvents(merged, batch)).toEqual(merged)
  })

  it('queue watch turns on only for waiting after_run rows on an idle thread', () => {
    const mk = seqMaker()
    const idleEmpty = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'run.started', task: 'x', model: null, permission_mode: 'yolo' }),
      mk({ ...RUN, type: 'run.completed', message_count: 1, duration_s: 1, final_text: '', usage: null }),
    ])
    expect(queueWatchActive(idleEmpty)).toBe(false)

    const waiting = applyEvents(idleEmpty, [
      mk({ run_id: '', thread_id: 't', type: 'queue.enqueued', item_id: 'q1', task: 'next', kind: 'after_run' }),
    ])
    expect(queueWatchActive(waiting)).toBe(true)

    // a live run means the stream and the watchdog already observe the thread
    const live = applyEvents(waiting, [
      mk({ ...RUN, type: 'run.started', task: 'y', model: null, permission_mode: 'yolo' }),
    ])
    expect(queueWatchActive(live)).toBe(false)

    // pending steer rows alone do not count: they belong to a live run
    const steerOnly = applyEvents(idleEmpty, [
      mk({ run_id: '', thread_id: 't', type: 'steer.queued', item_id: 's1', target_run_id: 't@9', task: 'hurry' }),
    ])
    expect(queueWatchActive(steerOnly)).toBe(false)
  })

  it('queue and steer events never answer a pending approval ask', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'run.started', task: 'x', model: null, permission_mode: 'default' }),
      mk({ ...RUN, type: 'tool.proposed', tool_call_id: 'c1', name: 'write_file', args: { path: 'a.py' } }),
      mk({ ...RUN, type: 'approval.required', interrupt_id: 'i1', calls: [{ tool_call_id: 'c1', tool: 'write_file', args: {}, reason: 'r' }] }),
      mk({ run_id: '', thread_id: 't', type: 'queue.enqueued', item_id: 'q1', task: 'next', kind: 'after_run' }),
      mk({ run_id: '', thread_id: 't', type: 'steer.queued', item_id: 's1', target_run_id: 't@1', task: 'hurry' }),
      mk({ ...RUN, type: 'steer.delivered', item_id: 's1' }),
      mk({ run_id: '', thread_id: 't', type: 'queue.dispatched', item_id: 'q1', task: 'next', kind: 'after_run' }),
      mk({ run_id: '', thread_id: 't', type: 'queue.canceled', item_id: 'q2', task: 'gone', kind: 'after_run' }),
    ])
    expect(pendingApproval(state)).not.toBeNull()
    expect(pendingApproval(state)?.end).toBeNull()
    expect(state.runs[0]?.status).toBe('awaiting_approval')
  })
})

describe('reducer: run snapshots', () => {
  it('attaches the run-boundary snapshot to its run view', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'run.started', task: '修 bug', model: null, permission_mode: 'default' }),
      mk({ ...RUN, type: 'snapshot.created', snapshot_id: 'snap-t@1', file_count: 3, total_bytes: 120, status: 'ok', skipped_count: 0 }),
      mk({ ...RUN, type: 'message.delta', message_id: 'm1', delta_text: 'done', thinking_text: '' }),
      mk({ ...RUN, type: 'run.completed', message_count: 1, duration_s: 1, final_text: 'done', usage: null }),
    ])
    expect(state.runs[0]?.snapshotId).toBe('snap-t@1')
    expect(state.runs[0]?.snapshotStatus).toBe('ok')
    // no transcript noise: the snapshot is a run attribute, not a card
    expect(state.transcript.some((i) => i.kind === 'system')).toBe(false)
  })

  it('keeps a truncated snapshot visible so the UI can refuse a full rollback', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'run.started', task: 'x', model: null, permission_mode: 'default' }),
      mk({ ...RUN, type: 'snapshot.created', snapshot_id: 'snap-t@1', file_count: 2, total_bytes: 9, status: 'truncated', skipped_count: 4 }),
    ])
    expect(state.runs[0]?.snapshotStatus).toBe('truncated')
  })

  it('snapshot.created never answers a pending approval ask and replays idempotently', () => {
    const mk = seqMaker()
    const RUN2 = { run_id: 't@2', thread_id: 't' }
    const events: AlkaidEvent[] = [
      mk({ ...RUN, type: 'run.started', task: 'x', model: null, permission_mode: 'default' }),
      mk({ ...RUN, type: 'tool.proposed', tool_call_id: 'c1', name: 'write_file', args: { path: 'a.py' } }),
      mk({ ...RUN, type: 'approval.required', interrupt_id: 'i1', calls: [{ tool_call_id: 'c1', tool: 'write_file', args: { path: 'a.py' }, reason: 'r' }] }),
    ]
    const waiting = applyEvents(initialState('t'), events)
    // A run-boundary snapshot is not an answer to any ask (it precedes the
    // ask of its own run; the exclusion keeps replay from misreading one).
    const withSnapshot = backfillEvents(waiting, [
      mk({ ...RUN2, type: 'snapshot.created', snapshot_id: 'snap-t@2', file_count: 1, total_bytes: 1, status: 'ok', skipped_count: 0 }),
    ])
    expect(pendingApproval(withSnapshot)).not.toBeNull()
    const replayed = applyEvents(initialState('t'), withSnapshot.events)
    expect(replayed).toEqual(withSnapshot)
  })
})

describe('reducer: model fallback switches', () => {
  const mk = seqMaker()
  // The seamless-switch shape: the primary refused before its first
  // token, so the card precedes every delta of the turn.
  const events: AlkaidEvent[] = [
    mk({ ...RUN, type: 'run.started', task: '修 bug', model: 'glm-5.3', permission_mode: 'default' }),
    mk({ ...RUN, type: 'model.switched', from_profile: 'GLM', to_profile: 'DeepSeek', model: 'deepseek-chat', reason: 'rate_limited', attempt: 1 }),
    mk({ ...RUN, type: 'message.delta', message_id: 'm1', delta_text: 'part', thinking_text: '' }),
    mk({ ...RUN, type: 'message.delta', message_id: 'm1', delta_text: ' continued', thinking_text: '' }),
    mk({ ...RUN, type: 'run.completed', message_count: 1, duration_s: 2, final_text: 'part continued', usage: null, cost_usd: 0.01, model: 'glm-5.3' }),
  ]

  it('renders one switch card ahead of the deltas, run stays intact', () => {
    const state = applyEvents(initialState('t'), events)
    expect(state.maxSeq).toBe(5)
    const card = state.transcript.find((i) => i.kind === 'model-switch')
    expect(card).toMatchObject({
      kind: 'model-switch',
      from: 'GLM',
      to: 'DeepSeek',
      reason: 'rate_limited',
    })
    // exactly one card, and the deltas still merged into one message
    expect(state.transcript.filter((i) => i.kind === 'model-switch')).toHaveLength(1)
    const assistant = state.transcript.find((i) => i.kind === 'assistant')
    expect(assistant).toMatchObject({ text: 'part continued', open: false })
  })

  it('replays idempotently through backfill (refresh-restore safety)', () => {
    const once = applyEvents(initialState('t'), events)
    const twice = backfillEvents(once, events)
    expect(twice).toEqual(once)
    expect(twice.transcript.filter((i) => i.kind === 'model-switch')).toHaveLength(1)
  })

  it('a mid-run switch proves a pending approval was answered', () => {
    const mk2 = seqMaker()
    const ask = applyEvents(initialState('t'), [
      mk2({ ...RUN, type: 'run.started', task: 'x', model: null, permission_mode: 'default' }),
      mk2({ ...RUN, type: 'tool.proposed', tool_call_id: 'c1', name: 'write_file', args: { path: 'a.py' } }),
      mk2({ ...RUN, type: 'approval.required', interrupt_id: 'i1', calls: [{ tool_call_id: 'c1', tool: 'write_file', args: { path: 'a.py' }, reason: 'r' }] }),
    ])
    expect(pendingApproval(ask)).not.toBeNull()
    const resumed = applyEvents(ask, [
      mk2({ ...RUN, type: 'model.switched', from_profile: 'A', to_profile: 'B', model: 'b', reason: 'quota_exhausted', attempt: 1 }),
    ])
    expect(pendingApproval(resumed)).toBeNull()
  })
})

describe('reducer: research subagents', () => {
  const envelope = {
    subagent_id: 'subagent-a',
    status: 'completed',
    conclusion: "README.md:1 says 'alkaid demo readme'",
    conclusion_truncated: false,
    rounds_used: 2,
    files_consulted: ['README.md'],
    files_consulted_truncated: false,
    duration_s: 4.5,
    usage: { input_tokens: 110, output_tokens: 25, total_tokens: 135 },
  }

  it('progress and completion fold into one card; the conclusion backfills from tool.output', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'run.started', task: 'survey', model: null, permission_mode: 'yolo' }),
      mk({ ...RUN, type: 'tool.proposed', tool_call_id: 'c1', name: 'task', args: { description: 'survey the readme' } }),
      mk({ ...RUN, type: 'tool.started', tool_call_id: 'c1', name: 'task', input: { description: 'survey the readme' } }),
      mk({ ...RUN, type: 'subagent.progress', subagent_id: 'subagent-a', goal: 'survey the readme', round: 1, max_rounds: 8, detail: 'read_file' }),
      mk({ ...RUN, type: 'subagent.progress', subagent_id: 'subagent-a', goal: 'survey the readme', round: 2, max_rounds: 8, detail: 'glob_files, search_text' }),
      mk({ ...RUN, type: 'subagent.completed', subagent_id: 'subagent-a', goal: 'survey the readme', status: 'completed', rounds_used: 2, duration_s: 4.5, usage: { input_tokens: 110, output_tokens: 25, total_tokens: 135 } }),
      mk({ ...RUN, type: 'tool.output', tool_call_id: 'c1', name: 'task', status: 'success', content: JSON.stringify(envelope) }),
      mk({ ...RUN, type: 'run.completed', message_count: 2, duration_s: 6, final_text: 'done', usage: null }),
    ])
    expect(state.subagents['subagent-a']).toMatchObject({
      subagentId: 'subagent-a',
      goal: 'survey the readme',
      status: 'completed',
      round: 2,
      maxRounds: 8,
      detail: 'glob_files, search_text',
      roundsUsed: 2,
      durationS: 4.5,
      usage: { input_tokens: 110, output_tokens: 25, total_tokens: 135 },
      conclusion: "README.md:1 says 'alkaid demo readme'",
      conclusionTruncated: false,
      filesConsulted: ['README.md'],
      filesConsultedTruncated: false,
    })
    // exactly one card, behind the dispatch call inside the run's activity sequence
    const cards = state.transcript.filter((i) => i.kind === 'subagent')
    expect(cards).toHaveLength(1)
    const toolAt = state.transcript.findIndex((i) => i.kind === 'tool')
    const cardAt = state.transcript.findIndex((i) => i.kind === 'subagent')
    expect(cardAt).toBeGreaterThan(toolAt)
    // the dispatch call itself still reports its output like any tool
    expect(state.toolCalls['c1']?.status).toBe('success')
  })

  it('a lone completed event still builds the card (partial replay)', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'run.started', task: 'survey', model: null, permission_mode: 'yolo' }),
      mk({ ...RUN, type: 'subagent.completed', subagent_id: 'subagent-b', goal: 'find the bug', status: 'budget_stopped', rounds_used: 3, duration_s: 9, usage: null }),
    ])
    expect(state.subagents['subagent-b']).toMatchObject({
      status: 'budget_stopped',
      goal: 'find the bug',
      roundsUsed: 3,
      durationS: 9,
    })
    expect(state.transcript.some((i) => i.kind === 'subagent')).toBe(true)
  })

  it('an error envelope never spawns a card; a late envelope alone still does', () => {
    const mk = seqMaker()
    const errored = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'tool.proposed', tool_call_id: 'c1', name: 'task', args: { description: '' } }),
      mk({ ...RUN, type: 'tool.output', tool_call_id: 'c1', name: 'task', status: 'error', content: JSON.stringify({ error: { code: 'INVALID_ARGUMENT', message: 'description must state the research goal' } }) }),
    ])
    expect(Object.keys(errored.subagents)).toEqual([])
    expect(errored.transcript.some((i) => i.kind === 'subagent')).toBe(false)
    expect(errored.toolCalls['c1']?.status).toBe('error')

    // the conclusion envelope is the card's only source when both subagent
    // events were missed: it carries id, status, and conclusion by itself
    const backfilled = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'tool.output', tool_call_id: 'c2', name: 'task', status: 'success', content: JSON.stringify(envelope) }),
    ])
    expect(backfilled.subagents['subagent-a']).toMatchObject({
      status: 'completed',
      conclusion: "README.md:1 says 'alkaid demo readme'",
      filesConsulted: ['README.md'],
      roundsUsed: 2,
    })
    expect(backfilled.transcript.some((i) => i.kind === 'subagent')).toBe(true)
  })

  it('subagent events never answer a pending approval ask', () => {
    const mk = seqMaker()
    const state = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'run.started', task: 'x', model: null, permission_mode: 'default' }),
      mk({ ...RUN, type: 'tool.proposed', tool_call_id: 'c1', name: 'write_file', args: { path: 'a.py' } }),
      mk({ ...RUN, type: 'approval.required', interrupt_id: 'i1', calls: [{ tool_call_id: 'c1', tool: 'write_file', args: { path: 'a.py' }, reason: 'r' }] }),
      // another run of the thread dispatches research while the ask waits
      mk({ ...RUN, type: 'subagent.progress', subagent_id: 'subagent-a', goal: 'survey', round: 1, max_rounds: 4, detail: 'read_file' }),
      mk({ ...RUN, type: 'subagent.completed', subagent_id: 'subagent-a', goal: 'survey', status: 'completed', rounds_used: 1, duration_s: 1, usage: null }),
    ])
    expect(pendingApproval(state)).not.toBeNull()
    expect(pendingApproval(state)?.end).toBeNull()
    expect(state.runs[0]?.status).toBe('awaiting_approval')
  })

  it('replay through backfill rebuilds the card once, idempotently', () => {
    const mk = seqMaker()
    const events: AlkaidEvent[] = [
      mk({ ...RUN, type: 'run.started', task: 'survey', model: null, permission_mode: 'yolo' }),
      mk({ ...RUN, type: 'tool.proposed', tool_call_id: 'c1', name: 'task', args: { description: 'survey the readme' } }),
      mk({ ...RUN, type: 'subagent.progress', subagent_id: 'subagent-a', goal: 'survey the readme', round: 1, max_rounds: 8, detail: 'read_file' }),
      mk({ ...RUN, type: 'subagent.completed', subagent_id: 'subagent-a', goal: 'survey the readme', status: 'completed', rounds_used: 1, duration_s: 2, usage: null }),
      mk({ ...RUN, type: 'tool.output', tool_call_id: 'c1', name: 'task', status: 'success', content: JSON.stringify(envelope) }),
    ]
    // live delivery jumped ahead of the two subagent events; the backfill
    // batch brings the whole window back in one piece
    const live = applyEvents(initialState('t'), events.slice(0, 2))
    const merged = backfillEvents(live, events)
    expect(merged.subagents['subagent-a']).toMatchObject({ status: 'completed', conclusion: "README.md:1 says 'alkaid demo readme'" })
    expect(merged.transcript.filter((i) => i.kind === 'subagent')).toHaveLength(1)
    // merging the same batch again changes nothing
    expect(backfillEvents(merged, events)).toEqual(merged)
    // and a fresh ordered replay derives the same view
    expect(applyEvents(initialState('t'), events)).toEqual(merged)
  })
})

describe('reducer: todo slice', () => {
  it('todo.updated still maintains the todos slice (the panel is gone, the protocol is not)', () => {
    const mk = seqMaker()
    const todos = [
      { content: '写测试', status: 'in_progress' },
      { content: '跑通', status: 'pending' },
    ]
    const state = applyEvents(initialState('t'), [
      mk({ ...RUN, type: 'todo.updated', todos, count: 2 }),
    ])
    expect(state.todos).toEqual(todos)
    expect(state.transcript).toHaveLength(0)
  })
})

describe('reducer: queue listing passthrough', () => {
  it('maps the REST queue rows onto chips, carrying the blocked flag through', () => {
    const rows: PendingQueueItem[] = [
      { item_id: 'q1', thread_id: 't', kind: 'after_run', target_run_id: null, task: 'waiting', permission_mode: null, model_profile: null, status: 'pending', created_at: 5, updated_at: null },
      { item_id: 'q2', thread_id: 't', kind: 'after_run', target_run_id: null, task: 'capped', permission_mode: null, model_profile: null, status: 'pending', created_at: 6, updated_at: null, blocked: true },
    ]
    expect(queueViewFromRows(rows)).toEqual([
      { itemId: 'q1', kind: 'after_run', task: 'waiting', createdAt: 5, blocked: false },
      { itemId: 'q2', kind: 'after_run', task: 'capped', createdAt: 6, blocked: true },
    ])
  })
})


describe('reducer: backfill preserves non-event state', () => {
  const start: AlkaidEvent = { seq: 1, ts: 1, ...RUN, type: 'run.started', task: 'x', model: null, permission_mode: 'default' }
  const ask: AlkaidEvent = { seq: 2, ts: 2, ...RUN, type: 'approval.required', interrupt_id: 'i1', calls: [{ tool_call_id: 'c1', tool: 'write_file', args: {}, reason: 'r' }] }
  const earlierQueue: AlkaidEvent = { seq: 3, ts: 3, run_id: '', thread_id: 't', type: 'queue.enqueued', item_id: 'q-new', task: 'later', kind: 'after_run' }

  it('keeps REST rows, optimistic user text, and submitted decisions', () => {
    const base = applyEvents(initialState('t'), [start, ask])
    const snapshot = { snapshot_id: 'snap-local' } as (typeof base.snapshots)[number]
    const submitted = markSubmitted(base, 't@1', [{ tool_call_id: 'c1', decision: 'allow' as const }])
    const withLocal = {
      ...submitted,
      snapshots: [snapshot],
      queue: [{ itemId: 'q-rest', kind: 'after_run', task: 'rest', createdAt: 1, blocked: true }],
      transcript: [...submitted.transcript, { kind: 'user' as const, key: 'u-opt-t@2', runId: 't@2', text: 'not started yet' }],
    }
    const replayed = backfillEvents(withLocal, [earlierQueue, {
      seq: 4, ts: 4, ...RUN, type: 'message.delta', message_id: 'm-after-submit',
      delta_text: 'continued', thinking_text: '', tool_call_chunks: [], chunk_position: null, usage: null,
    }])
    expect(replayed.snapshots).toEqual([snapshot])
    expect(replayed.queue.map((row) => row.itemId)).toEqual(['q-rest', 'q-new'])
    expect(replayed.transcript.some((item) => item.key === 'u-opt-t@2')).toBe(true)
    const approval = replayed.transcript.find((item) => item.kind === 'approval')
    expect(approval?.kind === 'approval' ? approval.submitted : null).toEqual([{ tool_call_id: 'c1', decision: 'allow' }])
    expect(replayed.runs[0]?.status).toBe('running')
  })

  it('reapplies a forced terminal only when no real terminal event exists', () => {
    const running = applyEvents(initialState('t'), [start])
    const forced = forceRunTerminal(running, 't@1', 'failed', '后端已停止')
    const stillForced = backfillEvents(forced, [earlierQueue])
    expect(stillForced.runs[0]?.status).toBe('failed')
    expect(stillForced.transcript.filter((item) => item.key === 's-force-t@1')).toHaveLength(1)

    const completed = backfillEvents(forced, [{ seq: 2, ts: 2, ...RUN, type: 'run.completed', message_count: 1, final_text: 'done', duration_s: 1, usage: null }])
    expect(completed.runs[0]?.status).toBe('completed')
    expect(completed.transcript.some((item) => item.key === 's-force-t@1')).toBe(false)
  })

  it('restores a submitted receipt onto its own card only', () => {
    // Two open asks of one run: the client answered the older card while the
    // newer ask still waits. A backfill must not stamp the newer ask with the
    // older receipt, which would show it as answered and hide the buttons.
    const secondAsk: AlkaidEvent = {
      seq: 5, ts: 5, ...RUN, type: 'approval.required', interrupt_id: 'i2',
      calls: [{ tool_call_id: 'c2', tool: 'read_file', args: {}, reason: 'r2' }],
    }
    const base = applyEvents(initialState('t'), [start, ask, secondAsk])
    const withReceipt = {
      ...base,
      transcript: base.transcript.map((item) =>
        item.kind === 'approval' && item.key === 'ap-2'
          ? {
              ...item,
              submitted: [{ tool_call_id: 'c1', decision: 'allow' as const }],
              end: 'answered' as const,
            }
          : item,
      ),
    }
    const replayed = backfillEvents(withReceipt, [earlierQueue])
    const submittedOf = (key: string) => {
      const found = replayed.transcript.find((item) => item.key === key)
      return found?.kind === 'approval' ? found.submitted : undefined
    }
    const endOf = (key: string) => {
      const found = replayed.transcript.find((item) => item.key === key)
      return found?.kind === 'approval' ? found.end : undefined
    }
    expect(submittedOf('ap-2')).toEqual([{ tool_call_id: 'c1', decision: 'allow' }])
    expect(endOf('ap-2')).toBe('answered')
    expect(submittedOf('ap-5')).toBeNull()
    expect(endOf('ap-5')).toBeNull()
  })
})
