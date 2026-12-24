import { describe, expect, it } from 'vitest'
import {
  activeRun,
  applyEvents,
  backfillEvents,
  forceRunTerminal,
  initialState,
  pendingApproval,
} from './reducer'
import type { AlkaidEvent } from '../types/events'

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
