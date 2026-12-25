import { describe, expect, it } from 'vitest'
import { EVENT_TYPES, parseEvent, type EventType } from './events'

const ENVELOPE = { seq: 1, run_id: 'r@1', thread_id: 't', ts: 0 }

/** The minimal payload each type needs to pass the per-type checks. */
const MINIMAL_PAYLOADS: Record<EventType, Record<string, unknown>> = {
  'run.started': { task: 'x', model: null, permission_mode: 'default' },
  'message.delta': { message_id: null, delta_text: 'a', thinking_text: '', usage: null },
  'tool.proposed': { tool_call_id: 'c1', name: 'write_file', args: {} },
  'approval.required': { interrupt_id: 'i1', calls: [{ tool_call_id: 'c1', tool: 'write_file', args: {}, reason: 'r' }] },
  'tool.started': { tool_call_id: 'c1', name: 'write_file', input: null },
  'tool.output': { tool_call_id: 'c1', name: 'write_file', status: 'success', content: 'ok' },
  'file.changed': { path: 'a.py', action: 'modified', diff: null, diff_truncated: false },
  'todo.updated': { todos: [{ content: 'x', status: 'pending' }], count: 1 },
  'snapshot.created': { snapshot_id: 'snap-1', status: 'ok' },
  'task.started': { task_id: 'k1', name: null, command: 'npm run dev', pid: 42 },
  'task.exited': { task_id: 'k1', exit_code: 0, duration_s: 1 },
  'task.stopped': { task_id: 'k1', reason: 'requested' },
  'steer.queued': { item_id: 's1', target_run_id: 'r@1', task: 'hurry' },
  'steer.delivered': { item_id: 's1' },
  'queue.enqueued': { item_id: 'q1', task: 'next', kind: 'after_run' },
  'queue.dispatched': { item_id: 'q1', task: 'next', kind: 'after_run' },
  'queue.canceled': { item_id: 'q1', task: 'next', kind: 'after_run' },
  'model.switched': { from_profile: 'A', to_profile: 'B', reason: 'rate_limited' },
  'subagent.progress': { subagent_id: 'sa1', goal: 'g', round: 1, max_rounds: 8, detail: '' },
  'subagent.completed': { subagent_id: 'sa1', goal: 'g', status: 'completed', rounds_used: 1, duration_s: 1, usage: null },
  'run.completed': { final_text: 'done', duration_s: 1, usage: null },
  'run.failed': { error: 'boom' },
  'run.cancelled': { reason: 'user' },
}

function wire(type: string, payload: Record<string, unknown>, envelope: Record<string, unknown> = ENVELOPE): string {
  return JSON.stringify({ ...envelope, type, ...payload })
}

describe('parseEvent: whitelist and envelope', () => {
  it('accepts every known type with its minimal payload', () => {
    for (const type of EVENT_TYPES) {
      const event = parseEvent(wire(type, MINIMAL_PAYLOADS[type]))
      expect(event, type).not.toBeNull()
      expect(event?.type).toBe(type)
    }
  })

  it('rejects an unknown type even with a valid envelope', () => {
    expect(parseEvent(wire('run.exploded', {}))).toBeNull()
    expect(parseEvent(wire('', {}))).toBeNull()
  })

  it('rejects broken JSON and non-object payloads', () => {
    for (const raw of ['{oops', 'null', '[]', '42', '"text"']) {
      expect(parseEvent(raw)).toBeNull()
    }
  })

  it('rejects envelope violations, including a missing or non-numeric ts', () => {
    const payload = MINIMAL_PAYLOADS['run.failed']
    expect(parseEvent(wire('run.failed', payload, { run_id: 'r@1', thread_id: 't', ts: 0 }))).toBeNull()
    expect(parseEvent(wire('run.failed', payload, { seq: '1', run_id: 'r@1', thread_id: 't', ts: 0 }))).toBeNull()
    expect(parseEvent(wire('run.failed', payload, { seq: 1, thread_id: 't', ts: 0 }))).toBeNull()
    expect(parseEvent(wire('run.failed', payload, { seq: 1, run_id: 'r@1', ts: 0 }))).toBeNull()
    expect(parseEvent(wire('run.failed', payload, { seq: 1, run_id: 'r@1', thread_id: 't' }))).toBeNull()
    expect(parseEvent(wire('run.failed', payload, { seq: 1, run_id: 'r@1', thread_id: 't', ts: '0' }))).toBeNull()
  })

  it('optional and forward-compat fields pass through untouched', () => {
    const event = parseEvent(wire('run.completed', {
      ...MINIMAL_PAYLOADS['run.completed'],
      message_count: 2,
      cost_usd: 0.01,
      model: 'glm-5.3',
      future_field: { anything: true },
    }))
    expect(event).not.toBeNull()
    expect(event?.type).toBe('run.completed')
    if (event?.type === 'run.completed') {
      expect(event.cost_usd).toBe(0.01)
      expect(event.model).toBe('glm-5.3')
    }
  })
})

describe('parseEvent: per-type minimal payload checks', () => {
  it('message.delta requires delta_text and thinking_text strings, usage object|null', () => {
    const base = MINIMAL_PAYLOADS['message.delta']
    const { delta_text: _delta, ...noDelta } = base
    expect(parseEvent(wire('message.delta', noDelta))).toBeNull()
    expect(parseEvent(wire('message.delta', { ...base, delta_text: 42 }))).toBeNull()
    expect(parseEvent(wire('message.delta', { ...base, thinking_text: null }))).toBeNull()
    expect(parseEvent(wire('message.delta', { ...base, usage: 'lots' }))).toBeNull()
    expect(parseEvent(wire('message.delta', { ...base, message_id: 7 }))).toBeNull()
    // An empty delta is legal (tool-only chunks carry no text).
    expect(parseEvent(wire('message.delta', { ...base, delta_text: '', thinking_text: '' }))).not.toBeNull()
  })

  it('the tool lifecycle requires tool_call_id; output requires content', () => {
    for (const type of ['tool.proposed', 'tool.started', 'tool.output'] as const) {
      const { tool_call_id: _id, ...missing } = MINIMAL_PAYLOADS[type]
      expect(parseEvent(wire(type, missing)), type).toBeNull()
    }
    expect(parseEvent(wire('tool.output', { ...MINIMAL_PAYLOADS['tool.output'], content: null }))).toBeNull()
    expect(parseEvent(wire('tool.proposed', { ...MINIMAL_PAYLOADS['tool.proposed'], args: 'path=a.py' }))).toBeNull()
  })

  it('approval.required validates every call entry', () => {
    expect(parseEvent(wire('approval.required', { interrupt_id: 'i1', calls: 'c1' }))).toBeNull()
    expect(parseEvent(wire('approval.required', { interrupt_id: 'i1', calls: [{}] }))).toBeNull()
    expect(parseEvent(wire('approval.required', {
      interrupt_id: 'i1',
      calls: [{ tool_call_id: 'c1', tool: 'write_file', args: {} }],
    }))).toBeNull()
  })

  it('file.changed requires path, action and a boolean diff_truncated', () => {
    const base = MINIMAL_PAYLOADS['file.changed']
    expect(parseEvent(wire('file.changed', { ...base, diff_truncated: 'false' }))).toBeNull()
    expect(parseEvent(wire('file.changed', { ...base, diff: 42 }))).toBeNull()
    const { path: _path, ...noPath } = base
    expect(parseEvent(wire('file.changed', noPath))).toBeNull()
  })

  it('run terminals require their defining payload fields', () => {
    const { final_text: _text, ...noFinal } = MINIMAL_PAYLOADS['run.completed']
    expect(parseEvent(wire('run.completed', noFinal))).toBeNull()
    expect(parseEvent(wire('run.completed', { ...MINIMAL_PAYLOADS['run.completed'], usage: undefined }))).toBeNull()
    expect(parseEvent(wire('run.failed', {}))).toBeNull()
    expect(parseEvent(wire('run.cancelled', {}))).toBeNull()
  })

  it('queue and steer rows require their ids', () => {
    const { item_id: _itemId, ...noItem } = MINIMAL_PAYLOADS['queue.enqueued']
    expect(parseEvent(wire('queue.enqueued', noItem))).toBeNull()
    expect(parseEvent(wire('queue.dispatched', { ...MINIMAL_PAYLOADS['queue.dispatched'], kind: null }))).toBeNull()
    expect(parseEvent(wire('steer.queued', { item_id: 's1', task: 'hurry' }))).toBeNull()
    expect(parseEvent(wire('steer.delivered', {}))).toBeNull()
  })

  it('snapshot.created requires snapshot_id and status', () => {
    expect(parseEvent(wire('snapshot.created', { status: 'ok' }))).toBeNull()
    expect(parseEvent(wire('snapshot.created', { snapshot_id: 'snap-1' }))).toBeNull()
  })

  it('task events require task_id and well-typed terminal facts', () => {
    const { task_id: _taskId, ...noId } = MINIMAL_PAYLOADS['task.started']
    expect(parseEvent(wire('task.started', noId))).toBeNull()
    expect(parseEvent(wire('task.exited', { ...MINIMAL_PAYLOADS['task.exited'], exit_code: '0' }))).toBeNull()
    expect(parseEvent(wire('task.stopped', { task_id: 'k1' }))).toBeNull()
  })

  it('subagent events require ids and numeric counters', () => {
    expect(parseEvent(wire('subagent.progress', { ...MINIMAL_PAYLOADS['subagent.progress'], round: '1' }))).toBeNull()
    const { subagent_id: _id, ...noId } = MINIMAL_PAYLOADS['subagent.completed']
    expect(parseEvent(wire('subagent.completed', noId))).toBeNull()
  })

  it('todo.updated and model.switched require their payloads', () => {
    expect(parseEvent(wire('todo.updated', { todos: {}, count: 0 }))).toBeNull()
    expect(parseEvent(wire('todo.updated', { todos: [{ content: 'x' }], count: 1 }))).toBeNull()
    expect(parseEvent(wire('model.switched', { from_profile: 'A', to_profile: 'B' }))).toBeNull()
  })
})