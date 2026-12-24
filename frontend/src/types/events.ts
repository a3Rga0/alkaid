/**
 * Wire types for the Alkaid run-event protocol, mirrored by hand from the
 * backend models in `alkaid/agent/events.py`. Every SSE `data:` payload and
 * every entry of `GET /api/threads/{id}/events` uses this envelope plus the
 * fields of the concrete `type`.
 */

export const EVENT_TYPES = [
  'run.started',
  'message.delta',
  'tool.proposed',
  'approval.required',
  'tool.started',
  'tool.output',
  'file.changed',
  'todo.updated',
  'run.completed',
  'run.failed',
  'run.cancelled',
] as const

export type EventType = (typeof EVENT_TYPES)[number]

/** The six statuses a run row can carry (`events.py` RUN_STATUS_*). */
export type RunStatus =
  | 'running'
  | 'awaiting_approval'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'refused'

const TERMINAL_EVENT_TYPES: ReadonlySet<string> = new Set([
  'run.completed',
  'run.failed',
  'run.cancelled',
])

/** True for the three event types that end a run and close the SSE stream. */
export function isTerminalEvent(event: AlkaidEvent): boolean {
  return TERMINAL_EVENT_TYPES.has(event.type)
}

export interface EventEnvelope {
  /** Thread-scoped monotonic sequence number; the reconnect cursor. */
  seq: number
  run_id: string
  thread_id: string
  /** Epoch seconds, stamped when the event was constructed. */
  ts: number
  type: EventType
}

export interface RunStartedEvent extends EventEnvelope {
  type: 'run.started'
  task: string
  model: string | null
  permission_mode: string
}

export interface ToolCallChunk {
  index: number
  name?: string
  args?: string
  id?: string
  type: 'tool_call_chunk'
}

export interface MessageDeltaEvent extends EventEnvelope {
  type: 'message.delta'
  message_id: string | null
  /** Incremental assistant text; append, never replace. */
  delta_text: string
  /** Incremental reasoning text; append alongside `delta_text`. */
  thinking_text: string
  tool_call_chunks: ToolCallChunk[]
  /** Always null on the current backend stack; kept for forward compatibility. */
  chunk_position: string | null
  usage: Record<string, unknown> | null
}

export interface ToolProposedEvent extends EventEnvelope {
  type: 'tool.proposed'
  tool_call_id: string
  name: string
  args: Record<string, unknown>
}

export interface ApprovalCall {
  tool_call_id: string
  tool: string
  args: Record<string, unknown>
  reason: string
}

export interface ApprovalRequiredEvent extends EventEnvelope {
  type: 'approval.required'
  interrupt_id: string
  calls: ApprovalCall[]
}

export interface ToolStartedEvent extends EventEnvelope {
  type: 'tool.started'
  tool_call_id: string
  name: string
  input: Record<string, unknown> | null
}

export interface ToolOutputEvent extends EventEnvelope {
  type: 'tool.output'
  tool_call_id: string
  name: string
  status: 'success' | 'error' | string
  /** Plain text on success; a `{"error": {code, message}}` JSON string on error. */
  content: string
}

export interface FileChangedEvent extends EventEnvelope {
  type: 'file.changed'
  path: string
  action: string
  diff: string | null
  diff_truncated: boolean
}

export interface Todo {
  content: string
  status: 'pending' | 'in_progress' | 'completed' | string
}

export interface TodoUpdatedEvent extends EventEnvelope {
  type: 'todo.updated'
  todos: Todo[]
  count: number
}

export interface RunCompletedEvent extends EventEnvelope {
  type: 'run.completed'
  message_count: number
  duration_s: number
  /** Full text of the final assistant message; reconciles accumulated deltas. */
  final_text: string
  usage: Record<string, unknown> | null
}

export interface RunFailedEvent extends EventEnvelope {
  type: 'run.failed'
  error: string
}

export interface RunCancelledEvent extends EventEnvelope {
  type: 'run.cancelled'
  reason: string
}

export type AlkaidEvent =
  | RunStartedEvent
  | MessageDeltaEvent
  | ToolProposedEvent
  | ApprovalRequiredEvent
  | ToolStartedEvent
  | ToolOutputEvent
  | FileChangedEvent
  | TodoUpdatedEvent
  | RunCompletedEvent
  | RunFailedEvent
  | RunCancelledEvent

export type UnknownEvent = EventEnvelope & Record<string, unknown>

/** Parse untyped JSON into an event; returns null for foreign shapes. */
export function parseEvent(raw: string): AlkaidEvent | null {
  let value: unknown
  try {
    value = JSON.parse(raw)
  } catch {
    return null
  }
  if (typeof value !== 'object' || value === null) return null
  const candidate = value as Record<string, unknown>
  if (
    typeof candidate.seq !== 'number' ||
    typeof candidate.run_id !== 'string' ||
    typeof candidate.thread_id !== 'string' ||
    typeof candidate.type !== 'string'
  ) {
    return null
  }
  return candidate as unknown as AlkaidEvent
}
