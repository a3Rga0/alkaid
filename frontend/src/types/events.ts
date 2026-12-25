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
  'snapshot.created',
  'task.started',
  'task.exited',
  'task.stopped',
  'steer.queued',
  'steer.delivered',
  'queue.enqueued',
  'queue.dispatched',
  'queue.canceled',
  'model.switched',
  'subagent.progress',
  'subagent.completed',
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
  /** Window the run's compaction is sized against; null = not configured. */
  context_window?: number | null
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

/**
 * A pre-run file snapshot taken at the run boundary: it stands for "the
 * workspace as it was when this task started", which is what the rollback
 * UI offers to restore. A `truncated` status (with `skipped_count`) marks
 * an incomplete capture that must not be trusted for a full rollback.
 */
export interface SnapshotCreatedEvent extends EventEnvelope {
  type: 'snapshot.created'
  snapshot_id: string
  file_count: number
  total_bytes: number
  status: 'ok' | 'truncated' | string
  skipped_count: number
}

/** The four statuses a terminal task row can carry (`storage.py` TASK_STATUS_*). */
export type TaskStatus = 'running' | 'exited' | 'stopped' | 'orphaned'

export interface TaskStartedEvent extends EventEnvelope {
  type: 'task.started'
  task_id: string
  name: string | null
  command: string
  pid: number
}

export interface TaskExitedEvent extends EventEnvelope {
  type: 'task.exited'
  task_id: string
  exit_code: number | null
  duration_s: number
}

export interface TaskStoppedEvent extends EventEnvelope {
  type: 'task.stopped'
  task_id: string
  reason: 'requested' | 'server shutdown' | string
}

/**
 * A task can outlive the run that spawned it: its `task.exited` /
 * `task.stopped` event may carry a `run_id` of an already-finished run and
 * arrive on a later run's stream of the same thread (the server fans
 * terminal task events out thread-wide), or only in the thread's persisted
 * log while no run streams - `seq` stays thread-scoped either way.
 */

/**
 * A steer or queue fact that belongs to the conversation, not to one run:
 * the envelope's `run_id` is empty (run-scoped replay never surfaces it),
 * the target or row travels in the payload, and live delivery rides
 * whichever run of the thread is streaming at the time - an idle thread
 * catches up through the thread-events endpoint or the queue REST pull.
 */
export interface SteerQueuedEvent extends EventEnvelope {
  type: 'steer.queued'
  item_id: string
  target_run_id: string
  task: string
}

export interface SteerDeliveredEvent extends EventEnvelope {
  type: 'steer.delivered'
  item_id: string
}

export interface QueueEnqueuedEvent extends EventEnvelope {
  type: 'queue.enqueued'
  item_id: string
  task: string
  kind: string
}

export interface QueueDispatchedEvent extends EventEnvelope {
  type: 'queue.dispatched'
  item_id: string
  task: string
  kind: string
}

export interface QueueCanceledEvent extends EventEnvelope {
  type: 'queue.canceled'
  item_id: string
  task: string
  kind: string
}

/**
 * The run's model chain advanced to its fallback profile: the primary
 * refused with a switchable provider error (rate limit, quota,
 * connection, 5xx). A switch at the stream head happened before this
 * turn's first token, so the deltas that follow are the backup's with no
 * duplicates; a mid-stream break still switches, but the node-level
 * retry that resumes on the backup may repeat the partial prefix the
 * dead primary already streamed (a known inherited defect).
 */
export interface ModelSwitchedEvent extends EventEnvelope {
  type: 'model.switched'
  from_profile: string
  to_profile: string
  model: string | null
  /** Stable error category (`rate_limited`, `quota_exhausted`, ...). */
  reason: string
  /** 1-based chain position that failed. */
  attempt: number
}

/**
 * One research subagent finished a tool round while the task tool's call
 * runs inside the executor. The subagent is keyed by its self-generated
 * `subagent_id` (a tool coroutine cannot see the `tool_call_id` that
 * spawned it); the card's conclusion arrives separately, as the task
 * call's own `tool.output` envelope.
 */
export interface SubagentProgressEvent extends EventEnvelope {
  type: 'subagent.progress'
  subagent_id: string
  goal: string
  /** Completed tool rounds so far, counted against `max_rounds`. */
  round: number
  max_rounds: number
  /** Comma-joined tool names that round used ('' when none). */
  detail: string
  /**
   * Cumulative model spend of the subagent at this round boundary, the
   * figure the run's budget gate reads in flight. Null when the provider
   * reports no usage; absent in replays that predate the field.
   */
  usage_total?: Record<string, unknown> | null
}

/**
 * One research subagent ended; `status` says how it ended. The conclusion
 * text itself rides the task call's `tool.output`, keeping this event
 * small while replay rebuilds the card's progress trail. `usage` is the
 * subagent's own model spend, already folded into the run's totals.
 */
export interface SubagentCompletedEvent extends EventEnvelope {
  type: 'subagent.completed'
  subagent_id: string
  goal: string
  status: 'completed' | 'budget_stopped' | 'timeout' | 'error' | string
  rounds_used: number
  duration_s: number
  usage: Record<string, unknown> | null
}

export interface RunCompletedEvent extends EventEnvelope {
  type: 'run.completed'
  message_count: number
  duration_s: number
  /** Full text of the final assistant message; reconciles accumulated deltas. */
  final_text: string
  usage: Record<string, unknown> | null
  /** Priced usage (profile prices per million tokens); null when unpriceable. */
  cost_usd?: number | null
  /** The chain's primary model id, for usage grouping. */
  model?: string | null
}

export interface RunFailedEvent extends EventEnvelope {
  type: 'run.failed'
  error: string
  /** What the run spent before dying; null when no model usage happened. */
  usage?: Record<string, unknown> | null
  cost_usd?: number | null
  /** Stable error category of the terminal exception ('' when unclassified). */
  category?: string
  model?: string | null
}

export interface RunCancelledEvent extends EventEnvelope {
  type: 'run.cancelled'
  reason: string
  usage?: Record<string, unknown> | null
  cost_usd?: number | null
  model?: string | null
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
  | SnapshotCreatedEvent
  | TaskStartedEvent
  | TaskExitedEvent
  | TaskStoppedEvent
  | SteerQueuedEvent
  | SteerDeliveredEvent
  | QueueEnqueuedEvent
  | QueueDispatchedEvent
  | QueueCanceledEvent
  | ModelSwitchedEvent
  | SubagentProgressEvent
  | SubagentCompletedEvent
  | RunCompletedEvent
  | RunFailedEvent
  | RunCancelledEvent

export type UnknownEvent = EventEnvelope & Record<string, unknown>

const KNOWN_EVENT_TYPES: ReadonlySet<string> = new Set(EVENT_TYPES)

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isString(value: unknown): value is string {
  return typeof value === 'string'
}

function isNumber(value: unknown): value is number {
  return typeof value === 'number'
}

function isBoolean(value: unknown): value is boolean {
  return typeof value === 'boolean'
}

function isStringOrNull(value: unknown): value is string | null {
  return value === null || isString(value)
}

function isNumberOrNull(value: unknown): value is number | null {
  return value === null || isNumber(value)
}

function isRecordOrNull(value: unknown): value is Record<string, unknown> | null {
  return value === null || isRecord(value)
}

function isArrayOf(value: unknown, itemCheck: (item: unknown) => boolean): boolean {
  return Array.isArray(value) && value.every(itemCheck)
}

function isApprovalCall(value: unknown): boolean {
  return (
    isRecord(value) &&
    isString(value.tool_call_id) &&
    isString(value.tool) &&
    isRecord(value.args) &&
    isString(value.reason)
  )
}

function isTodo(value: unknown): boolean {
  return isRecord(value) && isString(value.content) && isString(value.status)
}

function isQueueRow(candidate: Record<string, unknown>): boolean {
  return isString(candidate.item_id) && isString(candidate.task) && isString(candidate.kind)
}

/**
 * Minimal per-type payload checks: exactly the fields the reducer and the
 * view libs read, typed as the interfaces declare them. A frame missing one
 * would corrupt the view (undefined concatenated into message text, a crash
 * reading usage of undefined) or silently misgroup messages, so it is
 * rejected at the door instead. Optional/forward-compat fields pass through.
 */
const PAYLOAD_CHECKS: Record<EventType, (candidate: Record<string, unknown>) => boolean> = {
  'run.started': (c) => isString(c.task) && isString(c.permission_mode) && isStringOrNull(c.model),
  'message.delta': (c) =>
    isString(c.delta_text) &&
    isString(c.thinking_text) &&
    isStringOrNull(c.message_id) &&
    isRecordOrNull(c.usage),
  'tool.proposed': (c) => isString(c.tool_call_id) && isString(c.name) && isRecord(c.args),
  'approval.required': (c) => isString(c.interrupt_id) && isArrayOf(c.calls, isApprovalCall),
  'tool.started': (c) => isString(c.tool_call_id) && isString(c.name) && isRecordOrNull(c.input),
  'tool.output': (c) =>
    isString(c.tool_call_id) && isString(c.name) && isString(c.status) && isString(c.content),
  'file.changed': (c) =>
    isString(c.path) && isString(c.action) && isStringOrNull(c.diff) && isBoolean(c.diff_truncated),
  'todo.updated': (c) => isArrayOf(c.todos, isTodo) && isNumber(c.count),
  'snapshot.created': (c) => isString(c.snapshot_id) && isString(c.status),
  'task.started': (c) =>
    isString(c.task_id) && isStringOrNull(c.name) && isString(c.command) && isNumber(c.pid),
  'task.exited': (c) => isString(c.task_id) && isNumberOrNull(c.exit_code) && isNumber(c.duration_s),
  'task.stopped': (c) => isString(c.task_id) && isString(c.reason),
  'steer.queued': (c) => isString(c.item_id) && isString(c.target_run_id) && isString(c.task),
  'steer.delivered': (c) => isString(c.item_id),
  'queue.enqueued': isQueueRow,
  'queue.dispatched': isQueueRow,
  'queue.canceled': isQueueRow,
  'model.switched': (c) => isString(c.from_profile) && isString(c.to_profile) && isString(c.reason),
  'subagent.progress': (c) =>
    isString(c.subagent_id) &&
    isString(c.goal) &&
    isNumber(c.round) &&
    isNumber(c.max_rounds) &&
    isString(c.detail),
  'subagent.completed': (c) =>
    isString(c.subagent_id) &&
    isString(c.goal) &&
    isString(c.status) &&
    isNumber(c.rounds_used) &&
    isNumber(c.duration_s) &&
    isRecordOrNull(c.usage),
  'run.completed': (c) => isString(c.final_text) && isNumber(c.duration_s) && isRecordOrNull(c.usage),
  'run.failed': (c) => isString(c.error),
  'run.cancelled': (c) => isString(c.reason),
}

/**
 * Parse untyped JSON into an event; returns null for foreign shapes. The
 * envelope, the type whitelist, and the per-type payload checks together
 * make the final cast safe: every field the reducer reads is present and
 * well-typed, so a malformed frame can never poison the view.
 */
export function parseEvent(raw: string): AlkaidEvent | null {
  let value: unknown
  try {
    value = JSON.parse(raw)
  } catch {
    return null
  }
  if (!isRecord(value)) return null
  const candidate = value
  if (
    typeof candidate.seq !== 'number' ||
    typeof candidate.run_id !== 'string' ||
    typeof candidate.thread_id !== 'string' ||
    typeof candidate.ts !== 'number' ||
    typeof candidate.type !== 'string' ||
    !KNOWN_EVENT_TYPES.has(candidate.type)
  ) {
    return null
  }
  if (!PAYLOAD_CHECKS[candidate.type as EventType](candidate)) return null
  return candidate as unknown as AlkaidEvent
}
