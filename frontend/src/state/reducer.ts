/**
 * Pure event-to-view-model reducer: the single place that turns the append-only
 * run-event log into what the UI renders.
 *
 * The raw event log is kept in state alongside the derived view. Live SSE
 * events append via applyEvent (fast path, `seq` must beat maxSeq); backfilled
 * gap events merge via backfillEvents, which re-derives the whole view from
 * the merged log — a full replay is cheap, pure, and idempotent, which is what
 * makes refresh-restore, gap backfill, and SSE replay safe to interleave.
 *
 * Protocol facts this reducer leans on:
 * - `message.delta` payloads are incremental; `delta_text`/`thinking_text`
 *   accumulate into the current assistant message, grouped by `message_id`.
 * - While a run waits for approval, `approval.required` is the last event of
 *   the thread; any event with a higher `seq` proves the ask was answered —
 *   except run terminals, which end the run without answering anything.
 * - A denied call never gets `tool.started`/`tool.output`; the run just
 *   continues with more deltas. So per-call outcomes are inferred lazily from
 *   the tool-call table, not from any receipt event.
 * - Some terminal statuses never emit a terminal event (`refused`, and any run
 *   orphaned by a server restart). Those are closed from the outside via
 *   forceRunTerminal using a polled run row.
 */

import type {
  AlkaidEvent,
  ApprovalCall,
  RunStatus,
  TaskStatus,
  Todo,
} from '../types/events'
import type { SnapshotRecord } from '../types/api'
import type { PendingQueueItem } from '../types/queue'

export type ToolCallStatus = 'proposed' | 'running' | 'success' | 'error'

export interface DiffInfo {
  path: string
  action: string
  diff: string | null
  truncated: boolean
}

export interface ToolCallView {
  toolCallId: string
  name: string
  args: Record<string, unknown>
  status: ToolCallStatus
  input: Record<string, unknown> | null
  output: string | null
  diff: DiffInfo | null
}

export interface UserItem {
  kind: 'user'
  key: string
  runId: string
  text: string
  /**
   * Set when this bubble is a mid-run steer rather than the run's task:
   * the badge reads "干预" until the run's own delivery event (or the
   * dispatch of the row that flipped back into a queued task) flips it.
   */
  steer?: { itemId: string; delivered: boolean }
}

export interface AssistantItem {
  kind: 'assistant'
  key: string
  messageId: string | null
  text: string
  thinking: string
  usage: Record<string, unknown> | null
  /** False once a later message or a terminal event closed this message. */
  open: boolean
}

/** How an approval ask stopped waiting. */
export type ApprovalEnd = 'answered' | 'run-ended'

export interface ApprovalItem {
  kind: 'approval'
  key: string
  runId: string
  interruptId: string
  /** Seq of the `approval.required` event; decided iff any event has a higher seq. */
  seq: number
  calls: ApprovalCall[]
  /** Set locally right after the client POSTed these decisions. */
  submitted: { tool_call_id: string; decision: 'allow' | 'deny'; remember?: boolean }[] | null
  end: ApprovalEnd | null
}

export interface ToolItem {
  kind: 'tool'
  key: string
  toolCallId: string
  runId: string
}

export interface FileChangeItem {
  kind: 'file-change'
  key: string
  change: DiffInfo
}

export interface SystemItem {
  kind: 'system'
  key: string
  tone: 'error' | 'info'
  text: string
}

/** How a background task's wait ended, stamped by its terminal event. */
export type TaskEnd = 'exited' | 'stopped'

export interface TaskItem {
  kind: 'task'
  key: string
  runId: string
  taskId: string
  /** Null while the task runs; set by `task.exited` / `task.stopped`. */
  end: TaskEnd | null
}

/** How a research subagent's run stands: running, or how it ended. */
export type SubagentStatus = 'running' | 'completed' | 'budget_stopped' | 'timeout' | 'error' | string

export interface SubagentItem {
  kind: 'subagent'
  key: string
  runId: string
  subagentId: string
}

export type TranscriptItem =
  | UserItem
  | AssistantItem
  | ToolItem
  | ApprovalItem
  | FileChangeItem
  | SystemItem
  | TaskItem
  | SubagentItem
  | ModelSwitchItem

/** One model-chain fallback advance, shown as a quiet switch card. */
export interface ModelSwitchItem {
  kind: 'model-switch'
  key: string
  runId: string
  from: string
  to: string
  reason: string
}

export interface RunView {
  runId: string
  task: string
  model: string | null
  permissionMode: string
  status: RunStatus
  startedAt: number | null
  endedAt: number | null
  durationS: number | null
  error: string | null
  /** The pre-run snapshot id this run can be rolled back to, or null. */
  snapshotId: string | null
  /** 'ok' snapshots are safe to roll the whole run back; 'truncated' are not. */
  snapshotStatus: string | null
}

export interface TaskView {
  taskId: string
  name: string | null
  command: string
  pid: number
  status: TaskStatus
  exitCode: number | null
  startedAt: number
  endedAt: number | null
  durationS: number | null
}

/** One pending row of the thread's backend queue (the chip panel's data). */
export interface QueueItemView {
  itemId: string
  kind: string
  task: string
  createdAt: number
  /**
   * True while the server stopped auto-dispatching this row over
   * repeated budget refusals - the chip explains why the task waits.
   * Rows rebuilt from queue events default to false; the next queue
   * listing corrects them.
   */
  blocked: boolean
}

/**
 * One research subagent's card state, keyed by its self-generated id (a
 * tool coroutine cannot see the tool_call_id that spawned it, so the
 * progress events and the task call's conclusion envelope are correlated
 * through `subagent_id`). Progress events keep the trail current; the
 * completed event stamps the terminal facts; the conclusion text itself
 * is backfilled from the task call's `tool.output`.
 */
export interface SubagentView {
  subagentId: string
  goal: string
  status: SubagentStatus
  round: number
  maxRounds: number
  /** Tools the latest finished round used (the progress event's detail). */
  detail: string
  /** Null until the completed event stamps it. */
  roundsUsed: number | null
  durationS: number | null
  usage: Record<string, unknown> | null
  /** Backfilled from the task call's conclusion envelope; null before it. */
  conclusion: string | null
  conclusionTruncated: boolean
  filesConsulted: string[] | null
  filesConsultedTruncated: boolean
}

export interface ThreadViewState {
  threadId: string
  /** Highest applied seq; also the reconnect cursor. */
  maxSeq: number
  eventCount: number
  /** The raw, deduplicated, seq-ordered event log this view was built from. */
  events: AlkaidEvent[]
  transcript: TranscriptItem[]
  toolCalls: Record<string, ToolCallView>
  runs: RunView[]
  todos: Todo[]
  /** Background terminal tasks keyed by task id; they outlive their run. */
  tasks: Record<string, TaskView>
  /**
   * The thread's snapshots from the REST listing. Outside the event log on
   * purpose: pre-restore snapshots (and snapshots of runs whose events were
   * lost) never emit events, so this index is their only source.
   */
  snapshots: SnapshotRecord[]
  /**
   * The backend queue's pending rows as the queue.* events rebuilt them.
   * The REST pull on thread load replaces the whole list (rows parked
   * before this page opened never emitted an event here); only after_run
   * rows are shown as waiting chips - pending steer rows are the bubbles.
   */
  queue: QueueItemView[]
  /** Research subagent cards keyed by their self-generated id. */
  subagents: Record<string, SubagentView>
}

export function initialState(threadId: string): ThreadViewState {
  return {
    threadId,
    maxSeq: 0,
    eventCount: 0,
    events: [],
    transcript: [],
    toolCalls: {},
    runs: [],
    todos: [],
    tasks: {},
    snapshots: [],
    queue: [],
    subagents: {},
  }
}

/** Map the REST queue listing onto the event-derived view's shape. */
export function queueViewFromRows(rows: PendingQueueItem[]): QueueItemView[] {
  return rows.map((row) => ({
    itemId: row.item_id,
    kind: row.kind,
    task: row.task,
    createdAt: row.created_at,
    blocked: row.blocked === true,
  }))
}

export function isRunActive(status: RunStatus): boolean {
  return status === 'running' || status === 'awaiting_approval'
}

export function activeRun(state: ThreadViewState): RunView | null {
  return state.runs.find((r) => isRunActive(r.status)) ?? null
}

/**
 * Whether the thread waits on its queue with no run to watch: pending
 * after_run rows and no active run. This is the state in which nothing
 * else observes the thread (no live stream, no watchdog target), so the
 * controller must poll the queue itself - each poll also kicks the
 * server's dispatch, and the events tail it pulls surfaces a dispatched
 * run the moment one starts. Pending steer rows do not count: they
 * target a live run, and if that run died the rows flip into after_run.
 */
export function queueWatchActive(state: ThreadViewState): boolean {
  return activeRun(state) === null && state.queue.some((row) => row.kind === 'after_run')
}

/** The approval ask still waiting for an answer, if any. */
export function pendingApproval(state: ThreadViewState): ApprovalItem | null {
  const item = [...state.transcript].reverse().find((i) => i.kind === 'approval')
  if (item === undefined || item.kind !== 'approval') return null
  return item.end === null ? item : null
}

export function applyEvents(state: ThreadViewState, events: AlkaidEvent[]): ThreadViewState {
  let next = state
  for (const event of events) {
    next = applyEvent(next, event)
  }
  return next
}

export function applyEvent(state: ThreadViewState, event: AlkaidEvent): ThreadViewState {
  if (event.seq <= state.maxSeq) return state

  const transcript = [...state.transcript]
  const toolCalls = { ...state.toolCalls }
  const next: ThreadViewState = {
    ...state,
    maxSeq: event.seq,
    eventCount: state.eventCount + 1,
    events: [...state.events, event],
    transcript,
    toolCalls,
  }

  markApprovalEnd(transcript, event)

  switch (event.type) {
    case 'run.started': {
      if (!next.runs.some((r) => r.runId === event.run_id)) {
        next.runs = [
          ...state.runs,
          {
            runId: event.run_id,
            task: event.task,
            model: event.model,
            permissionMode: event.permission_mode,
            status: 'running',
            startedAt: event.ts,
            endedAt: null,
            durationS: null,
            error: null,
            snapshotId: null,
            snapshotStatus: null,
          },
        ]
      } else {
        next.runs = state.runs.map((r) =>
          r.runId === event.run_id ? { ...r, status: 'running' as const } : r,
        )
      }
      if (!transcript.some((i) => i.kind === 'user' && i.runId === event.run_id)) {
        transcript.push({ kind: 'user', key: `u-${event.seq}`, runId: event.run_id, text: event.task })
      }
      break
    }
    case 'message.delta': {
      setRunStatus(next, event.run_id, 'running')
      appendDelta(transcript, event)
      break
    }
    case 'tool.proposed': {
      toolCalls[event.tool_call_id] = {
        toolCallId: event.tool_call_id,
        name: event.name,
        args: event.args,
        status: 'proposed',
        input: null,
        output: null,
        diff: null,
      }
      transcript.push({ kind: 'tool', key: `t-${event.seq}`, toolCallId: event.tool_call_id, runId: event.run_id })
      break
    }
    case 'approval.required': {
      setRunStatus(next, event.run_id, 'awaiting_approval')
      transcript.push({
        kind: 'approval',
        key: `ap-${event.seq}`,
        runId: event.run_id,
        interruptId: event.interrupt_id,
        seq: event.seq,
        calls: event.calls,
        submitted: null,
        end: null,
      })
      break
    }
    case 'tool.started': {
      setRunStatus(next, event.run_id, 'running')
      patchToolCall(toolCalls, event.tool_call_id, (tc) => ({ ...tc, status: 'running', input: event.input }))
      break
    }
    case 'tool.output': {
      setRunStatus(next, event.run_id, 'running')
      patchToolCall(toolCalls, event.tool_call_id, (tc) => ({
        ...tc,
        status: event.status === 'error' ? 'error' : 'success',
        output: event.content,
      }))
      if (event.name === 'task') {
        backfillSubagentConclusion(next, event)
      }
      break
    }
    case 'file.changed': {
      const change: DiffInfo = {
        path: event.path,
        action: event.action,
        diff: event.diff,
        truncated: event.diff_truncated,
      }
      const target = findToolCallForPath(transcript, toolCalls, event.path, event.run_id)
      if (target !== null) {
        toolCalls[target] = { ...toolCalls[target], diff: change }
      } else {
        transcript.push({ kind: 'file-change', key: `f-${event.seq}`, change })
      }
      break
    }
    case 'todo.updated': {
      next.todos = event.todos
      break
    }
    case 'snapshot.created': {
      // Attaches the run's rollback handle; arrives before any model
      // activity of the run, so the run view always exists here.
      next.runs = state.runs.map((r) =>
        r.runId === event.run_id
          ? { ...r, snapshotId: event.snapshot_id, snapshotStatus: event.status }
          : r,
      )
      break
    }
    case 'task.started': {
      next.tasks = {
        ...state.tasks,
        [event.task_id]: {
          taskId: event.task_id,
          name: event.name,
          command: event.command,
          pid: event.pid,
          status: 'running',
          exitCode: null,
          startedAt: event.ts,
          endedAt: null,
          durationS: null,
        },
      }
      transcript.push({
        kind: 'task',
        key: `tk-${event.seq}`,
        runId: event.run_id,
        taskId: event.task_id,
        end: null,
      })
      break
    }
    case 'task.exited': {
      const base = state.tasks[event.task_id] ?? unknownTask(event.task_id, event.ts)
      next.tasks = {
        ...state.tasks,
        [event.task_id]: {
          ...base,
          status: 'exited',
          exitCode: event.exit_code,
          durationS: event.duration_s,
          endedAt: event.ts,
        },
      }
      stampTaskEnd(transcript, event.task_id, 'exited', event.seq)
      break
    }
    case 'task.stopped': {
      const base = state.tasks[event.task_id] ?? unknownTask(event.task_id, event.ts)
      next.tasks = {
        ...state.tasks,
        [event.task_id]: { ...base, status: 'stopped', endedAt: event.ts },
      }
      stampTaskEnd(transcript, event.task_id, 'stopped', event.seq)
      break
    }
    case 'steer.queued': {
      // A mid-run interjection renders as a user bubble with a badge;
      // its queue row is steer-kind, so it never shows as a waiting chip.
      transcript.push({
        kind: 'user',
        key: `sq-${event.seq}`,
        runId: event.target_run_id,
        text: event.task,
        steer: { itemId: event.item_id, delivered: false },
      })
      break
    }
    case 'steer.delivered': {
      stampSteerDelivered(transcript, event.item_id)
      break
    }
    case 'queue.enqueued': {
      if (!next.queue.some((row) => row.itemId === event.item_id)) {
        next.queue = [
          ...next.queue,
          {
            itemId: event.item_id,
            kind: event.kind,
            task: event.task,
            createdAt: event.ts,
            blocked: false,
          },
        ]
      }
      break
    }
    case 'queue.dispatched': {
      next.queue = next.queue.filter((row) => row.itemId !== event.item_id)
      // A dispatched row may be a steer that flipped back into a queued
      // task after its run ended: the bubble's badge settles here too.
      stampSteerDelivered(transcript, event.item_id)
      break
    }
    case 'queue.canceled': {
      next.queue = next.queue.filter((row) => row.itemId !== event.item_id)
      break
    }
    case 'model.switched': {
      // A run-scoped fact of the model layer: the chain advanced before
      // the backup's first token, so the card sits exactly where the
      // primary stopped answering. Model activity, so it also proves a
      // pending approval was answered (markApprovalEnd does not skip it).
      transcript.push({
        kind: 'model-switch',
        key: `ms-${event.seq}`,
        runId: event.run_id,
        from: event.from_profile,
        to: event.to_profile,
        reason: event.reason,
      })
      break
    }
    case 'subagent.progress': {
      // The card follows the task tool call that dispatched it; progress
      // events arrive while that call runs, so the transcript item lands
      // right after it in the run's activity sequence.
      const base = state.subagents[event.subagent_id]
      next.subagents = {
        ...state.subagents,
        [event.subagent_id]: {
          subagentId: event.subagent_id,
          goal: event.goal !== '' ? event.goal : base?.goal ?? '',
          status: base?.status ?? 'running',
          round: event.round,
          maxRounds: event.max_rounds,
          detail: event.detail,
          roundsUsed: base?.roundsUsed ?? null,
          durationS: base?.durationS ?? null,
          usage: base?.usage ?? null,
          conclusion: base?.conclusion ?? null,
          conclusionTruncated: base?.conclusionTruncated ?? false,
          filesConsulted: base?.filesConsulted ?? null,
          filesConsultedTruncated: base?.filesConsultedTruncated ?? false,
        },
      }
      pushSubagentItem(transcript, event.run_id, event.subagent_id, event.seq)
      break
    }
    case 'subagent.completed': {
      // Terminal stamp, never regressing an already-terminal card (the
      // same idempotence the task cards keep under replay).
      const base = state.subagents[event.subagent_id]
      const reported = event.status !== '' ? event.status : base?.status ?? 'error'
      next.subagents = {
        ...state.subagents,
        [event.subagent_id]: {
          subagentId: event.subagent_id,
          goal: event.goal !== '' ? event.goal : base?.goal ?? '',
          status: base !== undefined && base.status !== 'running' ? base.status : reported,
          round: base?.round ?? 0,
          maxRounds: base?.maxRounds ?? 0,
          detail: base?.detail ?? '',
          roundsUsed: event.rounds_used,
          durationS: event.duration_s,
          usage: event.usage,
          conclusion: base?.conclusion ?? null,
          conclusionTruncated: base?.conclusionTruncated ?? false,
          filesConsulted: base?.filesConsulted ?? null,
          filesConsultedTruncated: base?.filesConsultedTruncated ?? false,
        },
      }
      pushSubagentItem(transcript, event.run_id, event.subagent_id, event.seq)
      break
    }
    case 'run.completed': {
      setRunStatus(next, event.run_id, 'completed')
      finishRun(next.runs, event.run_id, { endedAt: event.ts, durationS: event.duration_s })
      closeOpenAssistants(transcript)
      // final_text is the full text of the last assistant message; reconcile
      // it into that item even when tool/file events sit between it and here.
      for (let i = transcript.length - 1; i >= 0; i--) {
        const item = transcript[i]
        if (item.kind !== 'assistant') continue
        transcript[i] = {
          ...item,
          open: false,
          usage: event.usage,
          text: event.final_text !== '' ? event.final_text : item.text,
        }
        break
      }
      break
    }
    case 'run.failed': {
      closeOpenAssistants(transcript)
      setRunStatus(next, event.run_id, 'failed')
      finishRun(next.runs, event.run_id, { endedAt: event.ts })
      setRunError(next.runs, event.run_id, event.error)
      transcript.push({ kind: 'system', key: `s-${event.seq}`, tone: 'error', text: `任务失败：${event.error}` })
      break
    }
    case 'run.cancelled': {
      closeOpenAssistants(transcript)
      setRunStatus(next, event.run_id, 'cancelled')
      finishRun(next.runs, event.run_id, { endedAt: event.ts })
      transcript.push({ kind: 'system', key: `s-${event.seq}`, tone: 'info', text: '任务已取消' })
      break
    }
  }

  return next
}

/**
 * Merge a backfill batch (typically fetched after an SSE seq jump) into the
 * log and re-derive the whole view. Unknown seqs are inserted in order;
 * already-known seqs are dropped, so the call is idempotent.
 */
export function backfillEvents(state: ThreadViewState, batch: AlkaidEvent[]): ThreadViewState {
  if (batch.length === 0) return state
  const known = new Set(state.events.map((e) => e.seq))
  const fresh = batch.filter((e) => !known.has(e.seq))
  if (fresh.length === 0) return state
  const merged = [...state.events, ...fresh].sort((a, b) => a.seq - b.seq)
  // REST-only collections and local overlays are not present in the event
  // log. Preserve them across replay instead of resetting to a bare state.
  const optimisticUsers = state.transcript.filter(
    (item): item is UserItem => item.kind === 'user' && item.key.startsWith('u-opt-'),
  )
  const submitted = state.transcript.filter(
    (item): item is ApprovalItem => item.kind === 'approval' && item.submitted !== null,
  )
  const forced = state.transcript.filter(
    (item): item is SystemItem => item.kind === 'system' && item.key.startsWith('s-force-'),
  )
  let replayed: ThreadViewState = {
    ...initialState(state.threadId),
    snapshots: state.snapshots,
    queue: state.queue,
  }
  for (const event of merged) {
    replayed = applyEvent(replayed, event)
  }
  for (const user of optimisticUsers) {
    if (!replayed.transcript.some((item) => item.kind === 'user' && item.runId === user.runId)) {
      replayed = { ...replayed, transcript: [...replayed.transcript, user] }
    }
  }
  for (const approval of submitted) {
    if (approval.submitted === null) continue
    const current = replayed.transcript.find(
      (item): item is ApprovalItem => item.kind === 'approval' && item.key === approval.key,
    )
    if (current?.end === null) {
      replayed = markSubmitted(replayed, approval.runId, approval.submitted, approval.key)
    }
    // A later event may already have ended this ask during replay. Restore
    // only this card's local receipt; never stamp a newer pending ask of the
    // same run with an older submission.
    replayed = {
      ...replayed,
      transcript: replayed.transcript.map((item) =>
        item.kind === 'approval' && item.key === approval.key
          ? { ...item, submitted: approval.submitted }
          : item,
      ),
    }
  }
  for (const note of forced) {
    const runId = note.key.slice('s-force-'.length)
    const previous = state.runs.find((run) => run.runId === runId)
    if (previous !== undefined) {
      replayed = forceRunTerminal(replayed, runId, previous.status, note.text)
    }
  }
  return replayed
}

/**
 * Close a run from the outside because its terminal event will never arrive
 * (polled row says terminal, run orphaned by a server restart, `refused`).
 * Unanswered approval asks are ended as run-ended, and a system note explains
 * what happened so the composer unlocks.
 */
export function forceRunTerminal(
  state: ThreadViewState,
  runId: string,
  status: RunStatus,
  note: string,
): ThreadViewState {
  const idx = state.runs.findIndex((r) => r.runId === runId)
  if (idx === -1) return state
  const current = state.runs[idx]
  if (!isRunActive(current.status)) return state

  const runs = [...state.runs]
  runs[idx] = {
    ...current,
    status,
    endedAt: current.endedAt ?? null,
    error: status === 'failed' ? note : current.error,
  }
  const transcript = state.transcript.map((item) => {
    if (item.kind === 'approval' && item.runId === runId && item.end === null) {
      return { ...item, end: 'run-ended' as const }
    }
    if (item.kind === 'assistant' && item.open) {
      return { ...item, open: false }
    }
    return item
  })
  const noteItem: SystemItem = {
    kind: 'system',
    key: `s-force-${runId}`,
    tone: status === 'failed' ? 'error' : 'info',
    text: note,
  }
  return { ...state, runs, transcript: [...transcript, noteItem] }
}

/** Fold the optimistic local decisions into the stored approval item. */
export function markSubmitted(
  state: ThreadViewState,
  runId: string,
  decisions: { tool_call_id: string; decision: 'allow' | 'deny'; remember?: boolean }[],
  key?: string,
): ThreadViewState {
  const transcript = state.transcript.map((item) => {
    if (item.kind !== 'approval' || item.end !== null) return item
    // A live submit answers the run's whole pending ask set (one POST per
    // run); a backfill restore passes the card key so an older receipt never
    // lands on a newer pending ask of the same run.
    const matches = key === undefined ? item.runId === runId : item.key === key
    return matches ? { ...item, submitted: decisions, end: 'answered' as const } : item
  })
  const runs = state.runs.map((r) =>
    r.runId === runId && r.status === 'awaiting_approval' ? { ...r, status: 'running' as const } : r,
  )
  return { ...state, transcript, runs }
}

/** Overlay a polled run row; `refused` is the status that never has events. */
export function applyRunRow(state: ThreadViewState, row: { run_id: string; status: string }): ThreadViewState {
  if (row.status === 'refused') {
    if (state.runs.some((r) => r.runId === row.run_id && r.status !== 'refused')) {
      return forceRunTerminal(state, row.run_id, 'refused', '运行被拒绝（workspace 不匹配）。')
    }
  }
  return state
}

function markApprovalEnd(transcript: TranscriptItem[], event: AlkaidEvent): void {
  // Background-task events fire outside any run's turn (a task exiting
  // while a later run waits for approval, say), so a higher seq on one of
  // them proves nothing about whether the ask was answered. Run-boundary
  // snapshots likewise precede any ask of their own run, and queue/steer
  // facts ride the thread timeline without touching any run's turn.
  // Subagent progress is a nested agent's fact, not this run's own model
  // activity, so it is withheld as approval evidence the same way.
  if (
    event.type === 'task.started' ||
    event.type === 'task.exited' ||
    event.type === 'task.stopped' ||
    event.type === 'snapshot.created' ||
    event.type === 'steer.queued' ||
    event.type === 'steer.delivered' ||
    event.type === 'queue.enqueued' ||
    event.type === 'queue.dispatched' ||
    event.type === 'queue.canceled' ||
    event.type === 'subagent.progress' ||
    event.type === 'subagent.completed'
  ) {
    return
  }
  for (let i = transcript.length - 1; i >= 0; i--) {
    const item = transcript[i]
    if (item.kind !== 'approval') continue
    if (item.end !== null) break
    if (event.seq > item.seq) {
      const end: ApprovalEnd =
        event.type === 'run.cancelled' || event.type === 'run.failed' ? 'run-ended' : 'answered'
      transcript[i] = { ...item, end }
    }
    break
  }
}

/** Flip the newest steer bubble of one queue item to delivered. */
function stampSteerDelivered(transcript: TranscriptItem[], itemId: string): void {
  for (let i = transcript.length - 1; i >= 0; i--) {
    const item = transcript[i]
    if (item.kind !== 'user' || item.steer === undefined) continue
    if (item.steer.itemId !== itemId) continue
    if (!item.steer.delivered) {
      transcript[i] = { ...item, steer: { ...item.steer, delivered: true } }
    }
    return
  }
}

/** Placeholder view for a terminal event whose start event was never seen. */
function unknownTask(taskId: string, ts: number): TaskView {
  return {
    taskId,
    name: null,
    command: '',
    pid: 0,
    status: 'running',
    exitCode: null,
    startedAt: ts,
    endedAt: null,
    durationS: null,
  }
}

/** Stamp the wait-end of the newest open task item, or surface a terminal-only one. */
function stampTaskEnd(
  transcript: TranscriptItem[],
  taskId: string,
  end: TaskEnd,
  seq: number,
): void {
  for (let i = transcript.length - 1; i >= 0; i--) {
    const item = transcript[i]
    if (item.kind !== 'task' || item.taskId !== taskId) continue
    if (item.end === null) transcript[i] = { ...item, end }
    return
  }
  transcript.push({ kind: 'task', key: `tk-${seq}`, runId: '', taskId, end })
}

/**
 * One card per subagent: the first event that mentions an id creates its
 * transcript item (behind the task tool call that dispatched it), later
 * ones only find it. A lone completed or conclusion event still builds
 * the card, so a partial replay shows what it can prove.
 */
function pushSubagentItem(
  transcript: TranscriptItem[],
  runId: string,
  subagentId: string,
  seq: number,
): void {
  if (transcript.some((i) => i.kind === 'subagent' && i.subagentId === subagentId)) return
  transcript.push({ kind: 'subagent', key: `sa-${seq}`, runId, subagentId })
}

/**
 * Fold a successful task call's conclusion envelope back into its
 * subagent card. The conclusion text rides the tool output (the custom
 * completion event stays small), and the envelope's `subagent_id` is the
 * join key - a tool coroutine cannot report the tool_call_id that spawned
 * it. Error envelopes and foreign payloads fail the shape checks quietly;
 * a card whose events were never seen is still created from the envelope.
 */
function backfillSubagentConclusion(
  next: ThreadViewState,
  event: Extract<AlkaidEvent, { type: 'tool.output' }>,
): void {
  let payload: unknown
  try {
    payload = JSON.parse(event.content)
  } catch {
    return
  }
  if (typeof payload !== 'object' || payload === null) return
  const record = payload as Record<string, unknown>
  if (record['error'] !== undefined) return
  const subagentId = record['subagent_id']
  if (typeof subagentId !== 'string' || subagentId === '') return
  const base = next.subagents[subagentId]
  const reported = record['status']
  const status: SubagentStatus =
    base !== undefined && base.status !== 'running'
      ? base.status
      : typeof reported === 'string' && reported !== ''
        ? reported
        : 'completed'
  const files = Array.isArray(record['files_consulted'])
    ? record['files_consulted'].filter((path): path is string => typeof path === 'string')
    : base?.filesConsulted ?? null
  next.subagents = {
    ...next.subagents,
    [subagentId]: {
      subagentId,
      goal: base?.goal ?? '',
      status,
      round: base?.round ?? 0,
      maxRounds: base?.maxRounds ?? 0,
      detail: base?.detail ?? '',
      roundsUsed: typeof record['rounds_used'] === 'number' ? record['rounds_used'] : base?.roundsUsed ?? null,
      durationS: typeof record['duration_s'] === 'number' ? record['duration_s'] : base?.durationS ?? null,
      usage: base?.usage ?? null,
      conclusion: typeof record['conclusion'] === 'string' ? record['conclusion'] : base?.conclusion ?? null,
      conclusionTruncated: record['conclusion_truncated'] === true || (base?.conclusionTruncated ?? false),
      filesConsulted: files,
      filesConsultedTruncated: record['files_consulted_truncated'] === true || (base?.filesConsultedTruncated ?? false),
    },
  }
  pushSubagentItem(next.transcript, event.run_id, subagentId, event.seq)
}

function appendDelta(transcript: TranscriptItem[], event: Extract<AlkaidEvent, { type: 'message.delta' }>): void {
  const last = transcript[transcript.length - 1]
  if (last !== undefined && last.kind === 'assistant' && last.open && last.messageId === event.message_id) {
    transcript[transcript.length - 1] = {
      ...last,
      text: last.text + event.delta_text,
      thinking: last.thinking + event.thinking_text,
    }
    return
  }
  // A chunk that carries only tool-call fragments (no text, no thinking)
  // must not spawn an empty assistant bubble.
  if (event.delta_text === '' && event.thinking_text === '') return
  // Any earlier bubble left open before tool/approval cards must close too,
  // otherwise it would stay plain-text streaming forever.
  closeOpenAssistants(transcript)
  transcript.push({
    kind: 'assistant',
    key: `a-${event.seq}`,
    messageId: event.message_id,
    text: event.delta_text,
    thinking: event.thinking_text,
    usage: null,
    open: true,
  })
}

function closeOpenAssistants(transcript: TranscriptItem[]): void {
  for (let i = 0; i < transcript.length; i++) {
    const item = transcript[i]
    if (item !== undefined && item.kind === 'assistant' && item.open) {
      transcript[i] = { ...item, open: false }
    }
  }
}

function setRunStatus(state: ThreadViewState, runId: string, status: RunStatus): void {
  state.runs = state.runs.map((r) => (r.runId === runId && r.status !== status ? { ...r, status } : r))
}

function finishRun(
  runs: RunView[],
  runId: string,
  extra: Partial<Pick<RunView, 'endedAt' | 'durationS'>>,
): void {
  for (let i = 0; i < runs.length; i++) {
    if (runs[i].runId === runId) {
      runs[i] = { ...runs[i], ...extra }
    }
  }
}

function setRunError(runs: RunView[], runId: string, error: string): void {
  for (let i = 0; i < runs.length; i++) {
    if (runs[i].runId === runId) {
      runs[i] = { ...runs[i], error }
    }
  }
}

function patchToolCall(
  toolCalls: Record<string, ToolCallView>,
  toolCallId: string,
  patch: (tc: ToolCallView) => ToolCallView,
): void {
  if (toolCalls[toolCallId] === undefined) {
    toolCalls[toolCallId] = {
      toolCallId,
      name: '',
      args: {},
      status: 'proposed',
      input: null,
      output: null,
      diff: null,
    }
  }
  toolCalls[toolCallId] = patch(toolCalls[toolCallId])
}

/** Compare tool args paths and event paths after light normalization. */
function samePath(a: unknown, b: string): boolean {
  if (typeof a !== 'string') return false
  const norm = (p: string): string => p.replace(/\\/g, '/').replace(/^\.\//, '')
  return norm(a) === norm(b)
}

function findToolCallForPath(
  transcript: TranscriptItem[],
  toolCalls: Record<string, ToolCallView>,
  path: string,
  runId: string,
): string | null {
  for (let i = transcript.length - 1; i >= 0; i--) {
    const item = transcript[i]
    if (item.kind !== 'tool' || item.runId !== runId) continue
    const tc = toolCalls[item.toolCallId]
    if (tc === undefined) continue
    // Edit tools name their target `path`; the language-server rename
    // names the queried file `file` while its events cover every file
    // the server rewrote, so both keys are tried against the event path.
    if (samePath(tc.args['path'], path) || samePath(tc.args['file'], path)) {
      return item.toolCallId
    }
  }
  return null
}
