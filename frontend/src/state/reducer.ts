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
  Todo,
} from '../types/events'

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

export type TranscriptItem =
  | UserItem
  | AssistantItem
  | ToolItem
  | ApprovalItem
  | FileChangeItem
  | SystemItem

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
  }
}

export function isRunActive(status: RunStatus): boolean {
  return status === 'running' || status === 'awaiting_approval'
}

export function activeRun(state: ThreadViewState): RunView | null {
  return state.runs.find((r) => isRunActive(r.status)) ?? null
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
  let replayed = initialState(state.threadId)
  for (const event of merged) {
    replayed = applyEvent(replayed, event)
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
): ThreadViewState {
  const transcript = state.transcript.map((item) => {
    if (item.kind === 'approval' && item.runId === runId && item.end === null) {
      return { ...item, submitted: decisions, end: 'answered' as const }
    }
    return item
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
    if (tc !== undefined && samePath(tc.args['path'], path)) {
      return item.toolCallId
    }
  }
  return null
}
