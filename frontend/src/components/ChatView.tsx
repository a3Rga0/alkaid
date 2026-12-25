import type React from 'react'
import { useEffect, useMemo, useRef, useState } from 'react'
import Markdown from 'react-markdown'
import { isRunActive } from '../state/reducer'
import type {
  AssistantItem,
  RunView,
  TaskItem,
  TaskView,
  ThreadViewState,
  ToolItem,
  TranscriptItem,
} from '../state/reducer'
import { getTranscriptContext } from '../lib/transcriptContext'
import { AssistantMessage } from './AssistantMessage'
import { ToolCallItem } from './ToolCallItem'
import { ApprovalCard } from './ApprovalCard'
import { SubagentCard } from './SubagentCard'
import { DiffView } from './DiffView'
import { ThreadBudget } from './ThreadBudget'
import { ChevronIcon, SparkIcon, TerminalIcon, UndoIcon } from './icons'
import type { ApprovalDecision, Budget, SnapshotRecord, ThreadBudgetResponse } from '../types/api'

function isCommand(tool: ToolItem, state: ThreadViewState): boolean {
  const name = state.toolCalls[tool.toolCallId]?.name.toLowerCase() ?? ''
  return name.includes('command') || name.includes('bash') || name.includes('shell')
}

/** The backend's stable switch reasons, in the language of the UI. */
function switchReasonLabel(reason: string): string {
  switch (reason) {
    case 'rate_limited':
      return '限流'
    case 'quota_exhausted':
      return '额度不足'
    case 'connection':
      return '连接异常'
    case 'server_error':
      return '服务端错误'
    default:
      return reason
  }
}

function groupLabel(tools: ToolItem[], state: ThreadViewState): string {
  const commands = tools.filter((tool) => isCommand(tool, state)).length
  const allEdits = commands === 0 && tools.every((tool) => state.toolCalls[tool.toolCallId]?.diff != null)
  if (allEdits) return `已编辑 ${tools.length} 个文件`
  const parts: string[] = []
  const ordinaryTools = tools.length - commands
  if (ordinaryTools > 0) parts.push(`使用了 ${ordinaryTools} 个工具`)
  if (commands > 0) parts.push(`运行 ${commands} 个命令`)
  return parts.join('，')
}

function workDuration(run: RunView | null): string {
  if (run === null) return '执行过程'
  if (isRunActive(run.status)) return '正在工作'
  if (run.durationS === null) return '执行已完成'
  const seconds = Math.max(0, Math.round(run.durationS))
  const minutes = Math.floor(seconds / 60)
  const rest = seconds % 60
  return minutes > 0 ? `工作了 ${minutes} 分钟 ${rest} 秒` : `工作了 ${rest} 秒`
}

/** Approvals, task cards, subagent cards, and reasoning-only chunks belong
 *  to the tool group. */
function canContinueToolGroup(item: TranscriptItem | undefined): boolean {
  if (item === undefined) return false
  return item.kind === 'tool' || item.kind === 'approval' || item.kind === 'file-change' ||
    item.kind === 'task' || item.kind === 'subagent' ||
    (item.kind === 'assistant' && item.text === '' && item.thinking !== '')
}

/** One background terminal task as a transcript row (a ToolCallItem shape). */
function TaskActivityRow({ task, item }: { task: TaskView | undefined; item: TaskItem }): React.JSX.Element {
  // `||`, not `??`: an unnamed task can carry an empty command string, and
  // the nullish chain would then show '' instead of falling back to the id.
  const label = task?.name || task?.command || item.taskId
  const status = item.end ?? task?.status ?? 'running'
  const state = item.end === 'exited'
    ? `已退出（代码 ${task?.exitCode ?? '?'}）`
    : item.end === 'stopped'
      ? '已停止'
      : status === 'orphaned'
        ? '已失联（服务重启前的进程）'
        : '运行中'
  return (
    <details className={`tool-call task-activity ${status}`}>
      <summary>
        <span className="tool-glyph"><TerminalIcon size={15} /></span>
        <span className="tool-name">后台任务</span>
        <span className="tool-divider" aria-hidden="true" />
        <span className="tool-summary" title={task?.command ?? ''}>{label}</span>
        <span className={`tool-status-dot ${status === 'running' ? 'running' : item.end === 'stopped' ? 'stopped' : 'done'}`} />
        <ChevronIcon size={12} className="tool-chevron" />
      </summary>
      <div className="tool-body">
        <div className="tool-section">
          <div className="tool-section-title">后台任务</div>
          <pre>
            {JSON.stringify(
              {
                task_id: item.taskId,
                name: task?.name ?? null,
                command: task?.command ?? '',
                pid: task?.pid ?? null,
                status,
                exit_code: task?.exitCode ?? null,
                duration_s: task?.durationS ?? null,
                state,
              },
              null,
              2,
            )}
          </pre>
        </div>
      </div>
    </details>
  )
}

function RunProcess({ run, children }: { run: RunView | null; children: React.ReactNode }): React.JSX.Element {
  const active = run !== null && isRunActive(run.status)
  const [open, setOpen] = useState(active)
  const wasActive = useRef(active)
  const detailsRef = useRef<HTMLDetailsElement>(null)

  useEffect(() => {
    if (active !== wasActive.current) {
      setOpen(active)
      wasActive.current = active
    }
  }, [active])

  useEffect(() => {
    if (detailsRef.current !== null) detailsRef.current.open = open
  }, [open])

  return (
    <details
      ref={(node) => {
        detailsRef.current = node
        if (node !== null) node.open = open
      }}
      className="run-details"
      open={open}
    >
      <summary
        className="response-meta"
        onClick={(event) => {
          event.preventDefault()
          setOpen((current) => !current)
        }}
      >
        <span className="response-avatar"><SparkIcon size={14} /></span>
        <span>{workDuration(run)}</span>
        <ChevronIcon size={11} className="run-chevron" />
      </summary>
      {children}
    </details>
  )
}

/**
 * The pre-restore snapshots of this thread, newest first: rolling back is
 * itself reversible by restoring one of these. They belong to no run
 * (run_id is null) and emit no events, so the REST index is their only
 * source; a truncated one cannot serve a full rollback and stays disabled.
 */
function RestorePoints({
  rows,
  busy,
  onRestore,
}: {
  rows: SnapshotRecord[]
  busy: boolean
  onRestore?: (snapshotId: string, paths?: string[]) => void
}): React.JSX.Element | null {
  const [confirming, setConfirming] = useState<string | null>(null)
  if (rows.length === 0) return null
  return (
    <details className="restore-points">
      <summary>
        <span>恢复点（历次回滚前的自动快照）</span>
        <ChevronIcon size={11} className="restore-chevron" />
      </summary>
      <div className="restore-point-list">
        {rows.map((row) => {
          const when = new Date(row.created_at * 1000).toLocaleString()
          const disabled = busy || onRestore === undefined || !row.restorable
          const title = row.restorable
            ? `回滚到 ${when} 回滚前的状态（回滚前会再自动保存快照，可撤销）`
            : '该快照不完整（超出大小预算），无法整树回滚'
          return (
            <div className="restore-point" key={row.snapshot_id}>
              <span className="restore-point-label" title={row.snapshot_id}>
                {when} · {row.file_count} 个文件
              </span>
              {confirming === row.snapshot_id ? (
                <span className="change-rollback-confirm">
                  <span>确认回滚到该恢复点？</span>
                  <button
                    className="change-rollback is-danger"
                    disabled={busy}
                    onClick={() => {
                      setConfirming(null)
                      onRestore?.(row.snapshot_id)
                    }}
                  >
                    确认回滚
                  </button>
                  <button className="change-rollback" onClick={() => setConfirming(null)}>
                    取消
                  </button>
                </span>
              ) : (
                <button
                  className="change-rollback"
                  disabled={disabled}
                  title={title}
                  onClick={() => setConfirming(row.snapshot_id)}
                >
                  <UndoIcon size={13} />
                  <span>回滚到此</span>
                </button>
              )}
            </div>
          )
        })}
      </div>
    </details>
  )
}

/** Each run has a collapsible process; its final response remains visible. */
export function ChatView(props: {
  state: ThreadViewState
  onSubmitApproval: (decisions: ApprovalDecision[]) => void
  onRestoreSnapshot?: (snapshotId: string, paths?: string[]) => void
  restoreBusy?: boolean
  /** The thread's budget view and editor entry (omitted = no panel). */
  budget?: ThreadBudgetResponse | null
  budgetBusy?: boolean
  onSaveBudget?: (budget: Budget) => Promise<void>
  onClearBudget?: () => Promise<void>
}): React.JSX.Element {
  const {
    state,
    onSubmitApproval,
    onRestoreSnapshot,
    restoreBusy = false,
    budget = null,
    budgetBusy = false,
    onSaveBudget,
    onClearBudget,
  } = props
  const scrollRef = useRef<HTMLDivElement>(null)
  const stick = useRef(true)
  // 只依赖 getTranscriptContext 实际读取的四个切片：无关的 store 更新
  // （banner、连接状态、队列 REST 拉取等）不重建索引，下游 memo 才能生效。
  const context = useMemo(
    () => getTranscriptContext(state),
    [state.transcript, state.events, state.snapshots, state.runs],
  )
  const textOnlyMessages = new Set<string>()

  useEffect(() => {
    const el = scrollRef.current
    if (el !== null && stick.current) el.scrollTop = el.scrollHeight
  }, [state.threadId, state.eventCount])

  const runForMessage = (item: AssistantItem): RunView | null => {
    const runId = context.messageRuns.get(item.key) ?? null
    return state.runs.find((candidate) => candidate.runId === runId) ?? null
  }

  const isFinalAssistant = (item: AssistantItem): boolean => {
    const runId = context.messageRuns.get(item.key) ?? null
    const run = runForMessage(item)
    return runId !== null && run !== null && !isRunActive(run.status) && context.finalMessages.get(runId) === item.key
  }

  const renderAssistant = (item: AssistantItem, grouped = false): React.JSX.Element => {
    const runId = context.messageRuns.get(item.key) ?? null
    const isFinal = !grouped && isFinalAssistant(item)
    const shownItem = textOnlyMessages.has(item.key) ? { ...item, thinking: '' } : item
    return (
      <AssistantMessage
        key={item.key}
        item={shownItem}
        isFinal={isFinal}
        context={context}
        runId={runId}
        onRestoreSnapshot={onRestoreSnapshot}
        restoreBusy={restoreBusy}
      />
    )
  }

  const blocks: React.JSX.Element[] = []
  let runActivities: React.JSX.Element[] = []
  let currentRun: string | null = null

  const flushRun = (force = false): void => {
    if (currentRun === null || (!force && runActivities.length === 0)) return
    const run = state.runs.find((candidate) => candidate.runId === currentRun) ?? null
    blocks.push(
      <RunProcess key={`process-${currentRun}`} run={run}>
        {runActivities.length > 0 && <div className="run-process">{runActivities}</div>}
      </RunProcess>,
    )
    runActivities = []
  }

  const emitActivity = (element: React.JSX.Element): void => {
    if (currentRun === null) blocks.push(element)
    else runActivities.push(element)
  }

  for (let index = 0; index < state.transcript.length;) {
    const item = state.transcript[index]
    if (item === undefined) break

    if (item.kind === 'user') {
      flushRun()
      currentRun = item.runId
      blocks.push(
        <div key={item.key} className="user">
          {item.steer !== undefined && (
            <span
              className={`steer-badge${item.steer.delivered ? ' is-delivered' : ''}`}
              title={item.steer.delivered ? '插话已注入当前任务' : '插话排队中：当前任务的下一轮生效'}
            >
              {item.steer.delivered ? '已生效' : '干预'}
            </span>
          )}
          <Markdown>{item.text}</Markdown>
        </div>,
      )
      index += 1
      continue
    }

    if (item.kind === 'tool' || (item.kind === 'assistant' && item.text === '' && item.thinking !== '')) {
      const activities: TranscriptItem[] = []
      while (canContinueToolGroup(state.transcript[index])) {
        const activity = state.transcript[index]
        if (activity !== undefined) activities.push(activity)
        index += 1
      }

      // When reasoning and visible text share one message, the reasoning closes
      // the preceding activity group while the visible text stays outside it.
      const next = state.transcript[index]
      if (next?.kind === 'assistant' && next.text !== '' && next.thinking !== '' &&
          activities.some((activity) => activity.kind === 'tool')) {
        activities.push({ ...next, key: `${next.key}-thinking`, text: '' })
        textOnlyMessages.add(next.key)
      }

      const tools = activities.filter((activity): activity is ToolItem => activity.kind === 'tool')
      const rows = activities.map((activity) => {
        switch (activity.kind) {
          case 'tool':
            return <ToolCallItem key={activity.key} tc={state.toolCalls[activity.toolCallId]} />
          case 'approval':
            return (
              <ApprovalCard
                key={activity.key}
                item={activity}
                toolCalls={state.toolCalls}
                onSubmit={onSubmitApproval}
              />
            )
          case 'assistant':
            return renderAssistant(activity, true)
          case 'file-change':
            return <div className="group-file-change" key={activity.key}><DiffView change={activity.change} /></div>
          case 'task':
            return <TaskActivityRow key={activity.key} task={state.tasks[activity.taskId]} item={activity} />
          case 'subagent':
            return <SubagentCard key={activity.key} view={state.subagents[activity.subagentId]} />
          default:
            return null
        }
      })
      if (tools.length === 0) {
        rows.forEach((row) => { if (row !== null) emitActivity(row) })
      } else {
        emitActivity(
          <details className="tool-group" open key={tools[0]?.key}>
            <summary>
              <span>{groupLabel(tools, state)}</span>
              <ChevronIcon size={11} />
            </summary>
            <div className="tool-group-items">{rows}</div>
          </details>,
        )
      }
      continue
    }

    index += 1
    switch (item.kind) {
      case 'model-switch':
        emitActivity(
          <div key={item.key} className="system info model-switch" title={`原因：${item.reason}`}>
            模型切换：从 {item.from} 切换到 {item.to}（{switchReasonLabel(item.reason)}）
          </div>,
        )
        break
      case 'assistant':
        if (isFinalAssistant(item) && currentRun !== null) {
          flushRun(true)
          blocks.push(renderAssistant(item))
          currentRun = null
        } else {
          emitActivity(renderAssistant(item))
        }
        break
      case 'approval':
        emitActivity(
          <ApprovalCard
            key={item.key}
            item={item}
            toolCalls={state.toolCalls}
            onSubmit={onSubmitApproval}
          />,
        )
        break
      case 'file-change':
        emitActivity(<div className="activity-tool" key={item.key}><DiffView change={item.change} /></div>)
        break
      case 'task':
        emitActivity(<TaskActivityRow key={item.key} task={state.tasks[item.taskId]} item={item} />)
        break
      case 'subagent':
        emitActivity(<SubagentCard key={item.key} view={state.subagents[item.subagentId]} />)
        break
      case 'system':
        emitActivity(<div key={item.key} className={`system ${item.tone}`}>{item.text}</div>)
        break
    }
  }
  flushRun()

  return (
    <div
      className="chat-scroll"
      ref={scrollRef}
      onScroll={() => {
        const el = scrollRef.current
        if (el === null) return
        stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 48
      }}
    >
      <div className="chat-inner">
        {onSaveBudget !== undefined && onClearBudget !== undefined && (
          <ThreadBudget data={budget} busy={budgetBusy} onSave={onSaveBudget} onClear={onClearBudget} />
        )}
        {blocks}
        <RestorePoints
          rows={state.snapshots.filter((row) => row.reason === 'pre_restore')}
          busy={restoreBusy}
          onRestore={onRestoreSnapshot}
        />
        {state.transcript.length === 0 && (
          <div className="chat-empty">
            <h2>开始一个新任务</h2>
            <p>描述你想完成的事情，Alkaid 会在这里展示执行过程。</p>
          </div>
        )}
      </div>
    </div>
  )
}
