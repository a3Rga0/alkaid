import type React from 'react'
import { useEffect, useRef, useState } from 'react'
import Markdown from 'react-markdown'
import { isRunActive } from '../state/reducer'
import type {
  AssistantItem,
  DiffInfo,
  RunView,
  ThreadViewState,
  ToolItem,
  TranscriptItem,
} from '../state/reducer'
import { AssistantMessage } from './AssistantMessage'
import { ToolCallItem } from './ToolCallItem'
import { ApprovalCard } from './ApprovalCard'
import { DiffView } from './DiffView'
import { ChevronIcon, SparkIcon } from './icons'
import type { ApprovalDecision } from '../types/api'

function getTranscriptContext(state: ThreadViewState) {
  const messageRuns = new Map<string, string>()
  const finalMessages = new Map<string, string>()
  const changes = new Map<string, Map<string, DiffInfo>>()
  let currentRun: string | null = null

  for (const item of state.transcript) {
    if (item.kind === 'user') currentRun = item.runId
    if (item.kind === 'assistant' && currentRun !== null) {
      messageRuns.set(item.key, currentRun)
      finalMessages.set(currentRun, item.key)
    }
  }
  for (const event of state.events) {
    if (event.type !== 'file.changed') continue
    const files = changes.get(event.run_id) ?? new Map<string, DiffInfo>()
    files.set(event.path, {
      path: event.path,
      action: event.action,
      diff: event.diff,
      truncated: event.diff_truncated,
    })
    changes.set(event.run_id, files)
  }
  return { messageRuns, finalMessages, changes }
}

function isCommand(tool: ToolItem, state: ThreadViewState): boolean {
  const name = state.toolCalls[tool.toolCallId]?.name.toLowerCase() ?? ''
  return name.includes('command') || name.includes('bash') || name.includes('shell')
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

/** Approvals and reasoning-only chunks belong to the surrounding tool group. */
function canContinueToolGroup(item: TranscriptItem | undefined): boolean {
  if (item === undefined) return false
  return item.kind === 'tool' || item.kind === 'approval' || item.kind === 'file-change' ||
    (item.kind === 'assistant' && item.text === '' && item.thinking !== '')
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

/** Each run has a collapsible process; its final response remains visible. */
export function ChatView(props: {
  state: ThreadViewState
  onSubmitApproval: (decisions: ApprovalDecision[]) => void
}): React.JSX.Element {
  const { state, onSubmitApproval } = props
  const scrollRef = useRef<HTMLDivElement>(null)
  const stick = useRef(true)
  const context = getTranscriptContext(state)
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
        changes={isFinal && runId !== null ? [...(context.changes.get(runId)?.values() ?? [])] : []}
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
      blocks.push(<div key={item.key} className="user"><Markdown>{item.text}</Markdown></div>)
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
        {blocks}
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
