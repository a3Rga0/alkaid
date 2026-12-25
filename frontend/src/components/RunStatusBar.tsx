import type React from 'react'
import type { RunView } from '../state/reducer'
import type { ConnectionState } from '../state/store'

const STATUS_LABEL: Record<string, string> = {
  running: '正在执行',
  awaiting_approval: '等待你的确认',
  failed: '执行失败',
  cancelled: '已取消',
  refused: '已被拒绝',
}

/** Quiet conversation header; diagnostics stay available through accessible labels. */
export function RunStatusBar(props: {
  run: RunView | null
  connection: ConnectionState
  title: string
  /** Spend-budget caption while a ceiling governs the thread; null hides it. */
  budgetText?: string | null
}): React.JSX.Element {
  const { run, connection, title, budgetText = null } = props
  const label = run === null ? null : STATUS_LABEL[run.status]
  return (
    <header className="run-bar">
      <div className="conversation-heading">
        <span className="conversation-title" title={title}>{title}</span>
        {label !== null && <span className={`conversation-status ${run?.status ?? ''}`}>{label}</span>}
        {budgetText !== null && (
          <span className="conversation-budget" title="线程花费预算（含历史任务）">{budgetText}</span>
        )}
      </div>
      <span
        className={`header-connection ${connection === 'open' ? 'online' : ''}`}
        title={`事件连接：${connection}`}
        aria-label={`事件连接：${connection}`}
      />
    </header>
  )
}
