import type React from 'react'
import type { SubagentView } from '../state/reducer'
import { ChevronIcon, SearchIcon } from './icons'

/** The statuses a subagent card can stand in, mapped to dot and badge tones. */
type CardTone = 'running' | 'completed' | 'budget_stopped' | 'timeout' | 'error'

function toneOf(status: string): CardTone {
  if (status === 'completed' || status === 'budget_stopped' || status === 'timeout' || status === 'error') {
    return status
  }
  return 'running'
}

/** Terminal labels in the language of the UI; unknown statuses show verbatim. */
function statusLabel(tone: CardTone, status: string): string {
  switch (tone) {
    case 'running':
      return '调研中'
    case 'completed':
      return '已完成'
    case 'budget_stopped':
      return '预算停止'
    case 'timeout':
      return '超时'
    default:
      return status === 'error' ? '出错' : status
  }
}

/** `1.2s` for short runs, `1m 03s` past the minute. */
function durationLabel(seconds: number | null): string {
  if (seconds === null) return ''
  const whole = Math.max(0, Math.round(seconds))
  const minutes = Math.floor(whole / 60)
  const rest = whole % 60
  return minutes > 0 ? `${minutes}m ${String(rest).padStart(2, '0')}s` : `${(Math.round(seconds * 10) / 10).toLocaleString()}s`
}

/** The usage record's token fields as one dim line, when the card has them. */
function usageLabel(usage: Record<string, unknown> | null): string {
  if (usage === null) return ''
  const input = usage['input_tokens']
  const output = usage['output_tokens']
  const parts: string[] = []
  if (typeof input === 'number') parts.push(`输入 ${input.toLocaleString()}`)
  if (typeof output === 'number') parts.push(`输出 ${output.toLocaleString()}`)
  return parts.length > 0 ? `${parts.join(' / ')} tokens` : ''
}

/** How many file chips to spell out before the "and N more" tail. */
const FILES_SHOWN = 8

/**
 * One research subagent as a transcript row: the goal it was dispatched
 * with, its live round trail, and - once its task call's conclusion
 * envelope arrives - the report it came back with. A dumb card over the
 * reducer's `SubagentView`; the conclusion text and the files-consulted
 * list are backfilled there from the task tool's own output.
 */
export function SubagentCard({ view }: { view: SubagentView | undefined }): React.JSX.Element | null {
  if (view === undefined) return null
  const tone = toneOf(view.status)
  const running = tone === 'running'
  const rounds = view.roundsUsed ?? view.round
  const facts: string[] = []
  const duration = durationLabel(view.durationS)
  if (duration !== '') facts.push(duration)
  const usage = usageLabel(view.usage)
  if (usage !== '') facts.push(usage)

  return (
    <details className={`tool-call subagent-card ${tone}`}>
      <summary>
        <span className="tool-glyph"><SearchIcon size={15} /></span>
        <span className="tool-name">子代理调研</span>
        <span className="tool-divider" aria-hidden="true" />
        <span className="tool-summary" title={view.goal}>
          {view.goal}
          {!running && ` · ${rounds}/${view.maxRounds} 轮`}
        </span>
        <span className={`tool-status-dot ${tone}`} title={statusLabel(tone, view.status)} />
        <ChevronIcon size={12} className="tool-chevron" />
      </summary>
      <div className="tool-body">
        <div className="tool-section">
          <div className="tool-section-title">
            调研目标
            <span className={`subagent-badge ${tone}`}>{statusLabel(tone, view.status)}</span>
          </div>
          <div className="subagent-goal">{view.goal}</div>
        </div>
        <div className="tool-section">
          <div className="tool-section-title">执行进度</div>
          <div className="subagent-facts">
            {running ? `进行中：第 ${view.round}/${view.maxRounds} 轮` : `共 ${rounds} 轮（上限 ${view.maxRounds}）`}
            {view.detail !== '' && `；最近一轮工具：${view.detail}`}
          </div>
        </div>
        {view.conclusion !== null && view.conclusion !== '' && (
          <div className="tool-section">
            <div className="tool-section-title">
              结论
              {view.conclusionTruncated && <span className="subagent-truncated">（超出长度上限，已截断）</span>}
            </div>
            <pre className="subagent-conclusion">{view.conclusion}</pre>
          </div>
        )}
        {view.filesConsulted !== null && view.filesConsulted.length > 0 && (
          <div className="tool-section">
            <div className="tool-section-title">
              查阅文件
              <span className="subagent-truncated">
                （共 {view.filesConsulted.length}
                {view.filesConsultedTruncated ? '+' : ''} 个
                {view.filesConsultedTruncated ? '，列表已截断' : ''}）
              </span>
            </div>
            <div className="subagent-files">
              {view.filesConsulted.slice(0, FILES_SHOWN).map((path) => (
                <code key={path} className="subagent-file">{path}</code>
              ))}
              {view.filesConsulted.length > FILES_SHOWN && (
                <span className="subagent-file-more">等 {view.filesConsulted.length} 个</span>
              )}
            </div>
          </div>
        )}
        {facts.length > 0 && <div className="subagent-footnote">{facts.join(' · ')}</div>}
      </div>
    </details>
  )
}
