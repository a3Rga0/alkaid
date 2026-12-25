import type React from 'react'
import type { ToolCallView } from '../state/reducer'
import { DiffView } from './DiffView'
import {
  ChevronIcon,
  FileIcon,
  GlobeIcon,
  PencilIcon,
  SearchIcon,
  TerminalIcon,
  ToolIcon,
} from './icons'

/** Pick the one argument worth showing inline (path, command, …). */
function summarizeArgs(tc: ToolCallView): string {
  const source = { ...tc.args, ...(tc.input ?? {}) }
  const preferred = [
    'path', 'file_path', 'command', 'cmd', 'pattern', 'query', 'url', 'skill', 'task_id',
    // the subagent dispatch tool: the goal names the research
    'subagent_id', 'goal', 'description',
  ]
  for (const key of preferred) {
    const value = source[key]
    if (typeof value === 'string' && value !== '') return value
  }
  for (const value of Object.values(source)) {
    if (typeof value === 'string' && value !== '') return value
  }
  return ''
}

function toolLabel(name: string): string {
  const value = name.toLowerCase()
  // The subagent dispatch tool is exactly 'task'; the substring matches
  // below keep the background terminal task tools (task_start, ...) labeled.
  if (value === 'task') return '派出子代理'
  if (value.includes('skill')) return '使用技能'
  if (value.includes('task') || value.includes('port')) return '后台任务'
  if (value.includes('edit') || value.includes('write') || value.includes('replace')) return '编辑'
  if (value.includes('read')) return '读取'
  if (value.includes('command') || value.includes('bash') || value.includes('shell')) return '运行命令'
  if (value.includes('browser')) return '使用浏览器'
  if (value.includes('fetch')) return '访问网页'
  if (value.includes('search') || value.includes('grep')) return '搜索'
  if (value.includes('list')) return '列出内容'
  return name
}

function ToolGlyph({ name }: { name: string }): React.JSX.Element {
  const value = name.toLowerCase()
  // Exact 'task' is the subagent dispatch: the research glyph the
  // subagent card itself uses, not the terminal-task one.
  if (value === 'task') return <SearchIcon size={15} />
  if (value.includes('task') || value.includes('port')) return <TerminalIcon size={15} />
  if (value.includes('edit') || value.includes('write') || value.includes('replace')) return <PencilIcon size={15} />
  if (value.includes('command') || value.includes('bash') || value.includes('shell')) return <TerminalIcon size={15} />
  if (value.includes('browser') || value.includes('fetch')) return <GlobeIcon size={15} />
  if (value.includes('search') || value.includes('grep') || value.includes('list')) return <SearchIcon size={15} />
  if (value.includes('read')) return <FileIcon size={15} />
  return <ToolIcon size={15} />
}

function inlineSummary(name: string, summary: string): string {
  const value = name.toLowerCase()
  if ((value.includes('edit') || value.includes('write') || value.includes('replace') || value.includes('read')) && summary !== '') {
    return summary.split(/[\\/]/).pop() ?? summary
  }
  return summary
}

/** A compact activity row; expanding reveals the real request, response and diff. */
export function ToolCallItem({ tc }: { tc: ToolCallView }): React.JSX.Element {
  const summary = inlineSummary(tc.name, summarizeArgs(tc))
  return (
    <details className={`tool-call ${tc.status}`}>
      <summary>
        <span className="tool-glyph"><ToolGlyph name={tc.name} /></span>
        <span className="tool-name">{toolLabel(tc.name === '' ? tc.toolCallId : tc.name)}</span>
        {summary !== '' && (
          <>
            <span className="tool-divider" aria-hidden="true" />
            <span className="tool-summary" title={summary}>{summary}</span>
          </>
        )}
        <span className={`tool-status-dot ${tc.status}`} title={tc.status} />
        <ChevronIcon size={12} className="tool-chevron" />
      </summary>
      <div className="tool-body">
        <div className="tool-section">
          <div className="tool-section-title">Request</div>
          <pre>{JSON.stringify(tc.input ?? tc.args, null, 2)}</pre>
        </div>
        {tc.output !== null && (
          <div className="tool-section">
            <div className="tool-section-title">Response</div>
            <pre className={tc.status === 'error' ? 'err' : ''}>{tc.output}</pre>
          </div>
        )}
        {tc.diff !== null && <DiffView change={tc.diff} />}
      </div>
    </details>
  )
}
