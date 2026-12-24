import type React from 'react'
import { memo, useState } from 'react'
import Markdown from 'react-markdown'
import type { AssistantItem, DiffInfo } from '../state/reducer'
import { formatUsage } from '../lib/format'
import { CheckIcon, ChevronIcon, CopyIcon, LightbulbIcon, PencilIcon } from './icons'
import { DiffView } from './DiffView'

/** Streaming messages render as plain text (O(1) per delta); finished ones as markdown. */
const STREAMING_PLAIN_LIMIT = 4000

function diffStats(change: DiffInfo): { added: number; removed: number } {
  let added = 0
  let removed = 0
  for (const line of (change.diff ?? '').split('\n')) {
    if (line.startsWith('+++') || line.startsWith('---')) continue
    if (line.startsWith('+')) added += 1
    if (line.startsWith('-')) removed += 1
  }
  return { added, removed }
}

function ChangeSummary({ changes }: { changes: DiffInfo[] }): React.JSX.Element | null {
  if (changes.length === 0) return null
  const totals = changes.reduce(
    (sum, change) => {
      const stats = diffStats(change)
      return { added: sum.added + stats.added, removed: sum.removed + stats.removed }
    },
    { added: 0, removed: 0 },
  )
  return (
    <details className="response-changes" open>
      <summary>
        <span className="change-icon"><PencilIcon size={17} /></span>
        <span className="change-heading">已编辑 {changes.length} 个文件</span>
        <span className="change-total"><span>+{totals.added}</span><span>−{totals.removed}</span></span>
        <ChevronIcon size={12} className="change-chevron" />
      </summary>
      <div className="response-file-list">
        {changes.map((change) => {
          const stats = diffStats(change)
          return (
            <details className="response-file" key={`${change.path}-${change.action}`}>
              <summary>
                <code title={change.path}>{change.path}</code>
                <span className="file-stats"><span>+{stats.added}</span><span>−{stats.removed}</span></span>
                <ChevronIcon size={11} className="file-chevron" />
              </summary>
              <DiffView change={change} />
            </details>
          )
        })}
      </div>
    </details>
  )
}

/** Reasoning, activity and the final response share one continuous transcript. */
export const AssistantMessage = memo(function AssistantMessage({
  item,
  isFinal,
  changes,
}: {
  item: AssistantItem
  isFinal: boolean
  changes: DiffInfo[]
}): React.JSX.Element {
  const [copyState, setCopyState] = useState<'idle' | 'copied' | 'failed'>('idle')
  const streaming = item.open && item.text.length < STREAMING_PLAIN_LIMIT

  const copyResponse = async (): Promise<void> => {
    try {
      try {
        if (navigator.clipboard === undefined) throw new Error('clipboard unavailable')
        await navigator.clipboard.writeText(item.text)
      } catch {
        const area = document.createElement('textarea')
        area.value = item.text
        area.style.position = 'fixed'
        area.style.opacity = '0'
        document.body.appendChild(area)
        area.select()
        const copied = document.execCommand('copy')
        area.remove()
        if (!copied) throw new Error('copy failed')
      }
      setCopyState('copied')
    } catch {
      setCopyState('failed')
    }
    window.setTimeout(() => setCopyState('idle'), 1600)
  }

  return (
    <div className={`assistant ${isFinal ? 'final-response' : 'activity-message'}`}>
      {item.thinking !== '' && (
        <details className="thinking">
          <summary>
            <LightbulbIcon size={15} />
            <span>{item.open ? '正在思考' : '思考已完成'}</span>
            <ChevronIcon size={11} className="thinking-chevron" />
          </summary>
          <pre>{item.thinking}</pre>
        </details>
      )}
      {item.text !== '' && (
        <div className="assistant-body">
          {streaming ? <pre className="streaming-text">{item.text}</pre> : <Markdown>{item.text}</Markdown>}
        </div>
      )}
      {isFinal && <ChangeSummary changes={changes} />}
      {item.usage !== null && <div className="usage">{formatUsage(item.usage)}</div>}
      {isFinal && item.text !== '' && (
        <div className="response-actions">
          <button
            className="response-action"
            onClick={() => void copyResponse()}
            title={copyState === 'copied' ? '已复制' : copyState === 'failed' ? '复制失败，请手动选择文本' : '复制回复'}
            aria-label={copyState === 'copied' ? '已复制回复' : '复制回复'}
          >
            {copyState === 'copied' ? <CheckIcon size={14} /> : <CopyIcon size={14} />}
            <span>{copyState === 'copied' ? '已复制' : copyState === 'failed' ? '复制失败' : '复制'}</span>
          </button>
        </div>
      )}
    </div>
  )
})
