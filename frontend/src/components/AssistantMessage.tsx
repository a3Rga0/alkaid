import type React from 'react'
import { memo, useMemo, useState } from 'react'
import Markdown from 'react-markdown'
import type { AssistantItem, DiffInfo } from '../state/reducer'
import { formatUsage } from '../lib/format'
import { singleFileUndoBlockReason } from '../lib/restoreUi'
import { runChanges, runSnapshot, type RunSnapshotInfo, type TranscriptContext } from '../lib/transcriptContext'
import { CheckIcon, ChevronIcon, CopyIcon, LightbulbIcon, PencilIcon, UndoIcon } from './icons'
import { DiffView } from './DiffView'

/** Streaming messages render as plain text (O(1) per delta); finished ones as markdown. */
const STREAMING_PLAIN_LIMIT = 4000

const statsByChange = new WeakMap<DiffInfo, { added: number; removed: number }>()

function diffStats(change: DiffInfo): { added: number; removed: number } {
  // DiffInfo 引用跨 context 重建稳定（见 lib/transcriptContext），按引用
  // 缓存统计，流式期间每个 token 不再逐行重扫全部历史 diff。
  const cached = statsByChange.get(change)
  if (cached !== undefined) return cached
  let added = 0
  let removed = 0
  for (const line of (change.diff ?? '').split('\n')) {
    if (line.startsWith('+++') || line.startsWith('---')) continue
    if (line.startsWith('+')) added += 1
    if (line.startsWith('-')) removed += 1
  }
  const stats = { added, removed }
  statsByChange.set(change, stats)
  return stats
}

function ChangeSummary({
  changes,
  snapshot,
  onRestore,
  busy = false,
}: {
  changes: DiffInfo[]
  snapshot: RunSnapshotInfo | null
  onRestore?: (snapshotId: string, paths?: string[]) => void
  busy?: boolean
}): React.JSX.Element | null {
  const [confirming, setConfirming] = useState<'all' | string | null>(null)
  if (changes.length === 0) return null
  const totals = changes.reduce(
    (sum, change) => {
      const stats = diffStats(change)
      return { added: sum.added + stats.added, removed: sum.removed + stats.removed }
    },
    { added: 0, removed: 0 },
  )
  const restorable = snapshot !== null && snapshot.status === 'ok' && onRestore !== undefined && !busy
  const runTitle =
    snapshot === null
      ? '此轮没有快照（内存模式或旧版本记录），无法回滚'
      : snapshot.status !== 'ok'
        ? '此轮快照不完整（超出大小预算），无法整轮回滚'
        : busy
          ? '正在执行另一次回滚，请稍候'
          : '回滚本轮改动：把工作区恢复到本轮开始前的状态（回滚前会自动再拍一份快照，可撤销）'
  const confirmNote =
    '将先自动保存当前状态为快照，随时可以再回滚撤销本次操作。'
  return (
    <details className="response-changes" open>
      <summary>
        <span className="change-icon"><PencilIcon size={17} /></span>
        <span className="change-heading">已编辑 {changes.length} 个文件</span>
        <span className="change-total"><span>+{totals.added}</span><span>−{totals.removed}</span></span>
        <span className="change-actions">
          {confirming !== 'all' ? (
            <button
              className="change-rollback"
              disabled={!restorable}
              title={runTitle}
              onClick={(event) => {
                event.preventDefault()
                if (restorable) setConfirming('all')
              }}
            >
              <UndoIcon size={13} />
              <span>回滚本轮</span>
            </button>
          ) : (
            <span className="change-rollback-confirm">
              <span>确认整轮回滚？{confirmNote}</span>
              <button
                className="change-rollback is-danger"
                disabled={busy}
                onClick={(event) => {
                  event.preventDefault()
                  setConfirming(null)
                  if (snapshot !== null) onRestore?.(snapshot.snapshotId)
                }}
              >
                确认回滚
              </button>
              <button
                className="change-rollback"
                onClick={(event) => {
                  event.preventDefault()
                  setConfirming(null)
                }}
              >
                取消
              </button>
            </span>
          )}
        </span>
        <ChevronIcon size={12} className="change-chevron" />
      </summary>
      <div className="response-file-list">
        {changes.map((change) => {
          const stats = diffStats(change)
          const willDelete = change.action === 'created'
          const blockReason = singleFileUndoBlockReason(snapshot)
          const fileDisabled = blockReason !== null || onRestore === undefined || busy
          const fileTitle =
            blockReason !== null
              ? blockReason
              : busy
                ? '正在执行另一次回滚，请稍候'
                : willDelete
                  ? '回滚该文件：它在本轮新建，将被删除'
                  : '回滚该文件到本轮开始前的内容'
          return (
            <details className="response-file" key={`${change.path}-${change.action}`}>
              <summary>
                <code title={change.path}>{change.path}</code>
                <span className="file-stats"><span>+{stats.added}</span><span>−{stats.removed}</span></span>
                <span className="change-actions">
                  <button
                    className="change-rollback icon-only"
                    disabled={fileDisabled}
                    title={fileTitle}
                    aria-label={fileTitle}
                    onClick={(event) => {
                      event.preventDefault()
                      if (!fileDisabled) setConfirming(change.path)
                    }}
                  >
                    <UndoIcon size={13} />
                  </button>
                </span>
                <ChevronIcon size={11} className="file-chevron" />
              </summary>
              {confirming === change.path ? (
                <div className="change-rollback-confirm row">
                  <span>
                    {willDelete ? '该文件在本轮新建，回滚将删除它。' : '将该文件恢复到本轮开始前的内容。'}
                    {confirmNote}
                  </span>
                  <button
                    className="change-rollback is-danger"
                    disabled={busy}
                    onClick={(event) => {
                      event.preventDefault()
                      setConfirming(null)
                      if (snapshot !== null) onRestore?.(snapshot.snapshotId, [change.path])
                    }}
                  >
                    确认回滚
                  </button>
                  <button
                    className="change-rollback"
                    onClick={(event) => {
                      event.preventDefault()
                      setConfirming(null)
                    }}
                  >
                    取消
                  </button>
                </div>
              ) : null}
              <DiffView change={change} />
            </details>
          )
        })}
      </div>
    </details>
  )
}

/**
 * The rollback entry for a run that changed no tracked files: the snapshot
 * still exists, so the round is reversible even without a change summary -
 * a run that only ran commands (or only read) can have its side effects
 * undone all the same.
 */
function RunTailRollback({
  snapshot,
  busy = false,
  onRestore,
}: {
  snapshot: RunSnapshotInfo
  busy?: boolean
  onRestore?: (snapshotId: string, paths?: string[]) => void
}): React.JSX.Element {
  const [confirming, setConfirming] = useState(false)
  const restorable = snapshot.status === 'ok' && onRestore !== undefined && !busy
  const title =
    snapshot.status !== 'ok'
      ? '此轮快照不完整（超出大小预算），无法整轮回滚'
      : busy
        ? '正在执行另一次回滚，请稍候'
        : '回滚本轮：把工作区恢复到本轮开始前的状态（本轮没有记录到文件改动，快照仍然可用；回滚前会自动再拍一份快照，可撤销）'
  if (!confirming) {
    return (
      <div className="response-actions">
        <button
          className="response-action"
          disabled={!restorable}
          title={title}
          onClick={() => {
            if (restorable) setConfirming(true)
          }}
        >
          <UndoIcon size={14} />
          <span>回滚本轮</span>
        </button>
      </div>
    )
  }
  return (
    <div className="response-actions">
      <span className="change-rollback-confirm">
        <span>确认整轮回滚？将先自动保存当前状态为快照，随时可以再回滚撤销本次操作。</span>
        <button
          className="change-rollback is-danger"
          disabled={busy}
          onClick={() => {
            setConfirming(false)
            onRestore?.(snapshot.snapshotId)
          }}
        >
          确认回滚
        </button>
        <button className="change-rollback" onClick={() => setConfirming(false)}>
          取消
        </button>
      </span>
    </div>
  )
}

/**
 * Reasoning, activity and the final response share one continuous transcript.
 * Props carry the memoized transcript context plus runId instead of derived
 * arrays/objects: a fresh `changes` array (even `[]`) or snapshot object per
 * render defeated memo, re-parsing every historical Markdown on each token.
 * The per-run slice is derived inside, where useMemo keeps it stable while
 * the context object is unchanged.
 */
export const AssistantMessage = memo(function AssistantMessage({
  item,
  isFinal,
  context,
  runId,
  onRestoreSnapshot,
  restoreBusy = false,
}: {
  item: AssistantItem
  isFinal: boolean
  context: TranscriptContext
  runId: string | null
  onRestoreSnapshot?: (snapshotId: string, paths?: string[]) => void
  restoreBusy?: boolean
}): React.JSX.Element {
  const [copyState, setCopyState] = useState<'idle' | 'copied' | 'failed'>('idle')
  const streaming = item.open && item.text.length < STREAMING_PLAIN_LIMIT
  const changes = useMemo(() => runChanges(context, runId, isFinal), [context, runId, isFinal])
  const snapshot = useMemo(() => runSnapshot(context, runId), [context, runId])
  // Markdown 解析昂贵：正文元素按文本缓存。别的消息流式增量会重建 context
  // 并触发本组件重渲染，但这条消息文本未变时元素引用不变，React 直接跳过
  // 整棵 Markdown 子树——历史回复不再每个 token 重新解析。
  const body = useMemo(() => {
    if (item.text === '') return null
    return streaming
      ? <pre className="streaming-text">{item.text}</pre>
      : <Markdown>{item.text}</Markdown>
  }, [item.text, streaming])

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
      {body !== null && <div className="assistant-body">{body}</div>}
      {isFinal && (
        <ChangeSummary
          changes={changes}
          snapshot={snapshot}
          onRestore={onRestoreSnapshot}
          busy={restoreBusy}
        />
      )}
      {isFinal && changes.length === 0 && snapshot !== null && (
        <RunTailRollback snapshot={snapshot} busy={restoreBusy} onRestore={onRestoreSnapshot} />
      )}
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
