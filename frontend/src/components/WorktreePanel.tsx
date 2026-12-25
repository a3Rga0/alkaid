/**
 * The thread's worktree isolation entry: the live binding's branch,
 * commits ahead, dirty file list, and the three-dot preview diff (the
 * DiffView renderer), plus the two human actions - merge and discard -
 * each gated behind an inline confirm whose copy discloses exactly what
 * the action does (a dirty worktree is auto-committed by a merge; a
 * discard throws away every change in it). When no isolation is live the
 * panel collapses to a single row offering to create one.
 *
 * Dumb component: the binding view, the refusal payload of the last
 * failed action, and the three actions all arrive as props.
 */

import type React from 'react'
import { useState } from 'react'
import type { WorktreeInfo } from '../types/api'
import type { WorktreeProblem } from '../lib/worktreeUi'
import {
  discardConfirmText,
  discardMissingConfirmText,
  mergeConfirmText,
  worktreeProblemText,
} from '../lib/worktreeUi'
import { DiffView } from './DiffView'
import type { DiffInfo } from '../state/reducer'
import { ChevronIcon, ShieldIcon } from './icons'

type Confirm = 'merge' | 'discard' | null

export function WorktreePanel(props: {
  info: WorktreeInfo | null
  problem: WorktreeProblem | null
  busy: boolean
  onCreate: () => Promise<boolean>
  onMerge: () => Promise<boolean>
  onDiscard: () => Promise<boolean>
}): React.JSX.Element {
  const { info, problem, busy, onCreate, onMerge, onDiscard } = props
  const [confirm, setConfirm] = useState<Confirm>(null)
  const [dirtyOpen, setDirtyOpen] = useState(false)

  if (info === null) {
    // WORKTREE_MISSING is the one refusal that also needs the discard
    // action here: the binding is still active (a plain create would be
    // refused with ALREADY_EXISTS), so the record must be discarded
    // before a new isolation can be built. The discard is a destructive
    // human action like any other, so it gates behind an inline confirm
    // whose copy names which half of the isolation is gone (a missing
    // branch may still leave a directory full of uncommitted changes,
    // and the discard force-removes it).
    const missing = problem?.code === 'WORKTREE_MISSING'
    return (
      <div className="worktree-panel worktree-panel-closed">
        <div className="worktree-head">
          <ShieldIcon size={13} />
          <span className="worktree-title">任务隔离</span>
          <span className="worktree-meta">关闭 · 新任务直接在主工作区执行</span>
          {problem !== null && (
            <span className="worktree-problem" role="alert">
              {worktreeProblemText(problem)}
            </span>
          )}
          {missing ? (
            <button
              type="button"
              className="btn ghost small worktree-discard-btn"
              disabled={busy}
              title="清退残留的隔离记录；若目录仍在，将连同未提交改动一并删除"
              onClick={() => setConfirm('discard')}
            >
              清退残留记录
            </button>
          ) : (
            <button
              type="button"
              className="btn ghost small worktree-action"
              disabled={busy}
              title="为该会话创建独立的 git worktree，之后的新任务都在隔离分支上执行"
              onClick={() => void onCreate()}
            >
              开启隔离
            </button>
          )}
        </div>
        {missing && confirm === 'discard' && problem !== null && (
          <div className="worktree-confirm">
            <span>{discardMissingConfirmText(problem)}</span>
            <button
              type="button"
              className="btn danger small"
              disabled={busy}
              onClick={() => {
                void onDiscard().then((ok) => { if (ok) setConfirm(null) })
              }}
            >
              确认清退
            </button>
            <button type="button" className="btn small" disabled={busy} onClick={() => setConfirm(null)}>
              取消
            </button>
          </div>
        )}
      </div>
    )
  }

  const preview: DiffInfo = {
    path: `${info.branch} → ${info.base_branch}`,
    action: 'preview',
    diff: info.preview_diff,
    truncated: info.preview_truncated,
  }
  const run = (action: () => Promise<boolean>): void => {
    void action().then((ok) => { if (ok) setConfirm(null) })
  }

  return (
    <div className="worktree-panel">
      <div className="worktree-head">
        <ShieldIcon size={13} />
        <span className="worktree-title">任务隔离</span>
        <code className="worktree-branch" title={info.worktree_path}>{info.branch}</code>
        <span className="worktree-meta">
          领先 {info.commits_ahead} 个提交 · 脏文件 {info.dirty_files.length} 个
        </span>
        {problem !== null && (
          <span className="worktree-problem" role="alert">
            {worktreeProblemText(problem)}
          </span>
        )}
      </div>
      <div className="worktree-body">
        {info.dirty_files.length > 0 && (
          <div className="worktree-dirty">
            <button
              type="button"
              className="worktree-dirty-toggle"
              aria-expanded={dirtyOpen}
              onClick={() => setDirtyOpen((open) => !open)}
            >
              未提交文件 {info.dirty_files.length} 个（合并时会先自动提交）
              <ChevronIcon size={11} className={dirtyOpen ? 'flip' : ''} />
            </button>
            {dirtyOpen && (
              <ul className="worktree-dirty-list">
                {info.dirty_files.map((path) => (
                  <li key={path} className="worktree-dirty-file">{path}</li>
                ))}
              </ul>
            )}
          </div>
        )}
        {info.preview_diff !== '' && (
          <div className="worktree-preview">
            <DiffView change={preview} />
          </div>
        )}
        {confirm === 'merge' ? (
          <div className="worktree-confirm">
            <span>{mergeConfirmText(info)}</span>
            <button
              type="button"
              className="btn primary small"
              disabled={busy}
              onClick={() => run(onMerge)}
            >
              确认合并
            </button>
            <button type="button" className="btn small" disabled={busy} onClick={() => setConfirm(null)}>
              取消
            </button>
          </div>
        ) : confirm === 'discard' ? (
          <div className="worktree-confirm">
            <span>{discardConfirmText(info)}</span>
            <button
              type="button"
              className="btn danger small"
              disabled={busy}
              onClick={() => run(onDiscard)}
            >
              确认清退
            </button>
            <button type="button" className="btn small" disabled={busy} onClick={() => setConfirm(null)}>
              取消
            </button>
          </div>
        ) : (
          <div className="worktree-actions">
            <button
              type="button"
              className="btn ghost small"
              disabled={busy}
              title="把隔离分支的改动合并进主工作区（未提交文件会先自动提交）"
              onClick={() => setConfirm('merge')}
            >
              合并到主工作区
            </button>
            <button
              type="button"
              className="btn ghost small worktree-discard-btn"
              disabled={busy}
              title="删除隔离 worktree 及其中的全部改动（不可恢复）"
              onClick={() => setConfirm('discard')}
            >
              清退
            </button>
          </div>
        )}
      </div>
    </div>
  )
}
