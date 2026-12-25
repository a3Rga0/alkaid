/**
 * Pure presentation logic for the worktree isolation panel: turning the
 * structured 409 details the endpoints answer with (code plus evidence)
 * into Chinese panel copy, and the confirm texts the merge and discard
 * buttons gate behind. No React here so every branch is unit-testable.
 */

import { ApiError } from '../api/rest'
import type { WorktreeInfo, WorktreeMergeResponse } from '../types/api'

/** One structured worktree refusal (the 409 detail payload, normalized). */
export interface WorktreeProblem {
  code: string
  message: string
  /** MAIN_DIRTY: the dirty paths of the main workspace. */
  files?: string[]
  /** CONFLICT: the paths a merge would conflict on. */
  conflicted?: string[]
  /** WORKTREE_MISSING: the directory the record names (directory gone). */
  worktree_path?: string
  /** WORKTREE_MISSING: the branch the record names (branch gone). */
  branch?: string
}

/** Unknown-shape detail rows collapse to empty evidence, never to crashes. */
function stringList(value: unknown): string[] | undefined {
  if (!Array.isArray(value)) return undefined
  const items = value.filter((item): item is string => typeof item === 'string')
  return items.length > 0 ? items : undefined
}

/** A string detail field, or undefined when the row carries none. */
function stringField(value: unknown): string | undefined {
  return typeof value === 'string' && value !== '' ? value : undefined
}

/**
 * The structured refusal one worktree call failed with, or null when the
 * error carries no code (a transport failure or a plain-string detail).
 * This is the seam that surfaces the backend's `detail.code` to the UI.
 */
export function worktreeProblemFrom(err: unknown): WorktreeProblem | null {
  if (!(err instanceof ApiError)) return null
  if (typeof err.detail !== 'object' || err.detail === null) return null
  const detail = err.detail as Record<string, unknown>
  if (typeof detail.code !== 'string' || detail.code === '') return null
  const problem: WorktreeProblem = {
    code: detail.code,
    message: typeof detail.message === 'string' ? detail.message : String(err.message),
  }
  const files = stringList(detail.files)
  if (files !== undefined) problem.files = files
  const conflicted = stringList(detail.conflicted)
  if (conflicted !== undefined) problem.conflicted = conflicted
  const worktreePath = stringField(detail.worktree_path)
  if (worktreePath !== undefined) problem.worktree_path = worktreePath
  const branch = stringField(detail.branch)
  if (branch !== undefined) problem.branch = branch
  return problem
}

function fileList(paths: string[], cap = 5): string {
  const shown = paths.slice(0, cap).join('、')
  const rest = paths.length - Math.min(paths.length, cap)
  return rest > 0 ? `${shown} 等 ${paths.length} 个文件` : shown
}

/** The panel text for one refusal: code-aware, evidence appended. */
export function worktreeProblemText(problem: WorktreeProblem): string {
  switch (problem.code) {
    case 'RUN_ACTIVE':
      return '该会话或其工作区有正在运行的任务，请先取消或等待完成后再操作隔离。'
    case 'ALREADY_EXISTS':
      return '该会话已有生效的隔离 worktree，请先合并或清退。'
    case 'WORKTREE_LIMIT':
      return '隔离 worktree 数量已达上限，请先合并或清退一个。'
    case 'NOT_A_GIT_REPO':
      return '当前工作区不是 git 仓库，无法建立隔离；会话仍以共享模式运行。'
    case 'NESTED_GIT_REPO':
      return '该工作区位于仓库的子目录内，无法建立隔离（worktree 会检出整个仓库）；请把工作区注册为仓库根目录。'
    case 'MAIN_DIRTY':
      return problem.files !== undefined
        ? `主工作区有未提交改动（${fileList(problem.files)}），请先提交或暂存后再合并。`
        : '主工作区有未提交改动，请先提交或暂存后再合并。'
    case 'CONFLICT':
      return problem.conflicted !== undefined
        ? `合并会在 ${fileList(problem.conflicted)} 上产生冲突，本次未写入任何文件；请先处理主工作区中这些文件的改动。`
        : '合并会产生冲突，本次未写入任何文件；请先处理主工作区中的相关改动。'
    case 'WORKTREE_MISSING':
      return '隔离 worktree 已不完整（目录或分支缺失），请清退后按需重新开启隔离。'
    case 'WORKTREE_BUSY':
      return 'worktree 目录被其他进程占用（如终端任务、杀毒软件），请停止后重试。'
    case 'WORKTREE_LOCATION_REFUSED':
      return '指定的 worktree 位置不被接受（不能位于工作区之内或包含工作区），请换一个位置。'
    case 'GIT_LOCK':
      return 'git 仓库锁正被其他进程持有，请稍后重试。'
    case 'GIT_TIMEOUT':
    case 'GIT_UNAVAILABLE':
      return 'git 暂不可用或响应超时，请稍后重试。'
    case 'GIT_ERROR':
      return 'git 操作失败，请查看后端日志后重试。'
    case 'INVALID_ARGUMENT':
      return '请求参数不合法（如分支名格式），请修正后重试。'
    default:
      return problem.message
  }
}

/**
 * The merge confirm copy: names the branch pair, discloses that a dirty
 * worktree is auto-committed first (the files the merge will include),
 * and states that a conflict refuses without writing anything.
 */
export function mergeConfirmText(info: WorktreeInfo): string {
  const dirtyNote =
    info.dirty_files.length > 0
      ? `worktree 中 ${info.dirty_files.length} 个未提交文件会先自动提交再合并。`
      : 'worktree 没有未提交文件。'
  return `将把分支 ${info.branch} 的改动合并进主工作区（${info.base_branch}）。${dirtyNote}若与主工作区的改动冲突，合并将被拒绝且不会写入任何文件。`
}

/** The discard confirm copy: everything in the worktree is lost for good. */
export function discardConfirmText(info: WorktreeInfo): string {
  return `将删除隔离 worktree（分支 ${info.branch}）及其中的全部改动，包括 ${info.dirty_files.length} 个未提交文件，此操作不可恢复。`
}

/**
 * The confirm copy for discarding a WORKTREE_MISSING residue, honest per
 * variant: the evidence fields say WHICH half is gone. A missing branch
 * means the directory may very well still sit there holding uncommitted
 * changes (the discard force-removes it); a missing directory means only
 * the record and the branch remain. No evidence at all gets the
 * cautious wording that covers both.
 */
export function discardMissingConfirmText(problem: WorktreeProblem): string {
  if (problem.branch !== undefined && problem.worktree_path === undefined) {
    return `分支 ${problem.branch} 已不存在，但 worktree 目录可能仍在并包含未提交改动；清退将强制删除该目录与全部残留记录，此操作不可恢复。`
  }
  if (problem.worktree_path !== undefined && problem.branch === undefined) {
    return `隔离目录（${problem.worktree_path}）已不存在；清退将删除残留的隔离记录与分支，不影响主工作区，之后可重新开启隔离。`
  }
  return '隔离 worktree 已不完整；清退将删除残留的目录（若仍在，含未提交改动）与隔离记录，此操作不可恢复。'
}

/** The banner text for one merge outcome. */
export function mergeResultText(res: WorktreeMergeResponse): string {
  if (!res.merged) return '隔离分支没有需要合并的改动，已结束本次隔离。'
  const auto = res.auto_committed_files?.length ?? 0
  const changed = res.changed_files?.length ?? 0
  const autoNote = auto > 0 ? `（自动提交了 ${auto} 个未提交文件）` : ''
  return `已合并隔离分支：${changed} 个文件变更${autoNote}。会话回到共享工作区。`
}

/** The banner text for one discard outcome. */
export function discardResultText(branch: string): string {
  return `已清退隔离 worktree（分支 ${branch}），其中全部改动已丢弃。`
}

/** Whether one thread summary carries a live isolation binding - the
 *  sidebar badge and the composer chip both key off this. */
export function isIsolatedThread(
  thread: { worktree_status?: string | null },
): boolean {
  return thread.worktree_status === 'active'
}
