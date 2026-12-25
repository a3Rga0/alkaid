import { describe, expect, it } from 'vitest'
import { ApiError } from '../api/rest'
import type { WorktreeInfo, WorktreeMergeResponse } from '../types/api'
import {
  discardConfirmText,
  discardMissingConfirmText,
  discardResultText,
  isIsolatedThread,
  mergeConfirmText,
  mergeResultText,
  worktreeProblemFrom,
  worktreeProblemText,
} from './worktreeUi'

const INFO: WorktreeInfo = {
  status: 'active',
  branch: 'alkaid/abc123',
  base_branch: 'main',
  base_commit: 'c0',
  worktree_path: 'C:/wt/abc123',
  base_workspace: 'C:/demo/project',
  dirty_files: ['src/a.py', 'notes.txt'],
  commits_ahead: 3,
  preview_diff: '',
  preview_truncated: false,
}

/** A 409 the way the worktree endpoints answer it: structured detail. */
function refusal(detail: unknown, status = 409): ApiError {
  return new ApiError(status, '409 Conflict /worktree', detail)
}

describe('worktreeProblemFrom', () => {
  it('extracts the structured code and evidence from a 409 detail', () => {
    const problem = worktreeProblemFrom(
      refusal({
        code: 'CONFLICT',
        message: 'merging would conflict',
        conflicted: ['src/a.py', 'src/b.py'],
        branch: 'alkaid/abc123',
      }),
    )
    expect(problem).not.toBeNull()
    expect(problem?.code).toBe('CONFLICT')
    expect(problem?.conflicted).toEqual(['src/a.py', 'src/b.py'])
  })

  it('carries MAIN_DIRTY file evidence', () => {
    const problem = worktreeProblemFrom(
      refusal({ code: 'MAIN_DIRTY', message: 'dirty', files: ['x.txt'] }),
    )
    expect(problem?.files).toEqual(['x.txt'])
  })

  it('carries the WORKTREE_MISSING evidence fields that name which half is gone', () => {
    const dirGone = worktreeProblemFrom(
      refusal({
        code: 'WORKTREE_MISSING',
        message: 'directory does not exist',
        worktree_path: 'C:/wt/abc123',
      }),
    )
    expect(dirGone?.worktree_path).toBe('C:/wt/abc123')
    expect(dirGone?.branch).toBeUndefined()
    const branchGone = worktreeProblemFrom(
      refusal({
        code: 'WORKTREE_MISSING',
        message: 'branch no longer exists',
        branch: 'alkaid/abc123',
      }),
    )
    expect(branchGone?.branch).toBe('alkaid/abc123')
    expect(branchGone?.worktree_path).toBeUndefined()
  })

  it('returns null for plain-string details and non-ApiError throws', () => {
    expect(worktreeProblemFrom(refusal('a run is active'))).toBeNull()
    expect(worktreeProblemFrom(new Error('network down'))).toBeNull()
    expect(worktreeProblemFrom(refusal({ message: 'no code here' }))).toBeNull()
  })
})

describe('worktreeProblemText', () => {
  it('renders the conflict refusal with the conflicted paths', () => {
    const text = worktreeProblemText({
      code: 'CONFLICT',
      message: 'would conflict',
      conflicted: ['src/a.py', 'src/b.py', 'src/c.py', 'src/d.py', 'src/e.py', 'src/f.py'],
    })
    expect(text).toContain('冲突')
    expect(text).toContain('src/a.py')
    expect(text).toContain('6 个文件')
    expect(text).toContain('未写入任何文件')
  })

  it('renders MAIN_DIRTY with its dirty files and the worktree-missing self-heal hint', () => {
    expect(
      worktreeProblemText({ code: 'MAIN_DIRTY', message: 'm', files: ['README.md'] }),
    ).toContain('README.md')
    expect(worktreeProblemText({ code: 'WORKTREE_MISSING', message: 'm' })).toContain('清退')
    expect(worktreeProblemText({ code: 'RUN_ACTIVE', message: 'm' })).toContain('正在运行')
    expect(worktreeProblemText({ code: 'WORKTREE_LIMIT', message: 'm' })).toContain('上限')
  })

  it('falls back to the backend message for unknown codes', () => {
    expect(worktreeProblemText({ code: 'SOMETHING_NEW', message: '来自后端的说明' })).toBe(
      '来自后端的说明',
    )
  })

  it('renders the argument, location, nested-repo, and raw-git refusals in Chinese', () => {
    expect(
      worktreeProblemText({ code: 'INVALID_ARGUMENT', message: 'm' }),
    ).toContain('参数不合法')
    expect(
      worktreeProblemText({ code: 'WORKTREE_LOCATION_REFUSED', message: 'm' }),
    ).toContain('位置不被接受')
    expect(worktreeProblemText({ code: 'NESTED_GIT_REPO', message: 'm' })).toContain(
      '子目录',
    )
    expect(worktreeProblemText({ code: 'GIT_ERROR', message: 'm' })).toContain('失败')
  })
})

describe('discardMissingConfirmText', () => {
  it('branch-missing variant states the directory may still hold uncommitted work', () => {
    const text = discardMissingConfirmText({
      code: 'WORKTREE_MISSING',
      message: 'branch no longer exists',
      branch: 'alkaid/abc123',
    })
    expect(text).toContain('alkaid/abc123')
    expect(text).toContain('目录可能仍在')
    expect(text).toContain('未提交改动')
    expect(text).toContain('强制删除')
    expect(text).toContain('不可恢复')
  })

  it('directory-missing variant states only the record and branch remain', () => {
    const text = discardMissingConfirmText({
      code: 'WORKTREE_MISSING',
      message: 'directory does not exist',
      worktree_path: 'C:/wt/abc123',
    })
    expect(text).toContain('C:/wt/abc123')
    expect(text).toContain('不影响主工作区')
    expect(text).not.toContain('强制删除')
  })

  it('no evidence gets the cautious wording covering both halves', () => {
    const text = discardMissingConfirmText({
      code: 'WORKTREE_MISSING',
      message: 'incomplete',
    })
    expect(text).toContain('不可恢复')
    expect(text).toContain('若仍在')
  })
})

describe('confirm and result texts', () => {
  it('merge confirm discloses the auto-commit of dirty files and the conflict refusal', () => {
    const text = mergeConfirmText(INFO)
    expect(text).toContain('alkaid/abc123')
    expect(text).toContain('main')
    expect(text).toContain('2 个未提交文件')
    expect(text).toContain('自动提交')
    expect(text).toContain('冲突')
  })

  it('merge confirm states a clean worktree when nothing is dirty', () => {
    expect(mergeConfirmText({ ...INFO, dirty_files: [] })).toContain('没有未提交文件')
  })

  it('discard confirm states the loss is unrecoverable and counts dirty files', () => {
    const text = discardConfirmText(INFO)
    expect(text).toContain('不可恢复')
    expect(text).toContain('2 个未提交文件')
    expect(text).toContain('alkaid/abc123')
  })

  it('merge result distinguishes a landed merge from nothing-to-merge', () => {
    const landed: WorktreeMergeResponse = {
      merged: true,
      merge_commit: 'c1',
      auto_committed_files: ['notes.txt'],
      changed_files: ['notes.txt', 'src/a.py'],
    }
    expect(mergeResultText(landed)).toContain('2 个文件变更')
    expect(mergeResultText(landed)).toContain('自动提交了 1 个')
    expect(mergeResultText({ merged: false, reason: 'nothing-to-merge' })).toContain(
      '没有需要合并的改动',
    )
  })

  it('discard result names the branch that went away', () => {
    expect(discardResultText('alkaid/dead00')).toContain('alkaid/dead00')
  })
})

describe('isIsolatedThread', () => {
  it('only an active binding isolates a thread row', () => {
    expect(isIsolatedThread({ worktree_status: 'active' })).toBe(true)
    expect(isIsolatedThread({ worktree_status: null })).toBe(false)
    expect(isIsolatedThread({ worktree_status: 'merged' })).toBe(false)
    expect(isIsolatedThread({})).toBe(false)
  })
})
