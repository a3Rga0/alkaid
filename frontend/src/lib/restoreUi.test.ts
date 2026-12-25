import { describe, expect, it } from 'vitest'
import { restoreConflictText, restoreSuccessBanner, singleFileUndoBlockReason } from './restoreUi'
import type { SnapshotRestoreResponse } from '../types/api'

function restoreResult(over: Partial<SnapshotRestoreResponse> = {}): SnapshotRestoreResponse {
  return {
    restore_id: 'res-1',
    pre_restore_snapshot_id: 'pre-1',
    restored_files: 2,
    deleted_files: 1,
    skipped_files: 0,
    ...over,
  }
}

describe('restoreSuccessBanner', () => {
  it('a clean restore shows the counts and an undo action for the pre-restore snapshot', () => {
    const banner = restoreSuccessBanner(restoreResult(), () => undefined)
    expect(banner.tone).toBe('info')
    expect(banner.text).toContain('恢复 2 个文件')
    expect(banner.text).toContain('删除 1 个文件')
    expect(banner.text).not.toContain('跳过')
    expect(banner.action?.label).toBe('撤销本次回滚')
  })

  it('skipped files render as a partial failure, never as success', () => {
    const banner = restoreSuccessBanner(restoreResult({ skipped_files: 3 }), () => undefined)
    expect(banner.tone).toBe('error')
    expect(banner.text).toContain('恢复 2 个文件')
    expect(banner.text).toContain('删除 1 个文件')
    expect(banner.text).toContain('跳过 3 个文件')
    // the rollback is still reversible even when it partially failed
    expect(banner.action?.label).toBe('撤销本次回滚')
  })

  it('without a pre-restore snapshot there is nothing to undo', () => {
    const banner = restoreSuccessBanner(
      restoreResult({ pre_restore_snapshot_id: null }),
      () => undefined,
    )
    expect(banner.action).toBeUndefined()
  })
})

describe('restoreConflictText', () => {
  it('branches each server refusal to its own remedy', () => {
    expect(restoreConflictText('a run is active in this workspace; cancel it first')).toContain(
      '取消任务',
    )
    expect(
      restoreConflictText('a background task is still running in this workspace; stop it first'),
    ).toContain('后台任务')
    expect(restoreConflictText('snapshot belongs to another workspace')).toContain(
      '不属于当前工作区',
    )
  })

  it('unknown refusals fall back to the generic guidance', () => {
    expect(restoreConflictText('some future guard')).toBe(
      '回滚被拒绝：该工作区有正在执行的任务或后台进程，请先停止再试。',
    )
  })
})

describe('singleFileUndoBlockReason', () => {
  it('blocks without a snapshot and on truncated snapshots, allows ok ones', () => {
    expect(singleFileUndoBlockReason(null)).toContain('没有快照')
    expect(singleFileUndoBlockReason({ status: 'truncated' })).toContain('不完整')
    expect(singleFileUndoBlockReason({ status: 'ok' })).toBeNull()
  })
})
