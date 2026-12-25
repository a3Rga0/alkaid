/**
 * Pure presentation logic for snapshot restores: the result banner (counts,
 * partial-failure tone, undo action), the 409 message branches, and the
 * single-file undo availability rules. Kept free of React so every branch
 * is testable without a renderer.
 */

import type { Banner } from '../state/store'
import type { SnapshotRestoreResponse } from '../types/api'

/**
 * The banner for a finished restore. Success shows restored/deleted counts;
 * any skipped file is a partial failure and must never render as success.
 * When the server took a pre-restore snapshot, the banner carries an undo
 * action that restores it, so the "reversible rollback" promise is one
 * click instead of an unreachable id.
 */
export function restoreSuccessBanner(
  result: SnapshotRestoreResponse,
  undo: () => void,
): Banner {
  const counts = [`恢复 ${result.restored_files} 个文件`]
  if (result.deleted_files > 0) counts.push(`删除 ${result.deleted_files} 个文件`)
  if (result.skipped_files > 0) counts.push(`跳过 ${result.skipped_files} 个文件`)
  const partial = result.skipped_files > 0
  const banner: Banner = partial
    ? {
        tone: 'error',
        text:
          `回滚部分失败：${counts.join('，')}。被占用或校验失败的文件未恢复，` +
          '请关闭占用它的程序后重试。',
      }
    : {
        tone: 'info',
        text: `已回滚：${counts.join('，')}。`,
      }
  if (result.pre_restore_snapshot_id !== null) {
    banner.action = { label: '撤销本次回滚', run: undo }
  }
  return banner
}

/**
 * The message for a 409 refusal, branched on the server's detail text:
 * each guard refusal has its own remedy, and the fallback stays generic.
 */
export function restoreConflictText(detail: string): string {
  if (detail.includes('a run is active')) {
    return '回滚被拒绝：该工作区有正在执行的任务，请先取消任务再试。'
  }
  if (detail.includes('a background task')) {
    return '回滚被拒绝：该工作区有仍在运行的后台任务，请先在任务面板停止它再试。'
  }
  if (detail.includes('another workspace')) {
    return '回滚被拒绝：该快照不属于当前工作区。'
  }
  return '回滚被拒绝：该工作区有正在执行的任务或后台进程，请先停止再试。'
}

/**
 * Why the per-file undo of one change is unavailable, or null when it is
 * ready. A truncated snapshot cannot prove a listed file was captured (or
 * absent) at snapshot time, so its single-file undo stays disabled instead
 * of failing server-side with a raw refusal.
 */
export function singleFileUndoBlockReason(
  snapshot: { status: string } | null,
): string | null {
  if (snapshot === null) {
    return '此轮没有快照（内存模式或旧版本记录），无法回滚该文件'
  }
  if (snapshot.status !== 'ok') {
    return '此轮快照不完整，无法证明该文件在快照时的状态，单文件回滚不可用'
  }
  return null
}
