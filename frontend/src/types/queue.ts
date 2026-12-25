/**
 * The backend thread queue's row shape (`thread_queue` in
 * `alkaid/runtime/storage.py`), mirrored by hand. The queue lives on the
 * server: these rows are what `GET /api/threads/{id}/queue` lists and what
 * the queue.* events keep in step, so a refresh or a restart never loses a
 * waiting task.
 */

import type { PermissionMode } from './api'

export type QueueKind = 'after_run' | 'steer'

export interface PendingQueueItem {
  item_id: string
  thread_id: string
  kind: QueueKind
  target_run_id: string | null
  task: string
  permission_mode: PermissionMode | null
  model_profile: string | null
  status: string
  created_at: number
  updated_at: number | null
  /**
   * True while the server stopped auto-dispatching this row over
   * repeated budget refusals (only the queue listing reports it; rows
   * rebuilt from events default to false until the next pull).
   */
  blocked?: boolean
}
