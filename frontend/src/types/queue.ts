import type { PermissionMode } from './api'

export interface TaskQueueItem {
  id: string
  threadId: string
  task: string
  mode: PermissionMode
  modelProfile?: string
}
