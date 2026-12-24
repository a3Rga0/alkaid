import type { RunDetail } from '../types/api'

/** A row saying live while this server process no longer holds its task. */
export function isOrphanRun(detail: RunDetail): boolean {
  const live = detail.status === 'running' || detail.status === 'awaiting_approval'
  return live && detail.active === false
}
