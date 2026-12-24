import { describe, expect, it } from 'vitest'
import type { RunDetail } from '../types/api'
import { isOrphanRun } from './runLiveness'

function detail(status: string, active?: boolean): RunDetail {
  return { run_id: 'r1', thread_id: 't1', task: 'test', status, created_at: 1, ended_at: null, active }
}

describe('isOrphanRun', () => {
  it('detects non-live executor rows even when status is running or awaiting', () => {
    expect(isOrphanRun(detail('running', false))).toBe(true)
    expect(isOrphanRun(detail('awaiting_approval', false))).toBe(true)
  })

  it('keeps true active and terminal runs on their normal paths', () => {
    expect(isOrphanRun(detail('running', true))).toBe(false)
    expect(isOrphanRun(detail('completed', false))).toBe(false)
    expect(isOrphanRun(detail('cancelled', false))).toBe(false)
    expect(isOrphanRun(detail('running'))).toBe(false)
  })
})
