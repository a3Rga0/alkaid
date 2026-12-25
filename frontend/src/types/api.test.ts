import { describe, expect, it } from 'vitest'
import { asRunStatus } from './api'
import { isRunActive } from '../state/reducer'

describe('asRunStatus', () => {
  it('passes the six known statuses through unchanged', () => {
    for (const status of ['running', 'awaiting_approval', 'completed', 'failed', 'cancelled', 'refused'] as const) {
      expect(asRunStatus(status)).toBe(status)
    }
  })

  it('maps an unknown status to failed, not running', () => {
    // 后端新增的终态（或任何未知字符串）不能伪装成 running。
    expect(asRunStatus('timed_out')).toBe('failed')
    expect(asRunStatus('some_future_terminal')).toBe('failed')
    expect(asRunStatus('')).toBe('failed')
  })

  it('an unknown status unlocks the composer (the safe direction)', () => {
    expect(isRunActive(asRunStatus('timed_out'))).toBe(false)
    expect(isRunActive(asRunStatus('running'))).toBe(true)
  })
})