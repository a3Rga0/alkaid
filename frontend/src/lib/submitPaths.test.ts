import { describe, expect, it } from 'vitest'
import { ApiError } from '../api/rest'
import { classifySendFailure, enqueuedFallbackBanner, sendErrorText, submitAction } from './submitPaths'

describe('classifySendFailure: the 409 enqueue fallback decision', () => {
  it('a 409 from the busy guard classifies as busy (the task can be queued)', () => {
    const failure = classifySendFailure(new ApiError(409, 'a run is already active'))
    expect(failure.kind).toBe('busy')
    expect(failure.message).toContain('排队')
  })

  it('any other status is an ordinary error to report', () => {
    const failure = classifySendFailure(new ApiError(502, 'bad gateway'))
    expect(failure).toEqual({ kind: 'error', message: 'bad gateway' })
  })

  it('non-ApiError throwables degrade to their string form', () => {
    expect(classifySendFailure(new Error('network down'))).toEqual({
      kind: 'error',
      message: 'network down',
    })
    expect(classifySendFailure('boom')).toEqual({ kind: 'error', message: 'boom' })
  })

  it('the busy banner explains the fallback; the error banner prefixes the reason', () => {
    expect(enqueuedFallbackBanner().tone).toBe('info')
    expect(sendErrorText('nope')).toBe('发送失败：nope')
  })
})

describe('submitAction: the in-flight re-entry guard', () => {
  it('an idle thread with no POST in flight sends directly', () => {
    expect(submitAction(false, false)).toBe('send')
  })

  it('a live run parks the task in the queue', () => {
    expect(submitAction(true, false)).toBe('enqueue')
  })

  it('a re-entrant press during the createRun POST drops instead of enqueueing', () => {
    // 首个 POST 未返回时再按 Enter：同一文本既在发送又被入队 = 执行两次。
    expect(submitAction(false, true)).toBe('drop')
  })

  it('in-flight wins over a live run: the guard still drops the duplicate', () => {
    expect(submitAction(true, true)).toBe('drop')
  })
})
