import { describe, expect, it } from 'vitest'
import { acquireThreadSend, draftStillMatches, releaseThreadSend } from './composerSend'

describe('draftStillMatches: clearing only the submitted draft', () => {
  it('clears when the textarea still holds exactly what was submitted', () => {
    expect(draftStillMatches('fix the test', 'fix the test')).toBe(true)
  })

  it('keeps newer text typed while the request was in flight', () => {
    expect(draftStillMatches('next task', 'fix the test')).toBe(false)
  })

  it('keeps an emptied or edited draft as the user left it', () => {
    expect(draftStillMatches('', 'fix the test')).toBe(false)
    expect(draftStillMatches('fix the tests', 'fix the test')).toBe(false)
  })
})

describe('thread-scoped send lock', () => {
  it('blocks a second acquire for the same thread', () => {
    const lock = new Map<string, symbol>()
    const token = acquireThreadSend(lock, 'thread-a')
    expect(token).not.toBeNull()
    expect(acquireThreadSend(lock, 'thread-a')).toBeNull()
  })

  it('lets another thread send while the first thread has a send in flight', () => {
    const lock = new Map<string, symbol>()
    const tokenA = acquireThreadSend(lock, 'thread-a')
    const tokenB = acquireThreadSend(lock, 'thread-b')
    expect(tokenA).not.toBeNull()
    expect(tokenB).not.toBeNull()
  })

  it('releasing one thread leaves another thread locked', () => {
    const lock = new Map<string, symbol>()
    const tokenA = acquireThreadSend(lock, 'thread-a')
    acquireThreadSend(lock, 'thread-b')

    expect(releaseThreadSend(lock, 'thread-a', tokenA)).toBe(true)
    expect(acquireThreadSend(lock, 'thread-a')).not.toBeNull()
    expect(acquireThreadSend(lock, 'thread-b')).toBeNull()
  })

  it('a stale release does not clear the current owner of the thread lock', () => {
    const lock = new Map<string, symbol>()
    const first = acquireThreadSend(lock, 'thread-a')
    expect(releaseThreadSend(lock, 'thread-a', first)).toBe(true)
    const second = acquireThreadSend(lock, 'thread-a')

    expect(releaseThreadSend(lock, 'thread-a', first)).toBe(false)
    expect(acquireThreadSend(lock, 'thread-a')).toBeNull()
    expect(releaseThreadSend(lock, 'thread-a', second)).toBe(true)
    expect(acquireThreadSend(lock, 'thread-a')).not.toBeNull()
  })

  it('releasing a thread that was never locked is a no-op', () => {
    const lock = new Map<string, symbol>()
    const token = Symbol('thread-a')
    expect(releaseThreadSend(lock, 'thread-a', token)).toBe(false)
    expect(releaseThreadSend(lock, 'thread-a', null)).toBe(false)
  })
})
