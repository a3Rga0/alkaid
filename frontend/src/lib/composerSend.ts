/**
 * Pure state helpers for the composer's send path: the draft snapshot check
 * that preserves text typed while a send is in flight, and the per-thread
 * in-flight lock so a slow request on one thread never blocks another.
 */

/**
 * Whether the draft may be cleared after a successful send: only when the
 * textarea still holds exactly what was submitted. Anything typed since is a
 * newer draft and must survive.
 */
export function draftStillMatches(current: string, submitted: string): boolean {
  return current === submitted
}

/** Per-thread in-flight lock; the stored symbol is the owner's token. */
export type ThreadSendLock = Map<string, symbol>

/**
 * Acquire the send lock for `threadId`. Returns an ownership token, or null
 * when that thread already has a send in flight.
 */
export function acquireThreadSend(lock: ThreadSendLock, threadId: string): symbol | null {
  if (lock.has(threadId)) return null
  const token = Symbol(threadId)
  lock.set(threadId, token)
  return token
}

/**
 * Release the send lock for `threadId` only when this acquisition still owns
 * it. Returns whether the lock was actually cleared.
 */
export function releaseThreadSend(lock: ThreadSendLock, threadId: string, token: symbol | null): boolean {
  if (token === null || lock.get(threadId) !== token) return false
  lock.delete(threadId)
  return true
}
