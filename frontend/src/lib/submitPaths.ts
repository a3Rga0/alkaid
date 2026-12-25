/**
 * Pure classification of a failed direct run start, shared by the send
 * paths. A 409 means the server's own busy guard refused the start even
 * though this tab's view considered the thread idle (another tab holds a
 * live run) - the task is not lost, it can be parked in the durable
 * queue instead, so the caller falls back to enqueue and reconciles the
 * view. Anything else is an ordinary error to report.
 */

import { ApiError } from '../api/rest'

export type SendFailure =
  | { kind: 'busy'; message: string }
  | { kind: 'error'; message: string }

const BUSY_TEXT =
  '该会话已有进行中的任务（可能在其他标签页），本次发送已改为排队；任务结束后会自动开始。'
const ERROR_PREFIX = '发送失败'

export function classifySendFailure(err: unknown): SendFailure {
  if (err instanceof ApiError && err.status === 409) {
    return { kind: 'busy', message: BUSY_TEXT }
  }
  return { kind: 'error', message: err instanceof Error ? err.message : String(err) }
}

export function sendErrorText(message: string): string {
  return `${ERROR_PREFIX}：${message}`
}

/** The banner shown after a 409 fallback successfully parked the task. */
export function enqueuedFallbackBanner(): { tone: 'info'; text: string } {
  return { tone: 'info', text: BUSY_TEXT }
}

/**
 * The submit-path decision for one Enter press. A live run parks the task
 * in the durable queue; but an in-flight createRun POST means this draft is
 * already being sent, so a re-entrant press must drop - enqueueing it would
 * run the same text twice (once live, once from the queue).
 */
export type SubmitAction = 'send' | 'enqueue' | 'drop'

export function submitAction(hasLiveRun: boolean, inFlight: boolean): SubmitAction {
  if (inFlight) return 'drop'
  return hasLiveRun ? 'enqueue' : 'send'
}
