import type React from 'react'
import { useEffect, useRef, useState } from 'react'
import type { ApprovalDecision } from '../types/api'
import type { ApprovalItem, ToolCallView } from '../state/reducer'
import { ShieldIcon } from './icons'

/**
 * The approval round-trip: one card per `approval.required`, one row per
 * pending call. Decisions are submitted as a single batch POST; unanswered
 * calls are denied by the backend, so every row gets an explicit choice.
 * After the fact the card collapses to a summary — decisions the client sent
 * itself are shown verbatim, replayed ones are inferred from tool activity
 * (a denied call never produces `tool.started`).
 */
const SUBMIT_REENABLE_MS = 3000
/**
 * How long the buttons stay locked after a submit. The card folds into its
 * answered summary as soon as the store takes the receipt; a failed
 * round-trip leaves it pending, so the guard releases itself instead of
 * locking the user out of retrying.
 */

export function ApprovalCard(props: {
  item: ApprovalItem
  toolCalls: Record<string, ToolCallView>
  onSubmit: (decisions: ApprovalDecision[]) => void
}): React.JSX.Element {
  const { item, toolCalls, onSubmit } = props
  const [choices, setChoices] = useState<Record<string, 'allow' | 'deny'>>({})
  const [remember, setRemember] = useState<Record<string, boolean>>({})
  const [submitting, setSubmitting] = useState(false)
  const reenableRef = useRef<number | null>(null)

  useEffect(() => {
    return () => {
      if (reenableRef.current !== null) window.clearTimeout(reenableRef.current)
    }
  }, [])

  useEffect(() => {
    if (item.end !== null) setSubmitting(false)
  }, [item.end])

  const submit = (decisions: ApprovalDecision[]): void => {
    if (submitting) return
    setSubmitting(true)
    onSubmit(decisions)
    if (reenableRef.current !== null) window.clearTimeout(reenableRef.current)
    reenableRef.current = window.setTimeout(() => setSubmitting(false), SUBMIT_REENABLE_MS)
  }

  if (item.end === 'run-ended') {
    return (
      <div className="approval answered">
        <ShieldIcon size={14} />
        <span className="approval-title">审批未作答</span>
        <span className="approval-decision deny">任务已结束</span>
      </div>
    )
  }

  if (item.end === 'answered') {
    return (
      <div className="approval answered">
        <ShieldIcon size={14} />
        <span className="approval-title">审批</span>
        <div className="approval-summary">
          {item.calls.map((call) => {
            const decision =
              item.submitted?.find((d) => d.tool_call_id === call.tool_call_id)?.decision ??
              inferDecision(toolCalls[call.tool_call_id])
            return (
              <span key={call.tool_call_id} className={`approval-decision ${decision}`}>
                {call.tool} · {decision === 'allow' ? '已允许' : '已拒绝'}
                {item.submitted === null ? '（推断）' : ''}
              </span>
            )
          })}
        </div>
      </div>
    )
  }

  const choose = (toolCallId: string, decision: 'allow' | 'deny'): void => {
    setChoices((prev) => ({ ...prev, [toolCallId]: decision }))
  }
  const toggleRemember = (toolCallId: string): void => {
    setRemember((prev) => ({ ...prev, [toolCallId]: !prev[toolCallId] }))
  }

  const build = (all: 'allow' | 'deny'): ApprovalDecision[] =>
    item.calls.map((call) => {
      const decision = all === 'deny' ? 'deny' : choices[call.tool_call_id] ?? 'allow'
      return {
        tool_call_id: call.tool_call_id,
        decision,
        ...(decision === 'allow' && (remember[call.tool_call_id] ?? false) ? { remember: true } : {}),
      }
    })

  return (
    <div className="approval pending">
      <div className="approval-title">
        <ShieldIcon size={15} />
        需要审批
      </div>
      {item.calls.map((call) => (
        <div key={call.tool_call_id} className="approval-call">
          <div className="approval-call-head">
            <code>{call.tool}</code>
          </div>
          {call.reason !== '' && <div className="approval-reason">{call.reason}</div>}
          <details className="tool-detail">
            <summary>入参</summary>
            <pre>{JSON.stringify(call.args, null, 2)}</pre>
          </details>
          <div className="approval-controls">
            <label>
              <input
                type="radio"
                name={`dec-${item.interruptId}-${call.tool_call_id}`}
                checked={(choices[call.tool_call_id] ?? 'allow') === 'allow'}
                onChange={() => choose(call.tool_call_id, 'allow')}
              />
              允许
            </label>
            <label>
              <input
                type="radio"
                name={`dec-${item.interruptId}-${call.tool_call_id}`}
                checked={choices[call.tool_call_id] === 'deny'}
                onChange={() => choose(call.tool_call_id, 'deny')}
              />
              拒绝
            </label>
            <label className={(choices[call.tool_call_id] ?? 'allow') === 'allow' ? '' : 'disabled'}>
              <input
                type="checkbox"
                checked={remember[call.tool_call_id] ?? false}
                onChange={() => toggleRemember(call.tool_call_id)}
              />
              总是允许
            </label>
          </div>
        </div>
      ))}
      <div className="approval-actions">
        <button
          className="btn primary"
          onClick={() => submit(build('allow'))}
          disabled={submitting}
        >
          提交
        </button>
        <button
          className="btn danger"
          onClick={() => submit(build('deny'))}
          disabled={submitting}
        >
          全部拒绝
        </button>
      </div>
    </div>
  )
}

function inferDecision(tc: ToolCallView | undefined): 'allow' | 'deny' {
  if (tc === undefined) return 'deny'
  return tc.status === 'proposed' ? 'deny' : 'allow'
}
