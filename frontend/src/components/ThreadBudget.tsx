import type React from 'react'
import { useEffect, useRef, useState } from 'react'
import type { ThreadBudgetResponse } from '../types/api'
import { budgetStatusText, formatCost, formatTokens, parseBudgetForm } from '../lib/budget'

/**
 * The thread's spend budget entry: current effective ceiling, accumulated
 * spend, and an inline editor for the thread's own override. Rendered at
 * the top of the conversation, collapsed by default.
 */
export function ThreadBudget(props: {
  data: ThreadBudgetResponse | null
  busy: boolean
  onSave: (budget: { max_total_tokens: number | null; max_cost_usd: number | null }) => Promise<void>
  onClear: () => Promise<void>
}): React.JSX.Element | null {
  const { data, busy, onSave, onClear } = props
  const [open, setOpen] = useState(false)
  const [tokens, setTokens] = useState('')
  const [cost, setCost] = useState('')
  const [error, setError] = useState<string | null>(null)
  // The last values pushed from the server: a refresh that lands while
  // the user is mid-edit must not clobber their input, so each field is
  // only reset while it still holds the previously synced value (the
  // dirty-marker pattern).
  const synced = useRef({ tokens: '', cost: '' })

  useEffect(() => {
    const nextTokens = data?.budget?.max_total_tokens != null ? String(data.budget.max_total_tokens) : ''
    const nextCost = data?.budget?.max_cost_usd != null ? String(data.budget.max_cost_usd) : ''
    setTokens((current) => (current === synced.current.tokens ? nextTokens : current))
    setCost((current) => (current === synced.current.cost ? nextCost : current))
    synced.current = { tokens: nextTokens, cost: nextCost }
    setError(null)
  }, [data])

  if (data === null) return null
  const status = budgetStatusText(data.effective, data.spend)
  const overridden = data.budget !== null

  const save = async (event: React.FormEvent): Promise<void> => {
    event.preventDefault()
    setError(null)
    try {
      await onSave(parseBudgetForm(tokens, cost))
      setOpen(false)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  return (
    <details className="thread-budget" open={open} onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>
        <span>{status !== null ? status : '预算：未设置'}</span>
        <span className="thread-budget-spend" title="该会话累计消耗（含失败/取消任务）">
          已用 {formatTokens(data.spend.total_tokens)} tokens · {formatCost(data.spend.cost_usd)}
          {overridden ? ' · 会话级' : ''}
        </span>
      </summary>
      <form className="thread-budget-form" onSubmit={(event) => void save(event)}>
        {error !== null && <div className="panel-message error" role="alert">{error}</div>}
        <label className="settings-field">
          <span>Token 上限（留空＝不限）</span>
          <input value={tokens} onChange={(e) => setTokens(e.target.value)} inputMode="numeric" placeholder="例如 200000" />
        </label>
        <label className="settings-field">
          <span>费用上限（美元，留空＝不限）</span>
          <input value={cost} onChange={(e) => setCost(e.target.value)} inputMode="decimal" placeholder="例如 5" />
        </label>
        <div className="form-actions">
          <button type="submit" className="btn primary small" disabled={busy}>保存预算</button>
          <button
            type="button"
            className="btn small"
            disabled={busy || !overridden}
            onClick={() => {
              void onClear().then(() => setOpen(false)).catch((err: unknown) =>
                setError(err instanceof Error ? err.message : String(err)),
              )
            }}
          >
            清除会话预算
          </button>
        </div>
        <p className="settings-description">会话预算优先于全局默认预算；两项都留空＝沿用全局设置。</p>
      </form>
    </details>
  )
}
