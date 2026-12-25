import type React from 'react'
import { useEffect, useState } from 'react'
import type { UsageGroup, UsageResponse } from '../types/api'
import { formatCost, formatTokens } from '../lib/budget'
import { formatUsage } from '../lib/format'

export function UsagePanel(props: {
  data: UsageResponse | null
  onClose: () => void
  onRefresh: () => Promise<void>
}): React.JSX.Element {
  const { data, onClose, onRefresh } = props
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)

  const refresh = async (): Promise<void> => {
    setLoading(true); setError(null)
    try { await onRefresh() }
    catch (err) { setError(err instanceof Error ? err.message : String(err)) }
    finally { setLoading(false) }
  }

  useEffect(() => {
    void onRefresh().catch((err: unknown) => setError(err instanceof Error ? err.message : String(err)))
  }, [onRefresh])

  return (
    <div className="management-page">
      <header className="management-head">
        <div>
          <button className="text-back" onClick={onClose}>← 返回对话</button>
          <h1>用量统计</h1>
          <p>统计各任务的模型 token 与费用消耗；失败/取消的任务同样计费，数据来自本地事件日志。</p>
        </div>
        <button className="btn" disabled={loading} onClick={() => void refresh()}>{loading ? '刷新中…' : '刷新'}</button>
      </header>
      {error !== null && <div className="panel-message error" role="alert">{error}</div>}
      {data === null ? <p className="panel-loading">正在加载用量数据…</p> : (
        <>
          <div className="usage-card-grid">
            <UsageCard label="已完成任务" value={data.totals.completed_runs} suffix="次" />
            <UsageCard label="失败/取消任务" value={data.totals.failed_runs} suffix="次" />
            <UsageCard label="输入 Tokens" value={formatTokens(data.totals.input_tokens)} />
            <UsageCard label="输出 Tokens" value={formatTokens(data.totals.output_tokens)} />
            <UsageCard label="总 Tokens" value={formatTokens(data.totals.total_tokens)} />
            <UsageCard label="总成本" value={formatCost(data.totals.cost_usd)} />
          </div>
          <GroupSection title="按模型分组" groups={data.by_model} />
          <GroupSection title="按会话分组" groups={data.by_thread} />
          <section className="settings-card usage-recent">
            <h2>最近任务</h2>
            {data.recent_runs.length === 0 ? <p className="settings-description">还没有任务记录。</p> : (
              <div className="usage-list">
                {[...data.recent_runs].reverse().map((item) => (
                  <div className="usage-row" key={item.run_id}>
                    <code title={item.run_id}>{item.run_id}</code>
                    <span className="usage-row-model">{item.model ?? '—'}</span>
                    <span>
                      {item.type === 'run.completed' ? '' : '（未完成）'}
                      {item.usage === null ? '无用量' : formatUsage(item.usage)}
                    </span>
                    <span className="usage-row-cost" title="估算成本">{formatCost(item.cost_usd)}</span>
                  </div>
                ))}
              </div>
            )}
          </section>
        </>
      )}
    </div>
  )
}

function UsageCard({ label, value, suffix = '' }: { label: string; value: string | number; suffix?: string }): React.JSX.Element {
  return (
    <article className="usage-stat-card">
      <span>{label}</span>
      <strong>{typeof value === 'number' ? value.toLocaleString('zh-CN') : value}{suffix}</strong>
    </article>
  )
}

function GroupSection({
  title,
  groups,
}: {
  title: string
  groups: Record<string, UsageGroup>
}): React.JSX.Element | null {
  const names = Object.keys(groups)
  if (names.length === 0) return null
  return (
    <section className="settings-card usage-recent">
      <h2>{title}</h2>
      <div className="usage-list">
        {names.map((name) => {
          const group = groups[name]
          if (group === undefined) return null
          return (
            <div className="usage-row" key={name}>
              <code title={name}>{name}</code>
              <span>{group.runs} 次</span>
              <span>{formatTokens(group.total_tokens)} tokens</span>
              <span className="usage-row-cost" title="估算成本">{formatCost(group.cost_usd)}</span>
            </div>
          )
        })}
      </div>
    </section>
  )
}
