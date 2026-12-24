import type React from 'react'
import { useEffect, useState } from 'react'
import type { UsageResponse } from '../types/api'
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
          <p>统计已完成任务的模型 token 消耗，数据来自本地事件日志。</p>
        </div>
        <button className="btn" disabled={loading} onClick={() => void refresh()}>{loading ? '刷新中…' : '刷新'}</button>
      </header>
      {error !== null && <div className="panel-message error" role="alert">{error}</div>}
      {data === null ? <p className="panel-loading">正在加载用量数据…</p> : (
        <>
          <div className="usage-card-grid">
            <UsageCard label="已完成任务" value={data.totals.completed_runs} suffix="次" />
            <UsageCard label="输入 Tokens" value={data.totals.input_tokens} />
            <UsageCard label="输出 Tokens" value={data.totals.output_tokens} />
            <UsageCard label="总 Tokens" value={data.totals.total_tokens} />
          </div>
          <section className="settings-card usage-recent">
            <h2>最近完成任务</h2>
            {data.recent_runs.length === 0 ? <p className="settings-description">还没有已完成的任务记录。</p> : (
              <div className="usage-list">
                {[...data.recent_runs].reverse().map((item) => (
                  <div className="usage-row" key={item.run_id}>
                    <code title={item.run_id}>{item.run_id}</code>
                    <span>{formatUsage(item.usage)}</span>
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

function UsageCard({ label, value, suffix = '' }: { label: string; value: number; suffix?: string }): React.JSX.Element {
  return <article className="usage-stat-card"><span>{label}</span><strong>{value.toLocaleString('zh-CN')}{suffix}</strong></article>
}
