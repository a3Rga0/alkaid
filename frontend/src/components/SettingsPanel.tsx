import type React from 'react'
import { useEffect, useState } from 'react'
import type { AppSettingsResponse, AppSettingsUpdate, PermissionMode } from '../types/api'
import { parseBudgetForm } from '../lib/budget'
import { FolderIcon } from './icons'

export function SettingsPanel(props: {
  data: AppSettingsResponse | null
  onClose: () => void
  onSave: (input: AppSettingsUpdate) => Promise<void>
  onRefresh: () => Promise<void>
  onPickFolder: (initialPath?: string) => Promise<string | null>
  onOpenModels: () => void
}): React.JSX.Element {
  const { data, onClose, onSave, onRefresh, onPickFolder, onOpenModels } = props
  const [mode, setMode] = useState<PermissionMode>('default')
  const [workspace, setWorkspace] = useState('')
  const [budgetTokens, setBudgetTokens] = useState('')
  const [budgetCost, setBudgetCost] = useState('')
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (data === null) return
    setMode(data.settings.permission_mode)
    setWorkspace(data.settings.workspace)
    setBudgetTokens(
      data.settings.budget?.max_total_tokens != null
        ? String(data.settings.budget.max_total_tokens)
        : '',
    )
    setBudgetCost(
      data.settings.budget?.max_cost_usd != null
        ? String(data.settings.budget.max_cost_usd)
        : '',
    )
  }, [data])

  useEffect(() => { void onRefresh().catch(() => undefined) }, [onRefresh])

  const save = async (event: React.FormEvent): Promise<void> => {
    event.preventDefault()
    setBusy(true); setMessage(null); setError(null)
    try {
      const budget = parseBudgetForm(budgetTokens, budgetCost)
      await onSave({
        permission_mode: mode,
        workspace: workspace.trim(),
        budget:
          budget.max_total_tokens === null && budget.max_cost_usd === null
            ? null
            : budget,
      })
      setMessage('设置已保存，对之后创建的新任务或新会话生效。')
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="management-page settings-page">
      <header className="management-head">
        <div>
          <button className="text-back" onClick={onClose}>← 返回对话</button>
          <h1>设置</h1>
          <p>管理新会话和新任务的默认值；已有会话的工作区保持不变。</p>
        </div>
      </header>
      {error !== null && <div className="panel-message error" role="alert">{error}</div>}
      {message !== null && <div className="panel-message" role="status">{message}</div>}
      {data === null ? <p className="panel-loading">正在加载设置…</p> : (
        <form className="settings-card" onSubmit={(event) => void save(event)}>
          <section className="settings-section">
            <h2>模型与密钥</h2>
            <p className="settings-description">模型厂家、模型 ID、接口地址和密钥请统一在模型档案中管理。</p>
            <div className="settings-summary-row">
              <div><strong>模型档案</strong><span>当前环境模型：{data.settings.model} · API Key {data.settings.api_key_set ? `已配置（尾号 ${data.settings.api_key_tail}）` : '未配置'}</span></div>
              <button type="button" className="btn" onClick={onOpenModels}>前往模型管理</button>
            </div>
          </section>

          <section className="settings-section">
            <h2>任务默认权限</h2>
            <label className="settings-field">
              <span>默认权限模式</span>
              <select value={mode} onChange={(e) => setMode(e.target.value as PermissionMode)}>
                <option value="default">每次审批（default）</option>
                <option value="accept-edits">自动接受编辑（accept-edits）</option>
                <option value="yolo">全自动（yolo）</option>
              </select>
            </label>
            <p className="settings-description">输入框旁手动选择的权限模式会优先用于发送的任务。</p>
          </section>

          <section className="settings-section">
            <h2>默认工作区</h2>
            <div className="settings-field">
              <span>新会话默认目录</span>
              <div className="workspace-setting-row">
                <input value={workspace} onChange={(e) => setWorkspace(e.target.value)} required />
                <button
                  type="button"
                  className="btn"
                  onClick={() => void onPickFolder(workspace || undefined).then((selected) => {
                    if (selected !== null) setWorkspace(selected)
                  })}
                ><FolderIcon size={14} />选择</button>
              </div>
            </div>
            <p className="settings-description">只影响之后新建且未指定项目目录的会话，旧会话绑定不变。</p>
          </section>

          <section className="settings-section">
            <h2>全局默认预算</h2>
            <div className="form-grid">
              <label className="settings-field">
                <span>Token 上限（可选）</span>
                <input
                  value={budgetTokens}
                  onChange={(e) => setBudgetTokens(e.target.value)}
                  placeholder="例如 200000"
                  inputMode="numeric"
                />
              </label>
              <label className="settings-field">
                <span>费用上限（美元，可选）</span>
                <input
                  value={budgetCost}
                  onChange={(e) => setBudgetCost(e.target.value)}
                  placeholder="例如 5"
                  inputMode="decimal"
                />
              </label>
            </div>
            <p className="settings-description">
              未单独设置预算的会话沿用这里的上限；会话自己的预算（会话页顶部）优先。两项都留空＝不限制。
            </p>
          </section>

          <div className="settings-meta">
            <span>密钥尾号：{data.settings.api_key_set ? data.settings.api_key_tail : '未设置'}</span>
            <span>数据库：{data.settings.db_path}</span>
          </div>
          <div className="form-actions">
            <button type="submit" className="btn primary" disabled={busy}>{busy ? '保存中…' : '保存设置'}</button>
          </div>
        </form>
      )}
    </div>
  )
}
