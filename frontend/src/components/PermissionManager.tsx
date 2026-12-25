import type React from 'react'
import { useEffect, useState } from 'react'
import type { PermissionRule, PermissionRuleInput, PermissionsResponse, RememberedEntry } from '../types/api'
import { LightbulbIcon, PlusIcon, ShieldIcon, TrashIcon } from './icons'

type Effect = 'allow' | 'ask' | 'deny'
type Dimension = 'command_prefix' | 'path_glob' | 'env_var' | 'domain_glob'

const DIMENSION_LABELS: Record<Dimension, string> = {
  command_prefix: '命令前缀',
  path_glob: '路径匹配',
  env_var: '环境变量',
  domain_glob: '域名匹配',
}

const EFFECT_LABELS: Record<Effect, string> = {
  allow: '总是允许',
  ask: '需要审批',
  deny: '总是拒绝',
}

interface FormState {
  effect: Effect
  tool: string
  dimension: Dimension
  value: string
  note: string
}

const EMPTY_FORM: FormState = { effect: 'ask', tool: '', dimension: 'command_prefix', value: '', note: '' }

/** The form as a create-rule body: the one edited dimension rides its key. */
function toInput(form: FormState, value: string): PermissionRuleInput {
  const input: PermissionRuleInput = {
    effect: form.effect,
    tool: form.tool.trim() === '' ? '*' : form.tool.trim(),
    note: form.note.trim() === '' ? null : form.note.trim(),
  }
  if (form.dimension === 'command_prefix') input.command_prefix = value
  else if (form.dimension === 'path_glob') input.path_glob = value
  else if (form.dimension === 'env_var') input.env_var = value
  else input.domain_glob = value
  return input
}

function dimensionOf(rule: PermissionRule): { key: Dimension; value: string } | null {
  if (rule.command_prefix !== null) return { key: 'command_prefix', value: rule.command_prefix }
  if (rule.path_glob !== null) return { key: 'path_glob', value: rule.path_glob }
  if (rule.env_var !== null) return { key: 'env_var', value: rule.env_var }
  if (rule.domain_glob !== null) return { key: 'domain_glob', value: rule.domain_glob }
  return null
}

function entryKey(entry: RememberedEntry): string {
  return `${entry.tool}|${entry.path ?? ''}|${entry.command ?? ''}|${entry.domain ?? ''}`
}

export function PermissionManager(props: {
  data: PermissionsResponse | null
  onClose: () => void
  onRefresh: () => Promise<void>
  onAddRule: (input: PermissionRuleInput) => Promise<void>
  onRemoveRule: (ruleId: string) => Promise<void>
  onRemoveEntry: (entry: RememberedEntry) => Promise<void>
}): React.JSX.Element {
  const { data, onClose, onRefresh, onAddRule, onRemoveRule, onRemoveEntry } = props
  const [form, setForm] = useState<FormState>(EMPTY_FORM)
  const [showForm, setShowForm] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  useEffect(() => { void onRefresh() }, [onRefresh])

  const addRule = async (event: React.FormEvent): Promise<void> => {
    event.preventDefault()
    setError(null)
    setNotice(null)
    const value = form.value.trim()
    if (value === '') {
      setError('匹配条件的值不能为空。')
      return
    }
    setBusy(true)
    try {
      await onAddRule(toInput(form, value))
      setForm({ ...EMPTY_FORM, effect: form.effect })
      setShowForm(false)
      setNotice('规则已保存，下一次任务开始时生效。')
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  const removeRule = async (rule: PermissionRule): Promise<void> => {
    if (!window.confirm(`确定删除规则「${rule.id}」？下次任务起不再生效。`)) return
    setError(null)
    try {
      await onRemoveRule(rule.id)
      setNotice('规则已删除，下一次任务开始时生效。')
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  const removeEntry = async (entry: RememberedEntry): Promise<void> => {
    const pinned = entry.path !== null
      ? `路径 ${entry.path}`
      : entry.command !== null
        ? `命令 ${entry.command}`
        : entry.domain != null && entry.domain !== ''
          ? `域名 ${entry.domain}`
          : '整个工具'
    if (!window.confirm(`确定删除「${entry.tool}」的总是允许记录（${pinned}）？删除后相关操作会重新询问。`)) return
    setError(null)
    try {
      await onRemoveEntry(entry)
      setNotice('总是允许记录已删除，下一次任务开始时生效。')
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  return (
    <div className="management-page">
      <header className="management-head">
        <div>
          <button className="text-back" onClick={onClose}>← 返回对话</button>
          <h1>权限管理</h1>
          <p>管理总是允许记录与自定义规则；规则改动从下一次任务开始生效，进行中的任务不受影响。</p>
        </div>
        <button
          className="btn primary"
          onClick={() => { setShowForm((current) => !current); setError(null); setNotice(null) }}
        >
          {showForm ? '收起表单' : (<><PlusIcon size={14} />新建规则</>)}
        </button>
      </header>

      {error !== null && <div className="panel-message error" role="alert">{error}</div>}
      {notice !== null && <div className="panel-message" role="status">{notice}</div>}
      {data?.error != null && (
        <div className="panel-message error" role="alert">
          <span>权限配置加载失败：{data.error}</span>
          <button className="btn ghost small" onClick={() => { void onRefresh() }}>重试</button>
        </div>
      )}
      {data !== null && data.error == null && data.allow.length === 0 && data.rules.length === 0 && (
        <div className="panel-empty">
          <ShieldIcon size={24} />
          <h3>还没有自定义权限</h3>
          <p>审批时勾选「总是允许」会在这里生成记录；也可以新建规则，按命令前缀、路径、环境变量或域名放行或加闸。</p>
        </div>
      )}

      {showForm && (
        <form className="settings-card model-form" onSubmit={(event) => void addRule(event)}>
          <div className="card-title-row">
            <h2>新建规则</h2>
          </div>
          <div className="form-grid">
            <label className="settings-field">
              <span>效果 *</span>
              <select
                value={form.effect}
                onChange={(e) => setForm({ ...form, effect: e.target.value as Effect })}
              >
                <option value="allow">总是允许</option>
                <option value="ask">需要审批</option>
                <option value="deny">总是拒绝</option>
              </select>
            </label>
            <label className="settings-field">
              <span>限定工具（留空＝全部）</span>
              <input
                value={form.tool}
                onChange={(e) => setForm({ ...form, tool: e.target.value })}
                placeholder="例如 run_command、write_file，或 * "
              />
            </label>
          </div>
          <div className="form-grid">
            <label className="settings-field">
              <span>匹配维度 *</span>
              <select
                value={form.dimension}
                onChange={(e) => setForm({ ...form, dimension: e.target.value as Dimension, value: '' })}
              >
                {Object.entries(DIMENSION_LABELS).map(([key, label]) => (
                  <option value={key} key={key}>{label}</option>
                ))}
              </select>
            </label>
            <label className="settings-field">
              <span>匹配值 *</span>
              <input
                value={form.value}
                onChange={(e) => setForm({ ...form, value: e.target.value })}
                placeholder={
                  form.dimension === 'command_prefix'
                    ? '例如 pytest -q'
                    : form.dimension === 'path_glob'
                      ? '例如 src/** 或 **/.env*'
                      : form.dimension === 'env_var'
                        ? '例如 API_KEY'
                        : '例如 *.example.com'
                }
                required
              />
            </label>
          </div>
          <label className="settings-field">
            <span>备注（可选）</span>
            <input value={form.note} onChange={(e) => setForm({ ...form, note: e.target.value })} placeholder="这条规则的用途" />
          </label>
          <p className="perm-hint">
            危险命令与密钥文件（见下方内置策略）不可被任何规则放行；命令前缀按分词边界匹配（py 不会匹配 python）。
            域名匹配用于 Web 工具的 url 主机：web_fetch 记住的域名授权与 domain_glob 规则都走此维度。
          </p>
          <div className="form-actions">
            <button type="submit" className="btn primary" disabled={busy}>{busy ? '保存中…' : '保存规则'}</button>
          </div>
        </form>
      )}

      {data === null ? <p className="panel-loading">正在加载权限配置…</p> : data.error != null ? null : (
        <>
          {data.allow.length > 0 && (
            <section className="settings-card">
              <div className="card-title-row">
                <h2>总是允许记录</h2>
                <span className="muted-badge">{data.allow.length} 条</span>
              </div>
              <table className="perm-table">
                <thead>
                  <tr><th>工具</th><th>路径</th><th>命令</th><th>域名</th><th aria-label="操作" /></tr>
                </thead>
                <tbody>
                  {data.allow.map((entry) => (
                    <tr key={entryKey(entry)}>
                      <td><code>{entry.tool}</code></td>
                      <td>{entry.path !== null ? <code>{entry.path}</code> : <span className="perm-muted">—</span>}</td>
                      <td>{entry.command !== null ? <code>{entry.command}</code> : <span className="perm-muted">—</span>}</td>
                      <td>{entry.domain != null && entry.domain !== '' ? <code>{entry.domain}</code> : <span className="perm-muted">—</span>}</td>
                      <td className="perm-row-actions">
                        <button className="btn danger small" onClick={() => void removeEntry(entry)}><TrashIcon size={13} />删除</button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          )}

          {data.rules.length > 0 && (
            <section className="settings-card">
              <div className="card-title-row">
                <h2>自定义规则</h2>
                <span className="muted-badge">{data.rules.length} 条</span>
              </div>
              <table className="perm-table">
                <thead>
                  <tr><th>效果</th><th>条件</th><th>工具</th><th>备注</th><th aria-label="操作" /></tr>
                </thead>
                <tbody>
                  {data.rules.map((rule) => {
                    const dimension = dimensionOf(rule)
                    return (
                      <tr key={rule.id}>
                        <td><span className={`effect-badge is-${rule.effect}`}>{EFFECT_LABELS[rule.effect]}</span></td>
                        <td>
                          {dimension === null
                            ? <span className="perm-muted">（文件中该规则缺少匹配维度）</span>
                            : (
                              <span className="perm-dimension">
                                <span className="perm-dimension-key">{DIMENSION_LABELS[dimension.key]}</span>
                                <code>{dimension.value}</code>
                              </span>
                            )}
                        </td>
                        <td><code>{rule.tool}</code></td>
                        <td>{rule.note !== null ? rule.note : <span className="perm-muted">—</span>}</td>
                        <td className="perm-row-actions">
                          <button className="btn danger small" onClick={() => void removeRule(rule)}><TrashIcon size={13} />删除</button>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
              <p className="perm-hint">规则按文件顺序取首个命中；「需要审批」与「总是拒绝」会压过总是允许记录。</p>
            </section>
          )}

          <section className="settings-card">
            <div className="card-title-row">
              <h2>内置敏感策略（只读）</h2>
              <span className="muted-badge">不可关闭</span>
            </div>
            <p className="perm-hint">
              以下模式由系统内置，任何模式下都生效，且不能被规则或总是允许记录越过：
              <strong>总是拒绝</strong>覆盖私钥与凭据文件，<strong>需要审批</strong>覆盖环境变量文件（.env，审批通过后可记住）。
            </p>
            <div className="perm-glob-group">
              <div className="perm-glob-column">
                <h3><ShieldIcon size={14} /> 总是拒绝（密钥材料）</h3>
                <div className="perm-glob-list">
                  {data.sensitive.deny.map((pattern) => <code key={pattern}>{pattern}</code>)}
                </div>
              </div>
              <div className="perm-glob-column">
                <h3><LightbulbIcon size={14} /> 需要审批（环境变量文件）</h3>
                <div className="perm-glob-list">
                  {data.sensitive.ask.map((pattern) => <code key={pattern}>{pattern}</code>)}
                </div>
              </div>
            </div>
            <p className="perm-hint">配置文件：<code>{data.file}</code>（位于工作区之外，可手工编辑）。</p>
          </section>
        </>
      )}
    </div>
  )
}
