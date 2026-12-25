import type React from 'react'
import { useEffect, useState } from 'react'
import type { ModelListResponse, ModelProfile, ModelProfileInput, ModelTestInput } from '../types/api'
import { fallbackCycleReaches } from '../lib/budget'
import { CheckIcon, CpuIcon, PencilIcon, PlusIcon, TrashIcon } from './icons'

interface FormState {
  label: string
  model: string
  base_url: string
  api_key: string
  extra_body: string
  context_window: string
  max_output_tokens: string
  compaction_ratio: string
  fallback_profile: string
  input_price: string
  output_price: string
}

function formFor(profile?: ModelProfile): FormState {
  return {
    label: profile?.label ?? '',
    model: profile?.model ?? '',
    base_url: profile?.base_url ?? 'https://',
    api_key: '',
    extra_body: profile?.extra_body ? JSON.stringify(profile.extra_body, null, 2) : '',
    context_window: profile?.context_window != null ? String(profile.context_window) : '',
    max_output_tokens: profile?.max_output_tokens != null ? String(profile.max_output_tokens) : '',
    compaction_ratio: profile?.compaction_ratio != null ? String(profile.compaction_ratio) : '',
    fallback_profile: profile?.fallback_profile ?? '',
    input_price: profile?.input_price_per_million != null ? String(profile.input_price_per_million) : '',
    output_price: profile?.output_price_per_million != null ? String(profile.output_price_per_million) : '',
  }
}

/** A whole number at or above a backend minimum typed into an optional
 *  numeric field; empty keeps it unset. The minimums mirror the server's
 *  validation so the client rejects early with the same bound. */
function optionalIntAtLeast(text: string, label: string, min: number): number | undefined {
  const trimmed = text.trim()
  if (trimmed === '') return undefined
  const value = Number(trimmed)
  if (!Number.isInteger(value) || value < min) throw new Error(`${label}不能低于 ${min}。`)
  return value
}

/** A positive price typed into an optional price field; empty keeps it unset. */
function optionalPositiveNumber(text: string, label: string): number | undefined {
  const trimmed = text.trim()
  if (trimmed === '') return undefined
  const value = Number(trimmed)
  if (!Number.isFinite(value) || value <= 0) throw new Error(`${label} 必须为正数。`)
  return value
}

/** A fraction within [0.1, 0.95] typed into the ratio field; empty keeps it unset. */
function optionalRatio(text: string): number | undefined {
  const trimmed = text.trim()
  if (trimmed === '') return undefined
  const value = Number(trimmed)
  if (!Number.isFinite(value) || value < 0.1 || value > 0.95) {
    throw new Error('压缩比例需在 0.1 – 0.95 之间。')
  }
  return value
}

function toInput(form: FormState, editingId: string | null, profiles: ModelProfile[]): ModelProfileInput {
  const label = form.label.trim()
  const model = form.model.trim()
  const baseUrl = form.base_url.trim()
  if (!label || !model || !baseUrl) throw new Error('名称、模型和 Base URL 都不能为空。')
  if (!baseUrl.startsWith('http://') && !baseUrl.startsWith('https://')) {
    throw new Error('Base URL 必须以 http:// 或 https:// 开头。')
  }
  let extraBody: Record<string, unknown> | null = null
  if (form.extra_body.trim() !== '') {
    const parsed: unknown = JSON.parse(form.extra_body)
    if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
      throw new Error('Extra Body 必须是 JSON 对象。')
    }
    extraBody = parsed as Record<string, unknown>
  }
  const contextWindow = optionalIntAtLeast(form.context_window, '上下文窗口', 4096)
  const maxOutputTokens = optionalIntAtLeast(form.max_output_tokens, '最大输出 tokens', 256)
  const compactionRatio = optionalRatio(form.compaction_ratio)
  if (extraBody !== null && 'max_tokens' in extraBody && maxOutputTokens !== undefined) {
    throw new Error('Extra Body 已设置 max_tokens，不能再配置最大输出 tokens。')
  }
  const inputPrice = optionalPositiveNumber(form.input_price, '输入单价')
  const outputPrice = optionalPositiveNumber(form.output_price, '输出单价')
  const fallback = form.fallback_profile
  if (fallback !== '') {
    if (editingId !== null && fallback === editingId) {
      throw new Error('备用档案不能是档案自身。')
    }
    if (!profiles.some((profile) => profile.id === fallback)) {
      throw new Error('备用档案不存在，请先创建它。')
    }
    if (editingId !== null && fallbackCycleReaches(profiles, editingId, fallback)) {
      throw new Error('该备用档案会绕回当前档案，形成环；请选择其他档案。')
    }
  }
  return {
    label,
    model,
    base_url: baseUrl,
    ...(form.api_key.trim() !== '' ? { api_key: form.api_key.trim() } : {}),
    extra_body: extraBody,
    ...(contextWindow !== undefined ? { context_window: contextWindow } : {}),
    ...(maxOutputTokens !== undefined ? { max_output_tokens: maxOutputTokens } : {}),
    ...(compactionRatio !== undefined ? { compaction_ratio: compactionRatio } : {}),
    // The fallback and price fields are always sent (null = cleared):
    // the form prefills stored values, so an empty input means the user
    // removed them - unlike the context fields above, which omit to keep.
    fallback_profile: fallback === '' ? null : fallback,
    input_price_per_million: inputPrice ?? null,
    output_price_per_million: outputPrice ?? null,
  }
}

export function ModelManager(props: {
  data: ModelListResponse | null
  onClose: () => void
  onRefresh: () => Promise<void>
  onSave: (input: ModelProfileInput, id?: string) => Promise<void>
  onRemove: (id: string) => Promise<void>
  onActivate: (id: string) => Promise<void>
  onTest: (input: ModelTestInput) => Promise<{ ok: true; reply: string }>
}): React.JSX.Element {
  const { data, onClose, onRefresh, onSave, onRemove, onActivate, onTest } = props
  const [editing, setEditing] = useState<string | 'new' | null>(null)
  const [form, setForm] = useState<FormState>(formFor())
  const [busy, setBusy] = useState(false)
  const [testing, setTesting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  useEffect(() => { void onRefresh().catch(() => undefined) }, [onRefresh])

  const startNew = (): void => {
    setEditing('new'); setForm(formFor()); setError(null); setNotice(null)
  }

  const startEdit = (profile: ModelProfile): void => {
    setEditing(profile.id); setForm(formFor(profile)); setError(null); setNotice(null)
  }

  const save = async (event: React.FormEvent): Promise<void> => {
    event.preventDefault()
    setError(null); setNotice(null); setBusy(true)
    try {
      const input = toInput(form, editing === 'new' || editing === null ? null : editing, data?.models ?? [])
      await onSave(input, editing === 'new' || editing === null ? undefined : editing)
      setEditing(null)
      setNotice('模型档案已保存。')
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  const test = async (): Promise<void> => {
    setError(null); setNotice(null)
    setTesting(true)
    try {
      const input = toInput(form, editing === 'new' || editing === null ? null : editing, data?.models ?? [])
      const {
        label: _label,
        context_window: _contextWindow,
        max_output_tokens: _maxOutputTokens,
        compaction_ratio: _compactionRatio,
        fallback_profile: _fallbackProfile,
        input_price_per_million: _inputPrice,
        output_price_per_million: _outputPrice,
        ...testInput
      } = input
      const result = await onTest(testInput)
      setNotice(`连接成功：${result.reply}`)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setTesting(false)
    }
  }

  const remove = async (profile: ModelProfile): Promise<void> => {
    const message = profile.id === data?.active
      ? `「${profile.label}」是当前激活模型，删除后将回退到环境或内联设置。确定删除？`
      : `确定删除模型档案「${profile.label}」？`
    if (!window.confirm(message)) return
    setError(null)
    try {
      await onRemove(profile.id)
      if (editing === profile.id) setEditing(null)
      setNotice('模型档案已删除。')
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  const activate = async (id: string): Promise<void> => {
    setError(null); setNotice(null)
    try {
      await onActivate(id)
      setNotice('默认模型已切换，后续任务立即生效。')
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  return (
    <div className="management-page">
      <header className="management-head">
        <div>
          <button className="text-back" onClick={onClose}>← 返回对话</button>
          <h1>模型管理</h1>
          <p>配置不同厂家与模型档案，激活后热切换；也可以在输入框旁为任务单独指定。</p>
        </div>
        <button className="btn primary" onClick={startNew}><PlusIcon size={14} />新建档案</button>
      </header>

      {error !== null && <div className="panel-message error" role="alert">{error}</div>}
      {notice !== null && <div className="panel-message" role="status">{notice}</div>}

      {editing !== null && (
        <form className="settings-card model-form" onSubmit={(event) => void save(event)}>
          <div className="card-title-row">
            <h2>{editing === 'new' ? '新建模型档案' : '编辑模型档案'}</h2>
            <button type="button" className="btn ghost small" onClick={() => setEditing(null)}>收起</button>
          </div>
          <div className="form-grid">
            <label className="settings-field">
              <span>显示名称 *</span>
              <input value={form.label} onChange={(e) => setForm({ ...form, label: e.target.value })} placeholder="例如：智谱 GLM-5.3" required />
            </label>
            <label className="settings-field">
              <span>模型 ID *</span>
              <input value={form.model} onChange={(e) => setForm({ ...form, model: e.target.value })} placeholder="glm-5.3" required />
            </label>
          </div>
          <label className="settings-field">
            <span>Base URL *</span>
            <input value={form.base_url} onChange={(e) => setForm({ ...form, base_url: e.target.value })} placeholder="https://open.bigmodel.cn/api/paas/v4" required />
          </label>
          <label className="settings-field">
            <span>API Key</span>
            <input
              type="password"
              autoComplete="new-password"
              value={form.api_key}
              onChange={(e) => setForm({ ...form, api_key: e.target.value })}
              placeholder={editing !== 'new' ? '留空则保留已保存密钥' : '输入 API Key（可选）'}
            />
            <small>{editing !== 'new' ? '编辑时若不填写新密钥进行测试，连接测试会使用环境密钥。' : '密钥只保存在后端，列表不会回传明文。'}</small>
          </label>
          <label className="settings-field">
            <span>Extra Body（JSON，可选）</span>
            <textarea value={form.extra_body} onChange={(e) => setForm({ ...form, extra_body: e.target.value })} placeholder='{"thinking":{"type":"disabled"}}' rows={4} />
          </label>
          <div className="form-grid">
            <label className="settings-field">
              <span>上下文窗口（tokens，可选）</span>
              <input
                value={form.context_window}
                onChange={(e) => setForm({ ...form, context_window: e.target.value })}
                placeholder="例如 1048576"
                inputMode="numeric"
              />
              <small>按模型真实窗口触发压缩（不低于 4096）；留空＝沿用默认阈值{editing !== 'new' ? '；编辑时留空＝保留已存值' : ''}。</small>
            </label>
            <label className="settings-field">
              <span>最大输出 tokens（可选）</span>
              <input
                value={form.max_output_tokens}
                onChange={(e) => setForm({ ...form, max_output_tokens: e.target.value })}
                placeholder="例如 8192"
                inputMode="numeric"
              />
              <small>作为 max_tokens 发给模型（不低于 256）；留空＝由服务端默认。不能与 Extra Body 的 max_tokens 同时设置。</small>
            </label>
            <label className="settings-field">
              <span>压缩比例（可选）</span>
              <input
                value={form.compaction_ratio}
                onChange={(e) => setForm({ ...form, compaction_ratio: e.target.value })}
                placeholder="0.1 – 0.95，默认 0.75"
                inputMode="decimal"
              />
              <small>可用窗口中触发压缩的比例（0.1 – 0.95）；留空＝默认 0.75。</small>
            </label>
            <label className="settings-field">
              <span>备用档案（可选）</span>
              <select
                value={form.fallback_profile}
                onChange={(e) => setForm({ ...form, fallback_profile: e.target.value })}
              >
                <option value="">无（不切换）</option>
                {(data?.models ?? [])
                  .filter((profile) => profile.id !== editing)
                  .map((profile) => (
                    <option value={profile.id} key={profile.id}>{profile.label}（{profile.id}）</option>
                  ))}
              </select>
              <small>当前档被限流/断连/额度不足时自动切换到该档案继续本轮回答。</small>
            </label>
          </div>
          <div className="form-grid">
            <label className="settings-field">
              <span>输入单价（美元/百万 tokens，可选）</span>
              <input
                value={form.input_price}
                onChange={(e) => setForm({ ...form, input_price: e.target.value })}
                placeholder="例如 0.5"
                inputMode="decimal"
              />
              <small>用于估算任务成本；留空＝该档不计价。</small>
            </label>
            <label className="settings-field">
              <span>输出单价（美元/百万 tokens，可选）</span>
              <input
                value={form.output_price}
                onChange={(e) => setForm({ ...form, output_price: e.target.value })}
                placeholder="例如 2"
                inputMode="decimal"
              />
              <small>与输入单价配合；任一留空则该档案的任务成本记为未知。</small>
            </label>
          </div>
          <div className="form-actions">
            <button type="button" className="btn" disabled={testing || busy} onClick={() => void test()}>
              {testing ? '测试中…' : '测试连接'}
            </button>
            <button type="submit" className="btn primary" disabled={busy || testing}>{busy ? '保存中…' : '保存档案'}</button>
          </div>
        </form>
      )}

      {data === null ? <p className="panel-loading">正在加载模型档案…</p> : (
        <>
          <div className="environment-model">
            <CpuIcon size={16} />
            <div><span>环境默认模型</span><strong>{data.environment.model}</strong><small>{data.environment.base_url}</small></div>
          </div>
          {data.models.length === 0 ? (
            <div className="panel-empty"><CpuIcon size={24} /><h3>还没有模型档案</h3><p>当前任务使用环境默认模型。新建档案后可以一键激活或按任务选择。</p></div>
          ) : (
            <div className="model-card-list">
              {data.models.map((profile) => {
                const active = profile.id === data.active
                return (
                  <article className={`model-profile-card ${active ? 'active' : ''}`} key={profile.id}>
                    <div className="model-profile-icon"><CpuIcon size={18} /></div>
                    <div className="model-profile-main">
                      <div className="model-profile-title">
                        <h2>{profile.label}</h2>
                        {active && <span className="active-badge">当前激活</span>}
                        {profile.api_key_set && <span className="muted-badge">已配置密钥</span>}
                        {profile.fallback_profile !== null && (
                          <span className="muted-badge" title="当前档失败时自动切换">备用 → {profile.fallback_profile}</span>
                        )}
                      </div>
                      <p className="model-profile-id">{profile.model}</p>
                      <p className="model-profile-url">{profile.base_url}</p>
                    </div>
                    <div className="model-profile-actions">
                      <button className="btn small" disabled={active} onClick={() => void activate(profile.id)}>
                        {active ? <CheckIcon size={13} /> : null}{active ? '已激活' : '激活'}
                      </button>
                      <button className="btn ghost small" onClick={() => startEdit(profile)}><PencilIcon size={13} />编辑</button>
                      <button className="btn danger small" onClick={() => void remove(profile)}><TrashIcon size={13} />删除</button>
                    </div>
                  </article>
                )
              })}
            </div>
          )}
        </>
      )}
    </div>
  )
}
