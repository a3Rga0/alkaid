import type React from 'react'
import { useEffect, useState } from 'react'
import type { ModelListResponse, ModelProfile, ModelProfileInput, ModelTestInput } from '../types/api'
import { CheckIcon, CpuIcon, PencilIcon, PlusIcon, TrashIcon } from './icons'

interface FormState {
  label: string
  model: string
  base_url: string
  api_key: string
  extra_body: string
}

function formFor(profile?: ModelProfile): FormState {
  return {
    label: profile?.label ?? '',
    model: profile?.model ?? '',
    base_url: profile?.base_url ?? 'https://',
    api_key: '',
    extra_body: profile?.extra_body ? JSON.stringify(profile.extra_body, null, 2) : '',
  }
}

function toInput(form: FormState): ModelProfileInput {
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
  return {
    label,
    model,
    base_url: baseUrl,
    ...(form.api_key.trim() !== '' ? { api_key: form.api_key.trim() } : {}),
    extra_body: extraBody,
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
      const input = toInput(form)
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
      const input = toInput(form)
      const { label: _label, ...testInput } = input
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
