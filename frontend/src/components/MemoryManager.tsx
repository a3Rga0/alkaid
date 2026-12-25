import type React from 'react'
import { useEffect, useState } from 'react'
import type {
  AppSettingsResponse,
  AppSettingsUpdate,
  MemoryItem,
  MemoryListResponse,
  MemoryQuery,
  MemoryWriteInput,
} from '../types/api'
import { LightbulbIcon, PencilIcon, PlusIcon, TrashIcon } from './icons'
import { canPurgeBoth, canPurgeTier, memoryQuery } from '../lib/memoryScope'

type Scope = 'user' | 'project'

interface FormState {
  key: string
  content: string
}

const EMPTY_FORM: FormState = { key: '', content: '' }

function workspaceName(workspace: string): string {
  const segments = workspace.split(/[\\/]/).filter((part) => part !== '')
  return segments[segments.length - 1] ?? workspace
}

function formatTime(iso: string | null): string {
  if (iso === null) return '—'
  const parsed = new Date(iso)
  return Number.isNaN(parsed.getTime()) ? iso : parsed.toLocaleString()
}

/** Trim one content to a preview line; full text stays in the editor. */
function preview(content: string): string {
  const collapsed = content.replace(/\s+/g, ' ').trim()
  return collapsed.length > 160 ? `${collapsed.slice(0, 160)}…` : collapsed
}

export function MemoryManager(props: {
  data: MemoryListResponse | null
  settings: AppSettingsResponse | null
  workspaces: string[]
  activeWorkspace: string | null
  onClose: () => void
  onRefresh: (query?: MemoryQuery) => Promise<void>
  onSave: (input: MemoryWriteInput, mode: 'create' | 'update') => Promise<void>
  onRemove: (query: { scope: Scope; key: string; workspace?: string }) => Promise<void>
  onPurge: (scope: Scope | 'both', workspace?: string) => Promise<number>
  onSaveSettings: (input: AppSettingsUpdate) => Promise<void>
}): React.JSX.Element {
  const {
    data, settings, workspaces, activeWorkspace, onClose, onRefresh, onSave,
    onRemove, onPurge, onSaveSettings,
  } = props
  const [scope, setScope] = useState<Scope>('user')
  const [workspace, setWorkspace] = useState(activeWorkspace ?? workspaces[0] ?? '')
  const [filter, setFilter] = useState('')
  const [editing, setEditing] = useState<{ mode: 'create' } | { mode: 'edit'; item: MemoryItem } | null>(null)
  const [form, setForm] = useState<FormState>(EMPTY_FORM)
  const [ttlForm, setTtlForm] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  // The project list can arrive after the page opens (it derives from the
  // thread list); whenever it changes, an empty or vanished pick is
  // re-seeded from the active workspace or the first known project.
  useEffect(() => {
    setWorkspace((current) => {
      if (current !== '' && workspaces.includes(current)) return current
      return activeWorkspace ?? workspaces[0] ?? ''
    })
  }, [workspaces, activeWorkspace])

  const projectMissing = scope === 'project' && workspace === ''

  const query: MemoryQuery = memoryQuery(scope, workspace)

  useEffect(() => {
    // The project tier is addressed by an explicit workspace (the server
    // refuses the call without one); with no project to point at there is
    // nothing to list and nothing to ask for.
    if (projectMissing) return
    void onRefresh(query)
    // Re-list when the tier or the project pick changes; the query object
    // is derived from those two states alone.
  }, [scope, workspace, onRefresh, projectMissing])

  useEffect(() => {
    const ttl = settings?.settings.memory_ttl_days ?? null
    setTtlForm(ttl === null ? '' : String(ttl))
  }, [settings])

  const projectContext = scope === 'project' && workspace !== '' ? workspace : undefined

  const startCreate = (): void => {
    setEditing({ mode: 'create' })
    setForm(EMPTY_FORM)
    setError(null)
    setNotice(null)
  }

  const startEdit = (item: MemoryItem): void => {
    setEditing({ mode: 'edit', item })
    setForm({ key: item.key, content: item.content })
    setError(null)
    setNotice(null)
  }

  const save = async (event: React.FormEvent): Promise<void> => {
    event.preventDefault()
    setError(null)
    setNotice(null)
    const key = form.key.trim()
    const content = form.content.trim()
    if (key === '' || content === '') {
      setError('键和内容都不能为空。')
      return
    }
    setBusy(true)
    try {
      const input: MemoryWriteInput = { scope, key, content, ...(projectContext !== undefined ? { workspace: projectContext } : {}) }
      await onSave(input, editing !== null && editing.mode === 'edit' ? 'update' : 'create')
      setEditing(null)
      setNotice('记忆已保存。任务中的记忆工具与下一次任务的快照都会使用最新内容。')
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  const remove = async (item: MemoryItem): Promise<void> => {
    if (!window.confirm(`确定删除记忆「${item.key}」？此操作不可恢复。`)) return
    setError(null)
    try {
      await onRemove({ scope, key: item.key, ...(projectContext !== undefined ? { workspace: projectContext } : {}) })
      if (editing !== null && editing.mode === 'edit' && editing.item.key === item.key) setEditing(null)
      setNotice('记忆已删除。')
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  /** Tier clears are irreversible bulk deletes: confirm twice. */
  const purge = async (purgeScope: Scope | 'both'): Promise<void> => {
    const label = purgeScope === 'both'
      ? '用户层和当前项目层的全部记忆'
      : purgeScope === 'user' ? '用户层的全部记忆' : `项目「${workspaceName(workspace)}」的全部记忆`
    if (!window.confirm(`确定清除${label}？此操作不可恢复。`)) return
    if (!window.confirm('再次确认：清除后无法找回，进行中的任务不受影响但下一次任务将看不到这些记忆。')) return
    setError(null)
    try {
      const purged = await onPurge(purgeScope, projectContext)
      setNotice(`已清除 ${purged} 条记忆。`)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  const saveTtl = async (event: React.FormEvent): Promise<void> => {
    event.preventDefault()
    setError(null)
    setNotice(null)
    const trimmed = ttlForm.trim()
    let ttl: number | null = null
    if (trimmed !== '') {
      const value = Number(trimmed)
      if (!Number.isInteger(value) || value < 1) {
        setError('记忆有效期必须是正整数天数，或留空表示永不过期。')
        return
      }
      ttl = value
    }
    setBusy(true)
    try {
      await onSaveSettings({ memory_ttl_days: ttl })
      setNotice(ttl === null ? '已关闭记忆过期。' : `记忆有效期已设为 ${ttl} 天。`)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  const items = data?.items ?? []
  const term = filter.trim().toLowerCase()
  const visible = term === ''
    ? items
    : items.filter((item) => `${item.key}\n${item.content}`.toLowerCase().includes(term))

  return (
    <div className="management-page">
      <header className="management-head">
        <div>
          <button className="text-back" onClick={onClose}>← 返回对话</button>
          <h1>记忆管理</h1>
          <p>查看、修改和清除跨会话记忆；改动立即写入，进行中的任务不受影响，下一次任务开始生效。</p>
        </div>
        <button
          className="btn primary"
          disabled={projectMissing}
          title={projectMissing ? '项目层记忆需要先选中一个项目。' : undefined}
          onClick={startCreate}
        ><PlusIcon size={14} />新建记忆</button>
      </header>

      {error !== null && <div className="panel-message error" role="alert">{error}</div>}
      {notice !== null && <div className="panel-message" role="status">{notice}</div>}
      {data?.error != null && (
        <div className="panel-message error" role="alert">
          <span>记忆列表加载失败：{data.error}</span>
          <button className="btn ghost small" onClick={() => { void onRefresh() }}>重试</button>
        </div>
      )}

      <div className="memory-toolbar">
        <div className="memory-scope-switch" role="tablist" aria-label="记忆层级">
          <button
            id="memory-scope-user"
            role="tab"
            aria-selected={scope === 'user'}
            aria-controls="memory-list-region"
            className={scope === 'user' ? 'active' : ''}
            onClick={() => { setScope('user'); setEditing(null) }}
          >用户记忆</button>
          <button
            id="memory-scope-project"
            role="tab"
            aria-selected={scope === 'project'}
            aria-controls="memory-list-region"
            className={scope === 'project' ? 'active' : ''}
            onClick={() => { setScope('project'); setEditing(null) }}
          >项目记忆</button>
        </div>
        {scope === 'project' && (
          <select
            className="memory-workspace-select"
            value={workspace}
            onChange={(e) => { setWorkspace(e.target.value); setEditing(null) }}
            aria-label="项目"
          >
            {workspaces.length === 0 && <option value="">（还没有项目）</option>}
            {workspaces.map((ws) => (
              <option value={ws} key={ws}>{workspaceName(ws)}</option>
            ))}
          </select>
        )}
        <input
          className="memory-filter"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          placeholder="按键或内容筛选…"
          aria-label="筛选记忆"
        />
      </div>

      {editing !== null && (
        <form className="settings-card model-form" onSubmit={(event) => void save(event)}>
          <div className="card-title-row">
            <h2>{editing.mode === 'create' ? '新建记忆' : `编辑记忆「${editing.item.key}」`}</h2>
            <button type="button" className="btn ghost small" onClick={() => setEditing(null)}>收起</button>
          </div>
          <label className="settings-field">
            <span>键 *</span>
            <input
              value={form.key}
              onChange={(e) => setForm({ ...form, key: e.target.value })}
              placeholder="例如 lang、testcmd（字母数字._-，1-64 字符）"
              disabled={editing.mode === 'edit'}
              required
            />
            <small>同一层级内键唯一，保存相同键会覆盖旧内容（首次写入时间保留）。</small>
          </label>
          <label className="settings-field">
            <span>内容 *</span>
            <textarea
              value={form.content}
              onChange={(e) => setForm({ ...form, content: e.target.value })}
              placeholder="要记住的事实或偏好"
              rows={4}
              required
            />
            <small>包含密钥特征的内容（API Key、私钥、密码赋值等）会被拒绝保存，请改写后再存。</small>
          </label>
          <div className="form-actions">
            <button type="submit" className="btn primary" disabled={busy}>{busy ? '保存中…' : '保存记忆'}</button>
          </div>
        </form>
      )}

      <div id="memory-list-region" role="region" aria-label="记忆列表与设置">
      {data === null ? <p className="panel-loading">正在加载记忆…</p> : (
        <>
          {projectMissing ? (
            <div className="panel-empty">
              <LightbulbIcon size={24} />
              <h3>还没有项目</h3>
              <p>项目层记忆按项目归档；先在左侧创建或打开一个项目，再回到这里管理它的记忆。</p>
            </div>
          ) : data.error == null && items.length === 0 ? (
            <div className="panel-empty">
              <LightbulbIcon size={24} />
              <h3>{scope === 'user' ? '用户层还没有记忆' : '该项目还没有记忆'}</h3>
              <p>任务中的 memory_save 工具会写入这里；也可以手动新建，供之后所有会话读取。</p>
            </div>
          ) : data.error == null && visible.length === 0 ? (
            <p className="panel-empty">没有匹配「{filter}」的记忆。</p>
          ) : data.error == null && (
            <>
              <div className="memory-item-list">
                {visible.map((item) => (
                  <article className="memory-item" key={`${item.scope}|${item.key}`}>
                    <div className="memory-item-main">
                      <div className="memory-item-head">
                        <code>{item.key}</code>
                        <span className={`muted-badge scope-${item.scope}`}>
                          {item.scope === 'user' ? '用户' : '项目'}
                        </span>
                        {item.sensitive !== null && (
                          <span className="memory-badge is-sensitive" title={`命中敏感模式 ${item.sensitive}`}>
                            疑似敏感（{item.sensitive}）
                          </span>
                        )}
                        {item.expired && <span className="memory-badge is-expired">已过期</span>}
                        {item.duplicates > 0 && (
                          <span className="muted-badge" title="本页中与其内容相同（忽略大小写与空白）的条数">
                            重复 ×{item.duplicates}
                          </span>
                        )}
                      </div>
                      <p className="memory-item-content">{preview(item.content)}</p>
                      <p className="memory-item-times">
                        更新 {formatTime(item.updated_at)} · 首次 {formatTime(item.first_written)}
                      </p>
                    </div>
                    <div className="memory-item-actions">
                      <button className="btn ghost small" onClick={() => startEdit(item)}><PencilIcon size={13} />编辑</button>
                      <button className="btn danger small" onClick={() => void remove(item)}><TrashIcon size={13} />删除</button>
                    </div>
                  </article>
                ))}
              </div>
              <p className="memory-count-note">
                共 {data.count} 条{data.count >= 200 ? '，仅显示前 200 条（更早的可在删除部分条目后刷新查看）' : ''}
              </p>
            </>
          )}

          <section className="settings-card">
            <div className="card-title-row">
              <h2>有效期与清除</h2>
            </div>
            <form className="settings-section" onSubmit={(event) => void saveTtl(event)}>
              <label className="settings-field">
                <span>记忆有效期（天，可选）</span>
                <input
                  value={ttlForm}
                  onChange={(e) => setTtlForm(e.target.value)}
                  placeholder="例如 30；留空＝永不过期"
                  inputMode="numeric"
                />
                <small>
                  超过天数未更新的记忆会从检索和任务快照中隐藏（不删除）；当前设置：
                  {settings?.settings.memory_ttl_days != null ? `${settings.settings.memory_ttl_days} 天` : '永不过期'}。
                </small>
              </label>
              <div className="form-actions">
                <button type="submit" className="btn" disabled={busy}>保存有效期</button>
              </div>
            </form>
            <div className="memory-purge-row">
              <button
                className="btn danger"
                disabled={!canPurgeTier(scope, workspace)}
                onClick={() => void purge(scope)}
              >
                <TrashIcon size={13} />{scope === 'user' ? '清除用户层记忆' : '清除本项目记忆'}
              </button>
              <button
                className="btn danger"
                disabled={!canPurgeBoth(scope, workspace)}
                title={scope !== 'project' ? '「清除全部」会连同当前项目层一起删除：请先切到项目页签并选中项目，再使用。' : undefined}
                onClick={() => void purge('both')}
              >
                <TrashIcon size={13} />清除全部（用户层＋当前项目层）
              </button>
            </div>
            <p className="settings-description">
              清除操作需确认两次，立即物理删除且不可恢复；「清除全部」只会作用于当前选中的项目层与用户层，建议先停止相关项目中的任务再清除。
            </p>
          </section>
        </>
      )}
      </div>
    </div>
  )
}
