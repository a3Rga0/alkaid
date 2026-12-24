import type React from 'react'
import { useEffect, useState } from 'react'
import { CloseIcon, FolderIcon } from './icons'

function workspaceParent(workspace: string | null): string {
  if (workspace === null || workspace === '') return ''
  const trimmed = workspace.replace(/[\\/]+$/, '')
  const separator = Math.max(trimmed.lastIndexOf('/'), trimmed.lastIndexOf('\\'))
  if (separator < 0) return ''
  if (separator === 2 && trimmed[1] === ':') return trimmed.slice(0, 3)
  return trimmed.slice(0, separator)
}

export function ProjectDialog({
  initialWorkspace,
  onClose,
  onSubmit,
  onPickFolder,
}: {
  initialWorkspace: string | null
  onClose: () => void
  onSubmit: (name: string, path: string) => Promise<boolean>
  onPickFolder: (initialPath?: string) => Promise<string | null>
}): React.JSX.Element {
  const [name, setName] = useState('')
  const [path, setPath] = useState(workspaceParent(initialWorkspace))
  const [busy, setBusy] = useState(false)
  const [picking, setPicking] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key === 'Escape' && !busy && !picking) onClose()
    }
    document.addEventListener('keydown', onKeyDown)
    return () => document.removeEventListener('keydown', onKeyDown)
  }, [busy, picking, onClose])

  const pickPath = async (): Promise<void> => {
    if (busy || picking) return
    setPicking(true)
    setError(null)
    const selected = await onPickFolder(path === '' ? undefined : path)
    if (selected !== null) setPath(selected)
    setPicking(false)
  }

  const submit = async (event: React.FormEvent): Promise<void> => {
    event.preventDefault()
    if (busy || picking) return
    if (name.trim() === '') {
      setError('请输入项目名称。')
      return
    }
    if (path.trim() === '') {
      setError('请点击路径栏选择项目保存位置。')
      return
    }
    setBusy(true)
    setError(null)
    const created = await onSubmit(name.trim(), path.trim())
    if (created) {
      onClose()
      return
    }
    setBusy(false)
    setError('项目创建失败，请检查名称、路径和顶部错误信息。')
  }

  return (
    <div
      className="project-dialog-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !busy && !picking) onClose()
      }}
    >
      <section className="project-dialog" role="dialog" aria-modal="true" aria-labelledby="project-dialog-title">
        <div className="project-dialog-head">
          <h2 id="project-dialog-title">创建项目</h2>
          <button className="project-dialog-close" onClick={onClose} disabled={busy || picking} aria-label="关闭" title="关闭">
            <CloseIcon size={17} />
          </button>
        </div>
        <form onSubmit={(event) => void submit(event)}>
          <label className="project-field">
            <span>项目名称 <b>*</b></span>
            <input
              autoFocus
              value={name}
              disabled={busy || picking}
              placeholder="请输入文件夹名称"
              onChange={(event) => { setName(event.target.value); setError(null) }}
            />
          </label>
          <div className="project-field">
            <span>选择项目路径 <b>*</b></span>
            <button
              type="button"
              className="project-path-input"
              disabled={busy || picking}
              onClick={() => void pickPath()}
              title="点击选择文件夹"
            >
              <FolderIcon size={16} />
              <span className={path === '' ? 'project-path-placeholder' : ''}>
                {picking ? '正在选择文件夹…' : path || '点击选择文件夹'}
              </span>
            </button>
          </div>
          <p className="project-dialog-hint">将在该路径下创建项目文件夹，并自动新建第一个会话。</p>
          {error !== null && <p className="project-dialog-error" role="alert">{error}</p>}
          <div className="project-dialog-actions">
            <button type="button" className="btn ghost" onClick={onClose} disabled={busy || picking}>取消</button>
            <button type="submit" className="btn primary" disabled={busy || picking}>
              {busy ? '创建中…' : '创建项目'}
            </button>
          </div>
        </form>
      </section>
    </div>
  )
}
