import type React from 'react'
import { useEffect, useState } from 'react'
import type { ThreadSummary } from '../types/api'
import { isIsolatedThread } from '../lib/worktreeUi'
import {
  ChartIcon,
  CpuIcon,
  FolderIcon,
  FolderOpenIcon,
  FolderPlusIcon,
  LightbulbIcon,
  MoonIcon,
  MoreIcon,
  PlusIcon,
  SettingsIcon,
  ShieldIcon,
  SparkIcon,
  SunIcon,
  TrashIcon,
} from './icons'
import { ProjectDialog } from './ProjectDialog'

type Theme = 'light' | 'dark'
const THEME_KEY = 'alkaid.theme'
const EXPANDED_KEY = 'alkaid.expanded-projects'

function loadTheme(): Theme {
  return window.localStorage.getItem(THEME_KEY) === 'dark' ? 'dark' : 'light'
}

function loadExpandedProjects(): string[] {
  try {
    const value: unknown = JSON.parse(window.localStorage.getItem(EXPANDED_KEY) ?? '[]')
    return Array.isArray(value) ? value.filter((item): item is string => typeof item === 'string') : []
  } catch {
    return []
  }
}

function workspaceName(workspace: string): string {
  if (workspace === '') return '默认工作区'
  const segments = workspace.split(/[\\/]/).filter((s) => s !== '')
  return segments[segments.length - 1] ?? workspace
}

export function ThreadSidebar(props: {
  threads: ThreadSummary[]
  activeThreadId: string | null
  online: boolean | null
  onSelect: (threadId: string) => void
  onNew: (workspace?: string) => Promise<boolean>
  onCreateProject: (name: string, parentPath: string) => Promise<boolean>
  onPickFolder: (initialPath?: string) => Promise<string | null>
  onDeleteProject: (workspace: string) => Promise<boolean>
  onDelete: (threadId: string) => void
  onOpenModels: () => void
  onOpenSettings: () => void
  onOpenUsage: () => void
  onOpenPermissions: () => void
  onOpenMemory: () => void
}): React.JSX.Element {
  const {
    threads, activeThreadId, online, onSelect, onNew, onCreateProject,
    onPickFolder, onDeleteProject, onDelete, onOpenModels, onOpenSettings, onOpenUsage,
    onOpenPermissions, onOpenMemory,
  } = props
  const [theme, setTheme] = useState<Theme>(loadTheme)
  const [projectDialog, setProjectDialog] = useState(false)
  const [projectCreateMenu, setProjectCreateMenu] = useState(false)
  const [projectMenu, setProjectMenu] = useState<string | null>(null)
  const [pickingProject, setPickingProject] = useState(false)
  const [selectedProject, setSelectedProject] = useState<string | null>(null)
  const [expandedProjects, setExpandedProjects] = useState<string[]>(loadExpandedProjects)
  const [threadMenu, setThreadMenu] = useState<string | null>(null)

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    window.localStorage.setItem(THEME_KEY, theme)
  }, [theme])

  useEffect(() => {
    window.localStorage.setItem(EXPANDED_KEY, JSON.stringify(expandedProjects))
  }, [expandedProjects])

  useEffect(() => {
    if (!projectCreateMenu && projectMenu === null && threadMenu === null) return
    const onDown = (event: MouseEvent): void => {
      const target = event.target
      if (!(target instanceof Element)) return
      if (target.closest('.projects-toolbar') === null) setProjectCreateMenu(false)
      if (target.closest('.project-actions') === null) setProjectMenu(null)
      if (target.closest('.thread-actions') === null) setThreadMenu(null)
    }
    const onKey = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') {
        setProjectCreateMenu(false)
        setProjectMenu(null)
        setThreadMenu(null)
      }
    }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [projectCreateMenu, projectMenu, threadMenu])

  const activeWorkspace = threads.find((t) => t.thread_id === activeThreadId)?.workspace ?? null

  useEffect(() => {
    if (activeWorkspace === null) return
    setSelectedProject(activeWorkspace)
    setExpandedProjects((current) =>
      current.includes(activeWorkspace) ? current : [...current, activeWorkspace],
    )
  }, [activeWorkspace])

  const currentProject = selectedProject ?? activeWorkspace
  const projects = new Map<string, ThreadSummary[]>()
  for (const thread of threads) {
    const list = projects.get(thread.workspace)
    if (list === undefined) projects.set(thread.workspace, [thread])
    else list.push(thread)
  }

  const expandProject = (workspace: string): void => {
    setExpandedProjects((current) => (current.includes(workspace) ? current : [...current, workspace]))
  }

  const selectProject = (workspace: string, items: ThreadSummary[]): void => {
    setSelectedProject(workspace)
    expandProject(workspace)
    const active = threads.find((t) => t.thread_id === activeThreadId)
    const latest = items[0]
    if (active?.workspace !== workspace && latest !== undefined) onSelect(latest.thread_id)
  }

  const handleProjectClick = (workspace: string, items: ThreadSummary[]): void => {
    const selected = currentProject === workspace
    const expanded = expandedProjects.includes(workspace)
    setThreadMenu(null)
    setProjectMenu(null)
    if (selected && expanded) {
      setExpandedProjects((current) => current.filter((item) => item !== workspace))
      return
    }
    selectProject(workspace, items)
  }

  const openExistingProject = async (): Promise<void> => {
    setProjectCreateMenu(false)
    setPickingProject(true)
    const workspace = await onPickFolder(currentProject ?? undefined)
    if (workspace !== null) await onNew(workspace)
    setPickingProject(false)
  }

  const removeProject = async (workspace: string, name: string): Promise<void> => {
    setProjectMenu(null)
    const confirmed = window.confirm(
      `删除项目「${name}」？\n\n将删除其中的所有会话记录，但不会删除磁盘上的文件夹和文件。此操作不可恢复。`,
    )
    if (!confirmed) return
    if (await onDeleteProject(workspace)) {
      setSelectedProject(null)
      setExpandedProjects((current) => current.filter((item) => item !== workspace))
    }
  }

  return (
    <aside className="sidebar">
      <div className="sidebar-head">
        <span className="brand">
          <span className="brand-mark"><SparkIcon size={15} /></span>
          Alkaid
          <span
            className={`dot ${online === true ? 'ok' : online === false ? 'bad' : ''}`}
            title={online === true ? '后端已连接' : online === false ? '后端未连接' : '检测中'}
          />
        </span>
      </div>
      <div className="projects-toolbar">
        <span>项目</span>
        <div className="projects-toolbar-actions">
          <button
            className="project-icon-button"
            title="新建项目"
            aria-label="新建项目"
            aria-expanded={projectCreateMenu}
            disabled={pickingProject}
            onClick={() => setProjectCreateMenu((current) => !current)}
          >
            <PlusIcon size={15} />
          </button>
          {projectCreateMenu && (
            <div className="project-create-menu" role="menu">
              <button
                className="project-menu-item"
                role="menuitem"
                onClick={() => { setProjectCreateMenu(false); setProjectDialog(true) }}
              >
                <PlusIcon size={14} />新建空白项目
              </button>
              <button className="project-menu-item" role="menuitem" onClick={() => void openExistingProject()}>
                <FolderOpenIcon size={14} />使用现有文件夹
              </button>
            </div>
          )}
        </div>
      </div>
      <div className="thread-list">
        {threads.length === 0 && <div className="thread-empty">还没有项目，点击上方 + 创建</div>}
        {[...projects.entries()].map(([workspace, items]) => {
          const selected = currentProject === workspace
          const expanded = expandedProjects.includes(workspace)
          const name = workspaceName(workspace)
          return (
            <section className="project-group" key={workspace}>
              <div className={`project-head ${selected ? 'active' : ''}`} title={workspace || name}>
                <button
                  className="project-select"
                  aria-label={`${expanded ? '收起' : '展开'}项目 ${name}`}
                  aria-expanded={expanded}
                  aria-pressed={selected}
                  onClick={() => handleProjectClick(workspace, items)}
                >
                  <FolderIcon size={14} />
                  <span className="project-name">{name}</span>
                </button>
                <div className="project-actions">
                  <button
                    className="project-icon-button project-row-action"
                    title="项目操作"
                    aria-label={`项目操作：${name}`}
                    aria-expanded={projectMenu === workspace}
                    onClick={(event) => {
                      event.stopPropagation()
                      setProjectMenu((current) => current === workspace ? null : workspace)
                    }}
                  >
                    <MoreIcon size={15} />
                  </button>
                  <button
                    className="project-icon-button project-new-thread"
                    title={`在 ${name} 中新建会话`}
                    aria-label={`在 ${name} 中新建会话`}
                    onClick={(event) => { event.stopPropagation(); void onNew(workspace) }}
                  >
                    <FolderPlusIcon size={15} />
                  </button>
                  {projectMenu === workspace && (
                    <div className="project-menu" role="menu">
                      <button className="project-menu-item danger" role="menuitem" onClick={() => void removeProject(workspace, name)}>
                        <TrashIcon size={13} />删除项目
                      </button>
                    </div>
                  )}
                </div>
              </div>
              {expanded && (
                <div className="project-threads">
                  {items.map((thread) => (
                    <div
                      key={thread.thread_id}
                      className={`thread-item ${thread.thread_id === activeThreadId ? 'active' : ''}`}
                      onClick={() => { setThreadMenu(null); onSelect(thread.thread_id) }}
                    >
                      <div className="thread-title" title={thread.title}>
                        {thread.title}
                        {isIsolatedThread(thread) && (
                          <span
                            className="thread-isolation-badge"
                            title={`任务隔离中：新任务在独立 worktree（分支 ${thread.worktree_branch ?? ''}）执行，主工作区不受影响`}
                          >
                            隔离
                          </span>
                        )}
                      </div>
                      <div className="thread-actions">
                        <button
                          className="thread-more"
                          title="会话操作"
                          aria-label={`会话操作：${thread.title}`}
                          aria-expanded={threadMenu === thread.thread_id}
                          onClick={(event) => {
                            event.stopPropagation()
                            setThreadMenu((current) => current === thread.thread_id ? null : thread.thread_id)
                          }}
                        >
                          <MoreIcon size={15} />
                        </button>
                        {threadMenu === thread.thread_id && (
                          <div className="thread-menu" role="menu">
                            <button
                              className="thread-menu-delete"
                              role="menuitem"
                              onClick={(event) => {
                                event.stopPropagation()
                                setThreadMenu(null)
                                if (window.confirm(`删除会话「${thread.title}」？此操作不可恢复。`)) onDelete(thread.thread_id)
                              }}
                            >
                              <TrashIcon size={13} />删除会话
                            </button>
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          )
        })}
      </div>
      <div className="sidebar-foot">
        <div className="sidebar-nav">
          <button onClick={onOpenModels}><CpuIcon size={14} />模型</button>
          <button onClick={onOpenUsage}><ChartIcon size={14} />用量</button>
          <button onClick={onOpenPermissions}><ShieldIcon size={14} />权限</button>
          <button onClick={onOpenMemory}><LightbulbIcon size={14} />记忆</button>
          <button onClick={onOpenSettings}><SettingsIcon size={14} />设置</button>
        </div>
        <div className="theme-switch" role="group" aria-label="主题">
          <button className={theme === 'light' ? 'active' : ''} onClick={() => setTheme('light')}>
            <SunIcon size={13} />浅色
          </button>
          <button className={theme === 'dark' ? 'active' : ''} onClick={() => setTheme('dark')}>
            <MoonIcon size={13} />深色
          </button>
        </div>
      </div>
      {projectDialog && (
        <ProjectDialog
          initialWorkspace={currentProject}
          onClose={() => setProjectDialog(false)}
          onSubmit={onCreateProject}
          onPickFolder={onPickFolder}
        />
      )}
    </aside>
  )
}
