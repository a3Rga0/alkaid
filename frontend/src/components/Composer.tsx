import type React from 'react'
import { useEffect, useRef, useState } from 'react'
import type { ModelProfile, PermissionMode } from '../types/api'
import type { QueueItemView } from '../state/reducer'
import { compactTokenCount, resolveContextWindow, type ContextUsage } from '../lib/contextUsage'
import { acquireThreadSend, draftStillMatches, releaseThreadSend } from '../lib/composerSend'
import { ArrowUpIcon, CheckIcon, ChevronIcon, CpuIcon, ListIcon, MinusIcon, PencilIcon, PlusIcon, ShieldIcon, SparkIcon, ZapIcon } from './icons'

const MODES: { value: PermissionMode; label: string; desc: string }[] = [
  { value: 'default', label: '每次审批', desc: '编辑文件和执行命令前都需要你确认' },
  { value: 'accept-edits', label: '自动接受编辑', desc: '文件编辑自动放行，命令仍需审批' },
  { value: 'yolo', label: '全自动', desc: '不再询问，危险命令仍会被拒绝' },
]

const MODE_ICON: Record<PermissionMode, React.JSX.Element> = {
  default: <ShieldIcon size={13} />,
  'accept-edits': <PencilIcon size={13} />,
  yolo: <ZapIcon size={13} />,
}

export function Composer(props: {
  busy: boolean
  /** The thread this composer edits; scopes the in-flight send lock. */
  threadId: string
  canSend: boolean
  defaultMode: PermissionMode
  modelProfiles: ModelProfile[]
  activeProfileId: string | null
  model: string | null
  contextUsage: ContextUsage
  /** The context window the latest run reported at its start, if any. */
  reportedWindow: number | null
  queuedTasks: QueueItemView[]
  /**
   * The thread's live isolation binding, present only while a worktree
   * is active. Pure display: the entry that creates, merges, or discards
   * the isolation lives in the WorktreePanel, not here.
   */
  isolation?: { branch: string } | null
  onSend: (task: string, mode: PermissionMode, modelProfile?: string) => Promise<boolean>
  /**
   * The mid-run steer entry, present only while a run is live (the
   * controller binds it to the active run). Absent when idle - there is
   * nothing to steer.
   */
  onSteer?: (text: string) => Promise<boolean>
  onCancel: () => void
  onManageModels: () => void
  onRemoveQueued: (id: string) => void
  onClearQueue: () => void
}): React.JSX.Element {
  const {
    busy, threadId, canSend, defaultMode, modelProfiles, activeProfileId, model, contextUsage,
    reportedWindow, queuedTasks, isolation, onSend, onSteer, onCancel, onManageModels,
    onRemoveQueued, onClearQueue,
  } = props
  const [text, setText] = useState('')
  const [mode, setMode] = useState<PermissionMode>(() => loadMode(defaultMode))
  const [modeOpen, setModeOpen] = useState(false)
  const [modelProfile, setModelProfile] = useState(loadModelProfile)
  const [modelOpen, setModelOpen] = useState(false)
  // In-flight send lock scoped per thread: the ref blocks re-entry
  // synchronously (two Enters can land before a re-render) and the state
  // only drives the send button's disabled flag. A request still running on
  // another thread neither disables sending here nor blocks a new send.
  const [sendingThreadIds, setSendingThreadIds] = useState<ReadonlySet<string>>(() => new Set())
  const sendingRef = useRef<Map<string, symbol>>(new Map())
  const sending = sendingThreadIds.has(threadId)
  // Snapshot of the current draft, compared when a request settles to tell
  // whether the user typed something new since submitting.
  const textRef = useRef('')
  const areaRef = useRef<HTMLTextAreaElement>(null)
  const modeRef = useRef<HTMLDivElement>(null)
  const modelRef = useRef<HTMLDivElement>(null)

  const updateText = (value: string): void => {
    textRef.current = value
    setText(value)
  }

  useEffect(() => {
    if (window.localStorage.getItem(MODE_KEY) === null) setMode(defaultMode)
  }, [defaultMode])

  useEffect(() => {
    if (modelProfile !== '' && !modelProfiles.some((profile) => profile.id === modelProfile)) {
      applyModelProfile('')
    }
    // Only reconcile when the available profiles change.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelProfiles])

  const autoresize = (): void => {
    const el = areaRef.current
    if (el === null) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`
  }

  const applyMode = (next: PermissionMode): void => {
    setMode(next)
    window.localStorage.setItem(MODE_KEY, next)
  }

  const applyModelProfile = (next: string): void => {
    setModelProfile(next)
    if (next === '') window.localStorage.removeItem(MODEL_KEY)
    else window.localStorage.setItem(MODEL_KEY, next)
  }

  const cycleMode = (): void => {
    const index = MODES.findIndex((item) => item.value === mode)
    applyMode(MODES[(index + 1) % MODES.length]?.value ?? 'default')
  }

  useEffect(() => {
    if (!modeOpen) return
    const onDown = (event: MouseEvent): void => {
      if (modeRef.current !== null && !modeRef.current.contains(event.target as Node)) setModeOpen(false)
    }
    const onKey = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') setModeOpen(false)
    }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [modeOpen])

  useEffect(() => {
    if (!modelOpen) return
    const onDown = (event: MouseEvent): void => {
      if (modelRef.current !== null && !modelRef.current.contains(event.target as Node)) setModelOpen(false)
    }
    const onKey = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') setModelOpen(false)
    }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [modelOpen])

  const send = (): void => {
    const submitted = text
    const task = submitted.trim()
    if (task === '' || (!canSend && !busy)) return
    const token = acquireThreadSend(sendingRef.current, threadId)
    if (token === null) return
    setSendingThreadIds(new Set(sendingRef.current.keys()))
    void onSend(task, mode, modelProfile || undefined)
      .then((ok) => {
        if (ok && draftStillMatches(textRef.current, submitted)) {
          updateText('')
          if (areaRef.current !== null) areaRef.current.style.height = 'auto'
        }
      })
      .finally(() => {
        if (releaseThreadSend(sendingRef.current, threadId, token)) {
          setSendingThreadIds(new Set(sendingRef.current.keys()))
        }
      })
  }

  /** Queue the draft as a steer for the live run instead of a queued task. */
  const steer = (): void => {
    if (onSteer === undefined) return
    const submitted = text
    const task = submitted.trim()
    if (task === '') return
    void onSteer(task).then((ok) => {
      if (ok && draftStillMatches(textRef.current, submitted)) {
        updateText('')
        if (areaRef.current !== null) areaRef.current.style.height = 'auto'
      }
    })
  }

  const activeMode = MODES.find((item) => item.value === mode) ?? MODES[0]
  const selectedModel = modelProfiles.find((profile) => profile.id === modelProfile) ?? null
  const activeModel = modelProfiles.find((profile) => profile.id === activeProfileId) ?? null
  const contextModelName = selectedModel?.label ?? activeModel?.label ?? model ?? '默认模型'
  const contextWindow = resolveContextWindow(
    reportedWindow,
    selectedModel ?? activeModel,
    selectedModel?.model ?? activeModel?.model ?? model,
  )
  const exactPercent = Math.min(100, (contextUsage.tokens / contextWindow.tokens) * 100)
  const contextPercent = Math.min(100, Math.round(exactPercent))
  const percentLabel = exactPercent > 0 && exactPercent < 1 ? `${exactPercent.toFixed(1)}` : String(contextPercent)
  const circumference = 2 * Math.PI * 7
  const stopMode = busy && text.trim() === ''
  const contextLabel = `已用上下文长度：${percentLabel}%（已用 ${compactTokenCount(contextUsage.tokens)}，共 ${compactTokenCount(contextWindow.tokens)}）`
  const windowSourceLabels: Record<typeof contextWindow.source, string> = {
    reported: '本次运行上报',
    profile: '档案配置',
    estimated: '按模型名估算',
  }
  const usageSourceLabel = contextUsage.source === 'usage' ? '模型上报（实测）' : '暂无实测'

  return (
    <div className="composer">
      {queuedTasks.length > 0 && (
        <div className="task-queue" aria-label="排队任务">
          <div className="task-queue-head">
            <div className="task-queue-title">
              <ListIcon size={14} />
              <span>排队</span>
              <i aria-hidden="true" />
              <span>{queuedTasks.length} 条消息排队中</span>
            </div>
            <div className="task-queue-tools">
              <button type="button" className="task-queue-tool" onClick={onClearQueue} aria-label="清空排队任务" title="清空排队任务">
                <MinusIcon size={14} />
              </button>
              <button type="button" className="task-queue-tool" onClick={() => areaRef.current?.focus()} aria-label="继续添加排队任务" title="继续添加排队任务">
                <PlusIcon size={14} />
              </button>
            </div>
          </div>
          <div className="task-queue-items">
            {queuedTasks.map((item, index) => (
              <div
                className={`task-queue-item${item.blocked ? ' is-blocked' : ''}`}
                key={item.itemId}
                title={item.blocked ? '预算受限：已多次因会话预算被拒，提升会话预算后自动继续，或移除此任务' : undefined}
              >
                <span className="queue-avatar" aria-hidden="true"><SparkIcon size={11} /></span>
                <span className="task-queue-text" title={item.task}>{item.task}</span>
                {item.blocked && <span className="queue-blocked-badge">预算受限</span>}
                <button type="button" onClick={() => onRemoveQueued(item.itemId)} aria-label={`移除排队任务 ${index + 1}`} title="移除此任务">×</button>
              </div>
            ))}
          </div>
        </div>
      )}
      <textarea
        ref={areaRef}
        value={text}
        placeholder={busy ? '任务进行中…输入后发送可排队，清空输入可停止' : '输入任务，Enter 发送，Shift+Enter 换行'}
        onChange={(event) => { updateText(event.target.value); autoresize() }}
        onKeyDown={(event) => {
          if (event.key === 'Escape' && busy) { event.preventDefault(); onCancel() }
          else if (event.key === 'Enter' && event.ctrlKey && busy) { event.preventDefault(); steer() }
          else if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); send() }
          else if (event.key === 'Tab' && event.shiftKey) { event.preventDefault(); cycleMode() }
        }}
        rows={3}
      />
      <div className="composer-bar">
        <div className="composer-left">
          <div className="mode-select" ref={modeRef}>
            <button
              className="mode-trigger"
              onClick={() => setModeOpen((open) => !open)}
              title="权限模式（Shift+Tab 快速切换）"
              aria-expanded={modeOpen}
            >
              {MODE_ICON[mode]}{activeMode.label}
              <ChevronIcon size={11} className={modeOpen ? 'flip' : ''} />
            </button>
            {modeOpen && (
              <div className="mode-menu" role="menu">
                {MODES.map((item) => (
                  <button
                    key={item.value}
                    className={`mode-option ${item.value === mode ? 'active' : ''}`}
                    onClick={() => { applyMode(item.value); setModeOpen(false) }}
                  >
                    <span className="mode-option-icon">{MODE_ICON[item.value]}</span>
                    <span className="mode-option-text">
                      <span className="mode-option-label">{item.label}</span>
                      <span className="mode-option-desc">{item.desc}</span>
                    </span>
                    {item.value === mode && <CheckIcon size={13} className="mode-option-check" />}
                  </button>
                ))}
                <div className="mode-menu-foot">发送新任务时生效 · Shift+Tab 循环切换</div>
              </div>
            )}
          </div>

          <div className="mode-select model-select" ref={modelRef}>
            <button
              className="mode-trigger"
              onClick={() => setModelOpen((open) => !open)}
              title="选择本次及后续任务的模型档案"
              aria-label="选择模型"
              aria-expanded={modelOpen}
            >
              <CpuIcon size={13} />
              <span className="model-name">{selectedModel?.label ?? '跟随设置'}</span>
              <ChevronIcon size={11} className={modelOpen ? 'flip' : ''} />
            </button>
            {modelOpen && (
              <div className="mode-menu model-menu" role="menu">
                <button
                  className={`mode-option ${modelProfile === '' ? 'active' : ''}`}
                  onClick={() => { applyModelProfile(''); setModelOpen(false) }}
                >
                  <span className="mode-option-icon"><CpuIcon size={13} /></span>
                  <span className="mode-option-text">
                    <span className="mode-option-label">跟随设置</span>
                    <span className="mode-option-desc">使用当前激活档案或环境配置</span>
                  </span>
                  {modelProfile === '' && <CheckIcon size={13} className="mode-option-check" />}
                </button>
                {modelProfiles.map((profile) => (
                  <button
                    key={profile.id}
                    className={`mode-option ${profile.id === modelProfile ? 'active' : ''}`}
                    onClick={() => { applyModelProfile(profile.id); setModelOpen(false) }}
                  >
                    <span className="mode-option-icon"><CpuIcon size={13} /></span>
                    <span className="mode-option-text">
                      <span className="mode-option-label">{profile.label}{profile.id === activeProfileId ? ' · 默认' : ''}</span>
                      <span className="mode-option-desc">{profile.model}</span>
                    </span>
                    {profile.id === modelProfile && <CheckIcon size={13} className="mode-option-check" />}
                  </button>
                ))}
                <div className="model-menu-footer">
                  <button className="model-manage-link" onClick={() => { setModelOpen(false); onManageModels() }}>管理模型档案…</button>
                </div>
              </div>
            )}
          </div>

          {isolation != null && (
            <span
              className="composer-isolation"
              title={`新任务将在隔离 worktree（分支 ${isolation.branch}）中执行，主工作区不受影响；在会话顶部的"任务隔离"面板中合并或清退。`}
            >
              <ShieldIcon size={12} />
              任务隔离
            </span>
          )}
        </div>
        <div className="composer-actions">
          <div
            className="context-indicator"
            tabIndex={0}
            aria-label={contextLabel}
          >
            <svg className="context-ring" width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
              <circle className="context-ring-track" cx="9" cy="9" r="7" fill="none" strokeWidth="1.7" />
              <circle
                className="context-ring-value"
                cx="9"
                cy="9"
                r="7"
                fill="none"
                strokeWidth="1.7"
                strokeDasharray={circumference}
                strokeDashoffset={circumference * (1 - contextPercent / 100)}
                transform="rotate(-90 9 9)"
              />
            </svg>
            <span className="context-model-name" title={contextModelName}>{contextModelName}</span>
            <div className="context-tooltip" role="tooltip">
              <div>{contextLabel}</div>
              <small>窗口来源：{windowSourceLabels[contextWindow.source]}；用量来源：{usageSourceLabel}</small>
            </div>
          </div>
          {busy && onSteer !== undefined && (
            <button
              type="button"
              className="composer-steer-btn"
              disabled={!canSend || text.trim() === ''}
              onClick={steer}
              aria-label="插话（立即生效）"
              title="插话：立即注入当前运行的任务，下一轮生效（Ctrl+Enter）"
            >
              <ZapIcon size={13} />
              <span>插话</span>
            </button>
          )}
          <button
            type="button"
            className={`composer-circle-btn ${stopMode ? 'is-stop' : 'is-send'}`}
            disabled={stopMode ? false : !canSend || text.trim() === '' || sending}
            onClick={() => { if (stopMode) onCancel(); else send() }}
            aria-label={stopMode ? '停止当前任务' : busy ? '排队任务' : '发送任务'}
            title={stopMode ? '停止当前任务（并清空排队任务）' : busy ? '加入排队任务（Ctrl+Enter 插话立即生效）' : '发送任务'}
          >
            {stopMode ? <span className="stop-square" aria-hidden="true" /> : <ArrowUpIcon size={17} />}
          </button>
        </div>
      </div>
    </div>
  )
}

const MODE_KEY = 'alkaid.permission-mode'
const MODEL_KEY = 'alkaid.model-profile'

function loadMode(defaultMode: PermissionMode): PermissionMode {
  const stored = window.localStorage.getItem(MODE_KEY)
  return stored === 'accept-edits' || stored === 'yolo' || stored === 'default' ? stored : defaultMode
}

function loadModelProfile(): string {
  return window.localStorage.getItem(MODEL_KEY) ?? ''
}
