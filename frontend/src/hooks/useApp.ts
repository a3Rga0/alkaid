/**
 * The application controller: owns the RunStream lifecycle, thread loading,
 * and every user action (send, approve, cancel, create/delete thread).
 * Components stay dumb and read the store.
 *
 * Async-safety model: `intentRef` is bumped by every action that changes which
 * stream should be live (select/new/send). Async continuations bail out when
 * their token is stale, so a slow old loadThread can never steal the stream of
 * a thread the user switched to — or of a run they just sent.
 *
 * Runs whose terminal event can never arrive (`refused`, runs orphaned by a
 * server restart) are detected by polling run rows and closed through
 * forceRunTerminal, which unlocks the composer.
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import { api, ApiError, API_BASE } from '../api/rest'
import { RunStream } from '../api/sse'
import { store, useStore } from '../state/store'
import { activeRun } from '../state/reducer'
import { isOrphanRun } from '../lib/runLiveness'
import { isTerminalEvent } from '../types/events'
import type {
  AppSettingsResponse,
  AppSettingsUpdate,
  ApprovalDecision,
  ModelListResponse,
  ModelProfileInput,
  ModelTestInput,
  PermissionMode,
  UsageResponse,
} from '../types/api'
import { asRunStatus } from '../types/api'
import type { TaskQueueItem } from '../types/queue'

const POLL_INTERVAL_MS = 15_000

function newThreadId(): string {
  const rand = Math.random().toString(36).slice(2, 10)
  return `web-${Date.now().toString(36)}-${rand}`
}

async function refreshThreads(): Promise<void> {
  try {
    store.setThreads(await api.listThreads())
  } catch {
    // The health badge already reports connectivity; keep the old list.
  }
}

export function useApp() {
  const state = useStore()
  const [modelData, setModelData] = useState<ModelListResponse | null>(null)
  const [settingsData, setSettingsData] = useState<AppSettingsResponse | null>(null)
  const [usageData, setUsageData] = useState<UsageResponse | null>(null)
  const [taskQueues, setTaskQueues] = useState<Record<string, TaskQueueItem[]>>({})
  const [queueTick, setQueueTick] = useState(0)
  const queueProcessingRef = useRef<Set<string>>(new Set())
  const submitInFlightRef = useRef<Set<string>>(new Set())
  const streamRef = useRef<RunStream | null>(null)
  const intentRef = useRef(0)

  const ensureStream = useCallback((): RunStream => {
    if (streamRef.current !== null) return streamRef.current
    const stream = new RunStream({
      url: (runId, after) => `${API_BASE}/api/runs/${encodeURIComponent(runId)}/events?after=${after}`,
      onEvent: (event) => {
        store.applyEvents(event.thread_id, [event])
        if (isTerminalEvent(event)) void refreshThreads()
      },
      onState: (streamState) => store.setConnection(streamState),
      onGap: (fromSeq) => {
        const threadId = store.getState().activeThreadId
        if (threadId === null) return
        void api
          .threadEvents(threadId, fromSeq)
          .then((res) => store.backfill(threadId, res.events))
          .catch(() => undefined)
      },
    })
    streamRef.current = stream
    return stream
  }, [])

  /**
   * Poll a run row and, when the row is terminal while the view still thinks
   * the run is live, reconcile: try to fetch the missing events once, then
   * force the run terminal so the composer unlocks and the stream closes.
   */
  const reconcileRunRow = useCallback(
    async (threadId: string, runId: string): Promise<void> => {
      let row
      try {
        row = await api.getRun(runId)
      } catch (err) {
        if (err instanceof ApiError && err.status === 404) {
          store.forceRunTerminal(threadId, runId, 'failed', '任务记录已不存在（数据库可能已重置）。')
          streamRef.current?.close()
        }
        return
      }
      if (isOrphanRun(row)) {
        const note = '后端已不再执行该任务（active=false），已结束本地等待。你可以重新发送任务。'
        store.forceRunTerminal(threadId, runId, 'failed', note)
        streamRef.current?.close()
        store.setBanner({ tone: 'info', text: '检测到假活任务，已恢复输入；可以重新发送任务。' })
        return
      }
      const rowStatus = asRunStatus(row.status)
      if (rowStatus !== 'refused' && (rowStatus === 'running' || rowStatus === 'awaiting_approval')) {
        store.applyRunRow(row)
        return
      }
      // Row says terminal. Give the event stream one chance to deliver the
      // terminal event before forcing the state.
      const before = store.threadState(threadId)
      const active = activeRun(before)
      if (active === null || active.runId !== runId) return
      try {
        const res = await api.threadEvents(threadId, before.maxSeq)
        store.applyEvents(threadId, res.events)
      } catch {
        // Fall through to forcing.
      }
      const after = store.threadState(threadId)
      const stillActive = activeRun(after)
      if (stillActive !== null && stillActive.runId === runId) {
        const note =
          rowStatus === 'refused'
            ? '运行被拒绝（workspace 不匹配）。'
            : rowStatus === 'failed'
              ? '任务已失败（事件流中断，以服务端状态为准）。'
              : '任务已结束（事件流中断，以服务端状态为准）。'
        store.forceRunTerminal(threadId, runId, rowStatus, note)
        streamRef.current?.close()
      }
    },
    [],
  )

  const loadThread = useCallback(
    async (threadId: string): Promise<void> => {
      const token = ++intentRef.current
      store.ensureThread(threadId)
      let history
      try {
        history = await api.threadEvents(threadId, 0)
      } catch (err) {
        if (token === intentRef.current) {
          store.setBanner({
            tone: 'error',
            text: `会话历史加载失败：${err instanceof Error ? err.message : String(err)}。请确认后端已启动后重试。`,
          })
        }
        return
      }
      if (token !== intentRef.current) return
      store.applyEvents(threadId, history.events)
      const snapshot = store.threadState(threadId)
      const lastRun = snapshot.runs[snapshot.runs.length - 1] ?? null
      if (lastRun !== null && activeRun(snapshot)?.runId === lastRun.runId) {
        await reconcileRunRow(threadId, lastRun.runId)
      }
      if (token !== intentRef.current) return
      if (store.getState().activeThreadId !== threadId) return
      const after = store.threadState(threadId)
      const live = activeRun(after)
      if (live !== null) {
        streamRef.current?.close()
        ensureStream().open(live.runId, after.maxSeq)
      } else {
        streamRef.current?.close()
        store.setConnection('idle')
      }
    },
    [ensureStream, reconcileRunRow],
  )

  const selectThread = useCallback(
    (threadId: string): void => {
      streamRef.current?.close()
      store.setActiveThread(threadId)
      store.setBanner(null)
      window.history.replaceState(null, '', `?thread=${encodeURIComponent(threadId)}`)
      void loadThread(threadId)
    },
    [loadThread],
  )

  const newThread = useCallback((workspace?: string): Promise<boolean> => {
    const token = ++intentRef.current
    const threadId = newThreadId()
    let effectiveWorkspace: string | null = null
    return (async () => {
      try {
        // Register first so the new conversation belongs to the selected
        // project even before its first run is created.
        const created = await api.createThread(threadId, workspace)
        effectiveWorkspace = created.workspace
      } catch (err) {
        if (token === intentRef.current) {
          store.setBanner({
            tone: 'error',
            text: `新建会话失败：${err instanceof Error ? err.message : String(err)}`,
          })
        }
        return false
      }
      if (token !== intentRef.current) return false
      streamRef.current?.close()
      store.setConnection('idle')
      store.ensureThread(threadId)
      store.setActiveThread(threadId)
      store.setBanner(null)
      window.history.replaceState(null, '', `?thread=${encodeURIComponent(threadId)}`)
      if (effectiveWorkspace !== null) {
        const now = Date.now() / 1000
        const known = store.getState().threads.find((thread) => thread.thread_id === threadId)
        store.setThreads([
          ...store.getState().threads.filter((thread) => thread.thread_id !== threadId),
          {
            thread_id: threadId,
            title: known?.title ?? '新会话',
            workspace: effectiveWorkspace,
            created_at: known?.created_at ?? now,
            last_active_at: now,
          },
        ])
      }
      await refreshThreads()
      return true
    })()
  }, [])

  const refreshModels = useCallback(async (): Promise<void> => {
    setModelData(await api.listModels())
  }, [])

  const saveModel = useCallback(async (input: ModelProfileInput, id?: string): Promise<void> => {
    if (id !== undefined) await api.updateModel(id, input)
    else await api.createModel(input)
    await refreshModels()
  }, [refreshModels])

  const removeModel = useCallback(async (id: string): Promise<void> => {
    await api.deleteModel(id)
    await refreshModels()
  }, [refreshModels])

  const activateModel = useCallback(async (id: string): Promise<void> => {
    await api.activateModel(id)
    await refreshModels()
  }, [refreshModels])

  const testModel = useCallback((input: ModelTestInput) => api.testModel(input), [])

  const refreshSettings = useCallback(async (): Promise<void> => {
    setSettingsData(await api.getSettings())
  }, [])

  const updateSettings = useCallback(async (input: AppSettingsUpdate): Promise<void> => {
    await api.updateSettings(input)
    setSettingsData(await api.getSettings())
  }, [])

  const refreshUsage = useCallback(async (): Promise<void> => {
    setUsageData(await api.getUsage())
  }, [])

  const createProject = useCallback(async (name: string, parentPath: string): Promise<boolean> => {
    try {
      const project = await api.createProject(name, parentPath)
      return await newThread(project.workspace)
    } catch (err) {
      store.setBanner({
        tone: 'error',
        text: `新建项目失败：${err instanceof Error ? err.message : String(err)}`,
      })
      return false
    }
  }, [newThread])

  const pickFolder = useCallback(async (initialPath?: string): Promise<string | null> => {
    try {
      return (await api.pickFolder(initialPath)).workspace
    } catch (err) {
      store.setBanner({
        tone: 'error',
        text: `打开目录选择器失败：${err instanceof Error ? err.message : String(err)}`,
      })
      return null
    }
  }, [])

  const deleteProject = useCallback(async (workspace: string): Promise<boolean> => {
    const current = store.getState()
    const active = current.threads.find((thread) => thread.thread_id === current.activeThreadId)
    try {
      await api.deleteProject(workspace)
    } catch (err) {
      const text = err instanceof ApiError && err.status === 409
        ? '该项目内有正在执行的任务，请先取消或等待任务完成再删除。'
        : err instanceof ApiError && err.status === 404
          ? '项目已不存在，正在刷新项目列表。'
          : `删除项目失败：${err instanceof Error ? err.message : String(err)}`
      store.setBanner({ tone: 'error', text })
      if (err instanceof ApiError && err.status === 404) await refreshThreads()
      return false
    }
    if (active?.workspace === workspace) {
      ++intentRef.current
      streamRef.current?.close()
      store.setActiveThread(null)
      store.setConnection('idle')
      window.history.replaceState(null, '', '?')
    }
    await refreshThreads()
    return true
  }, [])

  const deleteThread = useCallback(
    (threadId: string): void => {
      void (async () => {
        try {
          await api.deleteThread(threadId)
        } catch (err) {
          if (err instanceof ApiError && err.status === 409) {
            store.setBanner({ tone: 'error', text: '该会话有进行中的任务，请先取消或等待完成再删除。' })
          } else {
            store.setBanner({ tone: 'error', text: `删除失败：${err instanceof Error ? err.message : String(err)}` })
          }
          return
        }
        if (store.getState().activeThreadId === threadId) {
          ++intentRef.current
          streamRef.current?.close()
          store.setActiveThread(null)
          store.setConnection('idle')
          window.history.replaceState(null, '', '?')
        }
        await refreshThreads()
      })()
    },
    [],
  )

  /**
   * Send a task. Resolves to true when the run was created (the composer
   * clears the draft only then). After the POST resolves, the stream is only
   * rewired when this thread is still the one on screen.
   */
  const sendTask = useCallback(
    (task: string, mode: PermissionMode, modelProfile?: string): Promise<boolean> => {
      const current = store.getState()
      const threadId = current.activeThreadId ?? newThreadId()
      const token = ++intentRef.current
      return (async () => {
        try {
          const created = await api.createRun(threadId, {
            task,
            permission_mode: mode,
            model_profile: modelProfile || undefined,
          })
          if (token !== intentRef.current) {
            // A newer action owns the stream; events still land in the store.
            store.ensureThread(threadId)
            store.addUserItem(threadId, created.run_id, task)
            return true
          }
          if (store.getState().activeThreadId !== threadId) {
            store.ensureThread(threadId)
            store.setActiveThread(threadId)
            window.history.replaceState(null, '', `?thread=${encodeURIComponent(threadId)}`)
          }
          store.addUserItem(threadId, created.run_id, task)
          streamRef.current?.close()
          ensureStream().open(created.run_id, store.threadState(threadId).maxSeq)
          void refreshThreads()
          return true
        } catch (err) {
          if (err instanceof ApiError && err.status === 409) {
            store.setBanner({
              tone: 'error',
              text: '该会话已有进行中的任务；请等待完成、取消，或另开会话。',
            })
          } else {
            store.setBanner({ tone: 'error', text: `发送失败：${err instanceof Error ? err.message : String(err)}` })
          }
          return false
        }
      })()
    },
    [ensureStream],
  )

  const submitTask = useCallback(
    (task: string, mode: PermissionMode, modelProfile?: string): Promise<boolean> => {
      const threadId = store.getState().activeThreadId
      if (threadId === null) return Promise.resolve(false)
      const busy = activeRun(store.threadState(threadId)) !== null ||
        queueProcessingRef.current.has(threadId) || submitInFlightRef.current.has(threadId)
      if (busy) {
        const item: TaskQueueItem = {
          id: `q-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
          threadId,
          task,
          mode,
          modelProfile,
        }
        setTaskQueues((current) => ({
          ...current,
          [threadId]: [...(current[threadId] ?? []), item],
        }))
        return Promise.resolve(true)
      }
      submitInFlightRef.current.add(threadId)
      return sendTask(task, mode, modelProfile).finally(() => {
        submitInFlightRef.current.delete(threadId)
      })
    },
    [sendTask],
  )

  useEffect(() => {
    const threadId = state.activeThreadId
    if (threadId === null) return
    const queued = taskQueues[threadId] ?? []
    const next = queued[0]
    if (next === undefined || activeRun(store.threadState(threadId)) !== null) return
    if (queueProcessingRef.current.has(threadId) || submitInFlightRef.current.has(threadId)) return

    queueProcessingRef.current.add(threadId)
    const runsBefore = store.threadState(threadId).runs.length
    setTaskQueues((current) => ({
      ...current,
      [threadId]: (current[threadId] ?? []).filter((item) => item.id !== next.id),
    }))

    void (async () => {
      try {
        const started = await sendTask(next.task, next.mode, next.modelProfile)
        if (started) {
          const deadline = Date.now() + 8000
          while (Date.now() < deadline) {
            await new Promise((resolve) => setTimeout(resolve, 120))
            if (store.threadState(threadId).runs.length > runsBefore) break
          }
        }
      } finally {
        queueProcessingRef.current.delete(threadId)
        setQueueTick((tick) => tick + 1)
      }
    })()
  }, [state, taskQueues, queueTick, sendTask])

  const removeQueuedTask = useCallback((threadId: string, itemId: string): void => {
    setTaskQueues((current) => ({
      ...current,
      [threadId]: (current[threadId] ?? []).filter((item) => item.id !== itemId),
    }))
  }, [])

  const clearTaskQueue = useCallback((threadId: string): void => {
    setTaskQueues((current) => ({ ...current, [threadId]: [] }))
  }, [])

  const submitApproval = useCallback(
    (decisions: ApprovalDecision[]): void => {
      const current = store.getState()
      const threadId = current.activeThreadId
      if (threadId === null) return
      const run = activeRun(store.threadState(threadId))
      if (run === null) return
      void (async () => {
        try {
          await api.submitApproval(run.runId, decisions)
          store.markApprovalSubmitted(threadId, run.runId, decisions)
        } catch (err) {
          if (err instanceof ApiError && err.status === 409) {
            store.setBanner({
              tone: 'info',
              text: '审批提交被拒绝（409）：服务可能已重启，本次等待已失效。正在复核任务状态…',
            })
            // 409 while the view says awaiting = the waiter is gone (server
            // restart). Reconcile so the composer unlocks.
            await reconcileRunRow(threadId, run.runId)
            const still = activeRun(store.threadState(threadId))
            if (still !== null && still.runId === run.runId) {
              store.forceRunTerminal(
                threadId,
                run.runId,
                'failed',
                '服务可能已重启，本次任务已失效；发送新消息可恢复上下文（审批会重新询问）。',
              )
              streamRef.current?.close()
            }
          } else {
            store.setBanner({ tone: 'error', text: `审批提交失败：${err instanceof Error ? err.message : String(err)}` })
          }
        }
      })()
    },
    [reconcileRunRow],
  )

  const cancelActiveRun = useCallback((): void => {
    const current = store.getState()
    const threadId = current.activeThreadId
    if (threadId === null) return
    const queuedCount = (taskQueues[threadId] ?? []).length
    if (queuedCount > 0) setTaskQueues((queues) => ({ ...queues, [threadId]: [] }))
    const run = activeRun(store.threadState(threadId))
    if (run === null) return
    if (queuedCount > 0) {
      store.setBanner({ tone: 'info', text: `正在停止当前任务，并清空了 ${queuedCount} 个排队任务。` })
    }
    void api
      .cancelRun(run.runId)
      .then(() => undefined)
      .catch((err: unknown) => {
        if (err instanceof ApiError && err.status === 409) {
          store.setBanner({ tone: 'info', text: '任务已不在运行（可能刚结束）。正在复核任务状态…' })
          void reconcileRunRow(threadId, run.runId).then(() => {
            const still = activeRun(store.threadState(threadId))
            if (still !== null && still.runId === run.runId) {
              store.forceRunTerminal(
                threadId,
                run.runId,
                'failed',
                '取消未生效：服务可能已重启，本次任务已失效；发送新消息可恢复上下文。',
              )
              streamRef.current?.close()
            }
          })
        } else {
          store.setBanner({ tone: 'error', text: `取消失败：${err instanceof Error ? err.message : String(err)}` })
        }
      })
  }, [reconcileRunRow, taskQueues])

  const dismissBanner = useCallback((): void => {
    store.setBanner(null)
  }, [])

  // Boot: health probe, thread list, and restore the thread from ?thread=.
  useEffect(() => {
    void (async () => {
      try {
        await api.health()
        store.setServerOnline(true)
      } catch {
        store.setServerOnline(false)
      }
      await refreshThreads()
      void refreshModels().catch(() => undefined)
      void refreshSettings().catch(() => undefined)
      void refreshUsage().catch(() => undefined)
      const fromUrl = new URLSearchParams(window.location.search).get('thread')
      if (fromUrl !== null && fromUrl !== '') {
        store.ensureThread(fromUrl)
        store.setActiveThread(fromUrl)
        void loadThread(fromUrl).catch(() => undefined)
      }
    })()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Watchdog poll: reconciles runs whose terminal event cannot arrive
  // (refused, orphaned) and refreshes run rows while a run is live.
  useEffect(() => {
    const timer = setInterval(() => {
      const current = store.getState()
      const threadId = current.activeThreadId
      if (threadId === null) return
      const run = activeRun(store.threadState(threadId))
      if (run === null) return
      void reconcileRunRow(threadId, run.runId).catch(() => undefined)
    }, POLL_INTERVAL_MS)
    return () => clearInterval(timer)
  }, [reconcileRunRow])

  const threadState = state.activeThreadId !== null ? state.byThread[state.activeThreadId] : undefined

  return {
    state,
    threadState: threadState ?? null,
    selectThread,
    newThread,
    createProject,
    pickFolder,
    deleteProject,
    deleteThread,
    sendTask,
    submitTask,
    taskQueues,
    removeQueuedTask,
    clearTaskQueue,
    submitApproval,
    cancelActiveRun,
    dismissBanner,
    modelData,
    refreshModels,
    saveModel,
    removeModel,
    activateModel,
    testModel,
    settingsData,
    updateSettings,
    refreshSettings,
    usageData,
    refreshUsage,
  }
}
