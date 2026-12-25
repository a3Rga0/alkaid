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
import { activeRun, queueWatchActive } from '../state/reducer'
import { isOrphanRun } from '../lib/runLiveness'
import { isTerminalEvent } from '../types/events'
import type {
  AppSettingsResponse,
  AppSettingsUpdate,
  ApprovalDecision,
  Budget,
  MemoryListResponse,
  MemoryQuery,
  MemoryWriteInput,
  ModelListResponse,
  ModelProfileInput,
  ModelTestInput,
  PermissionMode,
  PermissionRuleInput,
  PermissionsResponse,
  RememberedEntry,
  TaskOutputResponse,
  ThreadBudgetResponse,
  ThreadTasksResponse,
  UsageResponse,
  WorktreeInfo,
} from '../types/api'
import { asRunStatus } from '../types/api'
import { restoreConflictText, restoreSuccessBanner } from '../lib/restoreUi'
import { classifySendFailure, enqueuedFallbackBanner, sendErrorText, submitAction } from '../lib/submitPaths'
import { errorText, foldLoad } from '../lib/managerLoad'
import {
  discardResultText,
  mergeResultText,
  worktreeProblemFrom,
  worktreeProblemText,
  type WorktreeProblem,
} from '../lib/worktreeUi'

const POLL_INTERVAL_MS = 15_000
const QUEUE_POLL_INTERVAL_MS = 5_000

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
  const [permissionsData, setPermissionsData] = useState<PermissionsResponse | null>(null)
  const [memoryData, setMemoryData] = useState<MemoryListResponse | null>(null)
  const [taskData, setTaskData] = useState<ThreadTasksResponse | null>(null)
  const [threadBudget, setThreadBudget] = useState<ThreadBudgetResponse | null>(null)
  const [budgetBusy, setBudgetBusy] = useState(false)
  const [worktreeData, setWorktreeData] = useState<WorktreeInfo | null>(null)
  const [worktreeProblem, setWorktreeProblem] = useState<WorktreeProblem | null>(null)
  const [worktreeBusy, setWorktreeBusy] = useState(false)
  const submitInFlightRef = useRef<Set<string>>(new Set())
  const streamRef = useRef<RunStream | null>(null)
  const intentRef = useRef(0)
  const tasksBackfillTimer = useRef<number | null>(null)
  const chainCheckTimer = useRef<number | null>(null)

  /** Refresh the active thread's workspace background tasks (the panel's data). */
  const refreshTasks = useCallback(async (): Promise<void> => {
    const threadId = store.getState().activeThreadId
    if (threadId === null) return
    setTaskData(await api.listTasks(threadId))
  }, [])

  /**
   * Refresh one thread's REST snapshot index: pre-restore snapshots and
   * snapshots of runs whose events were lost never appear in the event
   * log, so the listing is their only source (pulled on thread load and
   * after every restore).
   */
  const refreshSnapshots = useCallback(async (threadId?: string): Promise<void> => {
    const id = threadId ?? store.getState().activeThreadId
    if (id === null) return
    try {
      store.setSnapshots(id, (await api.listSnapshots(id)).snapshots)
    } catch {
      // The listing supplements the event index; its failure is non-fatal.
    }
  }, [])

  /**
   * Refresh the active thread's budget view (override, effective ceiling,
   * accumulated spend). Best-effort like the snapshot pull: an unknown
   * thread (registered lazily on its first run) simply has no view yet.
   */
  const refreshThreadBudget = useCallback(async (threadId?: string): Promise<void> => {
    const id = threadId ?? store.getState().activeThreadId
    if (id === null) return
    try {
      setThreadBudget(await api.getThreadBudget(id))
    } catch {
      setThreadBudget(null)
    }
  }, [])

  const saveThreadBudget = useCallback(async (budget: Budget): Promise<void> => {
    const threadId = store.getState().activeThreadId
    if (threadId === null) return
    setBudgetBusy(true)
    try {
      setThreadBudget(await api.putThreadBudget(threadId, budget))
    } finally {
      setBudgetBusy(false)
    }
  }, [])

  const clearThreadBudget = useCallback(async (): Promise<void> => {
    const threadId = store.getState().activeThreadId
    if (threadId === null) return
    setBudgetBusy(true)
    try {
      setThreadBudget(await api.deleteThreadBudget(threadId))
    } finally {
      setBudgetBusy(false)
    }
  }, [])

  /**
   * Worktree isolation of the active thread: the REST view (null = the
   * thread runs shared), and the three human actions. Worktree state has
   * no SSE channel by design, so every action re-pulls the view; a
   * structured refusal (the 409 detail's code and evidence) lands in
   * `worktreeProblem` for the panel to render instead of a banner, while
   * the thread list is refreshed for the sidebar badge. Only
   * WORKTREE_MISSING may collapse the view to null - that is the one
   * refusal whose remedy IS the closed panel's discard-record path.
   * Every other refusal is transient (a repo lock, a busy directory):
   * the previous view stays and the failure surfaces as an error
   * banner, never as a silent collapse into the closed dead end. A
   * plain transport failure leaves the previous view untouched.
   */
  const refreshWorktree = useCallback(async (threadId?: string): Promise<void> => {
    const id = threadId ?? store.getState().activeThreadId
    if (id === null) return
    try {
      setWorktreeData((await api.getWorktree(id)).worktree)
      setWorktreeProblem(null)
    } catch (err) {
      const problem = worktreeProblemFrom(err)
      if (problem === null) return
      if (problem.code === 'WORKTREE_MISSING') {
        setWorktreeData(null)
        setWorktreeProblem(problem)
        return
      }
      store.setBanner({
        tone: 'error',
        text: `任务隔离状态刷新失败：${worktreeProblemText(problem)}`,
      })
    }
  }, [])

  const runWorktreeAction = useCallback(
    async (action: (threadId: string) => Promise<unknown>): Promise<boolean> => {
      const threadId = store.getState().activeThreadId
      if (threadId === null) return false
      setWorktreeBusy(true)
      try {
        await action(threadId)
        // Threads first, worktree view second: the composer chip falls
        // back to the listing's badge while the panel still shows the
        // old binding, so updating the listing first keeps chip and
        // panel from contradicting each other for a beat.
        await refreshThreads()
        await refreshWorktree(threadId)
        return true
      } catch (err) {
        const problem = worktreeProblemFrom(err)
        if (problem !== null) setWorktreeProblem(problem)
        else {
          store.setBanner({
            tone: 'error',
            text: `任务隔离操作失败：${err instanceof Error ? err.message : String(err)}`,
          })
        }
        return false
      } finally {
        setWorktreeBusy(false)
      }
    },
    [refreshWorktree],
  )

  const createIsolation = useCallback(
    (): Promise<boolean> => runWorktreeAction((threadId) => api.createWorktree(threadId)),
    [runWorktreeAction],
  )

  const mergeIsolation = useCallback(
    (): Promise<boolean> =>
      runWorktreeAction(async (threadId) => {
        const res = await api.mergeWorktree(threadId)
        store.setBanner({ tone: 'info', text: mergeResultText(res) })
      }),
    [runWorktreeAction],
  )

  const discardIsolation = useCallback(
    (): Promise<boolean> =>
      runWorktreeAction(async (threadId) => {
        const res = await api.discardWorktree(threadId)
        store.setBanner({ tone: 'info', text: discardResultText(res.branch) })
      }),
    [runWorktreeAction],
  )

  /**
   * A background task can end while no run streams (it outlived its run and
   * the thread is idle), so its terminal event reaches nobody live. When the
   * task panel's poll sees a task flip terminal, backfill the thread's event
   * log from the last seen seq; a short timer coalesces a batch of flips
   * into one fetch. The backfill may also be the first place a terminal run
   * event lands (the stream that would have delivered it never did): then,
   * or when the thread is left waiting on its queue, the chain check runs
   * so a dispatched follow-up run is picked up.
   */
  const onTasksTerminal = useCallback((): void => {
    if (tasksBackfillTimer.current !== null) return
    tasksBackfillTimer.current = window.setTimeout(() => {
      tasksBackfillTimer.current = null
      const threadId = store.getState().activeThreadId
      if (threadId === null) return
      const after = store.threadState(threadId).maxSeq
      void api
        .threadEvents(threadId, after)
        .then((res) => {
          store.backfill(threadId, res.events)
          if (
            res.events.some(isTerminalEvent) ||
            queueWatchActive(store.threadState(threadId))
          ) {
            chainCheckRef.current()
          }
        })
        .catch(() => undefined)
    }, 300)
  }, [])

  const fetchTaskOutput = useCallback(
    (taskId: string, after: number): Promise<TaskOutputResponse> => {
      const threadId = store.getState().activeThreadId
      if (threadId === null) return Promise.reject(new Error('no active thread'))
      return api.taskOutput(threadId, taskId, after)
    },
    [],
  )

  /**
   * Replace the active thread's queue view with the server's pending rows.
   * The queue.* events keep it in step live; this pull is the baseline a
   * fresh page (or a stream that was already closed) cannot derive from
   * them, so it stays best-effort.
   */
  const refreshQueue = useCallback(async (threadId?: string): Promise<void> => {
    const id = threadId ?? store.getState().activeThreadId
    if (id === null) return
    try {
      store.setQueue(id, (await api.listQueue(id)).items)
    } catch {
      // Queue freshness is non-fatal: live events re-align the view.
    }
  }, [])

  /**
   * Pull the thread's event tail once. Thread-level facts (queue and
   * steering rows) do not ride a run's SSE stream, so after actions that
   * produce them - a steer, an enqueue - this fetch is what surfaces the
   * bubble or chip at once instead of at the run's next event.
   */
  const pullThreadTail = useCallback((threadId: string): void => {
    const after = store.threadState(threadId).maxSeq
    void api
      .threadEvents(threadId, after)
      .then((res) => store.backfill(threadId, res.events))
      .catch(() => undefined)
  }, [])

  // Latest-ref bridge: the stream's terminal hook schedules the queue
  // chain check, whose callback (defined below) needs the stream factory.
  const chainCheckRef = useRef<(delayMs?: number) => void>(() => undefined)

  const ensureStream = useCallback((): RunStream => {
    if (streamRef.current !== null) return streamRef.current
    const stream = new RunStream({
      url: (runId, after) => `${API_BASE}/api/runs/${encodeURIComponent(runId)}/events?after=${after}`,
      onEvent: (event) => {
        store.applyEvents(event.thread_id, [event])
        if (isTerminalEvent(event)) {
          void refreshThreads()
          // The finished run changed the thread's accumulated spend.
          void refreshThreadBudget().catch(() => undefined)
          // An isolated run's end changed the binding view too (dirty
          // files, commits ahead) - the panel has no channel of its own.
          void refreshWorktree(event.thread_id).catch(() => undefined)
          chainCheckRef.current()
        }
        if (event.type.startsWith('task.')) void refreshTasks().catch(() => undefined)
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
  }, [refreshTasks, refreshThreadBudget, refreshWorktree])

  /**
   * After a run ends, the server may dispatch a queued task into the freed
   * slot moments later - but the terminal event just closed our stream, so
   * nobody would hear the new run started. One delayed backfill (and one
   * more beat while queued rows still wait) picks the chain back up and
   * reopens the stream on the dispatched run.
   */
  const scheduleChainCheck = useCallback(
    (delayMs = 500): void => {
      if (chainCheckTimer.current !== null) window.clearTimeout(chainCheckTimer.current)
      chainCheckTimer.current = window.setTimeout(() => {
        chainCheckTimer.current = null
        const threadId = store.getState().activeThreadId
        if (threadId === null) return
        const after = store.threadState(threadId).maxSeq
        void api
          .threadEvents(threadId, after)
          .then((res) => {
            store.backfill(threadId, res.events)
          })
          .catch(() => undefined)
          .then(() => {
            if (store.getState().activeThreadId !== threadId) return
            const snapshot = store.threadState(threadId)
            const live = activeRun(snapshot)
            if (live !== null) {
              streamRef.current?.close()
              ensureStream().open(live.runId, snapshot.maxSeq)
              return
            }
            if (snapshot.queue.some((row) => row.kind === 'after_run')) {
              scheduleChainCheck(1500)
            }
          })
      }, delayMs)
    },
    // Self-referencing on purpose: the trailing retry schedules the same
    // check once more while queued rows still wait.
    [ensureStream],
  )

  useEffect(() => {
    chainCheckRef.current = scheduleChainCheck
  }, [scheduleChainCheck])

  useEffect(
    () => () => {
      if (chainCheckTimer.current !== null) window.clearTimeout(chainCheckTimer.current)
    },
    [],
  )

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
          streamRef.current?.closeRun(runId)
        }
        return
      }
      if (isOrphanRun(row)) {
        const note = '后端已不再执行该任务（active=false），已结束本地等待。你可以重新发送任务。'
        store.forceRunTerminal(threadId, runId, 'failed', note)
        streamRef.current?.closeRun(runId)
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
        streamRef.current?.closeRun(runId)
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
      void refreshTasks().catch(() => undefined)
      void refreshSnapshots(threadId)
      void refreshThreadBudget(threadId)
      void refreshWorktree(threadId)
      // The queue pull decides the next move: a thread left waiting on
      // pending rows with no run to watch gets a chain check, because
      // the server may dispatch a row into a slot at any moment and no
      // stream would otherwise notice.
      void refreshQueue(threadId).then(() => {
        if (
          token === intentRef.current &&
          store.getState().activeThreadId === threadId &&
          queueWatchActive(store.threadState(threadId))
        ) {
          chainCheckRef.current()
        }
      })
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
    [ensureStream, reconcileRunRow, refreshQueue, refreshSnapshots, refreshTasks, refreshThreadBudget, refreshWorktree],
  )

  const selectThread = useCallback(
    (threadId: string): void => {
      streamRef.current?.close()
      // Drop the previous thread's task rows first: the refresh below takes
      // a moment, and the panel would otherwise show the old workspace's
      // tasks under the new thread for up to one poll interval.
      setTaskData(null)
      setThreadBudget(null)
      setWorktreeData(null)
      setWorktreeProblem(null)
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
      // A fresh conversation has no tasks yet; clear whatever the previously
      // active thread was showing so the panel starts empty, not stale.
      setTaskData(null)
      setWorktreeData(null)
      setWorktreeProblem(null)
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

  /**
   * List refreshes fold failures into the data structure itself (empty
   * rows plus the backend's detail as `error`), so a page never hangs on
   * "loading" after a failed fetch and never shows the previous tier's
   * rows behind an error. See lib/managerLoad.ts.
   */
  const refreshPermissions = useCallback(async (): Promise<void> => {
    const failed = (): PermissionsResponse => ({
      version: 0,
      file: '',
      allow: [],
      rules: [],
      sensitive: { deny: [], ask: [] },
    })
    try {
      setPermissionsData(
        foldLoad<PermissionsResponse>({ ok: true, data: await api.listPermissions() }, failed),
      )
    } catch (err) {
      setPermissionsData(foldLoad<PermissionsResponse>({ ok: false, message: errorText(err) }, failed))
    }
  }, [])

  const addRule = useCallback(async (input: PermissionRuleInput): Promise<void> => {
    await api.createPermissionRule(input)
    await refreshPermissions()
  }, [refreshPermissions])

  const removeRule = useCallback(async (ruleId: string): Promise<void> => {
    await api.deletePermissionRule(ruleId)
    await refreshPermissions()
  }, [refreshPermissions])

  const removeRememberedEntry = useCallback(async (entry: RememberedEntry): Promise<void> => {
    await api.deleteRememberedEntry(entry)
    await refreshPermissions()
  }, [refreshPermissions])

  /**
   * Memory management: the refresh remembers the last listing query so
   * the write callbacks (save, remove, purge) can re-pull exactly the
   * tier the manager page is showing, and folds failures into the data
   * structure (empty rows plus the backend detail) instead of leaving
   * the page loading forever or showing the previous tier's rows. A
   * create answers 400 with a sensitive-pattern label in the message -
   * the banner text the page surfaces verbatim.
   */
  const memoryQueryRef = useRef<MemoryQuery | null>(null)
  const refreshMemory = useCallback(async (query?: MemoryQuery): Promise<void> => {
    const effective = query ?? memoryQueryRef.current
    if (effective === null) return
    memoryQueryRef.current = effective
    const failed = (): MemoryListResponse => ({ items: [], count: 0 })
    try {
      setMemoryData(foldLoad<MemoryListResponse>({ ok: true, data: await api.listMemory(effective) }, failed))
    } catch (err) {
      setMemoryData(foldLoad<MemoryListResponse>({ ok: false, message: errorText(err) }, failed))
    }
  }, [])

  const saveMemory = useCallback(
    async (input: MemoryWriteInput, mode: 'create' | 'update'): Promise<void> => {
      if (mode === 'create') await api.createMemory(input)
      else await api.updateMemory(input)
      await refreshMemory()
    },
    [refreshMemory],
  )

  const removeMemory = useCallback(
    async (query: { scope: 'user' | 'project'; key: string; workspace?: string }): Promise<void> => {
      await api.deleteMemory(query)
      await refreshMemory()
    },
    [refreshMemory],
  )

  const purgeMemory = useCallback(
    async (scope: 'user' | 'project' | 'both', workspace?: string): Promise<number> => {
      const result = await api.purgeMemory({ scope, workspace })
      await refreshMemory()
      return result.purged
    },
    [refreshMemory],
  )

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
   * rewired when this thread is still the one on screen. A 409 - the
   * server's busy guard refusing what this tab's view considered an idle
   * thread, typically a run in another tab - falls back to enqueueing the
   * task instead of dead-ending the send, and one reconcile pull fetches
   * the state our view missed.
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
          const failure = classifySendFailure(err)
          if (failure.kind === 'busy') {
            try {
              await api.enqueue(threadId, {
                task,
                permission_mode: mode,
                model_profile: modelProfile || undefined,
              })
              store.setBanner(enqueuedFallbackBanner())
              store.ensureThread(threadId)
              pullThreadTail(threadId)
              // Reconcile the view with the run our tab could not see: the
              // chain check backfills the thread tail and, finding a live
              // run, reopens the stream on it.
              chainCheckRef.current(0)
              return true
            } catch (enqErr) {
              store.setBanner({
                tone: 'error',
                text: `排队失败：${enqErr instanceof Error ? enqErr.message : String(enqErr)}`,
              })
              return false
            }
          }
          store.setBanner({ tone: 'error', text: sendErrorText(failure.message) })
          return false
        }
      })()
    },
    [ensureStream, pullThreadTail],
  )

  /**
   * Submit a task on the two paths the queue split open: an idle thread
   * starts its run directly (today's behavior); a busy thread parks the
   * task in the server's queue, which survives refreshes and restarts and
   * dispatches itself when the slot frees. While the createRun POST is in
   * flight a re-entrant submit is dropped outright (not enqueued), so one
   * draft can never land twice. Resolves to true when the task was sent or
   * queued (the composer clears its draft only then).
   */
  const submitTask = useCallback(
    (task: string, mode: PermissionMode, modelProfile?: string): Promise<boolean> => {
      const threadId = store.getState().activeThreadId
      if (threadId === null) return Promise.resolve(false)
      const action = submitAction(
        activeRun(store.threadState(threadId)) !== null,
        submitInFlightRef.current.has(threadId),
      )
      // POST 在途的重入直接丢弃（草稿保留）：同一文本不能既在发送又被入队。
      if (action === 'drop') return Promise.resolve(false)
      if (action === 'enqueue') {
        return api
          .enqueue(threadId, {
            task,
            permission_mode: mode,
            model_profile: modelProfile || undefined,
          })
          .then(() => {
            // The queue.enqueued fact is thread-level: pull the tail so
            // the waiting chip appears at once (the run's stream, if
            // any, no longer carries thread-level events).
            pullThreadTail(threadId)
            return true
          })
          .catch((err: unknown) => {
            store.setBanner({
              tone: 'error',
              text: `排队失败：${err instanceof Error ? err.message : String(err)}`,
            })
            return false
          })
      }
      submitInFlightRef.current.add(threadId)
      return sendTask(task, mode, modelProfile).finally(() => {
        submitInFlightRef.current.delete(threadId)
      })
    },
    [sendTask, pullThreadTail],
  )

  /**
   * Steer the live run: the text joins its next model turn instead of
   * waiting for the run to end. Fails softly - a run that just ended
   * answers 409 and the banner says the steer never landed. On success
   * the thread tail is pulled once: the steer.queued fact is thread-level
   * and the run's stream does not carry those, so this is what makes the
   * intervention bubble appear immediately.
   */
  const steerTask = useCallback(
    (runId: string, text: string): Promise<boolean> => {
      return api
        .steer(runId, text)
        .then(() => {
          const threadId = store.getState().activeThreadId
          if (threadId !== null) pullThreadTail(threadId)
          return true
        })
        .catch((err: unknown) => {
          if (err instanceof ApiError && err.status === 409) {
            store.setBanner({ tone: 'info', text: '任务已不在运行，插话未送达；可改用排队。' })
          } else if (err instanceof ApiError && err.status === 404) {
            store.setBanner({ tone: 'info', text: '任务记录已不存在，插话未送达。' })
          } else {
            store.setBanner({
              tone: 'error',
              text: `插话失败：${err instanceof Error ? err.message : String(err)}`,
            })
          }
          return false
        })
    },
    [pullThreadTail],
  )

  /** Drop one pending row of the server queue (the chip's × button). */
  const removeQueuedTask = useCallback(
    (threadId: string, itemId: string): void => {
      void api
        .cancelQueueItem(threadId, itemId)
        .catch((err: unknown) => {
          store.setBanner({
            tone: 'error',
            text: `移除排队任务失败：${err instanceof Error ? err.message : String(err)}`,
          })
        })
        .finally(() => void refreshQueue(threadId))
    },
    [refreshQueue],
  )

  /** Clear every pending row of the server queue (the panel's broom). */
  const clearTaskQueue = useCallback(
    (threadId: string): void => {
      void api
        .clearQueue(threadId)
        .then(() => void refreshQueue(threadId))
        .catch((err: unknown) => {
          store.setBanner({
            tone: 'error',
            text: `清空排队失败：${err instanceof Error ? err.message : String(err)}`,
          })
        })
    },
    [refreshQueue],
  )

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
              text: '审批提交未生效（409）：正在复核任务状态…',
            })
            // A 409 only says this approval was not accepted; it does not
            // prove a restart. Reconcile against the server row so the
            // composer unlocks only when the run is genuinely no longer live.
            // Reconcile uses the server row as the source of truth. A healthy
            // running row must stay running; terminal/orphan/missing rows are
            // closed by reconcileRunRow itself.
            await reconcileRunRow(threadId, run.runId)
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
    const queuedCount = store
      .threadState(threadId)
      .queue.filter((row) => row.kind === 'after_run').length
    if (queuedCount > 0) {
      void api
        .clearQueue(threadId)
        .then((res) => {
          store.setBanner({ tone: 'info', text: `正在停止当前任务，并清空了 ${res.canceled} 个排队任务。` })
          void refreshQueue(threadId)
        })
        .catch(() => undefined)
    }
    const run = activeRun(store.threadState(threadId))
    if (run === null) return
    void api
      .cancelRun(run.runId)
      .then(() => undefined)
      .catch((err: unknown) => {
        if (err instanceof ApiError && err.status === 409) {
          store.setBanner({ tone: 'info', text: '任务已不在运行（可能刚结束）。正在复核任务状态…' })
          void reconcileRunRow(threadId, run.runId)
        } else {
          store.setBanner({ tone: 'error', text: `取消失败：${err instanceof Error ? err.message : String(err)}` })
        }
      })
  }, [reconcileRunRow, refreshQueue])

  const dismissBanner = useCallback((): void => {
    store.setBanner(null)
  }, [])

  /** Stop one background task of the active thread's workspace (human action). */
  const stopTask = useCallback(
    async (taskId: string): Promise<void> => {
      const threadId = store.getState().activeThreadId
      if (threadId === null) return
      try {
        await api.stopTask(threadId, taskId)
      } catch (err) {
        store.setBanner({
          tone: 'error',
          text: `停止后台任务失败：${err instanceof Error ? err.message : String(err)}`,
        })
        return
      }
      await refreshTasks().catch(() => undefined)
    },
    [refreshTasks],
  )

  /**
   * Roll the active thread's workspace back to one snapshot (human
   * action, same class as cancelling a run). Without `paths` the whole
   * walkable tree returns to the snapshot's state; with `paths` only the
   * listed files. The success banner consumes the whole result - counts,
   * partial-failure tone when files were skipped, and an undo action that
   * restores the pre-restore snapshot the server took first.
   */
  const restoreFromSnapshot = useCallback(
    async function restoreFromSnapshot(snapshotId: string, paths?: string[]): Promise<void> {
      const current = store.getState()
      const threadId = current.activeThreadId
      if (threadId === null || current.restoreBusy) return
      store.setRestoreBusy(true)
      let result
      try {
        result = await api.restoreSnapshot(
          threadId,
          snapshotId,
          paths === undefined ? {} : { paths },
        )
      } catch (err) {
        store.setRestoreBusy(false)
        if (err instanceof ApiError && err.status === 409) {
          store.setBanner({ tone: 'error', text: restoreConflictText(err.message) })
        } else {
          store.setBanner({
            tone: 'error',
            text: `回滚失败：${err instanceof Error ? err.message : String(err)}`,
          })
        }
        return
      }
      const preId = result.pre_restore_snapshot_id
      store.setBanner(
        restoreSuccessBanner(result, () => {
          if (preId !== null) void restoreFromSnapshot(preId)
        }),
      )
      store.setRestoreBusy(false)
      // The pre-restore snapshot emits no events; pull the REST index so
      // the restore-points section and any run it belongs to stay current.
      void refreshSnapshots(threadId)
      // Nothing emits events for a restore; re-pull the tail anyway so any
      // server-side derived state stays fresh.
      const after = store.threadState(threadId).maxSeq
      void api
        .threadEvents(threadId, after)
        .then((res) => store.backfill(threadId, res.events))
        .catch(() => undefined)
    },
    [refreshSnapshots],
  )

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
  const queuedItems =
    threadState !== undefined ? threadState.queue.filter((row) => row.kind === 'after_run') : []

  // Idle-queue poll: pending rows with no run to watch is the one state
  // nothing else observes (no stream, no watchdog target), so a low-
  // frequency poll takes over. Each tick re-pulls the queue (the read
  // also kicks the server's dispatch) and the event tail, so a run the
  // server starts from the queue surfaces - and gets its stream opened -
  // without any user action. The interval stops itself the moment the
  // queue empties or a run goes live: the effect's condition turns false
  // and the cleanup clears the timer.
  // The watched thread id, not just the boolean: switching between two
  // threads that both wait on an idle queue has to re-arm the interval for
  // the thread now on screen, which a boolean dependency never does.
  const queueWatchThreadId =
    threadState !== undefined && queueWatchActive(threadState) ? state.activeThreadId : null
  useEffect(() => {
    if (queueWatchThreadId === null) return
    const threadId = queueWatchThreadId
    let inFlight = false
    const timer = window.setInterval(() => {
      if (inFlight) return
      inFlight = true
      void (async () => {
        try {
          await refreshQueue(threadId)
          if (store.getState().activeThreadId !== threadId) return
          const after = store.threadState(threadId).maxSeq
          const res = await api.threadEvents(threadId, after)
          store.backfill(threadId, res.events)
          const snap = store.threadState(threadId)
          const live = activeRun(snap)
          if (live !== null && store.getState().activeThreadId === threadId) {
            streamRef.current?.close()
            ensureStream().open(live.runId, snap.maxSeq)
          }
        } catch {
          // The next tick retries; the queue is durable either way.
        } finally {
          inFlight = false
        }
      })()
    }, QUEUE_POLL_INTERVAL_MS)
    return () => window.clearInterval(timer)
  }, [queueWatchThreadId, ensureStream, refreshQueue])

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
    steerTask,
    queuedItems,
    removeQueuedTask,
    clearTaskQueue,
    refreshQueue,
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
    permissionsData,
    refreshPermissions,
    addRule,
    removeRule,
    removeRememberedEntry,
    memoryData,
    refreshMemory,
    saveMemory,
    removeMemory,
    purgeMemory,
    threadBudget,
    budgetBusy,
    refreshThreadBudget,
    saveThreadBudget,
    clearThreadBudget,
    worktreeData,
    worktreeProblem,
    worktreeBusy,
    refreshWorktree,
    createIsolation,
    mergeIsolation,
    discardIsolation,
    taskData,
    refreshTasks,
    onTasksTerminal,
    stopTask,
    fetchTaskOutput,
    restoreFromSnapshot,
  }
}
