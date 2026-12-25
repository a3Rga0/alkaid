/**
 * Typed wrappers for the Alkaid REST surface. All non-2xx responses raise
 * {@link ApiError} carrying the HTTP status, so callers can branch on 409/404
 * without string matching.
 */

import type {
  AppSettingsResponse,
  AppSettingsUpdate,
  ApprovalDecision,
  Budget,
  MemoryListResponse,
  MemoryPurgeResult,
  MemoryQuery,
  MemoryWriteInput,
  ModelListResponse,
  ModelProfile,
  ModelProfileInput,
  ModelTestInput,
  PermissionMode,
  PermissionRule,
  PermissionRuleInput,
  PermissionsResponse,
  QueueEnqueueResponse,
  RememberedEntry,
  RunDetail,
  RunRow,
  SnapshotListResponse,
  SnapshotRestoreResponse,
  SteerResponse,
  TaskOutputResponse,
  ThreadBudgetResponse,
  ThreadEventsResponse,
  ThreadQueueResponse,
  ThreadSummary,
  ThreadTasksResponse,
  UsageResponse,
  WorktreeCreateResponse,
  WorktreeDiscardResponse,
  WorktreeInfo,
  WorktreeMergeResponse,
} from '../types/api'

/**
 * Resolve the API origin. An explicit VITE_API_BASE always wins (build-prod
 * sets '' to deploy same-origin). Unset, dev rides Vite's /api proxy through
 * same-origin relative paths - no dependency on the backend's CORS whitelist
 * knowing the dev port - while a bare production build keeps the local
 * backend default.
 */
export function resolveApiBase(configured: string | undefined, dev: boolean): string {
  if (configured !== undefined) return configured
  return dev ? '' : 'http://127.0.0.1:8000'
}

export const API_BASE: string = resolveApiBase(
  import.meta.env.VITE_API_BASE as string | undefined,
  import.meta.env.DEV,
)

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
    /** The parsed `detail` of the error body: a plain string for most
     *  refusals, or the structured object (code, message, evidence) the
     *  worktree endpoints answer with. */
    readonly detail: unknown = null,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers)
  if (init?.body !== undefined && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }
  const response = await fetch(API_BASE + path, {
    ...init,
    headers,
  })
  if (!response.ok) {
    const payload: unknown = await response.json().catch(() => null)
    const detail = typeof payload === 'object' && payload !== null && 'detail' in payload
      ? (payload as { detail?: unknown }).detail
      : null
    throw new ApiError(
      response.status,
      typeof detail === 'string' ? detail : `${response.status} ${response.statusText} ${path}`,
      detail,
    )
  }
  return (await response.json()) as T
}

export function buildRunPayload(
  task: string,
  permission_mode: PermissionMode,
  modelProfile?: string,
  budget?: Budget | null,
): {
  task: string
  permission_mode: PermissionMode
  model_profile?: string
  budget?: Budget
} {
  return {
    task,
    permission_mode,
    ...(modelProfile !== undefined && modelProfile !== '' ? { model_profile: modelProfile } : {}),
    ...(budget !== undefined && budget !== null ? { budget } : {}),
  }
}

export const api = {
  health(): Promise<{ ok: boolean }> {
    return request('/api/health')
  },

  listModels(): Promise<ModelListResponse> {
    return request('/api/models')
  },

  createModel(body: ModelProfileInput): Promise<{ model: ModelProfile }> {
    return request('/api/models', { method: 'POST', body: JSON.stringify(body) })
  },

  updateModel(id: string, body: ModelProfileInput): Promise<{ model: ModelProfile }> {
    return request(`/api/models/${encodeURIComponent(id)}`, { method: 'PUT', body: JSON.stringify(body) })
  },

  deleteModel(id: string): Promise<{ removed: string }> {
    return request(`/api/models/${encodeURIComponent(id)}`, { method: 'DELETE' })
  },

  activateModel(id: string): Promise<{ active: string }> {
    return request(`/api/models/${encodeURIComponent(id)}/activate`, { method: 'POST' })
  },

  testModel(body: ModelTestInput): Promise<{ ok: true; reply: string }> {
    return request('/api/models/test', { method: 'POST', body: JSON.stringify(body) })
  },

  getSettings(): Promise<AppSettingsResponse> {
    return request('/api/settings')
  },

  updateSettings(body: AppSettingsUpdate): Promise<{ updated: string[] }> {
    return request('/api/settings', { method: 'PUT', body: JSON.stringify(body) })
  },

  getUsage(): Promise<UsageResponse> {
    return request('/api/usage')
  },

  listThreads(): Promise<ThreadSummary[]> {
    return request<{ threads: ThreadSummary[] }>('/api/threads').then((r) => r.threads)
  },

  pickFolder(initialPath?: string): Promise<{ workspace: string | null }> {
    return request('/api/system/pick-folder', {
      method: 'POST',
      body: JSON.stringify({ initial_path: initialPath }),
    })
  },

  createProject(name: string, parentPath: string): Promise<{ name: string; workspace: string }> {
    return request('/api/projects', {
      method: 'POST',
      body: JSON.stringify({ name, parent_path: parentPath }),
    })
  },

  deleteProject(workspace: string): Promise<{ removed: number; memories_purged?: number; workspace: string }> {
    return request(`/api/projects?workspace=${encodeURIComponent(workspace)}`, { method: 'DELETE' })
  },

  createThread(threadId: string, workspace?: string): Promise<{ thread_id: string; workspace: string }> {
    return request('/api/threads', {
      method: 'POST',
      body: JSON.stringify({ thread_id: threadId, workspace, title: '新会话' }),
    })
  },

  deleteThread(threadId: string): Promise<{ removed: boolean }> {
    return request(`/api/threads/${encodeURIComponent(threadId)}`, { method: 'DELETE' })
  },

  createRun(
    threadId: string,
    body: {
      task: string
      permission_mode: PermissionMode
      model_profile?: string
      budget?: Budget | null
    },
  ): Promise<{ run_id: string; thread_id: string }> {
    return request(`/api/threads/${encodeURIComponent(threadId)}/runs`, {
      method: 'POST',
      body: JSON.stringify(
        buildRunPayload(body.task, body.permission_mode, body.model_profile, body.budget),
      ),
    })
  },

  getRun(runId: string): Promise<RunDetail> {
    return request<{ run: RunRow; active?: boolean }>(`/api/runs/${encodeURIComponent(runId)}`).then((r) => ({
      ...r.run,
      active: r.active,
    }))
  },

  threadEvents(threadId: string, after: number): Promise<ThreadEventsResponse> {
    return request(`/api/threads/${encodeURIComponent(threadId)}/events?after=${after}`)
  },

  listTasks(threadId: string): Promise<ThreadTasksResponse> {
    return request(`/api/threads/${encodeURIComponent(threadId)}/tasks`)
  },

  listSnapshots(threadId: string): Promise<SnapshotListResponse> {
    return request(`/api/threads/${encodeURIComponent(threadId)}/snapshots`)
  },

  restoreSnapshot(
    threadId: string,
    snapshotId: string,
    body: { paths?: string[] } = {},
  ): Promise<SnapshotRestoreResponse> {
    return request(
      `/api/threads/${encodeURIComponent(threadId)}/snapshots/${encodeURIComponent(snapshotId)}/restore`,
      { method: 'POST', body: JSON.stringify(body) },
    )
  },

  taskOutput(
    threadId: string,
    taskId: string,
    after: number,
    stream: 'stdout' | 'stderr' | 'combined' = 'combined',
  ): Promise<TaskOutputResponse> {
    return request(
      `/api/threads/${encodeURIComponent(threadId)}/tasks/${encodeURIComponent(taskId)}` +
        `/output?stream=${stream}&after=${after}`,
    )
  },

  stopTask(
    threadId: string,
    taskId: string,
  ): Promise<{ task_id: string; status: string; exit_code: number | null; note: string }> {
    return request(
      `/api/threads/${encodeURIComponent(threadId)}/tasks/${encodeURIComponent(taskId)}/stop`,
      { method: 'POST', body: JSON.stringify({}) },
    )
  },

  submitApproval(
    runId: string,
    decisions: ApprovalDecision[],
  ): Promise<{ accepted: boolean }> {
    return request(`/api/runs/${encodeURIComponent(runId)}/approval`, {
      method: 'POST',
      body: JSON.stringify({ decisions }),
    })
  },

  cancelRun(runId: string): Promise<{ cancelled: boolean }> {
    return request(`/api/runs/${encodeURIComponent(runId)}/cancel`, {
      method: 'POST',
      body: JSON.stringify({}),
    })
  },

  /** The permissions document: remembered entries, rules, built-in tables. */
  listPermissions(): Promise<PermissionsResponse> {
    return request('/api/permissions')
  },

  createPermissionRule(body: PermissionRuleInput): Promise<{ rule: PermissionRule }> {
    return request('/api/permissions/rules', { method: 'POST', body: JSON.stringify(body) })
  },

  deletePermissionRule(ruleId: string): Promise<{ removed: string }> {
    return request(`/api/permissions/rules/${encodeURIComponent(ruleId)}`, { method: 'DELETE' })
  },

  /** Drop remembered entries by their natural key (omitted axes read as null). */
  deleteRememberedEntry(entry: RememberedEntry): Promise<{ removed: boolean }> {
    const params = new URLSearchParams({ tool: entry.tool })
    if (entry.path !== null) params.set('path', entry.path)
    if (entry.command !== null) params.set('command', entry.command)
    if (entry.domain != null && entry.domain !== '') params.set('domain', entry.domain)
    return request(`/api/permissions/allow?${params.toString()}`, { method: 'DELETE' })
  },

  /** Park one task until the thread's run slot opens (the server queue). */
  enqueue(
    threadId: string,
    body: { task: string; permission_mode?: PermissionMode; model_profile?: string },
  ): Promise<QueueEnqueueResponse> {
    return request(`/api/threads/${encodeURIComponent(threadId)}/queue`, {
      method: 'POST',
      body: JSON.stringify(body),
    })
  },

  /** One memory tier as management rows; workspace rides the query for project scope. */
  listMemory(query: MemoryQuery): Promise<MemoryListResponse> {
    const params = new URLSearchParams({ scope: query.scope })
    if (query.workspace !== undefined && query.workspace !== '') {
      params.set('workspace', query.workspace)
    }
    if (query.limit !== undefined) params.set('limit', String(query.limit))
    if (query.offset !== undefined) params.set('offset', String(query.offset))
    return request(`/api/memory?${params.toString()}`)
  },

  /** Create or overwrite one memory item (sensitive content is refused with 400). */
  createMemory(body: MemoryWriteInput): Promise<{ memory: { key: string; scope: string; status: string } }> {
    return request('/api/memory', { method: 'POST', body: JSON.stringify(body) })
  },

  /** Edit one item's content in place; its first-written time survives. */
  updateMemory(body: MemoryWriteInput): Promise<{ memory: { key: string; scope: string; status: string } }> {
    return request('/api/memory', { method: 'PUT', body: JSON.stringify(body) })
  },

  /** Delete one memory item (key and optional workspace ride the query). */
  deleteMemory(query: { scope: 'user' | 'project'; key: string; workspace?: string }): Promise<{ removed: string }> {
    const params = new URLSearchParams({ scope: query.scope, key: query.key })
    if (query.workspace !== undefined && query.workspace !== '') {
      params.set('workspace', query.workspace)
    }
    return request(`/api/memory?${params.toString()}`, { method: 'DELETE' })
  },

  /** Clear whole tiers: one tier, or both (user plus this workspace's project tier). */
  purgeMemory(query: { scope: 'user' | 'project' | 'both'; workspace?: string }): Promise<MemoryPurgeResult> {
    const params = new URLSearchParams({ scope: query.scope })
    if (query.workspace !== undefined && query.workspace !== '') {
      params.set('workspace', query.workspace)
    }
    return request(`/api/memory/all?${params.toString()}`, { method: 'DELETE' })
  },

  listQueue(threadId: string): Promise<ThreadQueueResponse> {
    return request(`/api/threads/${encodeURIComponent(threadId)}/queue`)
  },

  clearQueue(threadId: string): Promise<{ canceled: number }> {
    return request(`/api/threads/${encodeURIComponent(threadId)}/queue`, {
      method: 'DELETE',
    })
  },

  cancelQueueItem(
    threadId: string,
    itemId: string,
  ): Promise<{ item_id: string; status: string; task: string }> {
    return request(
      `/api/threads/${encodeURIComponent(threadId)}/queue/${encodeURIComponent(itemId)}`,
      { method: 'DELETE' },
    )
  },

  /** Steer one live run: the text joins its next model turn. */
  steer(runId: string, text: string): Promise<SteerResponse> {
    return request(`/api/runs/${encodeURIComponent(runId)}/steer`, {
      method: 'POST',
      body: JSON.stringify({ text }),
    })
  },

  /** The thread's budget override, effective ceiling, and spend. */
  getThreadBudget(threadId: string): Promise<ThreadBudgetResponse> {
    return request(`/api/threads/${encodeURIComponent(threadId)}/budget`)
  },

  /** Replace the thread's budget override (both axes at once). */
  putThreadBudget(
    threadId: string,
    body: Budget,
  ): Promise<ThreadBudgetResponse> {
    return request(`/api/threads/${encodeURIComponent(threadId)}/budget`, {
      method: 'PUT',
      body: JSON.stringify(body),
    })
  },

  /** Clear the thread's budget override (global default takes over). */
  deleteThreadBudget(threadId: string): Promise<ThreadBudgetResponse & { removed: boolean }> {
    return request(`/api/threads/${encodeURIComponent(threadId)}/budget`, {
      method: 'DELETE',
    })
  },

  /** Give the thread its own worktree (human action; refusals answer 409
   *  with a structured detail whose `code` names the guard). */
  createWorktree(threadId: string): Promise<WorktreeCreateResponse> {
    return request(`/api/threads/${encodeURIComponent(threadId)}/worktree`, {
      method: 'POST',
      body: JSON.stringify({}),
    })
  },

  /** The thread's isolation view; worktree is null while it runs shared. */
  getWorktree(threadId: string): Promise<{ worktree: WorktreeInfo | null }> {
    return request(`/api/threads/${encodeURIComponent(threadId)}/worktree`)
  },

  /** Merge the worktree branch into the base workspace (human action). */
  mergeWorktree(threadId: string, message?: string): Promise<WorktreeMergeResponse> {
    return request(`/api/threads/${encodeURIComponent(threadId)}/worktree/merge`, {
      method: 'POST',
      body: JSON.stringify(message !== undefined && message !== '' ? { message } : {}),
    })
  },

  /** Discard the worktree: directory, branch, and every change in it. */
  discardWorktree(threadId: string): Promise<WorktreeDiscardResponse> {
    return request(`/api/threads/${encodeURIComponent(threadId)}/worktree`, {
      method: 'DELETE',
    })
  },
}
