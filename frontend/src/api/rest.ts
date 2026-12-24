/**
 * Typed wrappers for the Alkaid REST surface. All non-2xx responses raise
 * {@link ApiError} carrying the HTTP status, so callers can branch on 409/404
 * without string matching.
 */

import type {
  AppSettingsResponse,
  AppSettingsUpdate,
  ApprovalDecision,
  ModelListResponse,
  ModelProfile,
  ModelProfileInput,
  ModelTestInput,
  PermissionMode,
  RunDetail,
  RunRow,
  ThreadEventsResponse,
  ThreadSummary,
  UsageResponse,
} from '../types/api'

export const API_BASE: string =
  (import.meta.env.VITE_API_BASE as string | undefined) ?? 'http://127.0.0.1:8000'

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(API_BASE + path, {
    headers: { 'Content-Type': 'application/json' },
    ...init,
  })
  if (!response.ok) {
    const payload: unknown = await response.json().catch(() => null)
    const detail = typeof payload === 'object' && payload !== null && 'detail' in payload
      ? (payload as { detail?: unknown }).detail
      : null
    throw new ApiError(
      response.status,
      typeof detail === 'string' ? detail : `${response.status} ${response.statusText} ${path}`,
    )
  }
  return (await response.json()) as T
}

export function buildRunPayload(
  task: string,
  permission_mode: PermissionMode,
  modelProfile?: string,
): { task: string; permission_mode: PermissionMode; model_profile?: string } {
  return {
    task,
    permission_mode,
    ...(modelProfile !== undefined && modelProfile !== '' ? { model_profile: modelProfile } : {}),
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
    body: { task: string; permission_mode: PermissionMode; model_profile?: string },
  ): Promise<{ run_id: string; thread_id: string }> {
    return request(`/api/threads/${encodeURIComponent(threadId)}/runs`, {
      method: 'POST',
      body: JSON.stringify(buildRunPayload(body.task, body.permission_mode, body.model_profile)),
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
}
