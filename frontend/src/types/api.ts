/** REST request/response shapes for the Alkaid server (`alkaid/server/app.py`). */

import type { AlkaidEvent, RunStatus } from './events'

export interface ThreadSummary {
  thread_id: string
  title: string
  workspace: string
  created_at: number
  last_active_at: number
}

export interface RunRow {
  run_id: string
  thread_id: string
  task: string
  status: RunStatus | string
  created_at: number
  ended_at: number | null
}

export interface RunDetail extends RunRow {
  /** Whether this server process still holds the run's driving task. */
  active?: boolean
}

export interface ThreadEventsResponse {
  events: AlkaidEvent[]
  next_cursor: number
}

export type PermissionMode = 'default' | 'accept-edits' | 'yolo'

export interface ApprovalDecision {
  tool_call_id: string
  decision: 'allow' | 'deny'
  /** Persist an "always allow" rule for this tool when the decision is allow. */
  remember?: boolean
}

/** Cast a run-row status string into the known vocabulary, defaulting to running. */
export function asRunStatus(status: string): RunStatus {
  switch (status) {
    case 'running':
    case 'awaiting_approval':
    case 'completed':
    case 'failed':
    case 'cancelled':
    case 'refused':
      return status
    default:
      return 'running'
  }
}


export interface ModelProfile {
  id: string
  label: string
  model: string
  base_url: string
  api_key_set: boolean
  extra_body: Record<string, unknown> | null
}

export interface ModelProfileInput {
  label: string
  model: string
  base_url: string
  api_key?: string
  extra_body?: Record<string, unknown> | null
}

export type ModelTestInput = Omit<ModelProfileInput, 'label'>

export interface ModelListResponse {
  models: ModelProfile[]
  active: string | null
  environment: { model: string; base_url: string }
}

export interface AppSettings {
  model: string
  base_url: string
  api_key_set: boolean
  api_key_tail: string
  permission_mode: PermissionMode
  workspace: string
  model_profile: string | null
  db_path: string
}

export interface AppSettingsResponse {
  settings: AppSettings
  overridden: string[]
}

export interface AppSettingsUpdate {
  model?: string
  base_url?: string
  api_key?: string
  permission_mode?: PermissionMode
  workspace?: string
}

export interface UsageTotals {
  completed_runs: number
  input_tokens: number
  output_tokens: number
  total_tokens: number
}

export interface UsageResponse {
  totals: UsageTotals
  recent_runs: { run_id: string; usage: Record<string, unknown> }[]
}
