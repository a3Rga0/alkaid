/** REST request/response shapes for the Alkaid server (`alkaid/server/app.py`). */

import type { AlkaidEvent, RunStatus } from './events'
import type { PendingQueueItem } from './queue'

export interface ThreadSummary {
  thread_id: string
  title: string
  workspace: string
  created_at: number
  last_active_at: number
  /** Live worktree binding status ('active'); null = the thread runs shared. */
  worktree_status?: string | null
  /** The isolated branch name when worktree_status is 'active'; else null. */
  worktree_branch?: string | null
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

/** One background terminal task row (`GET /api/threads/{id}/tasks`). */
export interface TaskRecord {
  task_id: string
  name: string | null
  command: string
  status: string
  pid: number
  exit_code: number | null
  started_at: number
  ended_at: number | null
  duration_s: number
  started_by_run: string | null
  started_by_thread: string | null
}

export interface ThreadTasksResponse {
  tasks: TaskRecord[]
}

/** One pre-run file snapshot (`GET /api/threads/{id}/snapshots`). */
export interface SnapshotRecord {
  snapshot_id: string
  thread_id: string
  run_id: string | null
  workspace: string
  reason: string
  status: string
  file_count: number
  total_bytes: number
  skipped_count: number
  created_at: number
  /** False for truncated snapshots: a full rollback would delete what they never captured. */
  restorable: boolean
}

export interface SnapshotListResponse {
  snapshots: SnapshotRecord[]
}

/** The result of one user rollback (`POST .../snapshots/{id}/restore`). */
export interface SnapshotRestoreResponse {
  restore_id: string
  /** Snapshot taken right before the restore; restoring it undoes the rollback. */
  pre_restore_snapshot_id: string | null
  restored_files: number
  deleted_files: number
  skipped_files: number
}

/** The incremental output read of one task (`GET .../tasks/{id}/output`). */
export interface TaskOutputResponse {
  task_id: string
  status: string
  output: string
  next_cursor: number
  discarded_bytes: number
  encoding_note: string | null
  truncated_chars: number
  note: string | null
}

/** One task parked until the thread's run slot opens (`POST .../queue`). */
export interface QueueEnqueueResponse {
  item: PendingQueueItem
  /** 1-based position among the thread's pending rows at enqueue time. */
  position: number
}

export interface ThreadQueueResponse {
  items: PendingQueueItem[]
}

/** The queued row a steer request parked on its target run. */
export interface SteerResponse {
  item: PendingQueueItem
}

export type PermissionMode = 'default' | 'accept-edits' | 'yolo'

/** One custom rule from the permissions file (`~/.alkaid/permissions.json`). */
export interface PermissionRule {
  id: string
  effect: 'allow' | 'ask' | 'deny'
  /** One tool name, or `*` for any tool. */
  tool: string
  /** Command prefix matched on token boundaries (normalized); null = absent. */
  command_prefix: string | null
  /** Path glob matched against the normalized path; null = absent. */
  path_glob: string | null
  /** Environment variable referenced by the command; null = absent. */
  env_var: string | null
  /** Host glob matched against the web tools' url host (remembered domain allowances and domain rules both use this axis); null = absent. */
  domain_glob: string | null
  note: string | null
}

/** The create-rule request body: at least one dimension must be present. */
export interface PermissionRuleInput {
  id?: string
  effect: 'allow' | 'ask' | 'deny'
  tool?: string
  command_prefix?: string | null
  path_glob?: string | null
  env_var?: string | null
  domain_glob?: string | null
  note?: string | null
}

/** One remembered "always allow" entry, by its natural key. */
export interface RememberedEntry {
  tool: string
  path: string | null
  command: string | null
  /** The exact host a remembered web_fetch approval pinned; undefined/null = the entry pins no host. */
  domain?: string | null
}

/** `GET /api/permissions`: the file's document plus the built-in tables. */
export interface PermissionsResponse {
  version: number
  file: string
  allow: RememberedEntry[]
  rules: PermissionRule[]
  /** Read-only display of the built-in sensitive patterns. */
  sensitive: { deny: string[]; ask: string[] }
  /** Set by the client-side refresh fold on failure; null = clean. */
  error?: string | null
}

export interface ApprovalDecision {
  tool_call_id: string
  decision: 'allow' | 'deny'
  /** Persist an "always allow" rule for this tool when the decision is allow. */
  remember?: boolean
}

/**
 * Cast a run-row status string into the known vocabulary. An unknown status
 * maps to 'failed', not 'running': a future backend terminal state must
 * unlock the composer (fail safe) instead of stranding it on a run this
 * client will never see end.
 */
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
      return 'failed'
  }
}


export interface ModelProfile {
  id: string
  label: string
  model: string
  base_url: string
  api_key_set: boolean
  extra_body: Record<string, unknown> | null
  /** Context window in tokens; null = not configured (fixed defaults). */
  context_window: number | null
  /** Output cap injected as max_tokens; null = provider default. */
  max_output_tokens: number | null
  /** Compaction trigger as a fraction of the usable window; null = default 0.75. */
  compaction_ratio: number | null
  /** Next profile tried when this one refuses switchably; null = none. */
  fallback_profile: string | null
  /** USD per million input tokens; null = unpriced (run cost becomes null). */
  input_price_per_million: number | null
  /** USD per million output tokens; null = unpriced. */
  output_price_per_million: number | null
}

export interface ModelProfileInput {
  label: string
  model: string
  base_url: string
  api_key?: string
  extra_body?: Record<string, unknown> | null
  /** Omitted (undefined) fields keep their stored value on PUT. */
  context_window?: number | null
  max_output_tokens?: number | null
  compaction_ratio?: number | null
  fallback_profile?: string | null
  input_price_per_million?: number | null
  output_price_per_million?: number | null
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
  /** Global default spend ceiling; null = no global budget. */
  budget: Budget | null
  /** Days after which an un-updated memory item is hidden from reads; null = never expires. */
  memory_ttl_days: number | null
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
  /** Replaces the global default ceiling wholesale. */
  budget?: Budget | null
  /** An explicit null disables memory expiry; omitted keeps the stored value. */
  memory_ttl_days?: number | null
}

/** A spend ceiling; either axis optional (null = that axis unbounded). */
export interface Budget {
  max_total_tokens: number | null
  max_cost_usd: number | null
}

/** One thread's accumulated spend over its terminal runs. */
export interface ThreadSpend {
  runs: number
  total_tokens: number
  cost_usd: number
}

/** The thread budget view: stored override, effective ceiling, spend. */
export interface ThreadBudgetResponse {
  thread_id: string
  budget: Budget | null
  effective: Budget | null
  spend: ThreadSpend
}

export interface UsageTotals {
  completed_runs: number
  /** Failed AND cancelled runs - their spend counts too. */
  failed_runs: number
  input_tokens: number
  output_tokens: number
  total_tokens: number
  /** Sum of what runs could price; unpriced runs contribute zero. */
  cost_usd: number
}

/** Usage/cost grouped by model id or thread id. */
export interface UsageGroup {
  runs: number
  input_tokens: number
  output_tokens: number
  total_tokens: number
  cost_usd: number
}

export interface UsageResponse {
  totals: UsageTotals
  by_model: Record<string, UsageGroup>
  by_thread: Record<string, UsageGroup>
  recent_runs: {
    run_id: string
    usage: Record<string, unknown> | null
    cost_usd: number | null
    model: string | null
    type: string
  }[]
}

/** Which memory tier a request addresses (project needs a workspace). */
export interface MemoryQuery {
  scope: 'user' | 'project'
  workspace?: string
  limit?: number
  offset?: number
}

/** One create (POST) or edit (PUT) body for a memory item. */
export interface MemoryWriteInput {
  scope: 'user' | 'project'
  key: string
  content: string
  workspace?: string
}

/** One stored memory row as the management list shows it (`GET /api/memory`). */
export interface MemoryItem {
  scope: 'user' | 'project'
  key: string
  content: string
  /** ISO timestamp of the first write; survives edits. */
  first_written: string | null
  updated_at: string | null
  /** Sensitive-pattern label the write screen would refuse; null = clean. */
  sensitive: string | null
  /** True when older than the configured TTL (still stored, hidden from reads). */
  expired: boolean
  /** Other listed items carrying the same normalized content. */
  duplicates: number
}

export interface MemoryListResponse {
  items: MemoryItem[]
  count: number
  /** Set by the client-side refresh fold on failure; null = clean. */
  error?: string | null
}

/** Result of clearing whole tiers (`DELETE /api/memory/all`). */
export interface MemoryPurgeResult {
  purged: number
  scope: 'user' | 'project' | 'both'
}

/** The binding record of one created worktree (`POST .../worktree`). */
export interface WorktreeCreateResponse {
  base_workspace: string
  worktree_path: string
  branch: string
  base_ref: string
  base_commit: string
}

/** The live isolation view (`GET .../worktree`); dirty files, commits
 *  ahead of the base, and the three-dot diff a merge would land. */
export interface WorktreeInfo {
  status: string
  branch: string
  base_branch: string
  base_commit: string
  worktree_path: string
  base_workspace: string
  dirty_files: string[]
  commits_ahead: number
  preview_diff: string
  preview_truncated: boolean
}

/** The merge outcome (`POST .../worktree/merge`). */
export interface WorktreeMergeResponse {
  merged: boolean
  /** Present when merged is false; today only 'nothing-to-merge'. */
  reason?: string
  merge_commit?: string
  /** Files the merge auto-committed in the dirty worktree. */
  auto_committed_files?: string[]
  changed_files?: string[]
}

/** The discard outcome (`DELETE .../worktree`). */
export interface WorktreeDiscardResponse {
  discarded: boolean
  branch: string
  worktree_path: string
}
