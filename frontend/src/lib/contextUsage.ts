import type { ModelProfile } from '../types/api'
import type { AlkaidEvent } from '../types/events'

/** Where a displayed context window came from, most trusted first. */
export type ContextWindowSource = 'reported' | 'profile' | 'estimated'

export interface ContextWindow {
  tokens: number
  source: ContextWindowSource
}

/** Where a displayed token usage came from. */
export type ContextUsageSource = 'usage' | 'none'

export interface ContextUsage {
  tokens: number
  source: ContextUsageSource
}

/**
 * The window the latest run reported at its start: that run produced the
 * context being displayed, so its report is the authority on what the
 * compaction was sized against. Null when no run started yet or the run
 * carried no configured window.
 */
export function reportedContextWindow(events: AlkaidEvent[]): number | null {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const event = events[index]
    if (event.type !== 'run.started') continue
    const window = event.context_window
    return typeof window === 'number' && window > 0 ? window : null
  }
  return null
}

/** The hardcoded by-name fallback when nothing configured reports a window. */
function heuristicContextWindow(model: string | null | undefined): number {
  const name = (model ?? '').toLowerCase()
  if (name.includes('glm-5.3') || name.includes('glm-5.2')) {
    return 1_048_576
  }
  if (name.includes('k3.2')) {
    return 512 * 1024
  }
  return 128 * 1024
}

/**
 * Resolve the displayed window through its three sources: what the latest
 * run reported, then the profile's configured window, then the by-name
 * heuristic (the only source that is a guess).
 */
export function resolveContextWindow(
  reported: number | null | undefined,
  profile: ModelProfile | null | undefined,
  model: string | null | undefined,
): ContextWindow {
  if (typeof reported === 'number' && reported > 0) {
    return { tokens: reported, source: 'reported' }
  }
  const window = profile?.context_window
  if (typeof window === 'number' && window > 0) {
    return { tokens: window, source: 'profile' }
  }
  return { tokens: heuristicContextWindow(model), source: 'estimated' }
}

/**
 * The context size the model last reported. input_tokens is the number
 * that matters (it is what the model actually saw); total_tokens is the
 * fallback for providers that report only that. No usage event at all
 * means nothing was measured yet.
 */
export function latestContextUsage(events: AlkaidEvent[]): ContextUsage {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const event = events[index]
    if (event.type !== 'message.delta' && event.type !== 'run.completed') continue
    const usage = event.usage
    if (usage === null) continue
    const input = usage['input_tokens']
    const total = usage['total_tokens']
    if (typeof input === 'number') return { tokens: Math.max(0, input), source: 'usage' }
    if (typeof total === 'number') return { tokens: Math.max(0, total), source: 'usage' }
  }
  return { tokens: 0, source: 'none' }
}

export function compactTokenCount(tokens: number): string {
  if (tokens >= 1_000_000) return `${(tokens / 1_048_576).toFixed(2).replace(/\.00$/, '')}M`
  if (tokens >= 1000) return `${(tokens / 1000).toFixed(tokens >= 100_000 ? 0 : 1).replace(/\.0$/, '')}k`
  return String(Math.round(tokens))
}
