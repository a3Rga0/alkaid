/**
 * Pure helpers for the spend-budget UI: form parsing, cost formatting,
 * and the derived captions the panels and status bar render. No React,
 * no fetch - everything here is unit-testable logic.
 */

import type { Budget, ThreadSpend } from '../types/api'

/** Format an estimated cost; null/undefined renders as an em dash. */
export function formatCost(cost: number | null | undefined): string {
  if (cost === null || cost === undefined) return '—'
  if (cost >= 1) return `$${cost.toFixed(2)}`
  return `$${cost.toFixed(4)}`
}

/** Compact token count: 12,345 -> "12.3k". */
export function formatTokens(tokens: number | null | undefined): string {
  if (tokens === null || tokens === undefined) return '—'
  if (tokens < 1000) return String(tokens)
  if (tokens < 1_000_000) return `${(tokens / 1000).toFixed(1)}k`
  return `${(tokens / 1_000_000).toFixed(2)}M`
}

/**
 * Parse the two budget inputs. Empty string keeps that axis unset (null);
 * a value must be a positive finite number (integers for tokens, any
 * precision for cost). Throws Error with a user-facing message.
 */
export function parseBudgetForm(
  tokens: string,
  cost: string,
): { max_total_tokens: number | null; max_cost_usd: number | null } {
  const parseOne = (text: string, label: string, integer: boolean): number | null => {
    const trimmed = text.trim()
    if (trimmed === '') return null
    const value = Number(trimmed)
    if (!Number.isFinite(value) || value <= 0) {
      throw new Error(`${label} 必须为正数。`)
    }
    if (integer && !Number.isInteger(value)) {
      throw new Error(`${label} 必须为正整数。`)
    }
    return value
  }
  return {
    max_total_tokens: parseOne(tokens, 'Token 上限', true),
    max_cost_usd: parseOne(cost, '费用上限', false),
  }
}

/** Whether a budget configures any axis at all. */
export function budgetActive(budget: Budget | null | undefined): boolean {
  return (
    budget !== null &&
    budget !== undefined &&
    (budget.max_total_tokens !== null || budget.max_cost_usd !== null)
  )
}

/** Token headroom left under the effective ceiling; null = unbounded. */
export function remainingTokens(
  budget: Budget | null | undefined,
  spend: ThreadSpend | null | undefined,
): number | null {
  if (budget === null || budget === undefined || budget.max_total_tokens === null) return null
  const used = spend?.total_tokens ?? 0
  return budget.max_total_tokens - used
}

/** The status-bar caption while a budget governs the thread. */
export function budgetStatusText(
  budget: Budget | null | undefined,
  spend: ThreadSpend | null | undefined,
): string | null {
  if (!budgetActive(budget) || budget === null || budget === undefined) return null
  const parts: string[] = []
  if (budget.max_total_tokens !== null) {
    const left = remainingTokens(budget, spend)
    if (left !== null) parts.push(`剩余 ${formatTokens(Math.max(0, left))} tokens`)
  }
  if (budget.max_cost_usd !== null) {
    const used = spend?.cost_usd ?? 0
    parts.push(`已花费 ${formatCost(used)} / ${formatCost(budget.max_cost_usd)}`)
  }
  return `预算：${parts.join(' · ')}`
}

/**
 * Whether following fallback links from `targetId` reaches `selfId` -
 * the client-side pre-check that mirrors the server's acyclic guarantee,
 * so the form can refuse before the 422 ever happens.
 */
export function fallbackCycleReaches(
  profiles: { id: string; fallback_profile: string | null }[],
  selfId: string,
  targetId: string,
): boolean {
  const links = new Map(profiles.map((profile) => [profile.id, profile.fallback_profile]))
  const seen = new Set<string>()
  let current: string | null = targetId
  while (current !== null && current !== undefined && !seen.has(current)) {
    if (current === selfId) return true
    seen.add(current)
    current = links.get(current) ?? null
  }
  return false
}
