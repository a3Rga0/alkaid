import { describe, expect, it } from 'vitest'
import {
  budgetActive,
  budgetStatusText,
  fallbackCycleReaches,
  formatCost,
  formatTokens,
  parseBudgetForm,
  remainingTokens,
} from './budget'

describe('formatCost', () => {
  it('renders nullish as an em dash and trims decimals by magnitude', () => {
    expect(formatCost(null)).toBe('—')
    expect(formatCost(undefined)).toBe('—')
    expect(formatCost(5.5)).toBe('$5.50')
    expect(formatCost(0.0123)).toBe('$0.0123')
  })
})

describe('formatTokens', () => {
  it('compacts large counts', () => {
    expect(formatTokens(999)).toBe('999')
    expect(formatTokens(12_345)).toBe('12.3k')
    expect(formatTokens(1_234_567)).toBe('1.23M')
    expect(formatTokens(null)).toBe('—')
  })
})

describe('parseBudgetForm', () => {
  it('keeps empty axes unset and parses positive values', () => {
    expect(parseBudgetForm('', '')).toEqual({ max_total_tokens: null, max_cost_usd: null })
    expect(parseBudgetForm('1000', '0.5')).toEqual({
      max_total_tokens: 1000,
      max_cost_usd: 0.5,
    })
  })

  it('rejects non-positive, non-finite, and fractional token limits', () => {
    expect(() => parseBudgetForm('-1', '')).toThrow()
    expect(() => parseBudgetForm('abc', '')).toThrow()
    expect(() => parseBudgetForm('1.5', '')).toThrow()
    expect(() => parseBudgetForm('', '-0.1')).toThrow()
  })
})

describe('budget derived views', () => {
  const spend = { runs: 2, total_tokens: 800, cost_usd: 1.25 }

  it('budgetActive only when an axis is configured', () => {
    expect(budgetActive(null)).toBe(false)
    expect(budgetActive({ max_total_tokens: null, max_cost_usd: null })).toBe(false)
    expect(budgetActive({ max_total_tokens: 1000, max_cost_usd: null })).toBe(true)
  })

  it('remainingTokens is null when unbounded, clamped arithmetic otherwise', () => {
    expect(remainingTokens(null, spend)).toBeNull()
    expect(remainingTokens({ max_total_tokens: null, max_cost_usd: 1 }, spend)).toBeNull()
    expect(remainingTokens({ max_total_tokens: 1000, max_cost_usd: null }, spend)).toBe(200)
    expect(remainingTokens({ max_total_tokens: 500, max_cost_usd: null }, spend)).toBe(-300)
  })

  it('budgetStatusText stays null without a budget and joins both axes', () => {
    expect(budgetStatusText(null, spend)).toBeNull()
    expect(
      budgetStatusText({ max_total_tokens: 1000, max_cost_usd: 2 }, spend),
    ).toBe('预算：剩余 200 tokens · 已花费 $1.25 / $2.00')
    // a blown token budget never shows a negative remainder
    expect(budgetStatusText({ max_total_tokens: 500, max_cost_usd: null }, spend)).toBe(
      '预算：剩余 0 tokens',
    )
  })
})

describe('fallbackCycleReaches', () => {
  const profiles = [
    { id: 'a', fallback_profile: 'b' },
    { id: 'b', fallback_profile: 'a' },
    { id: 'c', fallback_profile: null },
    { id: 'd', fallback_profile: 'c' },
  ]

  it('detects a two-node cycle, a self link, and passes clean chains', () => {
    expect(fallbackCycleReaches(profiles, 'a', 'b')).toBe(true)
    expect(fallbackCycleReaches([...profiles, { id: 's', fallback_profile: 's' }], 's', 's')).toBe(
      true,
    )
    expect(fallbackCycleReaches(profiles, 'a', 'c')).toBe(false)
    // d falls back to c: pointing c back at d would close the loop
    expect(fallbackCycleReaches(profiles, 'c', 'd')).toBe(true)
    // the reverse direction is a clean chain (c falls back to nothing)
    expect(fallbackCycleReaches(profiles, 'd', 'c')).toBe(false)
  })
})
