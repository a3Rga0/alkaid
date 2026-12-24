import type { AlkaidEvent } from '../types/events'

export function latestContextTokens(events: AlkaidEvent[]): number {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const event = events[index]
    if (event.type !== 'message.delta' && event.type !== 'run.completed') continue
    const usage = event.usage
    if (usage === null) continue
    const input = usage['input_tokens']
    const output = usage['output_tokens']
    const total = usage['total_tokens']
    if (typeof input === 'number' && typeof output === 'number') return Math.max(0, input + output)
    if (typeof total === 'number') return Math.max(0, total)
  }
  return 0
}

export function contextWindowForModel(model: string | null | undefined): {
  tokens: number
  estimated: boolean
} {
  const name = (model ?? '').toLowerCase()
  if (name.includes('glm-5.3') || name.includes('glm-5.2')) {
    return { tokens: 1_048_576, estimated: false }
  }
  if (name.includes('k3.2')) {
    return { tokens: 512 * 1024, estimated: false }
  }
  return { tokens: 128 * 1024, estimated: true }
}

export function compactTokenCount(tokens: number): string {
  if (tokens >= 1_000_000) return `${(tokens / 1_048_576).toFixed(2).replace(/\.00$/, '')}M`
  if (tokens >= 1000) return `${(tokens / 1000).toFixed(tokens >= 100_000 ? 0 : 1).replace(/\.0$/, '')}k`
  return String(Math.round(tokens))
}
