/** Small display formatters shared by components. */

export function relativeTime(epochSeconds: number): string {
  const diffSec = Math.max(0, Date.now() / 1000 - epochSeconds)
  if (diffSec < 60) return '刚刚'
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)} 分钟前`
  if (diffSec < 86_400) return `${Math.floor(diffSec / 3600)} 小时前`
  return `${Math.floor(diffSec / 86_400)} 天前`
}

export function formatDuration(seconds: number | null): string {
  if (seconds === null) return ''
  if (seconds < 60) return `${seconds.toFixed(1)}s`
  const min = Math.floor(seconds / 60)
  const sec = Math.round(seconds % 60)
  return `${min}m${sec.toString().padStart(2, '0')}s`
}

export function shortRunId(runId: string): string {
  const at = runId.indexOf('@')
  return at === -1 ? runId.slice(0, 12) : runId.slice(at + 1, at + 13)
}

function compactCount(n: number): string {
  return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n)
}

/** Render a token-usage object as a compact caption instead of raw JSON. */
export function formatUsage(usage: Record<string, unknown>): string {
  const input = usage['input_tokens']
  const output = usage['output_tokens']
  const total = usage['total_tokens']
  if (typeof input !== 'number' && typeof output !== 'number' && typeof total !== 'number') {
    return JSON.stringify(usage)
  }
  const parts: string[] = []
  if (typeof input === 'number') parts.push(`输入 ${compactCount(input)}`)
  if (typeof output === 'number') parts.push(`输出 ${compactCount(output)}`)
  if (typeof total === 'number') parts.push(`共 ${compactCount(total)} tokens`)
  return parts.join(' · ')
}
