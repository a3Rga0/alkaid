import { describe, expect, it } from 'vitest'
import type { AlkaidEvent, RunStartedEvent } from '../types/events'
import type { ModelProfile } from '../types/api'
import {
  compactTokenCount,
  latestContextUsage,
  reportedContextWindow,
  resolveContextWindow,
} from './contextUsage'

function usageEvent(input: number, output: number, seq: number): AlkaidEvent {
  return {
    seq,
    run_id: 'r1',
    thread_id: 't1',
    ts: seq,
    type: 'message.delta',
    message_id: 'm1',
    delta_text: '',
    thinking_text: '',
    tool_call_chunks: [],
    chunk_position: null,
    usage: { input_tokens: input, output_tokens: output, total_tokens: input + output },
  }
}

function runStarted(contextWindow: number | null, seq: number): RunStartedEvent {
  return {
    seq,
    run_id: 'r1',
    thread_id: 't1',
    ts: seq,
    type: 'run.started',
    task: 'hi',
    model: 'glm-5.3',
    permission_mode: 'default',
    context_window: contextWindow,
  }
}

function profile(contextWindow: number | null): ModelProfile {
  return {
    id: 'p1',
    label: 'P',
    model: 'glm-5.3',
    base_url: 'https://x/v1',
    api_key_set: false,
    extra_body: null,
    context_window: contextWindow,
    max_output_tokens: null,
    compaction_ratio: null,
    fallback_profile: null,
    input_price_per_million: null,
    output_price_per_million: null,
  }
}

describe('context usage', () => {
  it('reports the latest model call as measured usage', () => {
    expect(latestContextUsage([usageEvent(3000, 100, 1), usageEvent(4200, 150, 2)])).toEqual({
      tokens: 4200,
      source: 'usage',
    })
    expect(latestContextUsage([])).toEqual({ tokens: 0, source: 'none' })
  })

  it('falls back to total_tokens when a provider reports only that', () => {
    const event = usageEvent(0, 0, 1) as unknown as { usage: Record<string, unknown> }
    event.usage = { total_tokens: 900 }
    expect(latestContextUsage([event as unknown as AlkaidEvent])).toEqual({
      tokens: 900,
      source: 'usage',
    })
  })

  it('resolves the window through the three sources, most trusted first', () => {
    const reported = resolveContextWindow(1_048_576, profile(200_000), 'glm-5.3')
    expect(reported).toEqual({ tokens: 1_048_576, source: 'reported' })

    const fromProfile = resolveContextWindow(null, profile(200_000), 'glm-5.3')
    expect(fromProfile).toEqual({ tokens: 200_000, source: 'profile' })

    const unconfigured = resolveContextWindow(null, profile(null), 'glm-5.3')
    expect(unconfigured).toEqual({ tokens: 1_048_576, source: 'estimated' })

    const unknown = resolveContextWindow(null, profile(null), 'custom-model')
    expect(unknown).toEqual({ tokens: 128 * 1024, source: 'estimated' })

    const noProfile = resolveContextWindow(null, null, null)
    expect(noProfile).toEqual({ tokens: 128 * 1024, source: 'estimated' })
  })

  it('reads the reported window from the latest run.started event', () => {
    const events: AlkaidEvent[] = [runStarted(200_000, 1), usageEvent(10, 5, 2), runStarted(1_048_576, 3)]
    expect(reportedContextWindow(events)).toBe(1_048_576)
    expect(reportedContextWindow([runStarted(null, 1)])).toBeNull()
    expect(reportedContextWindow([usageEvent(10, 5, 1)])).toBeNull()
    expect(reportedContextWindow([])).toBeNull()
  })

  it('formats compact counts', () => {
    expect(compactTokenCount(512 * 1024)).toBe('524k')
    expect(compactTokenCount(1_048_576)).toBe('1M')
  })
})
