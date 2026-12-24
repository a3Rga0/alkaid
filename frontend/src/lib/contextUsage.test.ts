import { describe, expect, it } from 'vitest'
import type { AlkaidEvent } from '../types/events'
import { compactTokenCount, contextWindowForModel, latestContextTokens } from './contextUsage'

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

describe('context usage', () => {
  it('uses the latest model call rather than summing all turns', () => {
    expect(latestContextTokens([usageEvent(3000, 100, 1), usageEvent(4200, 150, 2)])).toBe(4350)
    expect(latestContextTokens([])).toBe(0)
  })

  it('knows GLM-5.3 one-million-token window and marks unknown windows estimated', () => {
    expect(contextWindowForModel('glm-5.3-flash')).toEqual({ tokens: 1_048_576, estimated: false })
    expect(contextWindowForModel('custom-model').estimated).toBe(true)
  })

  it('formats compact counts', () => {
    expect(compactTokenCount(512 * 1024)).toBe('524k')
    expect(compactTokenCount(1_048_576)).toBe('1M')
  })
})
