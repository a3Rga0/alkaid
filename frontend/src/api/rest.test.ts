import { describe, expect, it } from 'vitest'
import { buildRunPayload } from './rest'

describe('buildRunPayload', () => {
  it('omits model_profile when following settings', () => {
    expect(buildRunPayload('test', 'default')).toEqual({ task: 'test', permission_mode: 'default' })
    expect(buildRunPayload('test', 'yolo', '')).toEqual({ task: 'test', permission_mode: 'yolo' })
  })

  it('includes a selected model profile id', () => {
    expect(buildRunPayload('test', 'accept-edits', 'glm-code')).toEqual({
      task: 'test',
      permission_mode: 'accept-edits',
      model_profile: 'glm-code',
    })
  })
})
