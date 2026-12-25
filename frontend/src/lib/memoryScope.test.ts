import { describe, expect, it } from 'vitest'
import { canPurgeBoth, canPurgeTier, memoryQuery } from './memoryScope'

describe('canPurgeBoth', () => {
  it('never runs from the user tab: no project is selected there', () => {
    // The original defect: the user-tab button sent scope 'both' with no
    // workspace, silently clearing the server default workspace's tier.
    expect(canPurgeBoth('user', '')).toBe(false)
    expect(canPurgeBoth('user', 'E:/some/project')).toBe(false)
  })

  it('requires an explicitly selected project on the project tab', () => {
    expect(canPurgeBoth('project', '')).toBe(false)
    expect(canPurgeBoth('project', 'E:/demo/project')).toBe(true)
  })
})

describe('canPurgeTier', () => {
  it('allows the user tier anywhere, the project tier only with a project', () => {
    expect(canPurgeTier('user', '')).toBe(true)
    expect(canPurgeTier('project', '')).toBe(false)
    expect(canPurgeTier('project', 'E:/demo/project')).toBe(true)
  })
})

describe('memoryQuery', () => {
  it('addresses the project tier only through a non-empty workspace', () => {
    expect(memoryQuery('project', 'E:/ws')).toEqual({ scope: 'project', limit: 200, workspace: 'E:/ws' })
    expect(memoryQuery('project', '')).toEqual({ scope: 'project', limit: 200 })
  })

  it('never carries a workspace for the global user tier', () => {
    expect(memoryQuery('user', 'E:/ws')).toEqual({ scope: 'user', limit: 200 })
  })
})
