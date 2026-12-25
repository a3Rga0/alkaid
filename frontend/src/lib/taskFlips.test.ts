import { describe, expect, it } from 'vitest'
import { terminalFlips } from './taskFlips'

describe('terminalFlips', () => {
  it('detects a task flipping from running to a terminal status', () => {
    expect(
      terminalFlips({ a: 'running', b: 'running' }, [
        { task_id: 'a', status: 'exited' },
        { task_id: 'b', status: 'running' },
      ]),
    ).toBe(true)
    expect(
      terminalFlips({ a: 'running' }, [{ task_id: 'a', status: 'stopped' }]),
    ).toBe(true)
  })

  it('stays quiet while everything keeps its status', () => {
    expect(
      terminalFlips({ a: 'running' }, [{ task_id: 'a', status: 'running' }]),
    ).toBe(false)
    expect(
      terminalFlips({ a: 'exited' }, [{ task_id: 'a', status: 'exited' }]),
    ).toBe(false)
  })

  it('ignores tasks that vanished from the list', () => {
    expect(terminalFlips({ a: 'running' }, [])).toBe(false)
  })

  it('ignores tasks that were never seen running', () => {
    expect(
      terminalFlips({ a: 'exited' }, [{ task_id: 'a', status: 'stopped' }]),
    ).toBe(false)
    expect(terminalFlips({}, [{ task_id: 'fresh', status: 'exited' }])).toBe(false)
  })
})
