import { describe, expect, it } from 'vitest'
import { errorText, foldLoad, type WithError } from './managerLoad'

interface Rows extends WithError {
  items: string[]
}

const emptyRows = (): Rows => ({ items: [] })

describe('foldLoad', () => {
  it('installs fetched rows and clears a stale error marker', () => {
    const folded = foldLoad({ ok: true, data: { items: ['a'], error: 'stale' } }, emptyRows)
    expect(folded).toEqual({ items: ['a'], error: null })
  })

  it('replaces previous rows with the empty fallback plus the message', () => {
    // The caller passes whatever was on screen; a failed refresh must
    // never let those rows survive under the error banner.
    const previous: Rows = { items: ['user-tier-row'], error: null }
    const folded = foldLoad(
      { ok: false, message: 'workspace is required for project-tier memory operations' },
      emptyRows,
    )
    expect(folded).toEqual({ items: [], error: 'workspace is required for project-tier memory operations' })
    expect(folded.items).not.toEqual(previous.items)
  })

  it('keeps the backend detail text verbatim', () => {
    const folded = foldLoad({ ok: false, message: '422 Unprocessable Entity' }, emptyRows)
    expect(folded.error).toBe('422 Unprocessable Entity')
  })
})

describe('errorText', () => {
  it('uses the message of Error-like values (ApiError carries the detail)', () => {
    expect(errorText(new Error('boom'))).toBe('boom')
  })

  it('stringifies anything else', () => {
    expect(errorText(42)).toBe('42')
    expect(errorText(undefined)).toBe('undefined')
  })
})
