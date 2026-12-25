import type React from 'react'
import { memo } from 'react'
import type { DiffInfo } from '../state/reducer'

/**
 * Unified-diff renderer: +/- lines tinted, hunk headers muted. Memoized on
 * the change object, whose reference stays stable across transcript-context
 * rebuilds (see lib/transcriptContext) - historical diffs sit out streaming.
 */
export const DiffView = memo(function DiffView({ change }: { change: DiffInfo }): React.JSX.Element {
  const lines = (change.diff ?? '').split('\n')
  return (
    <div className="diff">
      <div className="diff-head">
        <code>{change.path}</code>
        <span className="diff-action">{change.action}</span>
        {change.truncated && <span className="diff-truncated">（已截断）</span>}
      </div>
      {lines.length > 0 && (
        <pre className="diff-body">
          {lines.map((line, i) => (
            <span
              key={i}
              className={
                line.startsWith('+')
                  ? 'diff-add'
                  : line.startsWith('-')
                    ? 'diff-del'
                    : line.startsWith('@@')
                      ? 'diff-hunk'
                      : ''
              }
            >
              {line + '\n'}
            </span>
          ))}
        </pre>
      )}
    </div>
  )
})
