/**
 * Live monitor for the workspace's background terminal tasks: one row per
 * task (status dot, name, newest log line), a stop button per running
 * task, and a drawer that follows the incremental output log. Rows and
 * logs refresh on a short poll - terminal task events often fire while no
 * run is streaming, so the panel cannot rely on SSE alone.
 *
 * The poll also reports task flips: when a task turns terminal the caller
 * gets one `onTasksTerminal` notification, which backfills the thread
 * events the idle stream missed (a task routinely outlives its run).
 *
 * Dumb component: the task list, the stop action, the output fetch, and
 * the flip notification all arrive as props; only the ephemeral log
 * cursors and the open drawer live here.
 */

import type React from 'react'
import { useCallback, useEffect, useRef, useState } from 'react'
import type { TaskOutputResponse, TaskRecord } from '../types/api'
import { terminalFlips } from '../lib/taskFlips'
import { ChevronIcon, TerminalIcon } from './icons'

const POLL_INTERVAL_MS = 2000
const LOG_KEEP_CHARS = 20000

const TASK_STATUS_LABEL: Record<string, string> = {
  running: '运行中',
  exited: '已退出',
  stopped: '已停止',
  orphaned: '已失联',
}

interface TaskLog {
  cursor: number
  text: string
}

export function TaskPanel(props: {
  tasks: TaskRecord[]
  onRefresh: () => void
  onStop: (taskId: string) => Promise<void>
  fetchOutput: (taskId: string, after: number) => Promise<TaskOutputResponse>
  onTasksTerminal?: () => void
}): React.JSX.Element | null {
  const { tasks, onRefresh, onStop, fetchOutput, onTasksTerminal } = props
  const [logs, setLogs] = useState<Record<string, TaskLog>>({})
  const [openId, setOpenId] = useState<string | null>(null)
  const [stopping, setStopping] = useState<string | null>(null)
  const logsRef = useRef<Record<string, TaskLog>>({})
  const drawerRef = useRef<HTMLPreElement>(null)
  const runningIdsRef = useRef<Set<string>>(new Set())
  const statusesRef = useRef<Record<string, string>>({})

  /** Append one output increment; a cursor that did not advance (or moved
   * backward, as the persisted tail snapshot can after a task ends) means
   * there is nothing new to append - the guard keeps a slow poll response
   * from appending the same increment twice. */
  const drain = useCallback(
    (taskId: string): void => {
      void fetchOutput(taskId, logsRef.current[taskId]?.cursor ?? 0)
        .then((res) => {
          const prev = logsRef.current[taskId] ?? { cursor: 0, text: '' }
          if (res.next_cursor <= prev.cursor) return
          const text = (prev.text + res.output).slice(-LOG_KEEP_CHARS)
          logsRef.current[taskId] = { cursor: res.next_cursor, text }
          setLogs({ ...logsRef.current })
        })
        .catch(() => undefined)
    },
    [fetchOutput],
  )

  const runningKey = tasks
    .filter((task) => task.status === 'running')
    .map((task) => task.task_id)
    .join(',')

  useEffect(() => {
    const ids = runningKey === '' ? [] : runningKey.split(',')
    const timer = setInterval(() => {
      void Promise.resolve(onRefresh()).catch(() => undefined)
      for (const id of ids) {
        drain(id)
      }
    }, POLL_INTERVAL_MS)
    return () => clearInterval(timer)
  }, [runningKey, onRefresh, drain])

  // A task that left the running set gets one final drain: bytes printed
  // between the last poll and the process exit are still answerable (the
  // server serves the persisted tail snapshot once the task is terminal).
  // Ids that vanished from the list entirely (workspace cleared) are not
  // drains - there is nothing left to read.
  useEffect(() => {
    const running = new Set(
      tasks.filter((task) => task.status === 'running').map((task) => task.task_id),
    )
    const present = new Set(tasks.map((task) => task.task_id))
    for (const id of runningIdsRef.current) {
      if (!running.has(id) && present.has(id)) drain(id)
    }
    runningIdsRef.current = running
  }, [tasks, drain])

  // The poll is the only witness of an idle thread's task ending: report
  // each batch of flips once so the caller can backfill the missed events.
  useEffect(() => {
    const prev = statusesRef.current
    if (Object.keys(prev).length > 0 && terminalFlips(prev, tasks)) {
      onTasksTerminal?.()
    }
    statusesRef.current = Object.fromEntries(tasks.map((t) => [t.task_id, t.status]))
  }, [tasks, onTasksTerminal])

  // Follow the tail of the open drawer as increments land.
  useEffect(() => {
    const el = drawerRef.current
    if (el !== null && openId !== null) el.scrollTop = el.scrollHeight
  }, [openId, logs])

  const handleStop = (taskId: string): void => {
    setStopping(taskId)
    void onStop(taskId)
      .catch(() => undefined)
      .finally(() => setStopping(null))
  }

  if (tasks.length === 0) return null

  return (
    <div className="task-panel">
      <div className="task-panel-head">
        <TerminalIcon size={13} />
        <span>后台任务</span>
        <span className="task-panel-count">{tasks.length}</span>
      </div>
      {tasks.map((task) => {
        const log = logs[task.task_id]
        const lastLine =
          (log?.text ?? '')
            .split(/\r?\n/)
            .filter((line) => line.trim() !== '')
            .pop() ?? ''
        const isRunning = task.status === 'running'
        const isOpen = openId === task.task_id
        return (
          <div key={task.task_id} className={`task-row ${task.status}`}>
            <div className="task-row-line">
              <button
                type="button"
                className="task-row-main"
                onClick={() => setOpenId(isOpen ? null : task.task_id)}
              >
                <span className={`task-dot ${task.status}`} />
                <span className="task-name" title={task.command}>{task.name ?? task.command}</span>
                {lastLine !== '' && <span className="task-last-line" title={lastLine}>{lastLine}</span>}
                <span className="task-meta">
                  {TASK_STATUS_LABEL[task.status] ?? task.status}
                  {isRunning && task.pid > 0 ? ` · pid ${task.pid}` : ''}
                </span>
                <ChevronIcon size={11} className={isOpen ? 'task-chevron is-open' : 'task-chevron'} />
              </button>
              {isRunning && (
                <button
                  type="button"
                  className="btn ghost small task-stop-btn"
                  disabled={stopping === task.task_id}
                  onClick={() => handleStop(task.task_id)}
                >
                  {stopping === task.task_id ? '停止中…' : '停止'}
                </button>
              )}
            </div>
            {isOpen && (
              <div className="task-log-drawer">
                <pre ref={drawerRef} className="task-log">{log?.text ?? '（暂无输出）'}</pre>
              </div>
            )}
          </div>
        )
      })}
    </div>
  )
}
