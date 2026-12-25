/**
 * Detection of background tasks flipping from running to a terminal status
 * between two task-list polls. Terminal task events often fire while no run
 * is streaming (the task outlived its run and the thread is idle), so the
 * task panel's poll is the only witness - a flip is the trigger to backfill
 * the thread's event log.
 */

export interface TaskStatusLike {
  task_id: string
  status: string
}

/**
 * True when any task that was previously seen running now reports a
 * terminal status. Tasks absent from `tasks` are ignored: a disappeared id
 * means the workspace was cleared, not that the process ended observably.
 */
export function terminalFlips(
  prev: Readonly<Record<string, string>>,
  tasks: ReadonlyArray<TaskStatusLike>,
): boolean {
  for (const task of tasks) {
    if (prev[task.task_id] === 'running' && task.status !== 'running') return true
  }
  return false
}
