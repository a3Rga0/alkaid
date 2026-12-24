import type React from 'react'
import type { Todo } from '../types/events'

/** Live task list for the current conversation, docked at the sidebar bottom. */
export function TodoPanel({ todos }: { todos: Todo[] }): React.JSX.Element {
  const done = todos.filter((todo) => todo.status === 'completed').length
  return (
    <details className="todo-panel" open>
      <summary>
        <span className="todo-heading">任务</span>
        {todos.length > 0 && (
          <span className="todo-count">
            {done}/{todos.length}
          </span>
        )}
      </summary>
      {todos.length === 0 ? (
        <div className="sidebar-tasks-empty">任务会显示在这里</div>
      ) : (
        <ul>
          {todos.map((todo, i) => (
            <li key={i} className={todo.status}>
              <span className="todo-icon" />
              {todo.content}
            </li>
          ))}
        </ul>
      )}
    </details>
  )
}
