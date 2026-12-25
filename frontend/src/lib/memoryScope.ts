/**
 * Scope-driven decisions of the memory manager page, pure so the
 * targeting rules have their own tests: which tier a listing addresses,
 * and when the destructive "clear both" action may run.
 */

import type { MemoryQuery } from '../types/api'

export type MemoryScope = 'user' | 'project'

/**
 * The listing query for the current page state. The project tier is
 * addressed by an explicit workspace - the server refuses the call
 * without one - so an empty pick must never be sent as a workspace.
 */
export function memoryQuery(scope: MemoryScope, workspace: string, limit = 200): MemoryQuery {
  return {
    scope,
    limit,
    ...(scope === 'project' && workspace !== '' ? { workspace } : {}),
  }
}

/**
 * Whether the single-tier purge button may run: the user tier is global;
 * the project tier needs a selected project.
 */
export function canPurgeTier(scope: MemoryScope, workspace: string): boolean {
  return scope === 'user' || workspace !== ''
}

/**
 * Whether "clear both" (user tier plus the current project tier) may
 * run. It deletes a project tier, so a project must be explicitly
 * selected: from the user tab there is no "current project", and an
 * enabled button there would clear the server-default workspace's tier -
 * one the page cannot even show.
 */
export function canPurgeBoth(scope: MemoryScope, workspace: string): boolean {
  return scope === 'project' && workspace !== ''
}
