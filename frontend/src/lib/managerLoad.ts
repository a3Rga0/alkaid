/**
 * The shared fold for management pages' list refreshes.
 *
 * A refresh either replaces the whole data structure or replaces it with
 * an error marker over empty rows - never leaves the previous content in
 * place. That is what makes a failed tier switch safe: the page cannot
 * show the rows of the tier it just left behind a stale "loading" or an
 * unrelated list.
 */

/** Response shapes that can carry a refresh-error marker. */
export interface WithError {
  error?: string | null
}

/** One refresh attempt: the fetched data, or the failure's message. */
export type LoadOutcome<T> = { ok: true; data: T } | { ok: false; message: string }

/** The human-readable text of one thrown error (backend detail rides message). */
export function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err)
}

/**
 * Fold one refresh outcome into the page's data state. Success installs
 * the fresh rows and clears any stale error marker; failure installs the
 * empty fallback plus the message, so error text and empty rows always
 * travel together and old rows never survive a failed refresh.
 */
export function foldLoad<T extends WithError>(outcome: LoadOutcome<T>, failed: () => T): T {
  if (outcome.ok) {
    return { ...outcome.data, error: null }
  }
  return { ...failed(), error: outcome.message }
}
