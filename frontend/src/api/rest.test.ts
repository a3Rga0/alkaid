import { afterEach, describe, expect, it, vi } from 'vitest'
import { API_BASE, ApiError, api, buildRunPayload, resolveApiBase } from './rest'

describe('resolveApiBase', () => {
  it('an explicit VITE_API_BASE always wins, including the empty same-origin value', () => {
    expect(resolveApiBase('https://api.example.com', true)).toBe('https://api.example.com')
    // build-prod.mjs 置空 VITE_API_BASE：产物走同源相对路径。
    expect(resolveApiBase('', false)).toBe('')
    expect(resolveApiBase('', true)).toBe('')
  })

  it('unset in dev resolves to same-origin relative paths (the Vite proxy)', () => {
    expect(resolveApiBase(undefined, true)).toBe('')
  })

  it('unset in a production build keeps the local backend default', () => {
    expect(resolveApiBase(undefined, false)).toBe('http://127.0.0.1:8000')
  })
})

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

interface RecordedCall {
  url: string
  init: RequestInit | undefined
}

/** Stub fetch to record calls and answer 200 with the given JSON body. */
function stubFetch(body: unknown = {}): RecordedCall[] {
  const calls: RecordedCall[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string, init?: RequestInit) => {
      calls.push({ url, init })
      return new Response(JSON.stringify(body), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    }),
  )
  return calls
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('task endpoints', () => {
  it('listTasks GETs the thread task list', async () => {
    const calls = stubFetch({ tasks: [] })
    await api.listTasks('thread 1')
    expect(calls.length).toBe(1)
    expect(calls[0]?.url).toBe(`${API_BASE}/api/threads/${encodeURIComponent('thread 1')}/tasks`)
    expect(calls[0]?.init?.method).toBeUndefined()
  })

  it('taskOutput GETs stream and cursor as query parameters', async () => {
    const calls = stubFetch()
    await api.taskOutput('t1', 'task/a', 128)
    expect(calls[0]?.url).toBe(
      `${API_BASE}/api/threads/t1/tasks/${encodeURIComponent('task/a')}` +
        `/output?stream=combined&after=128`,
    )
    calls.length = 0
    await api.taskOutput('t1', 'task/a', 5, 'stderr')
    expect(calls[0]?.url).toBe(
      `${API_BASE}/api/threads/t1/tasks/${encodeURIComponent('task/a')}` +
        `/output?stream=stderr&after=5`,
    )
  })

  it('stopTask POSTs to the stop route with an empty body', async () => {
    const calls = stubFetch({ task_id: 'a', status: 'stopped', exit_code: 0, note: null })
    await api.stopTask('t1', 'task a')
    expect(calls[0]?.url).toBe(
      `${API_BASE}/api/threads/t1/tasks/${encodeURIComponent('task a')}/stop`,
    )
    expect(calls[0]?.init?.method).toBe('POST')
    expect(JSON.parse(String(calls[0]?.init?.body))).toEqual({})
  })
})

describe('queue and steer endpoints', () => {
  it('enqueue POSTs the task with optional mode and profile', async () => {
    const calls = stubFetch({ item: { item_id: 'q-1' }, position: 1 })
    await api.enqueue('thread 1', { task: 'later', permission_mode: 'yolo' })
    expect(calls[0]?.url).toBe(`${API_BASE}/api/threads/${encodeURIComponent('thread 1')}/queue`)
    expect(calls[0]?.init?.method).toBe('POST')
    expect(JSON.parse(String(calls[0]?.init?.body))).toEqual({
      task: 'later',
      permission_mode: 'yolo',
    })
    calls.length = 0
    await api.enqueue('t1', { task: 'later', model_profile: 'glm-code' })
    expect(JSON.parse(String(calls[0]?.init?.body))).toEqual({
      task: 'later',
      model_profile: 'glm-code',
    })
  })

  it('listQueue GETs the pending rows', async () => {
    const calls = stubFetch({ items: [] })
    await api.listQueue('thread 1')
    expect(calls[0]?.url).toBe(`${API_BASE}/api/threads/${encodeURIComponent('thread 1')}/queue`)
    expect(calls[0]?.init?.method).toBeUndefined()
  })

  it('clearQueue DELETEs the whole queue', async () => {
    const calls = stubFetch({ canceled: 2 })
    await api.clearQueue('t1')
    expect(calls[0]?.url).toBe(`${API_BASE}/api/threads/t1/queue`)
    expect(calls[0]?.init?.method).toBe('DELETE')
  })

  it('cancelQueueItem DELETEs one row by its id', async () => {
    const calls = stubFetch({ item_id: 'q/1', status: 'canceled', task: 'x' })
    await api.cancelQueueItem('t1', 'q/1')
    expect(calls[0]?.url).toBe(`${API_BASE}/api/threads/t1/queue/${encodeURIComponent('q/1')}`)
    expect(calls[0]?.init?.method).toBe('DELETE')
  })

  it('steer POSTs the text to the run route', async () => {
    const calls = stubFetch({ item: { item_id: 's-1' } })
    await api.steer('t@1', '换个思路')
    expect(calls[0]?.url).toBe(`${API_BASE}/api/runs/${encodeURIComponent('t@1')}/steer`)
    expect(calls[0]?.init?.method).toBe('POST')
    expect(JSON.parse(String(calls[0]?.init?.body))).toEqual({ text: '换个思路' })
  })
})

describe('permission endpoints', () => {
  it('listPermissions GETs the whole document', async () => {
    const calls = stubFetch({ version: 2, file: '~/.alkaid/permissions.json', allow: [], rules: [], sensitive: { deny: [], ask: [] } })
    await api.listPermissions()
    expect(calls.length).toBe(1)
    expect(calls[0]?.url).toBe(`${API_BASE}/api/permissions`)
    expect(calls[0]?.init?.method).toBeUndefined()
  })

  it('createPermissionRule POSTs the rule body', async () => {
    const calls = stubFetch({ rule: { id: 'allow-pytest' } })
    await api.createPermissionRule({ effect: 'allow', tool: 'run_command', command_prefix: 'pytest' })
    expect(calls[0]?.url).toBe(`${API_BASE}/api/permissions/rules`)
    expect(calls[0]?.init?.method).toBe('POST')
    expect(JSON.parse(String(calls[0]?.init?.body))).toEqual({
      effect: 'allow',
      tool: 'run_command',
      command_prefix: 'pytest',
    })
  })

  it('deletePermissionRule DELETEs by the rule id', async () => {
    const calls = stubFetch({ removed: 'allow-pytest' })
    await api.deletePermissionRule('allow/pytest')
    expect(calls[0]?.url).toBe(`${API_BASE}/api/permissions/rules/${encodeURIComponent('allow/pytest')}`)
    expect(calls[0]?.init?.method).toBe('DELETE')
  })

  it('deleteRememberedEntry DELETEs the natural key as query parameters', async () => {
    const calls = stubFetch({ removed: true })
    await api.deleteRememberedEntry({ tool: 'write_file', path: 'src/a.py', command: null })
    expect(calls[0]?.url).toBe(
      `${API_BASE}/api/permissions/allow?tool=write_file&path=${encodeURIComponent('src/a.py')}`,
    )
    expect(calls[0]?.init?.method).toBe('DELETE')
    calls.length = 0
    await api.deleteRememberedEntry({ tool: 'run_command', path: null, command: 'pytest*' })
    expect(calls[0]?.url).toBe(
      `${API_BASE}/api/permissions/allow?tool=run_command&command=${encodeURIComponent('pytest*')}`,
    )
    calls.length = 0
    await api.deleteRememberedEntry({ tool: 'web_fetch', path: null, command: null, domain: 'example.com' })
    expect(calls[0]?.url).toBe(
      `${API_BASE}/api/permissions/allow?tool=web_fetch&domain=${encodeURIComponent('example.com')}`,
    )
    expect(calls[0]?.init?.method).toBe('DELETE')
  })
})

describe('memory endpoints', () => {
  it('listMemory GETs scope and workspace as query parameters', async () => {
    const calls = stubFetch({ items: [], count: 0 })
    await api.listMemory({ scope: 'project', workspace: 'E:/ws a', limit: 200 })
    // URLSearchParams encodes a space as '+'.
    expect(calls[0]?.url).toBe(`${API_BASE}/api/memory?scope=project&workspace=E%3A%2Fws+a&limit=200`)
    expect(calls[0]?.init?.method).toBeUndefined()
    calls.length = 0
    await api.listMemory({ scope: 'user' })
    expect(calls[0]?.url).toBe(`${API_BASE}/api/memory?scope=user`)
  })

  it('createMemory and updateMemory POST/PUT the item body', async () => {
    const calls = stubFetch({ memory: { key: 'lang', scope: 'user', status: 'saved' } })
    const body = { scope: 'user' as const, key: 'lang', content: '回复用中文' }
    await api.createMemory(body)
    expect(calls[0]?.url).toBe(`${API_BASE}/api/memory`)
    expect(calls[0]?.init?.method).toBe('POST')
    expect(JSON.parse(String(calls[0]?.init?.body))).toEqual(body)
    calls.length = 0
    await api.updateMemory({ ...body, content: 'english' })
    expect(calls[0]?.init?.method).toBe('PUT')
    expect(JSON.parse(String(calls[0]?.init?.body))).toEqual({ ...body, content: 'english' })
  })

  it('deleteMemory DELETEs the key as query parameters', async () => {
    const calls = stubFetch({ removed: 'lang' })
    await api.deleteMemory({ scope: 'project', key: 'cmd a', workspace: 'E:/ws' })
    expect(calls[0]?.url).toBe(
      `${API_BASE}/api/memory?scope=project&key=cmd+a&workspace=${encodeURIComponent('E:/ws')}`,
    )
    expect(calls[0]?.init?.method).toBe('DELETE')
  })

  it('purgeMemory DELETEs the tier-clear route with its scope', async () => {
    const calls = stubFetch({ purged: 3, scope: 'both' })
    await api.purgeMemory({ scope: 'both', workspace: 'E:/ws' })
    expect(calls[0]?.url).toBe(
      `${API_BASE}/api/memory/all?scope=both&workspace=${encodeURIComponent('E:/ws')}`,
    )
    expect(calls[0]?.init?.method).toBe('DELETE')
  })
})

describe('snapshot endpoints', () => {
  it('listSnapshots GETs the thread snapshot list', async () => {
    const calls = stubFetch({ snapshots: [] })
    await api.listSnapshots('thread 1')
    expect(calls.length).toBe(1)
    expect(calls[0]?.url).toBe(`${API_BASE}/api/threads/${encodeURIComponent('thread 1')}/snapshots`)
    expect(calls[0]?.init?.method).toBeUndefined()
  })

  it('restoreSnapshot POSTs; paths ride the body only when given', async () => {
    const calls = stubFetch({
      restore_id: 'res-1',
      pre_restore_snapshot_id: 'pre-1',
      restored_files: 2,
      deleted_files: 1,
      skipped_files: 0,
    })
    await api.restoreSnapshot('t1', 'snap/t@1')
    expect(calls[0]?.url).toBe(
      `${API_BASE}/api/threads/t1/snapshots/${encodeURIComponent('snap/t@1')}/restore`,
    )
    expect(calls[0]?.init?.method).toBe('POST')
    expect(JSON.parse(String(calls[0]?.init?.body))).toEqual({})
    calls.length = 0
    await api.restoreSnapshot('t1', 'snap-t@1', { paths: ['src/a.py'] })
    expect(JSON.parse(String(calls[0]?.init?.body))).toEqual({ paths: ['src/a.py'] })
  })
})

describe('worktree endpoints', () => {
  it('createWorktree POSTs the thread route with an empty body', async () => {
    const calls = stubFetch({
      base_workspace: 'C:/demo/project',
      worktree_path: 'C:/wt/x',
      branch: 'alkaid/abc123',
      base_ref: 'main',
      base_commit: 'c0',
    })
    await api.createWorktree('thread 1')
    expect(calls[0]?.url).toBe(`${API_BASE}/api/threads/${encodeURIComponent('thread 1')}/worktree`)
    expect(calls[0]?.init?.method).toBe('POST')
    expect(JSON.parse(String(calls[0]?.init?.body))).toEqual({})
  })

  it('getWorktree GETs the isolation view', async () => {
    const calls = stubFetch({ worktree: null })
    await api.getWorktree('thread 1')
    expect(calls[0]?.url).toBe(`${API_BASE}/api/threads/${encodeURIComponent('thread 1')}/worktree`)
    expect(calls[0]?.init?.method).toBeUndefined()
  })

  it('mergeWorktree POSTs; the message rides the body only when given', async () => {
    const calls = stubFetch({ merged: true, merge_commit: 'c1', changed_files: ['a'] })
    await api.mergeWorktree('t1')
    expect(calls[0]?.url).toBe(`${API_BASE}/api/threads/t1/worktree/merge`)
    expect(calls[0]?.init?.method).toBe('POST')
    expect(JSON.parse(String(calls[0]?.init?.body))).toEqual({})
    calls.length = 0
    await api.mergeWorktree('t1', 'land it')
    expect(JSON.parse(String(calls[0]?.init?.body))).toEqual({ message: 'land it' })
  })

  it('discardWorktree DELETEs the thread worktree route', async () => {
    const calls = stubFetch({ discarded: true, branch: 'alkaid/abc123', worktree_path: 'C:/wt/x' })
    await api.discardWorktree('thread 1')
    expect(calls[0]?.url).toBe(`${API_BASE}/api/threads/${encodeURIComponent('thread 1')}/worktree`)
    expect(calls[0]?.init?.method).toBe('DELETE')
  })

  it('a 409 surfaces as an ApiError whose detail deep-equals the body detail', async () => {
    const detail = {
      code: 'WORKTREE_MISSING',
      message: 'worktree directory does not exist',
      worktree_path: 'C:/wt/abc123',
    }
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        new Response(JSON.stringify({ detail }), {
          status: 409,
          headers: { 'Content-Type': 'application/json' },
        }),
      ),
    )
    const err: unknown = await api.getWorktree('t1').then(
      () => null,
      (e: unknown) => e,
    )
    expect(err).toBeInstanceOf(ApiError)
    const apiErr = err as ApiError
    expect(apiErr.status).toBe(409)
    expect(apiErr.detail).toEqual(detail)
  })
})


describe('request headers', () => {
  it('omits Content-Type on bodyless requests and sets it on JSON bodies', async () => {
    const calls = stubFetch({ ok: true })
    await api.health()
    expect(new Headers(calls[0]?.init?.headers).has('Content-Type')).toBe(false)

    await api.testModel({ model: 'm', base_url: 'http://localhost/v1' })
    expect(new Headers(calls[1]?.init?.headers).get('Content-Type')).toBe('application/json')
  })
})
