/**
 * Contract probe: drives one real run against the Alkaid server and checks
 * the assumptions the frontend reducer relies on — event ordering,
 * message_id stability across deltas, tool.proposed completeness, and
 * final_text reconciliation. Purely observational; run it with:
 *
 *   node scripts/probe.mjs [baseUrl] [task] [permissionMode]
 */

const base = process.argv[2] ?? 'http://127.0.0.1:8000'
const task =
  process.argv[3] ?? '请列出当前工作区根目录下的文件，并简要说明每个文件的作用。不要修改任何文件。'
const mode = process.argv[4] ?? 'yolo'

const threadId = `probe-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`

async function main() {
  const health = await fetch(`${base}/api/health`)
  if (!health.ok) throw new Error(`health check failed: ${health.status}`)
  console.log(`[probe] server ok, thread=${threadId}, mode=${mode}`)

  const created = await fetch(`${base}/api/threads/${encodeURIComponent(threadId)}/runs`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ task, permission_mode: mode }),
  })
  if (!created.ok) throw new Error(`create run failed: ${created.status} ${await created.text()}`)
  const { run_id: runId } = await created.json()
  console.log(`[probe] run=${runId}`)

  const started = Date.now()
  const controller = new AbortController()
  const timeout = setTimeout(() => controller.abort(), 240_000)

  const response = await fetch(`${base}/api/runs/${encodeURIComponent(runId)}/events?after=0`, {
    signal: controller.signal,
  })
  if (!response.ok || response.body === null) throw new Error(`open stream failed: ${response.status}`)

  const counts = {}
  const messageDeltas = new Map()
  const order = []
  let assembled = ''
  let lastMessageId = null
  let finalText = null
  let terminal = null
  let lastSeq = 0
  let seqGaps = 0
  let pings = 0
  let eventType = ''
  let dataBuffer = ''

  const handleFrame = () => {
    if (dataBuffer === '') return
    const event = JSON.parse(dataBuffer)
    if (event.seq <= lastSeq + 1 || lastSeq === 0) {
      if (lastSeq > 0 && event.seq > lastSeq + 1) seqGaps += 1
    } else {
      seqGaps += 1
    }
    if (event.seq > lastSeq) lastSeq = event.seq
    counts[event.type] = (counts[event.type] ?? 0) + 1
    if (!order.includes(event.type)) order.push(event.type)
    if (event.type === 'message.delta') {
      const id = event.message_id
      const entry = messageDeltas.get(id) ?? { chunks: 0, text: '', thinking: '' }
      entry.chunks += 1
      entry.text += event.delta_text ?? ''
      entry.thinking += event.thinking_text ?? ''
      messageDeltas.set(id, entry)
      if (id !== lastMessageId) {
        order.push(`[assistant message ${id ?? 'null'}]`)
        lastMessageId = id
        assembled = ''
      }
      assembled += event.delta_text ?? ''
      if (event.usage !== null) console.log('[probe] usage on delta:', JSON.stringify(event.usage))
    }
    if (event.type === 'tool.proposed') {
      console.log(`[probe] tool.proposed ${event.name} args=${JSON.stringify(event.args).slice(0, 120)}`)
    }
    if (event.type === 'run.completed') {
      finalText = event.final_text
      terminal = 'run.completed'
    }
    if (event.type === 'run.failed') terminal = `run.failed: ${event.error}`
    if (event.type === 'run.cancelled') terminal = `run.cancelled: ${event.reason}`
    dataBuffer = ''
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let done = false
  let lineBuffer = ''
  while (!done) {
    const { value, done: streamDone } = await reader.read()
    if (streamDone) break
    // Buffer across chunk boundaries: a data: line can be split anywhere.
    const lines = (lineBuffer + decoder.decode(value, { stream: true })).split('\n')
    lineBuffer = lines.pop() ?? ''
    for (const line of lines) {
      const clean = line.endsWith('\r') ? line.slice(0, -1) : line
      if (clean === '') {
        handleFrame()
        eventType = ''
        continue
      }
      if (clean.startsWith(':')) {
        pings += 1
        continue
      }
      if (clean.startsWith('event:')) eventType = clean.slice(6).trim()
      if (clean.startsWith('data:')) dataBuffer += clean.slice(5).trim()
    }
    if (terminal !== null) {
      done = true
      controller.abort()
    }
  }
  clearTimeout(timeout)

  const elapsed = ((Date.now() - started) / 1000).toFixed(1)
  console.log('\n[probe] === summary ===')
  console.log(JSON.stringify({ elapsed_s: elapsed, terminal, counts, pings, seqGaps }, null, 2))
  console.log('[probe] appearance order:', order.join(' → '))
  const ids = [...messageDeltas.keys()]
  console.log(`[probe] message_id stability: ${ids.length} distinct ids: ${JSON.stringify(ids)}`)
  for (const [id, entry] of messageDeltas) {
    console.log(`  ${id ?? 'null'}: chunks=${entry.chunks} text=${entry.text.length}ch thinking=${entry.thinking.length}ch`)
  }
  if (finalText !== null) {
    console.log(`[probe] final_text matches assembled tail: ${finalText === assembled}`)
    if (finalText !== assembled) {
      console.log(`  assembled (${assembled.length}): ${assembled.slice(-80)}`)
      console.log(`  final    (${finalText.length}): ${finalText.slice(-80)}`)
    }
  }
  console.log('[probe] done')
}

main().catch((err) => {
  console.error('[probe] failed:', err)
  process.exitCode = 1
})
