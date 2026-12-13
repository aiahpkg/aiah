// Compare native guest inference with a running pinned llama-server.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { createInterface } from 'node:readline'
import { access, mkdtemp, open, rm } from 'node:fs/promises'
import { availableParallelism, tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { cacheMapBytes, vocab } from '../stage.mts'

const [dir, endpoint] = process.argv.slice(2)
if (!dir || !endpoint) {
  throw new Error('check.mts GUEST_DIRECTORY LLAMA_URL')
}
const launcher = fileURLToPath(new URL('../guest.mts', import.meta.url))
async function post(path: string, body: object) {
  const response = await fetch(new URL(path, endpoint), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(60_000),
  })
  if (!response.ok) {
    throw new Error(path + ' returned ' + response.status)
  }
  return response.json()
}
const prefixSource = await post('/tokenize', {
  content: 'A quick brown fox jumps over the lazy dog. '.repeat(160),
  add_special: true,
})
const interruptedPrompt = prefixSource.tokens.slice(0, 1153)
assert.equal(interruptedPrompt.length, 1153)
let uninterrupted: { tokens: number[] } | undefined
for (const { prompt, count, ignoreEos, long, positions } of [
  ...[517, 907].map(length => ({
    prompt: 'A quick brown fox jumps over the lazy dog. '.repeat(120),
    positions: length,
    ignoreEos: false,
    count: 1,
    long: true,
  })),
  {
    prompt: `${'A quick brown fox jumps over the lazy dog. '.repeat(90)}2 + 2 =`,
    count: 1,
    long: true,
  },
  { prompt: '2 + 2 =', count: 3 },
  { prompt: 'function add(a, b) { return', count: 3 },
  { prompt: 'The capital of France is', count: 5 },
  { prompt: 'The capital of France is', count: 3, ignoreEos: true },
]) {
  // Fetch the 1153-token fox reference while llama-server still holds the
  // 900-token fox prefix in its KV cache (before the short prompts evict it).
  if (!long && !uninterrupted) {
    uninterrupted = await post('/completion', {
      prompt: interruptedPrompt,
      temperature: 0,
      n_predict: 1,
      return_tokens: true,
    })
  }
  const tokenized = await post('/tokenize', {
    content: prompt,
    add_special: true,
  })
  const tokens = positions
    ? tokenized.tokens.slice(0, positions)
    : tokenized.tokens
  if (positions) {
    assert.equal(tokens.length, positions)
  }
  const reference = await post('/completion', {
    prompt: tokens,
    temperature: 0,
    n_predict: count,
    ignore_eos: Boolean(ignoreEos),
    return_tokens: true,
  })
  if (long) {
    assert.ok(
      tokens.length > 512,
      `Long prompt had only ${tokens.length} tokens`,
    )
  }
  assert.ok(reference.tokens.length > 0 && reference.tokens.length <= count)
  if (reference.tokens.length < count) {
    assert.equal(reference.stop_type, 'eos')
  }
  if (ignoreEos) {
    assert.equal(reference.tokens.length, count)
  }
  const start = performance.now()
  const guest = spawn(
    process.execPath,
    [
      launcher,
      'run',
      dir,
      '--tokens-stdin',
      String(count),
      ...(ignoreEos ? ['--ignore-eos'] : []),
    ],
    { stdio: ['pipe', 'pipe', 'inherit'] },
  )
  guest.stdin.end(tokens.join(',') + '\n')
  const completed = new Promise(resolve => guest.once('close', resolve))
  const result: number[] = []
  let ready: number | undefined, first: number | undefined
  let onlineCpus: number | undefined
  let isa: string | undefined
  for await (const line of createInterface({ input: guest.stdout })) {
    if (line.startsWith('Aiah weights ready')) {
      ready = Math.round(performance.now() - start)
    }
    const smp = /^SMP workers ready: (\d+)$/.exec(line)
    if (smp) {
      onlineCpus = Number(smp[1])
    }
    const isaMatch = /^ISA: (.+)$/.exec(line)
    if (isaMatch) {
      isa = isaMatch[1]
    }
    const match = /^token (\d+)$/.exec(line)
    if (match) {
      first ??= Math.round(performance.now() - start)
      result.push(Number(match[1]))
    }
  }
  assert.equal(await completed, 0)
  if (process.env.AIAH_REQUIRE_SMP === 'true') {
    const configuredCpus = Number(process.env.AIAH_METAL_VCPUS ?? 1)
    assert.equal(
      onlineCpus,
      Math.min(configuredCpus, availableParallelism(), 4),
      'The guest did not start its requested vCPUs',
    )
  }
  assert.deepEqual(
    result,
    reference.tokens,
    JSON.stringify({ prompt, isa, guest: result, reference: reference.tokens }),
  )
  console.log(
    JSON.stringify({
      prompt: long ? '[long prompt]' : prompt,
      promptTokens: tokens.length,
      ignoreEos: Boolean(ignoreEos),
      isa,
      tokens: result,
      readyMs: ready,
      firstTokenMs: first,
    }),
  )
}

// Exercise the shared high-RAM checkpoint with real guest inference. The file
// is private to this check process and remains sparse except for touched KV
// and local-ring pages.
const prefix = prefixSource.tokens.slice(0, 129)
assert.equal(prefix.length, 129, 'Prefix-cache prompt must contain 129 tokens')
const checkpoint = 128
const changed = [...prefix]
changed[10] = (changed[10] + 1) % vocab
assert.notEqual(changed[10], prefix[10])
const shmRoot = '/dev/shm'
let cacheParent = tmpdir()
try {
  await access(shmRoot)
  cacheParent = shmRoot
} catch {}
const cacheDir = await mkdtemp(join(cacheParent, 'aiah-metal-prefix-check-'))
const highRamPath = join(cacheDir, 'high-ram.sparse')
const highRam = await open(highRamPath, 'w', 0o600)
await highRam.truncate(cacheMapBytes)
await highRam.close()
const prefixVcpus = Math.min(availableParallelism(), 4)
async function runWithPrefixCache(
  tokens: number[],
  reuse: number,
  save: number,
  interruptAt?: number,
) {
  const started = performance.now()
  const guest = spawn(
    process.execPath,
    [launcher, 'run', dir, '--tokens-stdin', '1'],
    {
      detached: interruptAt !== undefined,
      stdio: ['pipe', 'pipe', 'inherit'],
      env: {
        ...process.env,
        AIAH_METAL_VCPUS: String(prefixVcpus),
        AIAH_REQUIRE_KVM: 'true',
        AIAH_METAL_HIGH_RAM_FILE: highRamPath,
        AIAH_METAL_REUSE_TOKENS: String(reuse),
        AIAH_METAL_SAVE_TOKENS: String(save),
      },
    },
  )
  guest.stdin.end(tokens.join(',') + '\n')
  const completed = new Promise(resolve => guest.once('close', resolve))
  const output: number[] = []
  let onlineCpus: number | undefined
  let restored = false
  let saved = false
  let interrupted = false
  for await (const line of createInterface({ input: guest.stdout })) {
    const smp = /^SMP workers ready: (\d+)$/.exec(line)
    if (smp) {
      onlineCpus = Number(smp[1])
    }
    if (interruptAt && line === `cache saved: ${interruptAt}`) {
      assert.ok(guest.pid)
      process.kill(-guest.pid, 'SIGTERM')
      interrupted = true
    }
    if (line === `cache restored: ${reuse}`) {
      restored = true
    }
    if (line === `cache saved: ${save}`) {
      saved = true
    }
    const token = /^token (\d+)$/.exec(line)
    if (token) {
      output.push(Number(token[1]))
    }
  }
  const status = await completed
  if (interruptAt) {
    assert.ok(
      interrupted,
      'Guest did not acknowledge the intermediate checkpoint',
    )
    assert.notEqual(status, 0)
    return {
      tokens: output,
      elapsedMs: Math.round(performance.now() - started),
    }
  }
  assert.equal(status, 0)
  assert.equal(
    onlineCpus,
    prefixVcpus,
    'The prefix-cache guest must use all configured vCPUs',
  )
  if (reuse) {
    assert.ok(restored, 'Guest did not restore the requested checkpoint')
  }
  if (save) {
    assert.ok(saved, 'Guest did not save the requested checkpoint')
  }
  assert.equal(output.length, 1)
  return { tokens: output, elapsedMs: Math.round(performance.now() - started) }
}
try {
  const cold = await runWithPrefixCache(prefix, 0, checkpoint)
  const warm = await runWithPrefixCache(prefix, checkpoint, checkpoint)
  assert.deepEqual(
    warm.tokens,
    cold.tokens,
    'Warm output differs from cold output',
  )
  assert.ok(
    warm.elapsedMs < cold.elapsedMs,
    'Reusing the 128-token prefix did not reduce inference time',
  )

  await runWithPrefixCache(interruptedPrompt, 0, 1152, 1024)
  const resumed = await runWithPrefixCache(interruptedPrompt, 1024, 1152)
  assert.ok(uninterrupted)
  assert.deepEqual(resumed.tokens, uninterrupted.tokens)

  const changedCold = await runWithPrefixCache(changed, 0, checkpoint)
  const changedReference = await post('/completion', {
    prompt: changed,
    temperature: 0,
    n_predict: 1,
    return_tokens: true,
  })
  assert.deepEqual(changedCold.tokens, changedReference.tokens)
  console.log(
    JSON.stringify({
      prefixCache: {
        checkpointTokens: checkpoint,
        coldMs: cold.elapsedMs,
        warmMs: warm.elapsedMs,
        warmSuffixTokens: prefix.length - checkpoint,
        changedPrefixColdMs: changedCold.elapsedMs,
      },
    }),
  )
} finally {
  await rm(cacheDir, { recursive: true, force: true })
}
