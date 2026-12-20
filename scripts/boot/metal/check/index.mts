// Compare native guest inference with a running pinned llama-server or a
// cached deterministic temp=0 oracle.
import assert from 'node:assert/strict'

import { isMainModule, runMain } from '../../../_shared/cli.mts'
import type { ScriptMeta } from '../../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Compare bare-metal guest inference tokens against llama-server or a cached temp=0 oracle.',
  help: 'Usage: node scripts/boot/metal/check/index.mts <guest-dir> [llama-url] [--oracle-file ORACLE_JSON]',
  category: 'metal',
  tags: ['metal', 'check', 'oracle', 'parity', 'qwen35'],
  mutates: false,
}
import { spawn } from 'node:child_process'
import { accessSync, constants } from 'node:fs'
import {
  access,
  mkdir,
  mkdtemp,
  open,
  readFile,
  rm,
  writeFile,
} from 'node:fs/promises'
import { availableParallelism, tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { createInterface } from 'node:readline'
import { fileURLToPath } from 'node:url'
import {
  cacheMapBytes,
  context as defaultContext,
  identity,
  lowRamBytes,
  lowRamLimit,
  modelBase,
  modelBytes,
  modelDigest,
  samplerSyncBase,
  tokenBase,
  vocab,
} from '../stage.mts'

interface CheckCaseSpec {
  prompt: string
  count: number
  ignoreEos?: boolean
  long?: boolean
  positions?: number
  cold?: boolean
}

interface OracleCase {
  prompt: string
  count: number
  ignoreEos: boolean
  long: boolean
  positions?: number
  tokens: number[]
  referenceTokens: number[]
  referenceStopType?: string
}

interface OracleData {
  version: 1
  prefixSourceTokens: number[]
  uninterruptedTokens: number[]
  changedTokens: number[]
  changedReferenceTokens: number[]
  cases: OracleCase[]
}

let oracleFile: string | undefined
let dir: string | undefined
let endpoint: string | undefined

function parseCheckArgs(rawArgs: readonly string[]): void {
  oracleFile = undefined
  const positional: string[] = []
  for (let i = 0; i < rawArgs.length; i++) {
    if (rawArgs[i] === '--oracle-file') {
      oracleFile = rawArgs[++i]
      if (!oracleFile) {
        throw new Error('--oracle-file requires a path')
      }
    } else {
      positional.push(rawArgs[i]!)
    }
  }

  const [dirArg, endpointArg] = positional
  dir = dirArg
  endpoint = endpointArg || undefined
  if (!dir || (!endpoint && !oracleFile) || positional.length > 2) {
    throw new Error(
      'check.mts GUEST_DIRECTORY [LLAMA_URL] [--oracle-file ORACLE_JSON]',
    )
  }
}

const launcher = fileURLToPath(new URL('../guest.mts', import.meta.url))
const persistentReqOffset = samplerSyncBase + 64
const samplerHintCountOffset = samplerSyncBase + 508

async function post(
  path: string,
  body: object,
): Promise<{ tokens: number[]; stop_type?: string }> {
  assert.ok(endpoint, 'Live llama-server endpoint is required')
  const response = await fetch(new URL(path, endpoint), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(60_000),
  })
  if (!response.ok) {
    throw new Error(path + ' returned ' + response.status)
  }
  return (await response.json()) as { tokens: number[]; stop_type?: string }
}

function longestCommonPrefix(a: readonly number[], b: readonly number[]) {
  const limit = Math.min(a.length, b.length)
  let i = 0
  while (i < limit && a[i] === b[i]) {
    i++
  }
  return i
}

async function createTempParent() {
  const shmRoot = '/dev/shm'
  try {
    await access(shmRoot)
    return shmRoot
  } catch {
    return tmpdir()
  }
}

function canUseWarmKvm(): string | undefined {
  if (
    process.platform !== 'linux' ||
    process.arch !== 'x64' ||
    process.env.AIAH_METAL_VMM === 'qemu'
  ) {
    return undefined
  }
  const kvmBin = process.env.AIAH_METAL_KVM_BIN
  if (!kvmBin) {
    return undefined
  }
  try {
    accessSync('/dev/kvm', constants.R_OK | constants.W_OK)
    accessSync(kvmBin, constants.X_OK)
    return kvmBin
  } catch {
    return undefined
  }
}

interface WarmGuestHandle {
  onlineCpus: number | undefined
  isa: string | undefined
  run: (opts: {
    tokens: number[]
    count: number
    ignoreEos?: boolean
    reuse?: number
    save?: number
  }) => Promise<{
    tokens: number[]
    elapsedMs: number
    firstTokenMs: number | undefined
    restored: boolean
    saved: boolean
  }>
  close: () => Promise<void>
}

async function startWarmGuest(
  kvmBin: string,
  vcpus: number,
  guestContext: number,
): Promise<WarmGuestHandle> {
  const descriptor = join(dir!, modelDigest + '.json')
  const saved = JSON.parse(await readFile(descriptor, 'utf8'))
  const modelFile = await open(saved.modelPath, 'r')
  const tempParent = await createTempParent()
  const workDir = await mkdtemp(join(tempParent, 'aiah-metal-check-warm-'))
  const samplerPath = join(workDir, 'sampler.bin')
  const samplerFile = await open(samplerPath, 'w+', 0o600)
  try {
    if (identity(await modelFile.stat({ bigint: true })) !== saved.identity) {
      throw new Error('The prepared model changed. Prepare the guest again.')
    }
    await samplerFile.truncate(lowRamBytes)
    const cmdline =
      'tokens= count=1 ignore_eos=0 context=' +
      guestContext +
      ' sampler=0 vcpus=' +
      vcpus +
      ' reuse=0 save=0 persistent=1'
    const kvmMappedBytes = Math.ceil(modelBytes / 4096) * 4096
    const kvmRamSize = lowRamLimit + kvmMappedBytes
    const vm = spawn(
      kvmBin,
      [
        '--persistent',
        '--kernel',
        'aiah-metal.elf',
        '--token-base',
        String(tokenBase),
        '--model-fd',
        '3',
        '--model-base',
        String(modelBase),
        '--mapped-bytes',
        String(kvmMappedBytes),
        '--ram-size',
        String(kvmRamSize),
        '--sampler-file',
        samplerPath,
        '--vcpus',
        String(vcpus),
        '--cmdline',
        cmdline,
      ],
      { cwd: dir, stdio: ['pipe', 'pipe', 'inherit', modelFile.fd] },
    )
    const vmStdin = vm.stdin
    const vmStdout = vm.stdout
    assert.ok(vmStdin && vmStdout, 'Persistent metal guest stdio unavailable')
    vmStdin.on('error', () => {})
    const lines = createInterface({ input: vmStdout })
    const iter = lines[Symbol.asyncIterator]()
    let onlineCpus: number | undefined
    let isa: string | undefined
    let ready = false
    for (;;) {
      const next = await iter.next()
      if (next.done) {
        break
      }
      const line = next.value
      const smp = /^SMP workers ready: (\d+)$/.exec(line)
      if (smp) {
        onlineCpus = Number(smp[1])
      } else if (line.startsWith('SMP unavailable')) {
        onlineCpus = 1
      }
      const isaMatch = /^ISA: (.+)$/.exec(line)
      if (isaMatch) {
        isa = isaMatch[1]
      }
      if (line.trim() === 'guest-ready') {
        ready = true
        break
      }
    }
    if (!ready) {
      throw new Error('Persistent metal guest failed to boot')
    }
    const writeExact = async (buf: Buffer, offset: number) => {
      let written = 0
      while (written < buf.length) {
        const res = await samplerFile.write(
          buf,
          written,
          buf.length - written,
          offset + written,
        )
        if (res.bytesWritten <= 0) {
          throw new Error('Short write to warm sampler file')
        }
        written += res.bytesWritten
      }
    }
    const zeroHint = Buffer.alloc(4)
    const reqBuf = Buffer.alloc(52)
    let closed = false
    return {
      onlineCpus,
      isa,
      async run({ tokens, count, ignoreEos = false, reuse = 0, save = 0 }) {
        const started = performance.now()
        const csv = Buffer.from(tokens.join(',') + '\0', 'ascii')
        assert.ok(
          csv.length <= lowRamBytes - tokenBase,
          'Prompt exceeds guest token buffer',
        )
        await writeExact(csv, tokenBase)
        await writeExact(zeroHint, samplerHintCountOffset)
        reqBuf.fill(0)
        reqBuf.writeUInt32LE(count, 0)
        reqBuf.writeUInt32LE(ignoreEos ? 1 : 0, 4)
        reqBuf.writeUInt32LE(0, 8)
        reqBuf.writeUInt32LE(reuse, 12)
        reqBuf.writeUInt32LE(save, 16)
        await writeExact(reqBuf, persistentReqOffset)
        vmStdin.write('go\n')
        const result: number[] = []
        let firstTokenMs: number | undefined
        let restored = false
        let savedOk = false
        let done = false
        for (;;) {
          const next = await iter.next()
          if (next.done) {
            break
          }
          const line = next.value
          if (line.trim() === 'request-done') {
            done = true
            break
          }
          if (reuse && line === `cache restored: ${reuse}`) {
            restored = true
          }
          if (save && line === `cache saved: ${save}`) {
            savedOk = true
          }
          const match = /^token (\d+)$/.exec(line)
          if (match) {
            firstTokenMs ??= Math.round(performance.now() - started)
            result.push(Number(match[1]))
          }
        }
        assert.ok(done, 'Persistent metal guest exited before request-done')
        return {
          tokens: result,
          elapsedMs: Math.round(performance.now() - started),
          firstTokenMs,
          restored,
          saved: savedOk,
        }
      },
      async close() {
        if (closed) {
          return
        }
        closed = true
        lines.close()
        if (vm.exitCode === null && vm.signalCode === null) {
          try {
            vmStdin.write('quit\n')
            vmStdin.end()
          } catch {}
          await new Promise<void>(resolve => {
            const timer = setTimeout(() => {
              try {
                vm.kill('SIGKILL')
              } catch {}
              resolve()
            }, 2000)
            vm.once('close', () => {
              clearTimeout(timer)
              resolve()
            })
          })
        }
        await samplerFile.close()
        await modelFile.close()
        await rm(workDir, { recursive: true, force: true })
      },
    }
  } catch (error) {
    await samplerFile.close()
    await modelFile.close()
    await rm(workDir, { recursive: true, force: true })
    throw error
  }
}

async function runColdGuest(
  tokens: number[],
  count: number,
  ignoreEos: boolean,
) {
  const start = performance.now()
  const guest = spawn(
    process.execPath,
    [
      launcher,
      'run',
      dir!,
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
  return {
    tokens: result,
    readyMs: ready,
    firstTokenMs: first,
    onlineCpus,
    isa,
  }
}

const caseSpecs: CheckCaseSpec[] = [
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
  // Keep one cold-boot check via guest.mts to verify cold startup, SMP, and ISA.
  { prompt: '2 + 2 =', count: 3, cold: true },
  { prompt: 'function add(a, b) { return', count: 3 },
  { prompt: 'The capital of France is', count: 5 },
  { prompt: 'The capital of France is', count: 3, ignoreEos: true },
]

// oxlint-disable-next-line complexity -- top-level oracle comparison harness wrapped in main() for --describe support.
async function main(): Promise<void> {
  parseCheckArgs(process.argv.slice(2))
  let oracle: OracleData
  if (!endpoint && oracleFile) {
    const parsed = JSON.parse(await readFile(oracleFile, 'utf8')) as OracleData
    assert.equal(parsed.version, 1, 'Unsupported oracle file version')
    assert.equal(
      parsed.cases.length,
      caseSpecs.length,
      'Oracle case count differs from check/index.mts',
    )
    oracle = parsed
  } else {
    const prefixSource = await post('/tokenize', {
      content: 'A quick brown fox jumps over the lazy dog. '.repeat(160),
      add_special: true,
    })
    const interruptedPrompt: number[] = prefixSource.tokens.slice(0, 129)
    assert.equal(interruptedPrompt.length, 129)
    let uninterruptedTokens: number[] | undefined
    const cases: OracleCase[] = []
    for (const spec of caseSpecs) {
      // Fetch the 129-token fox reference while llama-server still holds the
      // 900-token fox prefix in its KV cache (before the short prompts evict it).
      if (!spec.long && !uninterruptedTokens) {
        const uninterrupted = await post('/completion', {
          prompt: interruptedPrompt,
          temperature: 0,
          n_predict: 1,
          return_tokens: true,
        })
        uninterruptedTokens = uninterrupted.tokens
      }
      const tokenized = await post('/tokenize', {
        content: spec.prompt,
        add_special: true,
      })
      const tokens: number[] = spec.positions
        ? tokenized.tokens.slice(0, spec.positions)
        : tokenized.tokens
      if (spec.positions) {
        assert.equal(tokens.length, spec.positions)
      }
      const reference = await post('/completion', {
        prompt: tokens,
        temperature: 0,
        n_predict: spec.count,
        ignore_eos: Boolean(spec.ignoreEos),
        return_tokens: true,
      })
      cases.push({
        prompt: spec.prompt,
        count: spec.count,
        ignoreEos: Boolean(spec.ignoreEos),
        long: Boolean(spec.long),
        ...(spec.positions !== undefined ? { positions: spec.positions } : {}),
        tokens,
        referenceTokens: reference.tokens,
        referenceStopType: reference.stop_type,
      })
    }
    assert.ok(uninterruptedTokens)
    const prefix = prefixSource.tokens.slice(0, 129)
    assert.equal(
      prefix.length,
      129,
      'Prefix-cache prompt must contain 129 tokens',
    )
    const changed = [...prefix]
    changed[10] = (changed[10]! + 1) % vocab
    assert.notEqual(changed[10], prefix[10])
    const changedReference = await post('/completion', {
      prompt: changed,
      temperature: 0,
      n_predict: 1,
      return_tokens: true,
    })
    oracle = {
      version: 1,
      prefixSourceTokens: prefixSource.tokens,
      uninterruptedTokens,
      changedTokens: changed,
      changedReferenceTokens: changedReference.tokens,
      cases,
    }
    if (oracleFile) {
      await mkdir(dirname(oracleFile), { recursive: true })
      await writeFile(oracleFile, JSON.stringify(oracle), 'utf8')
    }
  }

  const interruptedPrompt = oracle.prefixSourceTokens.slice(0, 129)
  assert.equal(interruptedPrompt.length, 129)
  const prefix = oracle.prefixSourceTokens.slice(0, 129)
  assert.equal(
    prefix.length,
    129,
    'Prefix-cache prompt must contain 129 tokens',
  )
  const checkpoint = 128
  const changed = oracle.changedTokens
  assert.equal(changed.length, 129)
  assert.notEqual(changed[10], prefix[10])

  const configuredCpus = Number(process.env.AIAH_METAL_VCPUS ?? 4)
  const expectedVcpus = Math.min(configuredCpus, availableParallelism(), 4)
  const guestContext = Number(process.env.AIAH_CONTEXT ?? defaultContext)
  const kvmBin = canUseWarmKvm()
  const warm = kvmBin
    ? await startWarmGuest(kvmBin, expectedVcpus, guestContext)
    : undefined

  const cacheParent = await createTempParent()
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
    stride?: number,
  ) {
    const started = performance.now()
    const guest = spawn(
      process.execPath,
      [launcher, 'run', dir!, '--tokens-stdin', '1'],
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
          ...(stride !== undefined
            ? { AIAH_METAL_CHECKPOINT_STRIDE: String(stride) }
            : {}),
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
    return {
      tokens: output,
      elapsedMs: Math.round(performance.now() - started),
    }
  }

  try {
    let cold!: { tokens: number[]; elapsedMs: number }
    let warmRes!: { tokens: number[]; elapsedMs: number }
    let changedCold: { tokens: number[]; elapsedMs: number }
    let warmSlot0Tokens: number[] = []

    // Run the 129-token fox prefix check BEFORE Case 0 (517 tokens) when the
    // warm guest is active so Case 0 reuses the 128-token checkpoint directly.
    if (warm) {
      const c = await warm.run({
        tokens: prefix,
        count: 1,
        reuse: 0,
        save: checkpoint,
      })
      assert.ok(c.saved, 'Warm guest did not save the 128-token checkpoint')
      const w = await warm.run({
        tokens: prefix,
        count: 1,
        reuse: checkpoint,
        save: checkpoint,
      })
      assert.ok(
        w.restored,
        'Warm guest did not restore the 128-token checkpoint',
      )
      assert.ok(w.saved, 'Warm guest did not save the 128-token checkpoint')
      cold = { tokens: c.tokens, elapsedMs: c.elapsedMs }
      warmRes = { tokens: w.tokens, elapsedMs: w.elapsedMs }
      assert.deepEqual(
        warmRes.tokens,
        cold.tokens,
        'Warm output differs from cold output',
      )
      assert.deepEqual(cold.tokens, oracle.uninterruptedTokens)
      assert.ok(
        warmRes.elapsedMs < cold.elapsedMs,
        'Reusing the 128-token prefix did not reduce inference time',
      )
      warmSlot0Tokens = prefix.slice(0, checkpoint)
    }

    for (let i = 0; i < oracle.cases.length; i++) {
      const entry = oracle.cases[i]!
      const spec = caseSpecs[i]!
      const { tokens, count, ignoreEos, long, referenceTokens } = entry
      if (long) {
        assert.ok(
          tokens.length > 512,
          `Long prompt had only ${tokens.length} tokens`,
        )
      }
      assert.ok(referenceTokens.length > 0 && referenceTokens.length <= count)
      if (referenceTokens.length < count) {
        assert.equal(entry.referenceStopType, 'eos')
      }
      if (ignoreEos) {
        assert.equal(referenceTokens.length, count)
      }

      let result: number[]
      let ready: number | undefined
      let first: number | undefined
      let onlineCpus: number | undefined
      let isa: string | undefined

      if (warm && !spec.cold) {
        let reuse = 0
        if (
          warmSlot0Tokens.length > 0 &&
          tokens.length > warmSlot0Tokens.length &&
          longestCommonPrefix(tokens, warmSlot0Tokens) ===
            warmSlot0Tokens.length
        ) {
          reuse = warmSlot0Tokens.length
        }
        const nextEntry = oracle.cases[i + 1]
        let save = 0
        if (long && nextEntry?.long) {
          const nextLcp = longestCommonPrefix(tokens, nextEntry.tokens)
          const alignedSave =
            Math.floor(Math.min(nextLcp, tokens.length - 1) / 64) * 64
          if (alignedSave > reuse) {
            save = alignedSave
          }
        }
        const res = await warm.run({ tokens, count, ignoreEos, reuse, save })
        if (reuse) {
          assert.ok(
            res.restored,
            'Warm guest did not restore prefix checkpoint',
          )
        }
        if (save) {
          assert.ok(res.saved, 'Warm guest did not save prefix checkpoint')
          warmSlot0Tokens = tokens.slice(0, save)
        }
        result = res.tokens
        first = res.firstTokenMs
        onlineCpus = warm.onlineCpus
        isa = warm.isa
      } else {
        const res = await runColdGuest(tokens, count, ignoreEos)
        result = res.tokens
        ready = res.readyMs
        first = res.firstTokenMs
        onlineCpus = res.onlineCpus
        isa = res.isa
      }

      if (process.env.AIAH_REQUIRE_SMP === 'true') {
        assert.equal(
          onlineCpus,
          expectedVcpus,
          'The guest did not start its requested vCPUs',
        )
      }
      assert.deepEqual(
        result,
        referenceTokens,
        JSON.stringify({
          prompt: entry.prompt,
          isa,
          guest: result,
          reference: referenceTokens,
        }),
      )
      console.log(
        JSON.stringify({
          prompt: long ? '[long prompt]' : entry.prompt,
          promptTokens: tokens.length,
          ignoreEos,
          isa,
          warm: Boolean(warm && !spec.cold),
          tokens: result,
          readyMs: ready,
          firstTokenMs: first,
        }),
      )
    }

    if (warm) {
      const ch = await warm.run({
        tokens: changed,
        count: 1,
        reuse: 0,
        save: checkpoint,
      })
      assert.ok(
        ch.saved,
        'Warm guest did not save the changed-prefix checkpoint',
      )
      changedCold = { tokens: ch.tokens, elapsedMs: ch.elapsedMs }
      await warm.close()
    } else {
      cold = await runWithPrefixCache(prefix, 0, checkpoint)
      warmRes = await runWithPrefixCache(prefix, checkpoint, checkpoint)
      changedCold = await runWithPrefixCache(changed, 0, checkpoint)
      assert.deepEqual(
        warmRes.tokens,
        cold.tokens,
        'Warm output differs from cold output',
      )
      assert.deepEqual(cold.tokens, oracle.uninterruptedTokens)
      assert.ok(
        warmRes.elapsedMs < cold.elapsedMs,
        'Reusing the 128-token prefix did not reduce inference time',
      )
    }

    assert.deepEqual(changedCold.tokens, oracle.changedReferenceTokens)

    // Always verify cold SIGTERM crash-recovery on the sparse high-RAM file.
    await runWithPrefixCache(interruptedPrompt, 0, 128, 64, 64)
    const resumed = await runWithPrefixCache(
      interruptedPrompt,
      64,
      128,
      undefined,
      64,
    )
    assert.deepEqual(resumed.tokens, oracle.uninterruptedTokens)

    console.log(
      JSON.stringify({
        prefixCache: {
          checkpointTokens: checkpoint,
          coldMs: cold.elapsedMs,
          warmMs: warmRes.elapsedMs,
          warmSuffixTokens: prefix.length - checkpoint,
          changedPrefixColdMs: changedCold.elapsedMs,
        },
      }),
    )
  } finally {
    if (warm) {
      await warm.close().catch(() => {})
    }
    await rm(cacheDir, { recursive: true, force: true })
  }
}

if (isMainModule(import.meta.url)) {
  await runMain(() => main(), SCRIPT_META)
}
