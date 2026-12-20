// Real-GGUF Mixture-of-Experts (OLMoE-1B-7B) bare-metal verification harness.
// Boots aiah-kvm with the AIAH_MODEL_MOE (3) ELF against a real OLMoE GGUF,
// measures prefill/decode tok/s, and verifies strict 0-ULP greedy token parity
// against llama-server when --llama-server is provided.
import assert from 'node:assert/strict'

import { isMainModule, runMain } from '../../../_shared/cli.mts'
import type { ScriptMeta } from '../../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Run real-GGUF OLMoE-1B-7B bare-metal KVM throughput and 0-ULP parity verification.',
  help: 'Usage: node scripts/boot/metal/check/moe.mts --guest-dir <dir> --model <gguf> [--llama-server URL]',
  category: 'metal',
  tags: ['metal', 'check', 'moe', 'olmoe', 'parity', 'benchmark'],
  passthroughArgs: true,
  mutates: false,
}
import type { ChildProcess } from 'node:child_process'
import { spawn } from 'node:child_process'
import { accessSync, constants } from 'node:fs'
import type { FileHandle } from 'node:fs/promises'
import { appendFile, mkdtemp, open, rm, stat } from 'node:fs/promises'
import { createServer } from 'node:net'
import { availableParallelism, tmpdir } from 'node:os'
import { basename, dirname, join, resolve } from 'node:path'
import { performance } from 'node:perf_hooks'
import { createInterface } from 'node:readline'
import { parseArgs } from 'node:util'

import type { FourWayMultiReqResult } from './multireq-verify.mts'
import {
  openModelForKvm,
  resolveRepackStorageArgs,
  verifyFourWayMultiReqOnWarmVm,
} from './multireq-verify.mts'

const LOW_RAM_BYTES = 64 * 1024 * 1024
const LOW_RAM_LIMIT = 2048 * 1024 * 1024
const MODEL_BASE = 4 * 1024 * 1024 * 1024
const MODEL_MAX_BYTES = 12 * 1024 * 1024 * 1024
const TOKEN_BASE = 62 * 1024 * 1024
const SAMPLER_SYNC_BASE = 57 * 1024 * 1024
const PERSISTENT_REQ_OFFSET = SAMPLER_SYNC_BASE + 64
const SAMPLER_HINT_COUNT_OFFSET = SAMPLER_SYNC_BASE + 508
const DEFAULT_PROMPT = 'The capital of France is'
const DEFAULT_COUNT = 32
const DEFAULT_CONTEXT = 2048
const MAX_VCPUS = 4
// Default OLMoE (GPT-NeoX/OLMo tokenizer) fallback prompt tokens when invoked
// standalone without --llama-server or --tokens.
const DEFAULT_FALLBACK_TOKENS: readonly number[] = [
  50_279, 510, 5347, 273, 6181, 310,
]

interface MoeCheckConfig {
  readonly guestDir: string
  readonly modelPath: string
  readonly kvmBin: string
  readonly llamaServer: string | undefined
  readonly llamaLoader: string | undefined
  readonly llamaLibPath: string | undefined
  readonly prompt: string
  readonly explicitTokens: readonly number[] | undefined
  readonly count: number
  readonly context: number
  readonly vcpus: number
  readonly ignoreEos: boolean
  readonly repackInPlace: boolean | undefined
  readonly repackCache: string | undefined
  readonly skipMultireq: boolean
  readonly summaryFile: string | undefined
}

interface LlamaReferenceResult {
  readonly promptTokens: readonly number[]
  readonly referenceTokens: readonly number[]
  readonly referenceText: string
  readonly stopType: string | undefined
  readonly llamaDecodeTokS: number | undefined
}

interface MetalRunResult {
  readonly bootMs: number
  readonly ttftMs: number
  readonly totalMs: number
  readonly prefillTokS: number
  readonly decodeTokS: number
  readonly overallTokS: number
  readonly tokens: readonly number[]
  readonly isa: string | undefined
  readonly onlineCpus: number | undefined
  readonly specEvents: number | undefined
  readonly specAccepted: number | undefined
  readonly multireq: FourWayMultiReqResult | undefined
}

function parsePositiveInt(raw: string, flag: string): number {
  const value = Number(raw)
  if (!Number.isInteger(value) || value < 1) {
    throw new Error(`${flag} must be a positive integer, got ${raw}`)
  }
  return value
}

function parseTokenCsv(raw: string): number[] {
  const tokens = raw
    .split(',')
    .map(part => part.trim())
    .filter(Boolean)
    .map(part => Number(part))
  if (tokens.length === 0 || tokens.some(t => !Number.isInteger(t) || t < 0)) {
    throw new Error(`Invalid --tokens CSV: ${raw}`)
  }
  return tokens
}

function resolveOptionalPath(raw: string | undefined): string | undefined {
  return raw ? resolve(raw) : undefined
}

function resolveLlamaTarget(raw: string | undefined): string | undefined {
  if (!raw) {
    return undefined
  }
  return /^https?:\/\//.test(raw) ? raw : resolve(raw)
}

function parseOptionalPositiveInt(
  raw: string | undefined,
  flag: string,
  fallback: number,
): number {
  return raw ? parsePositiveInt(raw, flag) : fallback
}

function parseCliArgs(argv: readonly string[]): MoeCheckConfig {
  const { values } = parseArgs({
    args: [...argv],
    strict: true,
    options: {
      'guest-dir': { type: 'string' },
      model: { type: 'string' },
      'kvm-bin': { type: 'string' },
      'llama-server': { type: 'string' },
      'llama-loader': { type: 'string' },
      'llama-lib-path': { type: 'string' },
      prompt: { type: 'string' },
      tokens: { type: 'string' },
      count: { type: 'string' },
      context: { type: 'string' },
      vcpus: { type: 'string' },
      'ignore-eos': { type: 'boolean', default: false },
      'repack-in-place': { type: 'boolean' },
      'repack-cache': { type: 'string' },
      'skip-multireq': { type: 'boolean', default: false },
      'summary-file': { type: 'string' },
    },
  })
  const guestDir = resolveOptionalPath(values['guest-dir'])
  const modelPath = resolveOptionalPath(values.model)
  if (!guestDir || !modelPath) {
    throw new Error(
      'Usage: moe.mts --guest-dir DIR --model OLMOE_GGUF [--llama-server PATH_OR_URL] [--prompt TEXT] [--count N]',
    )
  }
  const kvmBin =
    resolveOptionalPath(values['kvm-bin']) ??
    process.env['AIAH_METAL_KVM_BIN'] ??
    ''
  if (!kvmBin) {
    throw new Error(
      'aiah-kvm binary path is required via --kvm-bin or AIAH_METAL_KVM_BIN',
    )
  }
  const defaultVcpus = Math.min(
    Number(process.env['AIAH_METAL_VCPUS'] ?? MAX_VCPUS),
    availableParallelism(),
    MAX_VCPUS,
  )
  const vcpus = parseOptionalPositiveInt(values.vcpus, '--vcpus', defaultVcpus)

  return {
    guestDir,
    modelPath,
    kvmBin,
    llamaServer: resolveLlamaTarget(values['llama-server']),
    llamaLoader: resolveOptionalPath(values['llama-loader']),
    llamaLibPath: resolveOptionalPath(values['llama-lib-path']),
    prompt: values.prompt ?? DEFAULT_PROMPT,
    explicitTokens: values.tokens ? parseTokenCsv(values.tokens) : undefined,
    count: parseOptionalPositiveInt(values.count, '--count', DEFAULT_COUNT),
    context: parseOptionalPositiveInt(
      values.context,
      '--context',
      Number(process.env['AIAH_CONTEXT'] ?? DEFAULT_CONTEXT),
    ),
    vcpus: Math.max(1, Math.min(vcpus, MAX_VCPUS)),
    ignoreEos: Boolean(values['ignore-eos']),
    repackInPlace: values['repack-in-place'],
    repackCache: resolveOptionalPath(values['repack-cache']),
    skipMultireq: Boolean(values['skip-multireq']),
    summaryFile:
      resolveOptionalPath(values['summary-file']) ??
      (process.env['GITHUB_STEP_SUMMARY'] || undefined),
  }
}

async function allocateLocalPort(): Promise<number> {
  return await new Promise<number>((resolvePort, rejectPort) => {
    const server = createServer()
    server.unref()
    server.on('error', rejectPort)
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address()
      if (!addr || typeof addr === 'string') {
        server.close(() =>
          rejectPort(new Error('Failed to bind ephemeral port')),
        )
        return
      }
      const { port } = addr
      server.close(err => {
        if (err) {
          rejectPort(err)
        } else {
          resolvePort(port)
        }
      })
    })
  })
}

async function postJson<T>(
  baseUrl: string,
  path: string,
  body: object,
): Promise<T> {
  const response = await fetch(new URL(path, baseUrl), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(180_000),
  })
  if (!response.ok) {
    const text = await response.text().catch(() => '')
    throw new Error(
      `llama-server ${path} returned HTTP ${String(response.status)}: ${text}`,
    )
  }
  return (await response.json()) as T
}

async function stopProcess(proc: ChildProcess): Promise<void> {
  if (proc.exitCode !== null || proc.signalCode !== null) {
    return
  }
  try {
    proc.kill('SIGTERM')
  } catch {}
  await new Promise<void>(resolveStop => {
    const timer = setTimeout(() => {
      try {
        proc.kill('SIGKILL')
      } catch {}
      resolveStop()
    }, 3000)
    proc.once('close', () => {
      clearTimeout(timer)
      resolveStop()
    })
  })
}

async function waitForLlamaHealth(
  baseUrl: string,
  proc: ChildProcess,
  stderrTail: string[],
): Promise<void> {
  const deadline = performance.now() + 180_000
  while (performance.now() < deadline) {
    if (proc.exitCode !== null || proc.signalCode !== null) {
      throw new Error(
        `llama-server exited early (code=${String(proc.exitCode)}, signal=${String(proc.signalCode)}):\n${stderrTail.join('\n')}`,
      )
    }
    try {
      const res = await fetch(new URL('/health', baseUrl), {
        signal: AbortSignal.timeout(1000),
      })
      if (res.ok) {
        return
      }
    } catch {}
    await new Promise(resolveSleep => setTimeout(resolveSleep, 100))
  }
  throw new Error(
    `Timed out waiting for llama-server /health:\n${stderrTail.join('\n')}`,
  )
}

async function collectLlamaReference(
  config: MoeCheckConfig,
): Promise<LlamaReferenceResult> {
  const target = config.llamaServer!
  const isUrl = /^https?:\/\//.test(target)
  let baseUrl = target
  let proc: ChildProcess | undefined

  if (!isUrl) {
    accessSync(target, constants.X_OK)
    const port = await allocateLocalPort()
    baseUrl = `http://127.0.0.1:${String(port)}`
    const serverArgs = [
      '-m',
      config.modelPath,
      '--host',
      '127.0.0.1',
      '--port',
      String(port),
      '-c',
      String(config.context),
      '-t',
      String(config.vcpus),
      '-np',
      '1',
      '--no-warmup',
    ]
    const cmd = config.llamaLoader ?? target
    const args = config.llamaLoader
      ? [
          ...(config.llamaLibPath
            ? ['--library-path', config.llamaLibPath]
            : []),
          target,
          ...serverArgs,
        ]
      : serverArgs
    const stderrTail: string[] = []
    proc = spawn(cmd, args, {
      cwd: dirname(target),
      stdio: ['ignore', 'ignore', 'pipe'],
    })
    if (proc.stderr) {
      createInterface({ input: proc.stderr }).on('line', line => {
        stderrTail.push(line)
        if (stderrTail.length > 40) {
          stderrTail.shift()
        }
      })
    }
    try {
      await waitForLlamaHealth(baseUrl, proc, stderrTail)
    } catch (error) {
      await stopProcess(proc)
      throw error
    }
  }

  try {
    const promptTokens =
      config.explicitTokens ??
      (
        await postJson<{ readonly tokens: number[] }>(baseUrl, '/tokenize', {
          content: config.prompt,
          add_special: true,
        })
      ).tokens
    assert.ok(
      promptTokens.length > 0,
      'llama-server /tokenize returned 0 tokens',
    )

    const completion = await postJson<{
      readonly tokens: number[]
      readonly content?: string
      readonly stop_type?: string
      readonly timings?: { readonly predicted_per_second?: number }
    }>(baseUrl, '/completion', {
      prompt: promptTokens,
      temperature: 0,
      n_predict: config.count,
      ignore_eos: config.ignoreEos,
      return_tokens: true,
    })
    assert.ok(
      Array.isArray(completion.tokens) && completion.tokens.length > 0,
      'llama-server /completion returned 0 tokens',
    )
    const rawTokS = completion.timings?.predicted_per_second
    return {
      promptTokens,
      referenceTokens: completion.tokens,
      referenceText: completion.content ?? '',
      stopType: completion.stop_type,
      llamaDecodeTokS:
        typeof rawTokS === 'number' && Number.isFinite(rawTokS)
          ? Math.round(rawTokS * 10) / 10
          : undefined,
    }
  } finally {
    if (proc) {
      await stopProcess(proc)
    }
  }
}

async function writeExact(
  fh: FileHandle,
  buf: Uint8Array,
  offset: number,
): Promise<void> {
  let written = 0
  while (written < buf.byteLength) {
    const res = await fh.write(
      buf,
      written,
      buf.byteLength - written,
      offset + written,
    )
    if (res.bytesWritten <= 0) {
      throw new Error('Short write to guest sampler file')
    }
    written += res.bytesWritten
  }
}

async function readGuestBootBanner(iter: AsyncIterator<string>): Promise<{
  readonly isa: string | undefined
  readonly onlineCpus: number | undefined
}> {
  let isa: string | undefined
  let onlineCpus: number | undefined
  for (;;) {
    const next = await iter.next()
    if (next.done) {
      throw new Error('AIAH_MODEL_MOE guest failed to reach guest-ready')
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
      return { isa, onlineCpus }
    }
  }
}

async function readGuestTokens(
  iter: AsyncIterator<string>,
  reqStarted: number,
): Promise<{
  readonly tokens: number[]
  readonly firstTokenMs: number | undefined
  readonly lastTokenMs: number | undefined
  readonly specEvents: number | undefined
  readonly specAccepted: number | undefined
}> {
  const tokens: number[] = []
  let firstTokenMs: number | undefined
  let lastTokenMs: number | undefined
  let specEvents: number | undefined
  let specAccepted: number | undefined
  for (;;) {
    const next = await iter.next()
    if (next.done) {
      throw new Error('AIAH_MODEL_MOE guest exited before request-done')
    }
    const line = next.value
    if (line.trim() === 'request-done') {
      return { tokens, firstTokenMs, lastTokenMs, specEvents, specAccepted }
    }
    const specMatch = /^spec-stats (\d+) (\d+)$/.exec(line)
    if (specMatch) {
      specEvents = Number(specMatch[1])
      specAccepted = Number(specMatch[2])
      continue
    }
    const match = /^token (\d+)$/.exec(line)
    if (match) {
      const now = performance.now() - reqStarted
      firstTokenMs ??= now
      lastTokenMs = now
      tokens.push(Number(match[1]))
    }
  }
}

function summarizeMetalTiming(params: {
  readonly promptLen: number
  readonly tokens: readonly number[]
  readonly bootMs: number
  readonly totalMs: number
  readonly firstTokenMs: number | undefined
  readonly lastTokenMs: number | undefined
  readonly isa: string | undefined
  readonly onlineCpus: number | undefined
  readonly specEvents: number | undefined
  readonly specAccepted: number | undefined
  readonly multireq: FourWayMultiReqResult | undefined
}): MetalRunResult {
  const ttftMs = params.firstTokenMs ?? params.totalMs
  const decodeSpanMs =
    params.tokens.length > 1 && params.lastTokenMs !== undefined
      ? Math.max(1, params.lastTokenMs - ttftMs)
      : Math.max(1, params.totalMs)
  const prefillTokS = (params.promptLen * 1000) / Math.max(1, ttftMs)
  const decodeTokS =
    params.tokens.length > 1
      ? ((params.tokens.length - 1) * 1000) / decodeSpanMs
      : (params.tokens.length * 1000) / Math.max(1, params.totalMs)
  const overallTokS =
    (params.tokens.length * 1000) / Math.max(1, params.totalMs)
  return {
    bootMs: Math.round(params.bootMs * 10) / 10,
    ttftMs: Math.round(ttftMs * 10) / 10,
    totalMs: Math.round(params.totalMs * 10) / 10,
    prefillTokS: Math.round(prefillTokS * 10) / 10,
    decodeTokS: Math.round(decodeTokS * 10) / 10,
    overallTokS: Math.round(overallTokS * 10) / 10,
    tokens: params.tokens,
    isa: params.isa,
    onlineCpus: params.onlineCpus,
    specEvents: params.specEvents,
    specAccepted: params.specAccepted,
    multireq: params.multireq,
  }
}

async function runMetalMoe(
  config: MoeCheckConfig,
  promptTokens: readonly number[],
  mappedBytes: number,
  ramSize: number,
): Promise<MetalRunResult> {
  const tempBase = process.env['RUNNER_TEMP'] || tmpdir()
  const workDir = await mkdtemp(join(tempBase, 'aiah-moe-check-'))
  const samplerPath = join(workDir, 'sampler.bin')
  const repackStorage = resolveRepackStorageArgs({
    modelPath: config.modelPath,
    repackInPlace: config.repackInPlace,
    repackCache: config.repackCache,
    llamaServer: config.llamaServer,
  })
  const { file: modelFile } = await openModelForKvm(
    config.modelPath,
    repackStorage.repackInPlace,
  )
  const samplerFile = await open(samplerPath, 'w+', 0o600)
  try {
    await samplerFile.truncate(LOW_RAM_BYTES)
    const moeSelfSpec =
      process.env['AIAH_METAL_MOE_SELF_SPEC'] === '1' ||
      process.env['AIAH_METAL_MOE_SELF_SPEC']?.toLowerCase() === 'true'
    const cmdline =
      `tokens= count=1 ignore_eos=0 context=${config.context} ` +
      `sampler=0 vcpus=${config.vcpus} reuse=0 save=0 persistent=1` +
      (moeSelfSpec ? ' moe_self_spec=1' : '')
    const repackQ4_0 = process.env['AIAH_METAL_REPACK_Q4_0'] !== '0'
    const bootStarted = performance.now()
    const vm = spawn(
      config.kvmBin,
      [
        '--persistent',
        ...(repackQ4_0 ? ['--repack-q4-0', ...repackStorage.args] : []),
        '--kernel',
        join(config.guestDir, 'aiah-metal.elf'),
        '--token-base',
        String(TOKEN_BASE),
        '--model-fd',
        '3',
        '--model-base',
        String(MODEL_BASE),
        '--mapped-bytes',
        String(mappedBytes),
        '--ram-size',
        String(ramSize),
        '--sampler-file',
        samplerPath,
        '--vcpus',
        String(config.vcpus),
        '--cmdline',
        cmdline,
      ],
      {
        cwd: config.guestDir,
        stdio: ['pipe', 'pipe', 'inherit', modelFile.fd],
      },
    )
    vm.stdin?.on('error', () => {})
    const lines = createInterface({ input: vm.stdout! })
    const iter = lines[Symbol.asyncIterator]()

    const { isa, onlineCpus } = await readGuestBootBanner(iter)
    const bootMs = performance.now() - bootStarted

    const csv = Buffer.from(promptTokens.join(',') + '\0', 'ascii')
    await writeExact(samplerFile, csv, TOKEN_BASE)
    await writeExact(samplerFile, Buffer.alloc(4), SAMPLER_HINT_COUNT_OFFSET)
    const reqBuf = Buffer.alloc(56)
    reqBuf.writeUInt32LE(config.count, 0)
    reqBuf.writeUInt32LE(config.ignoreEos ? 1 : 0, 4)
    await writeExact(samplerFile, reqBuf, PERSISTENT_REQ_OFFSET)

    const reqStarted = performance.now()
    vm.stdin!.write('go\n')
    const { tokens, firstTokenMs, lastTokenMs, specEvents, specAccepted } =
      await readGuestTokens(iter, reqStarted)
    const totalMs = performance.now() - reqStarted
    assert.ok(tokens.length > 0, 'AIAH_MODEL_MOE guest generated 0 tokens')

    const multireq = config.skipMultireq
      ? undefined
      : await verifyFourWayMultiReqOnWarmVm({
          vmStdin: vm.stdin!,
          iter,
          samplerFile,
          promptTokens,
          sampleTokens: tokens,
        })

    lines.close()
    try {
      vm.stdin?.write('quit\n')
      vm.stdin?.end()
    } catch {}
    await stopProcess(vm)

    return summarizeMetalTiming({
      promptLen: promptTokens.length,
      tokens,
      bootMs,
      totalMs,
      firstTokenMs,
      lastTokenMs,
      isa,
      onlineCpus,
      specEvents,
      specAccepted,
      multireq,
    })
  } finally {
    await samplerFile.close().catch(() => {})
    await modelFile.close().catch(() => {})
    await rm(workDir, { recursive: true, force: true }).catch(() => {})
  }
}

function assertZeroUlpParity(
  guestTokens: readonly number[],
  referenceTokens: readonly number[],
): void {
  const limit = Math.min(guestTokens.length, referenceTokens.length)
  for (let i = 0; i < limit; i++) {
    if (guestTokens[i] !== referenceTokens[i]) {
      throw new Error(
        `0-ULP MoE token mismatch at index ${String(i)}: ` +
          `guest=${String(guestTokens[i])} vs llama-server=${String(referenceTokens[i])}\n` +
          `guest=[${guestTokens.join(',')}]\n` +
          `reference=[${referenceTokens.join(',')}]`,
      )
    }
  }
  if (guestTokens.length !== referenceTokens.length) {
    throw new Error(
      `0-ULP MoE token length mismatch: guest=${String(guestTokens.length)} vs llama-server=${String(referenceTokens.length)}\n` +
        `guest=[${guestTokens.join(',')}]\n` +
        `reference=[${referenceTokens.join(',')}]`,
    )
  }
}

async function appendSummary(
  config: MoeCheckConfig,
  modelBytes: number,
  promptTokens: readonly number[],
  metal: MetalRunResult,
  reference: LlamaReferenceResult | undefined,
): Promise<void> {
  if (!config.summaryFile) {
    return
  }
  const modelGiB = (modelBytes / 1024 ** 3).toFixed(2)
  const parityCell = reference
    ? `PASS (\`${metal.tokens.length}/${reference.referenceTokens.length}\` 0-ULP exact vs \`llama-server\`)`
    : 'Standalone (no `--llama-server`)'
  const lines = [
    '## Bare-Metal MoE (`OLMoE-1B-7B`) Verification',
    '',
    `**Model:** \`${basename(config.modelPath)}\` (${modelGiB} GiB) · **ISA:** \`${metal.isa ?? 'unknown'}\` · **vCPUs:** \`${String(metal.onlineCpus ?? config.vcpus)}\``,
    '',
    '| Metric | Value |',
    '|:---|---:|',
    `| Prompt tokens | ${String(promptTokens.length)} |`,
    `| Generated tokens | ${String(metal.tokens.length)} |`,
    `| Cold boot | ${metal.bootMs.toFixed(1)} ms |`,
    `| TTFT / Prefill | ${metal.ttftMs.toFixed(1)} ms (${metal.prefillTokS.toFixed(1)} tok/s) |`,
    `| Bare-metal decode | **${metal.decodeTokS.toFixed(1)} tok/s** (${metal.totalMs.toFixed(1)} ms total) |`,
    ...(reference?.llamaDecodeTokS !== undefined
      ? [
          `| \`llama-server\` decode | ${reference.llamaDecodeTokS.toFixed(1)} tok/s |`,
        ]
      : []),
    ...(metal.specEvents !== undefined
      ? [
          `| N-gram spec verify | ${String(metal.specEvents)} events, ${String(metal.specAccepted ?? 0)} accepted |`,
        ]
      : []),
    `| 0-ULP Parity | ${parityCell} |`,
    ...(metal.multireq !== undefined
      ? [
          `| 4-Way \`SAMPLER_MULTIREQ\` (B3) | PASS (\`4\` slots × \`${String(metal.multireq.decodeSteps)}\` tok 0-ULP, \`${String(metal.multireq.acceptedDrafts)}\` acc / \`${String(metal.multireq.rejectedDrafts)}\` rej, \`${metal.multireq.multireqMs.toFixed(1)}\` ms vs \`${metal.multireq.serialMs.toFixed(1)}\` ms serial) |`,
        ]
      : []),
    '',
  ]
  if (reference?.referenceText) {
    const preview = reference.referenceText.replaceAll('\n', ' ').slice(0, 200)
    lines.push(`> **Prompt:** \`${config.prompt}\``)
    lines.push(`> **Output:** \`${preview}\``)
    lines.push('')
  }
  await appendFile(config.summaryFile, lines.join('\n') + '\n', 'utf8')
}

function buildMoeVerificationPayload(
  config: MoeCheckConfig,
  modelBytes: number,
  promptTokens: readonly number[],
  metal: MetalRunResult,
  reference: LlamaReferenceResult | undefined,
  parityMatches: boolean,
): Record<string, unknown> {
  return {
    model: basename(config.modelPath),
    modelBytes,
    isa: metal.isa,
    vcpus: metal.onlineCpus ?? config.vcpus,
    promptTokens: promptTokens.length,
    generatedTokens: metal.tokens.length,
    bootMs: metal.bootMs,
    ttftMs: metal.ttftMs,
    totalMs: metal.totalMs,
    prefillTokS: metal.prefillTokS,
    decodeTokS: metal.decodeTokS,
    overallTokS: metal.overallTokS,
    llamaDecodeTokS: reference?.llamaDecodeTokS,
    ...(metal.specEvents !== undefined
      ? {
          specEvents: metal.specEvents,
          specAccepted: metal.specAccepted ?? 0,
        }
      : {}),
    zeroUlpParity:
      reference === undefined ? 'skipped' : parityMatches ? 'pass' : 'fail',
    ...(metal.multireq !== undefined ? { multireq: metal.multireq } : {}),
    tokens: metal.tokens,
    textPreview: reference?.referenceText.slice(0, 160),
  }
}

async function main(): Promise<void> {
  const config = parseCliArgs(process.argv.slice(2))
  assert.equal(process.platform, 'linux', 'moe.mts requires Linux KVM')
  accessSync('/dev/kvm', constants.R_OK | constants.W_OK)
  accessSync(config.kvmBin, constants.X_OK)
  accessSync(join(config.guestDir, 'aiah-metal.elf'), constants.R_OK)
  const modelStat = await stat(config.modelPath)
  const mappedBytes = Math.ceil(modelStat.size / 4096) * 4096
  assert.ok(
    mappedBytes <= MODEL_MAX_BYTES,
    `MoE GGUF (${String(mappedBytes)} bytes) exceeds 12 GiB GPA window`,
  )
  const ramSize = LOW_RAM_LIMIT + mappedBytes

  const reference = config.llamaServer
    ? await collectLlamaReference(config)
    : undefined
  const promptTokens =
    reference?.promptTokens ?? config.explicitTokens ?? DEFAULT_FALLBACK_TOKENS

  const metal = await runMetalMoe(config, promptTokens, mappedBytes, ramSize)
  const parityMatches =
    reference === undefined ||
    (metal.tokens.length === reference.referenceTokens.length &&
      metal.tokens.every((t, i) => t === reference.referenceTokens[i]))

  console.log(
    JSON.stringify({
      moeVerification: buildMoeVerificationPayload(
        config,
        modelStat.size,
        promptTokens,
        metal,
        reference,
        parityMatches,
      ),
    }),
  )
  if (reference) {
    assertZeroUlpParity(metal.tokens, reference.referenceTokens)
  }
  await appendSummary(config, modelStat.size, promptTokens, metal, reference)
}

if (isMainModule(import.meta.url)) {
  await runMain(() => main(), SCRIPT_META)
}
