// Live Linux KVM end-to-end HTTP verification for:
// 1. Production CoW snapshot save (--snapshot-save) -> instant CoW HTTP fork
//    (--snapshot-cow) via scripts/boot/metal/serve.mts.
// 2. Live PR-diff AST/symbol prefix trie (diff_trie_hits / diff_trie_drafted)
//    and rdtsc phase_cycles telemetry on a real unified code diff.
// 3. Live 4-way concurrent HTTP /v1/chat/completions (AIAH_METAL_BATCH_CONCURRENCY=4)
//    sharing a common system prefix vs 4x serial execution exact greedy parity.
// 4. Live X-Aiah-Proof cryptographic receipt verification on every HTTP response
//    (serial, diff-trie, and 4-way concurrent) plus GET /metrics and
//    GET /metrics/roofline (both Markdown X-Ray and ?format=json).
import assert from 'node:assert/strict'

import { isMainModule, runMain } from '../../../_shared/cli.mts'
import type { ScriptMeta } from '../../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Run live HTTP batch concurrency, CoW snapshot, and roofline verification against metal serve.',
  help: 'Usage: node scripts/boot/metal/check/http-batch-live.mts --guest-dir <dir> --model <gguf> --tokenizer-bin <bin>',
  category: 'metal',
  tags: ['metal', 'check', 'http', 'batch', 'live', 'cow'],
  passthroughArgs: true,
  mutates: false,
}
import type { ChildProcess } from 'node:child_process'
import { spawn } from 'node:child_process'
import { accessSync, constants, existsSync } from 'node:fs'
import { appendFile, mkdtemp, rm, stat } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { basename, dirname, join, resolve } from 'node:path'
import { performance } from 'node:perf_hooks'
import { createInterface } from 'node:readline'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'

import {
  PROOF_OF_INFERENCE_HEADER_NAME,
  parseProofHeader,
} from '../serve/proof-of-inference.mts'

const DEFAULT_CONTEXT = 2048
const DEFAULT_MAX_TOKENS = 32
const DIFF_TRIE_MAX_TOKENS = 384
const REQUEST_TIMEOUT_MS = 120_000
const READY_TIMEOUT_MS = 90_000
const SERVE_BUNDLE_SCRIPT = resolve(
  dirname(fileURLToPath(import.meta.url)),
  '..',
  '..',
  '..',
  '..',
  'dist',
  'metal-serve.mjs',
)
const SERVE_SCRIPT = existsSync(SERVE_BUNDLE_SCRIPT)
  ? SERVE_BUNDLE_SCRIPT
  : resolve(dirname(fileURLToPath(import.meta.url)), '..', 'serve.mts')

const SHARED_SYSTEM_PROMPT = [
  'You are a concise deterministic calculator for automated CI verification.',
  'Follow every rule strictly: compute the exact integer result and reply with ONLY the final integer.',
  'Do not explain your reasoning, do not include units, and do not add punctuation.',
].join(' ')

const CONCURRENT_USER_PROMPTS: readonly string[] = [
  'Compute 14 + 23 and reply with only the integer.',
  'Compute 19 + 28 and reply with only the integer.',
  'Compute 31 + 16 and reply with only the integer.',
  'Compute 42 + 15 and reply with only the integer.',
]

const DIFF_TRIE_PROMPT = [
  'You are reviewing a TypeScript pull request.',
  'Quote the exact file path and the exact added function signature and return line from the diff below verbatim (one per line, no extra commentary):',
  '',
  '```diff',
  'diff --git a/src/retry/backoff-policy.mts b/src/retry/backoff-policy.mts',
  '--- a/src/retry/backoff-policy.mts',
  '+++ b/src/retry/backoff-policy.mts',
  '@@ -1,5 +1,6 @@',
  '-export function retryDelay(attempt: number): number {',
  '-  return Math.min(attempt * 100, 1000)',
  '+export function computeExponentialBackoffDelayMs(attemptCount: number, maxBackoffDelayMs: number): number {',
  '+  const normalizedAttemptCount = Math.max(0, Math.floor(attemptCount))',
  '+  return Math.min(100 * (2 ** normalizedAttemptCount), maxBackoffDelayMs)',
  ' }',
  '```',
].join('\n')

interface HttpBatchCheckConfig {
  readonly guestDir: string
  readonly modelPath: string
  readonly tokenizerBin: string
  readonly kvmBin: string
  readonly context: number
  readonly maxTokens: number
  readonly summaryFile: string | undefined
}

interface SpawnedServeHandle {
  readonly url: string
  readonly readyMs: number
  readonly proc: ChildProcess
  readonly generations: Array<Record<string, unknown>>
  readonly stderrTail: string[]
  stop: () => Promise<void>
}

interface ChatCallResult {
  readonly content: string
  readonly finishReason: string | null
  readonly proofHeader: string
  readonly receiptSha256: string
  readonly isa: string
  readonly latencyMs: number
  readonly completionTokens: number
}

interface BatchWaveTelemetryJson {
  readonly waveIndex: number
  readonly batchSize: number
  readonly admittedCount: number
  readonly completedCount: number
  readonly durationMs: number
}

interface BatchTelemetryJson {
  readonly maxBatchSize: number
  readonly totalRequests: number
  readonly totalCompleted: number
  readonly totalWaves: number
  readonly totalTokenSteps: number
  readonly avgBatchSize: number
  readonly maxBatchSizeObserved: number
  readonly estimatedWeightReadSavingsPct: number
  readonly recentWaves?: readonly BatchWaveTelemetryJson[] | undefined
}

interface RooflineJsonResponse {
  readonly status: string
  readonly count: number
  readonly records: ReadonlyArray<Record<string, unknown>>
  readonly batching?: BatchTelemetryJson | null
}

function parsePositiveInt(raw: string, flag: string): number {
  const value = Number(raw)
  if (!Number.isInteger(value) || value < 1) {
    throw new Error(`${flag} must be a positive integer, got ${raw}`)
  }
  return value
}

function parseCliArgs(argv: readonly string[]): HttpBatchCheckConfig {
  const { values } = parseArgs({
    args: [...argv],
    strict: true,
    options: {
      'guest-dir': { type: 'string' },
      model: { type: 'string' },
      'tokenizer-bin': { type: 'string' },
      'kvm-bin': { type: 'string' },
      context: { type: 'string' },
      'max-tokens': { type: 'string' },
      'summary-file': { type: 'string' },
    },
  })
  const guestDir = values['guest-dir'] ? resolve(values['guest-dir']) : ''
  const tokenizerBin = values['tokenizer-bin']
    ? resolve(values['tokenizer-bin'])
    : ''
  if (!guestDir || !tokenizerBin) {
    throw new Error(
      'Usage: http-batch-live.mts --guest-dir DIR --tokenizer-bin BIN [--model GGUF] [--kvm-bin BIN]',
    )
  }
  const modelPath = values.model
    ? resolve(values.model)
    : join(guestDir, 'model.gguf')
  const kvmBin = values['kvm-bin']
    ? resolve(values['kvm-bin'])
    : (process.env['AIAH_METAL_KVM_BIN'] ?? '')
  if (!kvmBin) {
    throw new Error(
      'aiah-kvm binary path is required via --kvm-bin or AIAH_METAL_KVM_BIN',
    )
  }
  const context = values.context
    ? parsePositiveInt(values.context, '--context')
    : DEFAULT_CONTEXT
  const maxTokens = values['max-tokens']
    ? parsePositiveInt(values['max-tokens'], '--max-tokens')
    : DEFAULT_MAX_TOKENS
  const summaryFile = values['summary-file']
    ? resolve(values['summary-file'])
    : process.env['GITHUB_STEP_SUMMARY'] || undefined
  return {
    guestDir,
    modelPath,
    tokenizerBin,
    kvmBin,
    context,
    maxTokens,
    summaryFile,
  }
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
    }, 5000)
    proc.once('close', () => {
      clearTimeout(timer)
      resolveStop()
    })
  })
}

interface TokenizerSidecarHandle {
  readonly controlSock: string
  readonly samplerIpcSock: string
  readonly startMs: number
  stop: () => Promise<void>
}

async function startTokenizerSidecar(
  config: HttpBatchCheckConfig,
  workDir: string,
  vocabCachePath: string,
): Promise<TokenizerSidecarHandle | null> {
  const controlSock = join(workDir, 'tokenizer-ctrl.sock')
  const samplerIpcSock = join(workDir, 'tokenizer-sampler.sock')
  const startedAt = performance.now()
  const proc = spawn(
    config.tokenizerBin,
    [
      '--model',
      config.modelPath,
      '--vocab-cache',
      vocabCachePath,
      '--control-sock',
      controlSock,
      '--sampler-ipc-sock',
      samplerIpcSock,
    ],
    {
      stdio: ['ignore', 'pipe', 'pipe'],
    },
  )
  const stdoutLines = createInterface({ input: proc.stdout! })
  const stderrTail: string[] = []
  const stderrLines = createInterface({ input: proc.stderr! })
  stderrLines.on('line', line => {
    stderrTail.push(line)
    if (stderrTail.length > 30) {
      stderrTail.shift()
    }
  })
  const ok = await new Promise<boolean>(resolveReady => {
    let settled = false
    const done = (val: boolean): void => {
      if (!settled) {
        settled = true
        clearTimeout(timer)
        resolveReady(val)
      }
    }
    const timer = setTimeout(() => done(false), 30_000)
    stdoutLines.on('line', line => {
      try {
        const parsed = JSON.parse(line) as Record<string, unknown>
        if (parsed['ready'] === true) {
          done(true)
        }
      } catch {}
    })
    proc.once('exit', () => done(false))
    proc.once('error', () => done(false))
  })
  if (!ok) {
    stdoutLines.close()
    stderrLines.close()
    await stopProcess(proc)
    return null
  }
  const startMs = performance.now() - startedAt
  return {
    controlSock,
    samplerIpcSock,
    startMs,
    stop: async () => {
      stdoutLines.close()
      stderrLines.close()
      await stopProcess(proc)
    },
  }
}

async function spawnServe(
  config: HttpBatchCheckConfig,
  opts: {
    readonly batchConcurrency: number
    readonly batchCoalesceMs?: number
    readonly snapshotSave?: string
    readonly snapshotCow?: string
    readonly vocabCache?: string
    readonly tokenizerSock?: string
  },
): Promise<SpawnedServeHandle> {
  const args = [
    SERVE_SCRIPT,
    '--guest-dir',
    config.guestDir,
    '--model',
    config.modelPath,
    '--tokenizer-bin',
    config.tokenizerBin,
    '--port',
    '0',
    '--context',
    String(config.context),
  ]
  if (opts.snapshotSave) {
    args.push('--snapshot-save', opts.snapshotSave)
  }
  if (opts.snapshotCow) {
    args.push('--snapshot-cow', opts.snapshotCow)
  }
  if (opts.vocabCache) {
    args.push('--vocab-cache', opts.vocabCache)
  }
  if (opts.tokenizerSock) {
    args.push('--tokenizer-sock', opts.tokenizerSock)
  }
  const env: NodeJS.ProcessEnv = {
    ...process.env,
    AIAH_REQUIRE_KVM: 'true',
    AIAH_METAL_KVM_BIN: config.kvmBin,
    AIAH_METAL_VCPUS: process.env['AIAH_METAL_VCPUS'] ?? '4',
    AIAH_METAL_BATCH_CONCURRENCY: String(opts.batchConcurrency),
    ...(opts.batchCoalesceMs !== undefined
      ? { AIAH_METAL_BATCH_COALESCE_MS: String(opts.batchCoalesceMs) }
      : {}),
  }
  // Ensure optional snapshot env vars from parent do not conflict with CLI flags.
  delete env['AIAH_METAL_SNAPSHOT_COW']
  delete env['AIAH_METAL_SNAPSHOT_SAVE']

  const startedAt = performance.now()
  const proc = spawn(process.execPath, args, {
    env,
    stdio: ['ignore', 'pipe', 'pipe'],
  })
  const generations: Array<Record<string, unknown>> = []
  const stderrTail: string[] = []
  const stdoutLines = createInterface({ input: proc.stdout! })
  const stderrLines = createInterface({ input: proc.stderr! })
  stderrLines.on('line', line => {
    stderrTail.push(line)
    if (stderrTail.length > 60) {
      stderrTail.shift()
    }
  })

  const readyUrl = await new Promise<string>((resolveReady, rejectReady) => {
    let settled = false
    const timer = setTimeout(() => {
      if (!settled) {
        settled = true
        rejectReady(
          new Error(
            `Timed out waiting for serve.mts metal-ready.\nstderr:\n${stderrTail.join('\n')}`,
          ),
        )
      }
    }, READY_TIMEOUT_MS)

    stdoutLines.on('line', line => {
      if (line.startsWith('metal-generation ')) {
        try {
          generations.push(
            JSON.parse(line.slice('metal-generation '.length)) as Record<
              string,
              unknown
            >,
          )
        } catch {}
        return
      }
      if (!settled && line.startsWith('metal-ready ')) {
        settled = true
        clearTimeout(timer)
        resolveReady(line.slice('metal-ready '.length).trim())
      }
    })
    proc.once('exit', (code, signal) => {
      if (!settled) {
        settled = true
        clearTimeout(timer)
        rejectReady(
          new Error(
            `serve.mts exited before metal-ready (code=${String(code)}, signal=${String(signal)}).\nstderr:\n${stderrTail.join('\n')}`,
          ),
        )
      }
    })
  })

  const readyMs = performance.now() - startedAt
  return {
    url: readyUrl,
    readyMs,
    proc,
    generations,
    stderrTail,
    stop: async () => {
      stdoutLines.close()
      stderrLines.close()
      await stopProcess(proc)
    },
  }
}

async function callChatCompletion(
  baseUrl: string,
  messages: ReadonlyArray<{ readonly role: string; readonly content: string }>,
  maxTokens: number,
): Promise<ChatCallResult> {
  const startedAt = performance.now()
  const res = await fetch(new URL('/v1/chat/completions', baseUrl), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: 'aiah-metal',
      messages,
      temperature: 0,
      max_tokens: maxTokens,
      stream: false,
    }),
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  })
  const rawBody = await res.text()
  const latencyMs = performance.now() - startedAt
  assert.equal(
    res.status,
    200,
    `/v1/chat/completions failed with HTTP ${String(res.status)}: ${rawBody}`,
  )
  const proofHeader = res.headers.get(
    PROOF_OF_INFERENCE_HEADER_NAME.toLowerCase(),
  )
  assert.ok(
    typeof proofHeader === 'string' && proofHeader.length > 0,
    `Missing ${PROOF_OF_INFERENCE_HEADER_NAME} header on /v1/chat/completions response`,
  )
  const parsedProof = parseProofHeader(proofHeader)
  assert.ok(
    parsedProof !== null,
    `Malformed ${PROOF_OF_INFERENCE_HEADER_NAME} header: ${proofHeader}`,
  )
  assert.equal(
    parsedProof.zeroUlp,
    true,
    `Expected ulp=0 in ${PROOF_OF_INFERENCE_HEADER_NAME}: ${proofHeader}`,
  )
  const payload = JSON.parse(rawBody) as {
    readonly choices?: ReadonlyArray<{
      readonly message?: { readonly content?: string }
      readonly finish_reason?: string | null
    }>
    readonly usage?: { readonly completion_tokens?: number }
  }
  const choice = payload.choices?.[0]
  assert.ok(choice !== undefined, `Missing choice in response: ${rawBody}`)
  return {
    content: choice.message?.content ?? '',
    finishReason: choice.finish_reason ?? null,
    proofHeader,
    receiptSha256: parsedProof.receiptSha256,
    isa: parsedProof.isa,
    latencyMs,
    completionTokens: payload.usage?.completion_tokens ?? 0,
  }
}

async function appendSummary(
  summaryFile: string | undefined,
  report: {
    readonly isa: string
    readonly serialWallMs: number
    readonly serialPerReqMs: readonly number[]
    readonly concurrentWallMs: number
    readonly concurrentPerReqMs: readonly number[]
    readonly speedup: number
    readonly snapshotBytes: number
    readonly snapshotDiskBytes?: number
    readonly cowReadyMs: number
    readonly batching: BatchTelemetryJson
    readonly diffTrieHits: number
    readonly diffTrieDrafted: number
    readonly phaseCyclesPresent: boolean
    readonly rooflineCount: number
    readonly proofMatches: number
  },
): Promise<void> {
  if (!summaryFile) {
    return
  }
  const snapMiB = (report.snapshotBytes / (1024 * 1024)).toFixed(1)
  const snapDiskLabel =
    typeof report.snapshotDiskBytes === 'number' &&
    report.snapshotDiskBytes < report.snapshotBytes
      ? `, ${(report.snapshotDiskBytes / (1024 * 1024)).toFixed(1)} MiB sparse on disk`
      : ''
  const serialPerReqLabel = report.serialPerReqMs
    .map(v => `${v.toFixed(1)}`)
    .join(' / ')
  const concurrentPerReqLabel = report.concurrentPerReqMs
    .map(v => `${v.toFixed(1)}`)
    .join(' / ')
  const waveDurationLabel = (report.batching.recentWaves ?? [])
    .map(w => `W${String(w.waveIndex)}=${w.durationMs.toFixed(1)}ms`)
    .join(', ')
  const lines = [
    '## Live 4-Way HTTP Concurrency, `X-Aiah-Proof`, `/metrics/roofline`, CoW Fork & PR-Diff `diff_trie`',
    '',
    `**ISA:** \`${report.isa}\` · **4/4 Greedy Parity:** \`PASS (0-ULP)\` · **\`X-Aiah-Proof\` Receipts:** \`${String(report.proofMatches)}/4 deterministic match\``,
    '',
    '| Check | Measured Result |',
    '|:---|---:|',
    `| 4x Serial HTTP total wall | ${report.serialWallMs.toFixed(1)} ms (per-req: \`${serialPerReqLabel}\` ms) |`,
    `| 4-Way Concurrent HTTP total wall | **${report.concurrentWallMs.toFixed(1)} ms** (**${report.speedup.toFixed(2)}×**; per-req: \`${concurrentPerReqLabel}\` ms) |`,
    `| Observed HTTP batch waves / max / avg | ${String(report.batching.totalWaves)} waves · max ${String(report.batching.maxBatchSizeObserved)} · avg ${report.batching.avgBatchSize.toFixed(2)}${waveDurationLabel ? ` (${waveDurationLabel})` : ''} |`,
    `| Est. weight-read bandwidth savings | **${report.batching.estimatedWeightReadSavingsPct.toFixed(1)}%** |`,
    `| Production CoW snapshot HTTP restart | **${report.cowReadyMs.toFixed(1)} ms** ready (${snapMiB} MiB \`AIAH_SNAP_V2\`${snapDiskLabel}) |`,
    `| Live PR-diff \`diff_trie\` hits / drafted | **${String(report.diffTrieHits)} hits / ${String(report.diffTrieDrafted)} drafted** |`,
    `| \`/metrics/roofline\` records & \`phase_cycles\` | ${String(report.rooflineCount)} records · \`phase_cycles=${String(report.phaseCyclesPresent)}\` |`,
    '',
  ]
  await appendFile(summaryFile, lines.join('\n') + '\n', 'utf8')
}

function assertLivePrerequisites(config: HttpBatchCheckConfig): void {
  assert.equal(
    process.platform,
    'linux',
    'http-batch-live.mts requires Linux KVM',
  )
  accessSync('/dev/kvm', constants.R_OK | constants.W_OK)
  accessSync(config.kvmBin, constants.X_OK)
  accessSync(config.tokenizerBin, constants.X_OK)
  accessSync(join(config.guestDir, 'aiah-metal.elf'), constants.R_OK)
  accessSync(config.modelPath, constants.R_OK)
}

function summarizeDiffTrieGenerations(
  diffGenerations: ReadonlyArray<Record<string, unknown>>,
): {
  readonly diffTrieHits: number
  readonly diffTrieDrafted: number
  readonly phaseCyclesPresent: boolean
} {
  let diffTrieHits = 0
  let diffTrieDrafted = 0
  let phaseCyclesPresent = false
  for (const rec of diffGenerations) {
    if (typeof rec['diff_trie_hits'] === 'number') {
      diffTrieHits += rec['diff_trie_hits']
    }
    if (typeof rec['diff_trie_drafted'] === 'number') {
      diffTrieDrafted += rec['diff_trie_drafted']
    }
    if (rec['phase_cycles'] && typeof rec['phase_cycles'] === 'object') {
      phaseCyclesPresent = true
    }
  }
  return { diffTrieHits, diffTrieDrafted, phaseCyclesPresent }
}

async function verifyRooflineEndpoints(
  baseUrl: string,
  expectedMinCount: number,
): Promise<RooflineJsonResponse> {
  const rooflineJsonRes = await fetch(
    new URL('/metrics/roofline?format=json', baseUrl),
    { signal: AbortSignal.timeout(10_000) },
  )
  assert.equal(
    rooflineJsonRes.status,
    200,
    'GET /metrics/roofline?format=json failed',
  )
  const rooflineJson = (await rooflineJsonRes.json()) as RooflineJsonResponse
  assert.equal(rooflineJson.status, 'ok')
  assert.ok(
    rooflineJson.count >= expectedMinCount,
    `Expected >= ${String(expectedMinCount)} roofline records, got ${String(rooflineJson.count)}`,
  )
  assert.ok(
    rooflineJson.batching && rooflineJson.batching.maxBatchSizeObserved >= 2,
    'Expected batching telemetry on /metrics/roofline?format=json',
  )
  for (const rec of rooflineJson.records) {
    assert.equal(
      typeof rec['proofReceiptSha256'],
      'string',
      `Missing proofReceiptSha256 on roofline record: ${JSON.stringify(rec)}`,
    )
  }

  const rooflineMdRes = await fetch(new URL('/metrics/roofline', baseUrl), {
    signal: AbortSignal.timeout(10_000),
  })
  assert.equal(rooflineMdRes.status, 200, 'GET /metrics/roofline failed')
  const rooflineMarkdown = await rooflineMdRes.text()
  assert.ok(
    rooflineMarkdown.includes('## Aiah Metal Roofline X-Ray'),
    'Missing Roofline X-Ray heading in GET /metrics/roofline Markdown',
  )
  assert.ok(
    rooflineMarkdown.includes('**Proof-of-Inference:** `0-ULP`'),
    'Missing 0-ULP Proof-of-Inference badge in GET /metrics/roofline Markdown',
  )
  assert.ok(
    rooflineMarkdown.includes('| **Total** |'),
    'Missing Total row in GET /metrics/roofline Markdown',
  )
  return rooflineJson
}

function round1(v: number): number {
  return Math.round(v * 10) / 10
}

function optionalRound1(v: unknown): number | null {
  return typeof v === 'number' ? round1(v) : null
}

function optionalNumber(v: unknown): number | null {
  return typeof v === 'number' ? v : null
}

function optionalObject(v: unknown): unknown {
  return v && typeof v === 'object' ? v : null
}

function buildTimingTelemetry(
  serialResults: readonly ChatCallResult[],
  concurrentResults: readonly ChatCallResult[],
  serialGenerations: ReadonlyArray<Record<string, unknown>>,
  rooflineRecords: ReadonlyArray<Record<string, unknown>>,
  batching: BatchTelemetryJson,
) {
  const serialPerReqMs = serialResults.map(r => round1(r.latencyMs))
  const concurrentPerReqMs = concurrentResults.map(r => round1(r.latencyMs))
  const serialAvgMs =
    serialPerReqMs.length > 0
      ? round1(
          serialPerReqMs.reduce((acc, v) => acc + v, 0) / serialPerReqMs.length,
        )
      : 0
  const concurrentMinMs =
    concurrentPerReqMs.length > 0 ? Math.min(...concurrentPerReqMs) : 0
  const concurrentMaxMs =
    concurrentPerReqMs.length > 0 ? Math.max(...concurrentPerReqMs) : 0
  const serialGenTimings = serialGenerations
    .slice(0, CONCURRENT_USER_PROMPTS.length)
    .map(rec => ({
      totalMs: optionalRound1(rec['total_ms']),
      firstTokenMs: optionalRound1(rec['first_token_ms']),
      outputTokens: optionalNumber(rec['output_tokens']),
      reusedPrefixTokens: optionalNumber(rec['reused_prefix_tokens']),
      prefillSuffixTokens: optionalNumber(rec['prefill_suffix_tokens']),
      decodeTokS: optionalRound1(rec['decode_tok_s']),
      estDramGbS: optionalRound1(rec['est_dram_gb_s']),
      draftHitPct: optionalRound1(rec['draft_hit_pct']),
      phaseCycles: optionalObject(rec['phase_cycles']),
    }))
  const concurrentWaveTimings = (batching.recentWaves ?? []).map(w => ({
    waveIndex: w.waveIndex,
    batchSize: w.batchSize,
    admittedCount: w.admittedCount,
    completedCount: w.completedCount,
    durationMs: round1(w.durationMs),
  }))
  const concurrentRooflineTimings = rooflineRecords.map(rec => ({
    inputTokens: optionalNumber(rec['inputTokens']),
    reusedPrefixTokens: optionalNumber(rec['reusedPrefixTokens']),
    outputTokens: optionalNumber(rec['outputTokens']),
    totalMs: optionalRound1(rec['totalMs']),
    decodeTokS: optionalRound1(rec['decodeTokS']),
    phaseCycles: optionalObject(rec['phaseCycles']),
  }))
  return {
    serialAvgMs,
    serialPerReqMs,
    serialGenTimings,
    concurrentMinMs,
    concurrentMaxMs,
    concurrentPerReqMs,
    concurrentWaveTimings,
    concurrentRooflineTimings,
  }
}

async function main(): Promise<void> {
  const config = parseCliArgs(process.argv.slice(2))
  assertLivePrerequisites(config)

  const workDir = await mkdtemp(
    join(process.env['RUNNER_TEMP'] || tmpdir(), 'aiah-http-batch-'),
  )
  const snapshotPath = join(workDir, 'warm-v2.snap')
  const vocabCachePath = join(workDir, 'vocab.cache')
  let sidecar: TokenizerSidecarHandle | null = null
  try {
    // Keep one warm persistent tokenizer sidecar across both Phase 1 and Phase 2
    // so CoW-forked serve.mts skips vocab/template loading (~150-180 ms).
    sidecar = await startTokenizerSidecar(config, workDir, vocabCachePath)
    const tokenizerSock = sidecar?.controlSock

    // -------------------------------------------------------------------------
    // Phase 1: Serial baseline + --snapshot-save + live PR-diff diff_trie
    // -------------------------------------------------------------------------
    const serialServe = await spawnServe(config, {
      batchConcurrency: 1,
      snapshotSave: snapshotPath,
      vocabCache: vocabCachePath,
      ...(tokenizerSock ? { tokenizerSock } : {}),
    })
    const serialResults: ChatCallResult[] = []
    let serialWallMs = 0
    let diffTrieResult: ChatCallResult
    let diffTrieHits = 0
    let diffTrieDrafted = 0
    let phaseCyclesPresent = false
    try {
      const serialStarted = performance.now()
      for (const userPrompt of CONCURRENT_USER_PROMPTS) {
        const res = await callChatCompletion(
          serialServe.url,
          [
            { role: 'system', content: SHARED_SYSTEM_PROMPT },
            { role: 'user', content: userPrompt },
          ],
          config.maxTokens,
        )
        serialResults.push(res)
      }
      serialWallMs = performance.now() - serialStarted

      const genBeforeDiff = serialServe.generations.length
      diffTrieResult = await callChatCompletion(
        serialServe.url,
        [{ role: 'user', content: DIFF_TRIE_PROMPT }],
        DIFF_TRIE_MAX_TOKENS,
      )
      // Give stdout readline a brief tick to flush the metal-generation line.
      await new Promise(resolveTick => setTimeout(resolveTick, 50))
      const diffGenerations = serialServe.generations.slice(genBeforeDiff)
      const diffStats = summarizeDiffTrieGenerations(diffGenerations)
      diffTrieHits = diffStats.diffTrieHits
      diffTrieDrafted = diffStats.diffTrieDrafted
      phaseCyclesPresent = diffStats.phaseCyclesPresent
      assert.ok(
        diffTrieResult.content.includes('backoff-policy.mts') ||
          diffTrieResult.content.includes('computeExponentialBackoffDelayMs'),
        `PR-diff prompt did not quote diff symbols: ${diffTrieResult.content} (records=${JSON.stringify(diffGenerations)})`,
      )
      assert.ok(
        diffTrieHits > 0 && diffTrieDrafted > 0,
        `Expected live PR-diff diff_trie hits > 0, got hits=${String(diffTrieHits)} drafted=${String(diffTrieDrafted)} (output=${JSON.stringify(diffTrieResult.content)}, records=${JSON.stringify(diffGenerations)})`,
      )
      assert.ok(
        phaseCyclesPresent,
        `Expected live phase_cycles telemetry on warm guest, got records=${JSON.stringify(diffGenerations)}`,
      )
    } finally {
      await serialServe.stop()
    }

    const snapStat = await stat(snapshotPath)
    assert.ok(
      snapStat.size > 0,
      `Expected non-empty AIAH_SNAP_V2 snapshot at ${snapshotPath}`,
    )

    // -------------------------------------------------------------------------
    // Phase 2: CoW snapshot warm HTTP restart + 4-way concurrent HTTP wave
    // -------------------------------------------------------------------------
    const batchServe = await spawnServe(config, {
      batchConcurrency: 4,
      batchCoalesceMs: 50,
      snapshotCow: snapshotPath,
      vocabCache: vocabCachePath,
      ...(tokenizerSock ? { tokenizerSock } : {}),
    })
    let concurrentResults: ChatCallResult[] = []
    let concurrentWallMs = 0
    let batching: BatchTelemetryJson
    let rooflineJson: RooflineJsonResponse
    try {
      const concurrentStarted = performance.now()
      concurrentResults = await Promise.all(
        CONCURRENT_USER_PROMPTS.map(userPrompt =>
          callChatCompletion(
            batchServe.url,
            [
              { role: 'system', content: SHARED_SYSTEM_PROMPT },
              { role: 'user', content: userPrompt },
            ],
            config.maxTokens,
          ),
        ),
      )
      concurrentWallMs = performance.now() - concurrentStarted

      for (let i = 0; i < CONCURRENT_USER_PROMPTS.length; i++) {
        assert.equal(
          concurrentResults[i]!.content,
          serialResults[i]!.content,
          `4-way concurrent HTTP response[${String(i)}] diverged from serial baseline: got ${JSON.stringify(concurrentResults[i]!.content)} vs ${JSON.stringify(serialResults[i]!.content)}`,
        )
        assert.equal(
          concurrentResults[i]!.receiptSha256,
          serialResults[i]!.receiptSha256,
          `X-Aiah-Proof receiptSha256[${String(i)}] diverged between serial (${serialResults[i]!.proofHeader}) and 4-way concurrent HTTP (${concurrentResults[i]!.proofHeader})`,
        )
      }

      const metricsRes = await fetch(new URL('/metrics', batchServe.url), {
        signal: AbortSignal.timeout(10_000),
      })
      assert.equal(metricsRes.status, 200, 'GET /metrics failed')
      const metricsPayload = (await metricsRes.json()) as {
        readonly status: string
        readonly max_concurrent_requests: number
        readonly batching: BatchTelemetryJson | null
      }
      assert.equal(metricsPayload.status, 'ok')
      assert.equal(metricsPayload.max_concurrent_requests, 4)
      assert.ok(
        metricsPayload.batching !== null,
        'Missing batching telemetry on /metrics',
      )
      batching = metricsPayload.batching
      assert.ok(
        batching.totalWaves > 0,
        `Expected totalWaves > 0, got ${String(batching.totalWaves)}`,
      )
      assert.ok(
        batching.maxBatchSizeObserved >= 2,
        `Expected maxBatchSizeObserved >= 2, got ${String(batching.maxBatchSizeObserved)}`,
      )
      assert.ok(
        batching.avgBatchSize > 1,
        `Expected avgBatchSize > 1, got ${String(batching.avgBatchSize)}`,
      )
      assert.ok(
        batching.estimatedWeightReadSavingsPct > 0,
        `Expected estimatedWeightReadSavingsPct > 0, got ${String(batching.estimatedWeightReadSavingsPct)}`,
      )

      rooflineJson = await verifyRooflineEndpoints(
        batchServe.url,
        CONCURRENT_USER_PROMPTS.length,
      )
    } finally {
      await batchServe.stop()
    }

    const timingTelemetry = buildTimingTelemetry(
      serialResults,
      concurrentResults,
      serialServe.generations,
      rooflineJson.records,
      batching,
    )
    const isa = concurrentResults[0]?.isa ?? serialResults[0]?.isa ?? 'unknown'
    const speedup = serialWallMs / Math.max(1, concurrentWallMs)
    const report = {
      isa,
      serveEntry: basename(SERVE_SCRIPT),
      tokenizerSidecar: sidecar !== null,
      sidecarStartMs: sidecar !== null ? round1(sidecar.startMs) : null,
      serialReadyMs: round1(serialServe.readyMs),
      serialWallMs: round1(serialWallMs),
      serialAvgMs: timingTelemetry.serialAvgMs,
      serialPerReqMs: timingTelemetry.serialPerReqMs,
      serialCompletionTokens: serialResults.map(r => r.completionTokens),
      serialGenTimings: timingTelemetry.serialGenTimings,
      concurrentWallMs: round1(concurrentWallMs),
      concurrentMinMs: timingTelemetry.concurrentMinMs,
      concurrentMaxMs: timingTelemetry.concurrentMaxMs,
      concurrentPerReqMs: timingTelemetry.concurrentPerReqMs,
      concurrentCompletionTokens: concurrentResults.map(
        r => r.completionTokens,
      ),
      concurrentWaveTimings: timingTelemetry.concurrentWaveTimings,
      concurrentRooflineTimings: timingTelemetry.concurrentRooflineTimings,
      speedup: Math.round(speedup * 100) / 100,
      snapshotBytes: snapStat.size,
      snapshotDiskBytes: snapStat.blocks * 512,
      cowReadyMs: round1(batchServe.readyMs),
      batching,
      diffTrieHits,
      diffTrieDrafted,
      phaseCyclesPresent,
      rooflineCount: rooflineJson.count,
      proofMatches: concurrentResults.length,
      serialOutputs: serialResults.map(r => r.content.trim()),
      concurrentOutputs: concurrentResults.map(r => r.content.trim()),
    }
    console.log(JSON.stringify({ httpBatchLiveVerification: report }))
    await appendSummary(config.summaryFile, report)
  } finally {
    if (sidecar !== null) {
      await sidecar.stop().catch(() => {})
    }
    await rm(workDir, { recursive: true, force: true }).catch(() => {})
  }
}

if (isMainModule(import.meta.url)) {
  await runMain(() => main(), SCRIPT_META)
}
