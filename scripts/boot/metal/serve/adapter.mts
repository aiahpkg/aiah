import { spawn } from 'node:child_process'
import type {
  ChildProcess,
  SpawnOptions,
  StdioOptions,
} from 'node:child_process'
import { createHash, randomBytes, randomUUID } from 'node:crypto'
import {
  accessSync,
  closeSync,
  constants as fsConstants,
  existsSync,
  fchmodSync,
  fstatSync,
  ftruncateSync,
  openSync,
  readdirSync,
  readFileSync,
  statSync,
  unlinkSync,
} from 'node:fs'
import { availableParallelism } from 'node:os'
import { basename, dirname, join, resolve } from 'node:path'
import { performance } from 'node:perf_hooks'
import type { Writable } from 'node:stream'
import { fileURLToPath } from 'node:url'

import {
  decodeMultiReqAutoCommitExt,
  decodeMultiReqPacket,
  encodeMultiReqAutoCommitExt,
  encodeMultiReqPacket,
  encodeMultiReqPrefillExt,
  MULTIREQ_ARGMAX_EXT_OFFSET,
  MULTIREQ_AUTOCOMMIT_EXT_BYTES,
  MULTIREQ_AUTOCOMMIT_EXT_OFFSET,
  MULTIREQ_DRAFT_FLAG_MTP,
  MULTIREQ_MAX_DIRECT_PER_REQ,
  MULTIREQ_MAX_DIRECT_TOKENS,
  MULTIREQ_MAX_PREFILL_TOKENS,
  MULTIREQ_MAX_STOP_TOKENS,
  MULTIREQ_MAX_TOKENS,
  MULTIREQ_OP_COMMIT_SPEC,
  MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP,
  MULTIREQ_OP_DRAFT_MTP_BATCH,
  MULTIREQ_OP_PREFILL_SHARED,
  MULTIREQ_OP_RESET_SLOT,
  MULTIREQ_OP_RESTORE_SHARED_SLOT0,
  MULTIREQ_OP_RUN_LOCKSTEP_SPEC,
  MULTIREQ_OP_SNAPSHOT_DN_SLOT,
  MULTIREQ_PERSISTENT_SENTINEL,
  MULTIREQ_PREFILL_EXT_OFFSET,
  MULTIREQ_REASONING_INACTIVE,
  MULTIREQ_STATUS_DONE,
  MULTIREQ_STATUS_PENDING,
  MULTIREQ_TOK_FLAG_DIRECT_COMMIT,
  MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
  MULTIREQ_TOK_FLAG_SKIP_LM,
  SAMPLER_MULTIREQ_OFFSET,
  SAMPLER_MULTIREQ_PACKET_BYTES,
} from '../guest.mts'
import type {
  MultiReqAutoCommitConfig,
  MultiReqWaveInput,
  MultiReqWaveOutput,
} from '../guest.mts'
import {
  ContinuousBatchScheduler,
  DEFAULT_COALESCE_WINDOW_MS,
  DEFAULT_MAX_QUEUE_SIZE,
  MAX_CONCURRENT_REQUESTS,
  ServerBusyError,
} from './batch-scheduler.mts'
import type {
  BatchSlotHandle,
  BatchStepResult,
  BatchWaveStats,
  ContinuousBatchExecutor,
  ContinuousBatchOptions,
  ContinuousBatchRunResult,
  ContinuousBatchSubmitOptions,
  ContinuousBatchTelemetry,
} from './batch-scheduler.mts'
import {
  applyQwen35MtpQuantProfile,
  applyQwen35QuantProfile,
  CACHE_ALIAS_BYTES,
  checkpointMarkerOffset,
  DEFAULT_CONTEXT,
  formatDraftSlicesCmd,
  LOW_RAM_BELOW_4G,
  MAX_SPEC_DRAFT_LEAD,
  MODEL_BASE_BYTES,
  PAGE_BYTES,
  PERSISTENT_REQ_BYTES,
  preadExactSync,
  pwriteAllSync,
  resolveModelFamilyProfile,
  SAMPLER_BYTES,
  SAMPLER_HINT_CLEAR_SENTINEL,
  SAMPLER_HINT_COUNT_BYTES,
  SAMPLER_HINT_MAX_TOKENS,
  SAMPLER_HINT_TOKENS_BYTES,
  SAMPLER_STREAM_PROGRESS_OFFSET,
  SAMPLER_SYNC_BYTES,
  samplerTempDir,
  stableStringify,
  STREAM_PROGRESS_BYTES,
  STREAM_PROGRESS_MAGIC,
  TOKEN_BASE_BYTES,
  tokenLcp,
  tryResolveModelFamilyProfile,
} from './constants.mts'
import type { ModelFamilyProfile } from './constants.mts'
import {
  DIFF_TRIE_MAX_BYTES,
  SessionDiffTrieMemory,
  extractDiffTrieCandidates,
  lookupDiffTrie,
  packDiffTrieBuffer,
} from './diff-trie.mts'
import {
  computePrefixCacheEnabled,
  formatSyncFileInCmd,
  formatSyncFileOutCmd,
  formatSyncInBatchCmd,
  formatSyncOutBatchCmd,
  getModelIdentity,
  modelSizeFromIdentity,
  PrefixCacheManager,
} from './prefix-cache.mts'
import type { WarmGuestSyncBridge } from './prefix-cache.mts'
import {
  computeInferenceReceipt,
  formatProofHeader,
} from './proof-of-inference.mts'
import type { InferenceReceipt } from './proof-of-inference.mts'
import { renderRooflineStepSummary } from './roofline-report.mts'
import type {
  PhaseCyclesSummary,
  RooflineCallRecord,
  RooflineSummaryOptions,
  TokenProvenanceSummary,
} from './roofline-report.mts'
import {
  buildDraftHintFragments,
  buildTemplatePayload,
  isRecord,
  normalizeToolChoice,
  normalizeTools,
  parseAndValidateJsonOutput,
  parseToolCallOutput,
  resolveCompletionBudget,
  stripThinking,
  validateCompletionBody,
} from './schema.mts'
import type {
  NormalizedTool,
  ResponseFormat,
  ValidatedCompletionBody,
} from './schema.mts'
import {
  AdapterError,
  AsyncLock,
  GuestRunMachine,
  GuestRunState,
  PrefixCacheState,
  StateTransitionError,
} from './state.mts'
import {
  LineReader,
  TokenizerProcess,
  TokenizerSocketClient,
} from './tokenizer.mts'
import type { TokenizerClient, TokenizerFn } from './tokenizer.mts'

const DEFAULT_LOCK_TIMEOUT_MS = 2000
const DEFAULT_STAGE_WAIT_TIMEOUT_MS = 120_000
const DEFAULT_PREFIX_WAIT_MAX_MS = 1800
const MIN_ADAPTIVE_PREFIX_WAIT_MS = 400
const MIN_PREFIX_SLOT_WAIT_TOKENS = 64
const ESTIMATED_COLD_PREFILL_MS_PER_TOKEN = 2.5
const TEMPLATE_CACHE_MAX_ENTRIES = 4
const DEFAULT_DEADLINE_MS = 300_000
const STAGE_POLL_INTERVAL_MS = 2
const WARM_CLOSE_GRACE_MS = 1500
const WARM_BOOT_CLOSE_WAIT_MS = 2000
const COLD_CLOSE_GRACE_MS = 1000
const DECIMAL_RE = /^\d+$/
const SIGNED_DECIMAL_RE = /^-?\d+$/
const SHA256_HEX_RE = /^[0-9a-f]{64}$/i
const PROOF_ISA_RE = /^[a-z0-9._-]+$/i
const FALLBACK_SHA256 = '0'.repeat(64)
const MAX_HASHABLE_ELF_BYTES = 32 * 1024 * 1024
const SAMPLER_PHASE_CYCLES_OFFSET = 128
const SAMPLER_PHASE_CYCLES_BYTES = 64
const SAMPLER_DIFF_TRIE_OFFSET = 131_072
const SAMPLER_DIFF_TRIE_MAX_BYTES = DIFF_TRIE_MAX_BYTES
const DIFF_TRIE_HEADER_BYTES = 16
const DIFF_TRIE_CACHE_MAX_ENTRIES = 16
const DIFF_TRIE_MAX_CANDIDATES = 96
const DIFF_TRIE_INDIVIDUAL_CAP = 32
const DIFF_TRIE_MIN_PROMPT_CHARS = 32
const ROOFLINE_RING_CAPACITY = 64

const DIAGNOSTIC_LINES: ReadonlySet<string> = new Set([
  'Invalid model or boot input',
  'guest invalid sampler token id',
  'guest sampler returned forbidden end token',
])

const ADAPTER_SELF_DIR = dirname(fileURLToPath(import.meta.url))
const DEFAULT_GUEST_LAUNCHER = existsSync(
  resolve(ADAPTER_SELF_DIR, '..', 'guest.mts'),
)
  ? resolve(ADAPTER_SELF_DIR, '..', 'guest.mts')
  : resolve(ADAPTER_SELF_DIR, '..', 'scripts', 'boot', 'metal', 'guest.mts')

export type OnTextCallback = (delta: string) => void

export type OnToolCallback = (
  index: number,
  callId: string,
  nameDelta: string,
  argumentsDelta: string,
  initial: boolean,
) => void

export interface CompletionCallbacks {
  onText?: OnTextCallback | undefined
  onTool?: OnToolCallback | undefined
  signal?: AbortSignal | undefined
}

export interface ToolCallResult {
  readonly id: string
  readonly name: string
  readonly arguments: Record<string, unknown>
}

export type FinishReason = 'stop' | 'length' | 'tool_calls'

export type CompletionParsed =
  | Record<string, unknown>
  | { readonly __tool_calls: ToolCallResult[] }
  | null

export interface CompletionResult {
  readonly text: string
  readonly promptTokens: number
  readonly completionTokens: number
  readonly parsed: CompletionParsed
  readonly finishReason: FinishReason
  readonly toolCalls: ToolCallResult[]
  readonly cachedTokens: number
  readonly proof?: InferenceReceipt | undefined
}

export interface GenerateOptions {
  onToken?:
    | ((tokens: readonly number[]) => Promise<boolean> | boolean)
    | undefined
  batchTokenDrain?: boolean | undefined
  sampler?: Record<string, unknown> | null | undefined
  signal?: AbortSignal | undefined
  reuseCheckpoint?: number | undefined
  saveCheckpoint?: number | undefined
  reuseSlot?: number | undefined
  saveRamSlot?: number | undefined
  saveCheckpoint2?: number | undefined
  saveRamSlot2?: number | undefined
  prefixWaitMs?: number | undefined
}

export type SpawnLike = (
  command: string,
  args: readonly string[],
  options: SpawnOptions,
) => ChildProcess

export {
  ContinuousBatchScheduler,
  DEFAULT_COALESCE_WINDOW_MS,
  DEFAULT_MAX_QUEUE_SIZE,
  MAX_CONCURRENT_REQUESTS,
  ServerBusyError,
}
export type {
  BatchSlotHandle,
  BatchStepResult,
  BatchWaveStats,
  ContinuousBatchExecutor,
  ContinuousBatchOptions,
  ContinuousBatchRunResult,
  ContinuousBatchSubmitOptions,
  ContinuousBatchTelemetry,
  MultiReqWaveInput,
  MultiReqWaveOutput,
}

export interface BatchCompletionRequest {
  readonly validated: ValidatedCompletionBody
  readonly tokens: readonly number[]
  readonly promptText?: string | undefined
  readonly count: number
  readonly promptOpensThink: boolean
  readonly reuseCheckpoint: number
  readonly saveCheckpoint: number
  readonly diffTrie?: Uint8Array | null | undefined
  readonly signal?: AbortSignal | undefined
}

export interface MetalAdapterOptions {
  guestDir: string
  model?: string | null | undefined
  draftModel?: string | null | undefined
  tokenizerBin?: string | null | undefined
  tokenizerSock?: string | null | undefined
  vocabCachePath?: string | null | undefined
  context?: number | undefined
  modelFamily?: string | null | undefined
  modelProfile?: ModelFamilyProfile | undefined
  quantProfile?: string | null | undefined
  mtpQuant?: string | null | undefined
  waitForStageFile?: string | null | undefined
  streamProgressFile?: string | null | undefined
  prefixReadyFile?: string | null | undefined
  prefixSlotsReadyFile?: string | null | undefined
  prefixWaitMaxMs?: number | undefined
  stageWaitTimeoutMs?: number | undefined
  prefixCacheDir?: string | null | undefined
  prefixSlotsCacheDir?: string | null | undefined
  lockTimeoutMs?: number | undefined
  asyncPersist?: boolean | undefined
  startWarmGuest?: boolean | undefined
  deferWarmGuest?: boolean | undefined
  guestLauncherPath?: string | undefined
  devKvmPath?: string | null | undefined
  deadlineMs?: number | undefined
  tokenizer?: TokenizerClient | TokenizerFn | null | undefined
  tokenizerFactory?:
    | ((executable: string, model: string) => Promise<TokenizerClient>)
    | undefined
  spawnImpl?: SpawnLike | undefined
  env?: NodeJS.ProcessEnv | undefined
  stdoutWrite?: ((s: string) => void) | undefined
  stderrWrite?: ((s: string) => void) | undefined
  nodeBin?: string | undefined
  kvmBin?: string | null | undefined
  maxConcurrentRequests?: number | undefined
  maxBatchSize?: number | undefined
  maxBatchQueueSize?: number | undefined
  batchCoalesceWindowMs?: number | undefined
  batchExecutor?:
    | ContinuousBatchExecutor<BatchCompletionRequest, number>
    | undefined
  onBatchWave?: ((stats: BatchWaveStats) => void) | undefined
  elfSha256?: string | undefined
  modelSha256?: string | undefined
  mtpSha256?: string | undefined
  snapshotCowPath?: string | undefined
  snapshotSavePath?: string | undefined
  repackTile4?: boolean | undefined
  repackQ4_0?: boolean | undefined
  repackInPlace?: boolean | undefined
  repackCachePath?: string | undefined
}

export interface MetalAdapterInitOptions {
  readonly deferWarmGuest?: boolean | undefined
}

interface PersistentRequestFields {
  readonly count: number
  readonly samplerEnabled: boolean
  readonly reuseCheckpoint: number
  readonly guestSaveCheckpoint: number
  readonly reuseSlot: number
  readonly saveRamSlot: number
  readonly saveCheckpoint2: number
  readonly saveRamSlot2: number
  readonly reasoningBudget: number
  readonly endThinkToken: number
  readonly writeLogits: number
  readonly skipSlot0: boolean
}

interface GenerateRunContext {
  readonly tokens: readonly number[]
  readonly count: number
  readonly sampler: Record<string, unknown> | null
  readonly onToken:
    | ((tokens: readonly number[]) => Promise<boolean> | boolean)
    | undefined
  readonly batchTokenDrain: boolean
  readonly reuseCheckpoint: number
  readonly saveCheckpoint: number
  readonly guestSaveCheckpoint: number
  readonly reuseSlot: number
  readonly saveRamSlot: number
  readonly saveCheckpoint2: number
  readonly saveRamSlot2: number
  readonly skipSlot0Save: boolean
  readonly skipSlot0: boolean
  readonly useWarm: boolean
  readonly startedAt: number
  readonly run: GuestRunMachine
  readonly runAbort: AbortController
  proc: ChildProcess | null
  reader: LineReader | null
  samplerPath: string | null
  generated: number[]
  firstTokenMs: number | null
  firstSampleMs: number | null
  warmWaitMs: number | null
  prefixWaitMs: number
  initSamplerMs: number | null
  sampleTotalMs: number
  sampleEvents: number
  specEvents: number
  specAcceptedDrafts: number
  draftEvents: number
  draftAccepted: number
  draftDrafted: number
  vcpus: number | null
  isa: string | null
  profile: Record<string, number> | null
  cacheRestored: boolean
  lastSaved: number
  warmCompleted: boolean
  errorCode: string
}

interface PendingDraftHints {
  readonly activeHints: readonly number[][]
  readonly hintTokens: readonly number[]
  readonly hintKey: string | null
  readonly clearHints: boolean
}

interface StreamedToolState {
  readonly id: string
  name: string
  arguments: string
  emittedName: string
  emittedArguments: string
}

interface TemplateCacheEntry {
  readonly tokens: number[]
  readonly promptText: string
  readonly opensThink: boolean
  readonly hasGrammarOrTools: boolean
  readonly grammarPrewarmed: boolean
}

interface CompletionRequestContext {
  readonly validated: ValidatedCompletionBody
  readonly tokens: number[]
  readonly promptText: string
  readonly count: number
  readonly promptOpensThink: boolean
  readonly reuseCheckpoint: number
  readonly saveCheckpoint: number
  readonly prefixWaitMs: number
  readonly startedAt: number
  readonly rooflineSeqBefore: number
  readonly isBatched?: boolean | undefined
  readonly onText: OnTextCallback | undefined
  readonly onTool: OnToolCallback | undefined
  readonly signal: AbortSignal | undefined
}

function isRegularFile(filePath: string): boolean {
  try {
    return statSync(filePath).isFile()
  } catch {
    return false
  }
}

function isExecutableFile(filePath: string): boolean {
  try {
    accessSync(filePath, fsConstants.X_OK)
    return true
  } catch {
    return false
  }
}

function isChildExited(child: ChildProcess): boolean {
  return child.exitCode !== null || child.signalCode !== null
}

function exitStatusCode(child: ChildProcess): number {
  if (child.exitCode !== null) {
    return child.exitCode
  }
  return child.signalCode !== null ? 1 : 0
}

function killChildGroup(
  child: ChildProcess | null,
  signal: NodeJS.Signals,
): void {
  if (child === null || isChildExited(child)) {
    return
  }
  const pid = child.pid
  if (typeof pid === 'number' && pid > 0) {
    try {
      process.kill(-pid, signal)
      return
    } catch (error: unknown) {
      const code = (error as NodeJS.ErrnoException | null)?.code
      if (code === 'ESRCH') {
        return
      }
    }
  }
  try {
    child.kill(signal)
  } catch {}
}

function waitForChildExit(
  child: ChildProcess,
  timeoutMs?: number,
): Promise<{ readonly exited: boolean; readonly status: number }> {
  if (isChildExited(child)) {
    return Promise.resolve({ exited: true, status: exitStatusCode(child) })
  }
  return new Promise(resolveExit => {
    let settled = false
    let timer: ReturnType<typeof setTimeout> | null = null
    const cleanup = (): void => {
      child.off('exit', onExit)
      child.off('error', onError)
      if (timer !== null) {
        clearTimeout(timer)
        timer = null
      }
    }
    const onExit = (
      code: number | null,
      signal: NodeJS.Signals | null,
    ): void => {
      if (settled) {
        return
      }
      settled = true
      cleanup()
      resolveExit({ exited: true, status: code ?? (signal !== null ? 1 : 0) })
    }
    const onError = (): void => {
      if (settled) {
        return
      }
      settled = true
      cleanup()
      resolveExit({ exited: true, status: 1 })
    }
    if (timeoutMs !== undefined) {
      timer = setTimeout(() => {
        if (settled) {
          return
        }
        settled = true
        cleanup()
        resolveExit({ exited: false, status: 1 })
      }, timeoutMs)
    }
    child.once('exit', onExit)
    child.once('error', onError)
  })
}

function writeStdinAsync(stdin: Writable, data: string): Promise<void> {
  return new Promise<void>((resolveWrite, rejectWrite) => {
    if (stdin.destroyed || stdin.writableEnded) {
      rejectWrite(new Error('Child stdin is closed'))
      return
    }
    let settled = false
    const cleanup = (): void => {
      stdin.off('error', onError)
      stdin.off('close', onClose)
    }
    const fail = (error: Error): void => {
      if (settled) {
        return
      }
      settled = true
      cleanup()
      rejectWrite(error)
    }
    const onError = (error: Error): void => {
      fail(error)
    }
    const onClose = (): void => {
      fail(new Error('Child stdin closed during write'))
    }
    stdin.once('error', onError)
    stdin.once('close', onClose)
    try {
      stdin.write(data, 'utf8', error => {
        if (settled) {
          return
        }
        if (error !== null && error !== undefined) {
          fail(error)
          return
        }
        settled = true
        cleanup()
        resolveWrite()
      })
    } catch (error: unknown) {
      fail(error instanceof Error ? error : new Error(String(error)))
    }
  })
}

function createTempFileSync(
  dir: string,
  prefix: string,
  size: number,
): { readonly fd: number; readonly path: string } {
  const filePath = join(dir, `${prefix}${randomBytes(6).toString('hex')}`)
  const fd = openSync(filePath, 'wx+', 0o600)
  try {
    fchmodSync(fd, 0o600)
    if (size > 0) {
      ftruncateSync(fd, size)
    }
    return { fd, path: filePath }
  } catch (error: unknown) {
    safeCloseFd(fd)
    safeUnlinkSync(filePath)
    throw error
  }
}

function safeCloseFd(fd: number | null): void {
  if (fd === null) {
    return
  }
  try {
    closeSync(fd)
  } catch {}
}

function safeUnlinkSync(filePath: string | null): void {
  if (filePath === null) {
    return
  }
  try {
    unlinkSync(filePath)
  } catch {}
}

function destroyPipes(child: ChildProcess): void {
  try {
    if (child.stdin !== null && !child.stdin.destroyed) {
      child.stdin.destroy()
    }
  } catch {}
  try {
    if (child.stdout !== null && !child.stdout.destroyed) {
      child.stdout.destroy()
    }
  } catch {}
}

function delay(ms: number): Promise<void> {
  return new Promise(resolveTimer => {
    setTimeout(resolveTimer, ms)
  })
}

function round1(value: number): number {
  return Math.round(value * 10) / 10
}

function round2(value: number): number {
  return Math.round(value * 100) / 100
}

function formatErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function isTokenizerClient(
  value: TokenizerClient | TokenizerFn | null,
): value is TokenizerClient {
  return (
    typeof value === 'object' &&
    value !== null &&
    typeof value.request === 'function'
  )
}

function isValidTokenId(value: unknown, vocabSize: number): value is number {
  return (
    typeof value === 'number' &&
    Number.isInteger(value) &&
    value >= 0 &&
    value < vocabSize
  )
}

function packUint32Array(values: readonly number[]): Buffer {
  const buf = Buffer.allocUnsafe(values.length * 4)
  for (let i = 0; i < values.length; i++) {
    buf.writeUInt32LE(values[i]! >>> 0, i * 4)
  }
  return buf
}

function packUint32(value: number): Buffer {
  const buf = Buffer.allocUnsafe(4)
  buf.writeUInt32LE(value >>> 0, 0)
  return buf
}

function packPersistentRequest(req: PersistentRequestFields): Buffer {
  const buf = Buffer.allocUnsafe(56)
  buf.writeUInt32LE(req.count >>> 0, 0)
  buf.writeUInt32LE(0, 4)
  buf.writeUInt32LE(req.samplerEnabled ? 1 : 0, 8)
  buf.writeUInt32LE(req.reuseCheckpoint >>> 0, 12)
  buf.writeUInt32LE(req.guestSaveCheckpoint >>> 0, 16)
  buf.writeUInt32LE(0, 20)
  buf.writeUInt32LE(req.reuseSlot >>> 0, 24)
  buf.writeUInt32LE(req.saveRamSlot >>> 0, 28)
  buf.writeUInt32LE(req.saveCheckpoint2 >>> 0, 32)
  buf.writeUInt32LE(req.saveRamSlot2 >>> 0, 36)
  buf.writeUInt32LE(req.reasoningBudget >>> 0, 40)
  buf.writeUInt32LE(req.endThinkToken >>> 0, 44)
  buf.writeUInt32LE(req.writeLogits >>> 0, 48)
  buf.writeUInt32LE(req.skipSlot0 ? 1 : 0, 52)
  return buf
}

function computeWriteLogits(sampler: Record<string, unknown> | null): number {
  if (sampler === null) {
    return 0
  }
  const temp = sampler['temperature'] ?? 0
  const topK = sampler['top_k']
  const presencePenalty = sampler['presence_penalty'] ?? 0
  const frequencyPenalty = sampler['frequency_penalty'] ?? 0
  const isPureGreedy =
    (temp === 0 || topK === 1) &&
    presencePenalty === 0 &&
    frequencyPenalty === 0
  return isPureGreedy ? 0 : 1
}

function parseProfileLine(line: string): Record<string, number> | null {
  const parsed: Record<string, number> = {}
  let count = 0
  for (const item of line.slice('PROFILE: '.length).split(/\s+/)) {
    const eqIdx = item.indexOf('=')
    if (eqIdx < 0) {
      continue
    }
    const key = item.slice(0, eqIdx)
    const val = item.slice(eqIdx + 1)
    if (key.length > 0 && DECIMAL_RE.test(val)) {
      parsed[key] = round1(Number.parseInt(val, 10) / 10)
      count += 1
    }
  }
  return count > 0 ? parsed : null
}

function parseSpecStatsLine(line: string): readonly [number, number] | null {
  const parts = line.trim().split(/\s+/)
  if (
    parts.length === 3 &&
    DECIMAL_RE.test(parts[1]!) &&
    DECIMAL_RE.test(parts[2]!)
  ) {
    return [Number.parseInt(parts[1]!, 10), Number.parseInt(parts[2]!, 10)]
  }
  return null
}

function parseDraftStatsLine(
  line: string,
): readonly [number, number, number] | null {
  const parts = line.trim().split(/\s+/)
  if (
    parts.length === 4 &&
    DECIMAL_RE.test(parts[1]!) &&
    DECIMAL_RE.test(parts[2]!) &&
    DECIMAL_RE.test(parts[3]!)
  ) {
    return [
      Number.parseInt(parts[1]!, 10),
      Number.parseInt(parts[2]!, 10),
      Number.parseInt(parts[3]!, 10),
    ]
  }
  return null
}

function parseSamplerStatsLine(
  line: string,
): readonly [number, number, number, number, number] | null {
  const parts = line.trim().split(/\s+/)
  if (
    parts.length === 6 &&
    DECIMAL_RE.test(parts[1]!) &&
    DECIMAL_RE.test(parts[2]!) &&
    DECIMAL_RE.test(parts[3]!) &&
    DECIMAL_RE.test(parts[4]!) &&
    SIGNED_DECIMAL_RE.test(parts[5]!)
  ) {
    return [
      Number.parseInt(parts[1]!, 10),
      Number.parseInt(parts[2]!, 10),
      Number.parseInt(parts[3]!, 10),
      Number.parseInt(parts[4]!, 10),
      Number.parseInt(parts[5]!, 10),
    ]
  }
  return null
}

function applySamplerStatsLine(ctx: GenerateRunContext, line: string): void {
  const stats = parseSamplerStatsLine(line)
  if (stats === null) {
    return
  }
  ctx.sampleEvents += stats[0]
  ctx.specEvents += stats[1]
  ctx.specAcceptedDrafts += stats[2]
  ctx.sampleTotalMs += stats[3] / 1000
  if (ctx.firstSampleMs === null && stats[4] >= 0) {
    ctx.firstSampleMs = round1(stats[4] / 1000)
  }
}

function resolveVcpus(env: NodeJS.ProcessEnv): number {
  const raw = env['AIAH_METAL_VCPUS']
  const parsed =
    raw !== undefined && DECIMAL_RE.test(raw)
      ? Number.parseInt(raw, 10)
      : Math.min(4, Math.max(1, availableParallelism()))
  return Math.max(1, Math.min(4, parsed))
}

function buildApplyTemplateRequestPayload(
  templatePayload: Record<string, unknown>,
  preserveState: boolean,
  prewarmGrammar: boolean,
): Record<string, unknown> {
  const requestPayload: Record<string, unknown> = {
    ...templatePayload,
    return_tokens: true,
  }
  if (preserveState) {
    requestPayload['preserve_state'] = true
  }
  if (prewarmGrammar) {
    requestPayload['prewarm_grammar'] = true
  }
  return requestPayload
}

function normalizeDigestHex(value: string | null | undefined): string | null {
  if (typeof value !== 'string') {
    return null
  }
  const trimmed = value.trim()
  return SHA256_HEX_RE.test(trimmed) ? trimmed.toLowerCase() : null
}

function normalizeProofIsa(value: string | null | undefined): string {
  if (typeof value === 'string') {
    const trimmed = value.trim()
    if (trimmed.length > 0 && PROOF_ISA_RE.test(trimmed)) {
      return trimmed
    }
  }
  return 'unknown'
}

function readDigestFileHex(filePath: string): string | null {
  try {
    return normalizeDigestHex(readFileSync(filePath, 'utf8'))
  } catch {
    return null
  }
}

function hashSmallFileSha256(filePath: string): string | null {
  try {
    const st = statSync(filePath)
    if (!st.isFile() || st.size <= 0 || st.size > MAX_HASHABLE_ELF_BYTES) {
      return null
    }
    return createHash('sha256').update(readFileSync(filePath)).digest('hex')
  } catch {
    return null
  }
}

function findModelDigestInGuestDir(guestDir: string): string | null {
  const fromFile = readDigestFileHex(join(guestDir, 'model.sha256'))
  if (fromFile !== null) {
    return fromFile
  }
  try {
    for (const entry of readdirSync(guestDir)) {
      if (entry.endsWith('.json') && entry.length === 69) {
        const stem = entry.slice(0, 64)
        if (SHA256_HEX_RE.test(stem)) {
          return stem.toLowerCase()
        }
      }
    }
  } catch {}
  return null
}

function looksLikeCodeOrDiff(text: string): boolean {
  if (text.length < DIFF_TRIE_MIN_PROMPT_CHARS) {
    return false
  }
  return (
    text.includes('diff --git ') ||
    text.includes('+++ b/') ||
    text.includes('--- a/') ||
    text.includes('@@ ') ||
    text.includes('```') ||
    /\b(?:function|class|interface|export|const|static|struct|def)\s+[A-Za-z_$]/.test(
      text,
    )
  )
}

function resolveVocabCachePath(
  options: MetalAdapterOptions,
  env: NodeJS.ProcessEnv,
): string | null {
  const raw = options.vocabCachePath ?? env['AIAH_METAL_VOCAB_CACHE'] ?? null
  return typeof raw === 'string' && raw.trim().length > 0 ? raw.trim() : null
}

function resolveTokenizerSockPath(
  options: MetalAdapterOptions,
  env: NodeJS.ProcessEnv,
): string | null {
  const raw = options.tokenizerSock ?? env['AIAH_METAL_TOKENIZER_SOCK'] ?? null
  return typeof raw === 'string' && raw.trim().length > 0 ? raw.trim() : null
}

function resolveInitialProfile(
  options: MetalAdapterOptions,
  env: NodeJS.ProcessEnv,
): {
  readonly hasExplicitProfile: boolean
  readonly quantProfile: string | null | undefined
  readonly mtpQuant: string | null | undefined
  readonly profile: ModelFamilyProfile
} {
  const explicitFamily = options.modelFamily ?? env['AIAH_METAL_MODEL_FAMILY']
  const hasExplicitProfile =
    options.modelProfile !== undefined ||
    (typeof explicitFamily === 'string' && explicitFamily.trim().length > 0)
  const explicitQuant = options.quantProfile ?? env['AIAH_METAL_QUANT_PROFILE']
  const explicitMtpQuant = options.mtpQuant ?? env['AIAH_METAL_MTP_QUANT']
  const profile =
    options.modelProfile ??
    applyQwen35MtpQuantProfile(
      applyQwen35QuantProfile(
        resolveModelFamilyProfile(explicitFamily),
        explicitQuant,
      ),
      explicitMtpQuant,
    )
  return {
    hasExplicitProfile,
    quantProfile: explicitQuant,
    mtpQuant: explicitMtpQuant,
    profile,
  }
}

function resolveExplicitProofDigests(
  options: MetalAdapterOptions,
  env: NodeJS.ProcessEnv,
): {
  readonly elfSha256: string | null
  readonly modelSha256: string | null
  readonly mtpSha256: string | null
} {
  return {
    elfSha256: normalizeDigestHex(
      options.elfSha256 ?? env['AIAH_METAL_ELF_SHA256'],
    ),
    modelSha256: normalizeDigestHex(
      options.modelSha256 ?? env['AIAH_METAL_MODEL_SHA256'],
    ),
    mtpSha256: normalizeDigestHex(
      options.mtpSha256 ?? env['AIAH_METAL_MTP_SHA256'],
    ),
  }
}

function appendWarmRepackStorageArgs(
  extra: string[],
  options: {
    readonly repackInPlace?: boolean | undefined
    readonly repackCachePath?: string | undefined
  },
  env: NodeJS.ProcessEnv,
): void {
  const repackCachePath = (
    options.repackCachePath ?? env['AIAH_METAL_REPACK_CACHE']
  )?.trim()
  if (repackCachePath) {
    extra.push('--repack-cache', repackCachePath)
    return
  }
  if (options.repackInPlace ?? env['AIAH_METAL_REPACK_IN_PLACE'] === '1') {
    extra.push('--repack-in-place')
  }
}

function resolveWarmKvmFeatureArgs(
  options: {
    readonly snapshotCowPath?: string | undefined
    readonly snapshotSavePath?: string | undefined
    readonly repackTile4?: boolean | undefined
    readonly repackQ4_0?: boolean | undefined
    readonly repackInPlace?: boolean | undefined
    readonly repackCachePath?: string | undefined
  },
  env: NodeJS.ProcessEnv,
  profileId?: ModelFamilyProfile['id'] | undefined,
): string[] {
  const snapshotCowPath = (
    options.snapshotCowPath ?? env['AIAH_METAL_SNAPSHOT_COW']
  )?.trim()
  const snapshotSavePath = (
    options.snapshotSavePath ?? env['AIAH_METAL_SNAPSHOT_SAVE']
  )?.trim()
  const repackTile4 =
    options.repackTile4 ?? env['AIAH_METAL_REPACK_TILE4'] === '1'
  const isQ4Family = profileId === 'gemma4' || profileId === 'moe'
  const repackQ4_0 =
    options.repackQ4_0 ??
    (env['AIAH_METAL_REPACK_Q4_0'] !== undefined
      ? env['AIAH_METAL_REPACK_Q4_0'] === '1'
      : isQ4Family)
  const extra: string[] = []
  if (snapshotCowPath) {
    extra.push('--snapshot-cow', snapshotCowPath)
  }
  if (snapshotSavePath) {
    extra.push('--snapshot-save', snapshotSavePath)
  }
  if (repackTile4) {
    extra.push('--repack-tile4')
  }
  if (repackQ4_0) {
    extra.push('--repack-q4-0')
  }
  appendWarmRepackStorageArgs(extra, options, env)
  return extra
}

interface WarmShmPhaseCounters {
  readonly phaseCycles?: PhaseCyclesSummary | undefined
  readonly diffTrieHits: number
  readonly diffTrieDrafted: number
}

interface WarmStreamProgressReading {
  readonly state: number
  readonly verifiedEnd: number
  readonly totalBytes: number
  readonly waitCycles: number
}

function readWarmStreamProgress(
  samplerFd: number,
): WarmStreamProgressReading | null {
  try {
    const raw = preadExactSync(
      samplerFd,
      STREAM_PROGRESS_BYTES,
      SAMPLER_SYNC_BYTES + SAMPLER_STREAM_PROGRESS_OFFSET,
    )
    const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength)
    if (view.getUint32(0, true) !== STREAM_PROGRESS_MAGIC) {
      return null
    }
    return {
      state: view.getUint32(4, true),
      verifiedEnd: Number(view.getBigUint64(8, true)),
      totalBytes: Number(view.getBigUint64(16, true)),
      waitCycles: Number(view.getBigUint64(24, true)),
    }
  } catch {
    return null
  }
}

function readWarmShmPhaseCounters(
  samplerFd: number,
): WarmShmPhaseCounters | null {
  try {
    const raw = preadExactSync(
      samplerFd,
      SAMPLER_PHASE_CYCLES_BYTES,
      SAMPLER_SYNC_BYTES + SAMPLER_PHASE_CYCLES_OFFSET,
    )
    const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength)
    const prefill = Number(view.getBigUint64(0, true))
    const specVerify = Number(view.getBigUint64(8, true))
    const mtpDraft = Number(view.getBigUint64(16, true))
    const lmHead = Number(view.getBigUint64(24, true))
    const sampler = Number(view.getBigUint64(32, true))
    const diffTrieHits = Number(view.getBigUint64(40, true))
    const diffTrieDrafted = Number(view.getBigUint64(48, true))
    const hasCycles = prefill + specVerify + mtpDraft + lmHead + sampler > 0
    if (!hasCycles && diffTrieHits === 0 && diffTrieDrafted === 0) {
      return null
    }
    return {
      phaseCycles: hasCycles
        ? { prefill, specVerify, mtpDraft, lmHead, sampler }
        : undefined,
      diffTrieHits,
      diffTrieDrafted,
    }
  } catch {
    return null
  }
}

function buildRooflineCallRecordFromTelemetry(
  telemetry: Record<string, unknown>,
  ctx: GenerateRunContext,
  totalMs: number,
  shmCounters: WarmShmPhaseCounters | null,
): RooflineCallRecord {
  const activeMs = Math.max(
    1,
    totalMs - ctx.prefixWaitMs - (ctx.warmWaitMs ?? 0),
  )
  let provenance: TokenProvenanceSummary | undefined
  if (shmCounters !== null && shmCounters.diffTrieHits > 0) {
    const mtpAccepted = Math.max(
      0,
      ctx.draftAccepted - shmCounters.diffTrieHits,
    )
    const targetTokens = Math.max(
      0,
      ctx.generated.length - shmCounters.diffTrieHits - mtpAccepted,
    )
    provenance = {
      diffTrie: shmCounters.diffTrieHits,
      mtp: mtpAccepted,
      target: targetTokens,
    }
  }
  return {
    inputTokens: ctx.tokens.length,
    reusedPrefixTokens: ctx.reuseCheckpoint,
    outputTokens: ctx.generated.length,
    totalMs,
    activeMs: round1(activeMs),
    decodeTokS: finiteNumber(telemetry['decode_tok_s']) ?? undefined,
    specEvents: ctx.specEvents > 0 ? ctx.specEvents : undefined,
    specAcceptedDrafts: ctx.specEvents > 0 ? ctx.specAcceptedDrafts : undefined,
    specAcceptAvg: finiteNumber(telemetry['spec_accept_avg']) ?? undefined,
    draftAccepted: ctx.draftDrafted > 0 ? ctx.draftAccepted : undefined,
    draftDrafted: ctx.draftDrafted > 0 ? ctx.draftDrafted : undefined,
    draftHitPct: finiteNumber(telemetry['draft_hit_pct']) ?? undefined,
    estDramGbS: finiteNumber(telemetry['est_dram_gb_s']) ?? undefined,
    phaseCycles: shmCounters?.phaseCycles,
    provenance,
  }
}

function buildWarmGuestArgs(params: {
  readonly guestDir: string
  readonly context: number
  readonly mappedBytes: number
  readonly tailRamBytes: number
  readonly ramSize: number
  readonly draftBytes: number
  readonly hasDraft: boolean
  readonly samplerPath: string
  readonly samplerIpcSockPath: string | null
  readonly highRamPath: string | null
  readonly streamProgressFilePath?: string | null | undefined
  readonly persistEnabled: boolean
  readonly vcpus: number
  readonly moeSelfSpec?: boolean | undefined
  readonly extraFeatureArgs?: readonly string[] | undefined
}): string[] {
  let cmdline =
    `tokens= count=1 ignore_eos=0 context=${params.context} ` +
    `sampler=0 vcpus=${params.vcpus} reuse=0 save=0 persistent=1`
  if (params.hasDraft && params.draftBytes > 0) {
    cmdline += ` draft_bytes=${params.draftBytes}`
  }
  if (params.moeSelfSpec) {
    cmdline += ' moe_self_spec=1'
  }
  const args: string[] = [
    '--persistent',
    '--kernel',
    join(params.guestDir, 'aiah-metal.elf'),
    '--token-base',
    String(TOKEN_BASE_BYTES),
    '--model-fd',
    '3',
    '--model-base',
    String(MODEL_BASE_BYTES),
    '--mapped-bytes',
    String(params.mappedBytes),
  ]
  if (params.tailRamBytes > 0) {
    args.push('--tail', join(params.guestDir, 'tail.bin'))
  }
  if (params.hasDraft && params.draftBytes > 0) {
    args.push('--draft-fd', '4', '--draft-bytes', String(params.draftBytes))
  }
  args.push(
    '--ram-size',
    String(params.ramSize),
    '--sampler-file',
    params.samplerPath,
  )
  if (params.samplerIpcSockPath !== null) {
    args.push('--sampler-ipc-sock', params.samplerIpcSockPath)
  }
  // Only file-back high RAM when disk prefix persistence is enabled;
  // otherwise let aiah-kvm map 1.98 GiB anonymous 2 MiB THP (zero ext4
  // writeback and zero 4 KiB EPT misses across DeltaNet & KV caches).
  if (params.persistEnabled && params.highRamPath !== null) {
    args.push('--high-ram-file', params.highRamPath)
    if (
      params.streamProgressFilePath !== undefined &&
      params.streamProgressFilePath !== null &&
      params.streamProgressFilePath.length > 0
    ) {
      args.push('--stream-progress-file', params.streamProgressFilePath)
    }
  }
  if (
    params.extraFeatureArgs !== undefined &&
    params.extraFeatureArgs.length > 0
  ) {
    args.push(...params.extraFeatureArgs)
  }
  args.push('--vcpus', String(params.vcpus), '--cmdline', cmdline)
  return args
}

function findEarliestStopIndex(
  text: string,
  stopSequences: readonly string[],
): number {
  let earliest = -1
  for (const seq of stopSequences) {
    const idx = text.indexOf(seq)
    if (idx >= 0 && (earliest < 0 || idx < earliest)) {
      earliest = idx
    }
  }
  return earliest
}

function computeOpensThink(
  prompt: string,
  thinkStartTag: string | null,
  thinkEndTag: string | null,
): boolean {
  if (
    thinkStartTag === null ||
    thinkStartTag.length === 0 ||
    thinkEndTag === null ||
    thinkEndTag.length === 0
  ) {
    return false
  }
  const lastThink = prompt.lastIndexOf(thinkStartTag)
  const lastEndThink = prompt.lastIndexOf(thinkEndTag)
  return lastThink >= 0 && lastEndThink < lastThink
}

function stripTrailingStopToken(
  tokens: readonly number[],
  stopTokenIds: ReadonlySet<number>,
): readonly number[] {
  if (tokens.length > 0 && stopTokenIds.has(tokens[tokens.length - 1]!)) {
    return tokens.slice(0, -1)
  }
  return tokens
}

function alignStaticCheckpoint(
  staticTokens: readonly number[],
  fullTokens: readonly number[],
  checkpointTokens: number,
): number {
  if (fullTokens.length === 0) {
    return 0
  }
  const lcp = tokenLcp(staticTokens, fullTokens)
  const maxCp = Math.max(
    0,
    Math.floor((fullTokens.length - 1) / checkpointTokens) * checkpointTokens,
  )
  const staticCp = Math.min(
    Math.floor(lcp / checkpointTokens) * checkpointTokens,
    maxCp,
  )
  return staticCp >= checkpointTokens ? staticCp : 0
}

function requiresNativeSampler(validated: ValidatedCompletionBody): boolean {
  const { params, responseFormat, tools, toolChoice } = validated
  if (responseFormat !== null || (tools.length > 0 && toolChoice !== 'none')) {
    return true
  }
  return (
    params.temperature !== 0 ||
    params.top_p !== 1 ||
    params.top_k !== 1 ||
    params.presence_penalty !== 0 ||
    params.frequency_penalty !== 0 ||
    params.seed !== null
  )
}

function requiresBatchFallbackForSampler(
  validated: ValidatedCompletionBody,
): boolean {
  const { params, tools, toolChoice } = validated
  if (tools.length > 0 && toolChoice !== 'none') {
    return true
  }
  return (
    params.temperature !== 0 ||
    params.top_p !== 1 ||
    params.top_k !== 1 ||
    params.presence_penalty !== 0 ||
    params.frequency_penalty !== 0 ||
    params.seed !== null
  )
}

function resolveDevKvmPath(options: MetalAdapterOptions): string | null {
  if (options.devKvmPath !== undefined) {
    return options.devKvmPath
  }
  if (
    options.spawnImpl !== undefined &&
    options.kvmBin !== undefined &&
    options.kvmBin !== null
  ) {
    return null
  }
  return '/dev/kvm'
}

function resolvePrefixCacheDir(
  options: MetalAdapterOptions,
  env: NodeJS.ProcessEnv,
): string | null {
  const raw =
    options.prefixCacheDir !== undefined
      ? options.prefixCacheDir
      : (env['AIAH_METAL_PREFIX_CACHE_DIR'] ?? null)
  return raw !== null && raw.length > 0 ? raw : null
}

function resolvePrefixSlotsCacheDir(
  options: MetalAdapterOptions,
  env: NodeJS.ProcessEnv,
): string | null {
  const raw =
    options.prefixSlotsCacheDir !== undefined
      ? options.prefixSlotsCacheDir
      : (env['AIAH_METAL_PREFIX_SLOTS_CACHE_DIR'] ?? null)
  return raw !== null && raw.length > 0 ? raw : null
}

function resolvePrefixReadyFile(
  options: MetalAdapterOptions,
  env: NodeJS.ProcessEnv,
): string | null {
  const raw =
    options.prefixReadyFile !== undefined
      ? options.prefixReadyFile
      : (env['AIAH_METAL_PREFIX_READY_FILE'] ?? null)
  return raw !== null && raw.length > 0 ? raw : null
}

function resolvePrefixSlotsReadyFile(
  options: MetalAdapterOptions,
  env: NodeJS.ProcessEnv,
): string | null {
  const raw =
    options.prefixSlotsReadyFile !== undefined
      ? options.prefixSlotsReadyFile
      : (env['AIAH_METAL_PREFIX_SLOTS_READY_FILE'] ?? null)
  return raw !== null && raw.length > 0 ? raw : null
}

function resolvePrefixWaitMaxMs(
  options: MetalAdapterOptions,
  env: NodeJS.ProcessEnv,
): number {
  if (
    options.prefixWaitMaxMs !== undefined &&
    Number.isFinite(options.prefixWaitMaxMs) &&
    options.prefixWaitMaxMs > 0
  ) {
    return Math.max(1, Math.floor(options.prefixWaitMaxMs))
  }
  const raw = env['AIAH_METAL_PREFIX_WAIT_MAX_MS']
  if (raw !== undefined && DECIMAL_RE.test(raw)) {
    const parsed = Number.parseInt(raw, 10)
    if (parsed > 0) {
      return parsed
    }
  }
  return DEFAULT_PREFIX_WAIT_MAX_MS
}

function templateHasGrammarOrTools(payload: Record<string, unknown>): boolean {
  if (
    payload['response_format'] !== undefined &&
    payload['response_format'] !== null
  ) {
    return true
  }
  const tools = payload['tools']
  return Array.isArray(tools) && tools.length > 0
}

function parseOptionalPromptTokens(rawTokens: unknown): number[] | null {
  if (
    !Array.isArray(rawTokens) ||
    rawTokens.length === 0 ||
    rawTokens.some(
      (t): boolean => typeof t !== 'number' || !Number.isInteger(t) || t < 0,
    )
  ) {
    return null
  }
  return rawTokens as number[]
}

const MULTIREQ_MAX_SPEC_TOTAL = 32
const MULTIREQ_MAX_SPEC_PER_REQ = 8
const MULTIREQ_SHARED_PREFIX_MIN_LEN = 16
const MULTIREQ_SPEC_MAX_DRAFT = 7
const MULTIREQ_HISTORY_MAX_LEN = 2048

interface BatchMultiReqSlotState {
  readonly slotId: number
  pos: number
  sharedPrefixLen: number
  promptConsumed: number
  lastToken: number
  readonly history: number[]
  initialized: boolean
  inThinking: boolean
  readonly reasoningBudget: number
  reasoningTokens: number
  readonly endThinkToken: number
  readonly diffTrie: Uint8Array | null
}

function tokenSlicesEqual(a: readonly number[], b: readonly number[]): boolean {
  if (a.length !== b.length) {
    return false
  }
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) {
      return false
    }
  }
  return true
}

function appendBoundedHistory(
  history: number[],
  added: readonly number[],
): void {
  for (let i = 0; i < added.length; i++) {
    history.push(added[i]!)
  }
  if (history.length > MULTIREQ_HISTORY_MAX_LEN) {
    history.splice(0, history.length - MULTIREQ_HISTORY_MAX_LEN)
  }
}

function matchNgramTail(
  history: readonly number[],
  order: number,
  maxDraft: number,
): number[] {
  const n = history.length
  if (n <= order) {
    return []
  }
  const tailStart = n - order
  for (let i = tailStart - 1; i >= 0; i--) {
    let matched = true
    for (let j = 0; j < order; j++) {
      if (history[i + j] !== history[tailStart + j]) {
        matched = false
        break
      }
    }
    if (matched) {
      const start = i + order
      const end = Math.min(n, start + maxDraft)
      return history.slice(start, end)
    }
  }
  return []
}

function buildMultiReqNgramDrafts(
  history: readonly number[],
  maxDraft: number,
): number[] {
  if (maxDraft <= 0 || history.length < 3) {
    return []
  }
  const tri = matchNgramTail(history, 3, maxDraft)
  if (tri.length > 0) {
    return tri
  }
  return matchNgramTail(history, 2, maxDraft)
}

function groupBySharedPrefix<
  T extends { readonly state: BatchMultiReqSlotState },
>(
  items: readonly T[],
): Array<{ readonly sharedPrefixLen: number; readonly items: T[] }> {
  const byPrefix = new Map<number, T[]>()
  for (const item of items) {
    const key = item.state.sharedPrefixLen
    let list = byPrefix.get(key)
    if (list === undefined) {
      list = []
      byPrefix.set(key, list)
    }
    list.push(item)
  }
  const groups: Array<{
    readonly sharedPrefixLen: number
    readonly items: T[]
  }> = []
  for (const [sharedPrefixLen, groupItems] of byPrefix) {
    groups.push({ sharedPrefixLen, items: groupItems })
  }
  return groups
}

function resolveMaxConcurrentRequests(
  options: MetalAdapterOptions,
  env: NodeJS.ProcessEnv,
): number {
  const explicit = options.maxConcurrentRequests ?? options.maxBatchSize
  if (explicit !== undefined && Number.isFinite(explicit)) {
    return Math.max(1, Math.min(MAX_CONCURRENT_REQUESTS, Math.trunc(explicit)))
  }
  const concurrencyRaw = env['AIAH_METAL_BATCH_CONCURRENCY']?.trim()
  const maxBatchRaw = env['AIAH_METAL_MAX_BATCH']?.trim()
  const raw =
    concurrencyRaw !== undefined && concurrencyRaw.length > 0
      ? concurrencyRaw
      : maxBatchRaw
  if (raw !== undefined && DECIMAL_RE.test(raw)) {
    const parsed = Number.parseInt(raw, 10)
    if (Number.isSafeInteger(parsed) && parsed >= 1) {
      return Math.max(1, Math.min(MAX_CONCURRENT_REQUESTS, parsed))
    }
  }
  return 1
}

function resolveBatchQueueSize(
  options: MetalAdapterOptions,
  env: NodeJS.ProcessEnv,
): number {
  if (
    options.maxBatchQueueSize !== undefined &&
    Number.isFinite(options.maxBatchQueueSize)
  ) {
    return Math.max(0, Math.trunc(options.maxBatchQueueSize))
  }
  const raw = env['AIAH_METAL_MAX_BATCH_QUEUE']?.trim()
  if (raw !== undefined && DECIMAL_RE.test(raw)) {
    const parsed = Number.parseInt(raw, 10)
    if (Number.isSafeInteger(parsed) && parsed >= 0) {
      return parsed
    }
  }
  return DEFAULT_MAX_QUEUE_SIZE
}

function resolveBatchCoalesceWindowMs(
  options: MetalAdapterOptions,
  env: NodeJS.ProcessEnv,
): number {
  if (
    options.batchCoalesceWindowMs !== undefined &&
    Number.isFinite(options.batchCoalesceWindowMs)
  ) {
    return Math.max(0, options.batchCoalesceWindowMs)
  }
  const raw = env['AIAH_METAL_BATCH_COALESCE_MS']?.trim()
  if (raw !== undefined && raw.length > 0) {
    const parsed = Number(raw)
    if (Number.isFinite(parsed) && parsed >= 0) {
      return parsed
    }
  }
  return DEFAULT_COALESCE_WINDOW_MS
}

function resolveRuntimeIo(
  options: MetalAdapterOptions,
  env: NodeJS.ProcessEnv,
): {
  readonly spawnImpl: SpawnLike
  readonly stdoutWrite: (s: string) => void
  readonly stderrWrite: (s: string) => void
  readonly nodeBin: string
} {
  return {
    spawnImpl: options.spawnImpl ?? spawn,
    stdoutWrite: options.stdoutWrite ?? (text => process.stdout.write(text)),
    stderrWrite: options.stderrWrite ?? (text => process.stderr.write(text)),
    nodeBin: options.nodeBin ?? env['AIAH_NODE'] ?? 'node',
  }
}

function resolveTimingConfig(options: MetalAdapterOptions): {
  readonly stageWaitTimeoutMs: number
  readonly lockTimeoutMs: number
  readonly deadlineMs: number
  readonly guestLauncherPath: string
} {
  return {
    stageWaitTimeoutMs:
      options.stageWaitTimeoutMs ?? DEFAULT_STAGE_WAIT_TIMEOUT_MS,
    lockTimeoutMs: options.lockTimeoutMs ?? DEFAULT_LOCK_TIMEOUT_MS,
    deadlineMs: options.deadlineMs ?? DEFAULT_DEADLINE_MS,
    guestLauncherPath: options.guestLauncherPath ?? DEFAULT_GUEST_LAUNCHER,
  }
}

function hasStaticPromptHeader(
  messages: unknown,
  tools: readonly NormalizedTool[],
  fmt: ResponseFormat | null,
): boolean {
  if (tools.length > 0 || fmt !== null) {
    return true
  }
  if (!Array.isArray(messages) || messages.length === 0) {
    return false
  }
  const first = messages[0]
  return (
    isRecord(first) &&
    (first['role'] === 'system' || first['role'] === 'developer')
  )
}

function resolveAllowedToolNames(
  tools: readonly NormalizedTool[],
  choice: string,
): string[] {
  const names = tools.map(tool => tool.function.name)
  if (choice !== 'auto' && choice !== 'required') {
    return names.filter(name => name === choice)
  }
  return names
}

function generateToolCallId(): string {
  return `call_${randomUUID().replaceAll('-', '').slice(0, 24)}`
}

function isPipeOrOsError(error: unknown): boolean {
  if (!(error instanceof Error)) {
    return false
  }
  const code = (error as NodeJS.ErrnoException).code
  return (
    code === 'EPIPE' ||
    code === 'ENOENT' ||
    code === 'EACCES' ||
    code === 'EIO' ||
    code === 'ECONNRESET'
  )
}

const INCREMENTAL_DECODE_MIN_TOKENS = 8
const INCREMENTAL_DECODE_MAX_DELTA = 16
const INCREMENTAL_DECODE_CTX_OVERLAP = 4
const INCREMENTAL_DECODE_MAX_WINDOW = 32

function hasTokenPrefix(
  tokens: readonly number[],
  prefix: readonly number[],
): boolean {
  if (tokens.length < prefix.length) {
    return false
  }
  for (let i = 0; i < prefix.length; i++) {
    if (tokens[i] !== prefix[i]) {
      return false
    }
  }
  return true
}

class CompletionStreamTracker {
  readonly canStreamText: boolean
  readonly canStreamParsedText: boolean
  readonly streamedTools = new Map<number, StreamedToolState>()
  lastText = ''
  stoppedBySequence = false

  private readonly _adapter: MetalAdapter
  private readonly _tools: readonly NormalizedTool[]
  private readonly _choice: string
  private readonly _stopSequences: readonly string[]
  private readonly _stopWindow: number
  private readonly _promptOpensThink: boolean
  private readonly _onText: OnTextCallback | undefined
  private readonly _onTool: OnToolCallback | undefined
  private _decodedRawCache = ''
  private _decodedRawLen = 0
  private _decodedRawTokens: number[] | null = null
  private _ctxStart = -1
  private _ctxLen = 0
  private _ctxText = ''
  private _cachedFinalParseChat: {
    readonly tokens: number[]
    readonly response: Record<string, unknown>
  } | null = null

  constructor(adapter: MetalAdapter, req: CompletionRequestContext) {
    this._adapter = adapter
    this._tools = req.validated.tools
    this._choice = req.validated.toolChoice
    this._stopSequences = req.validated.stopSequences
    this._stopWindow = req.validated.stopSequences.reduce(
      (maxLen, item) => Math.max(maxLen, item.length),
      0,
    )
    this._promptOpensThink = req.promptOpensThink
    this._onText = req.onText
    this._onTool = req.onTool
    const hasTools = this._tools.length > 0 && this._choice !== 'none'
    this.canStreamText =
      this._onText !== undefined &&
      req.validated.responseFormat === null &&
      !hasTools
    this.canStreamParsedText =
      this._onText !== undefined &&
      req.validated.responseFormat === null &&
      hasTools
  }

  async emitProgress(current: readonly number[]): Promise<boolean> {
    const partialMessage = await this._emitPartialToolCalls(current)
    if (this.canStreamParsedText) {
      return this._emitParsedContent(partialMessage)
    }
    if (this._stopWindow === 0 && !this.canStreamText) {
      return false
    }
    return this._emitRawTextProgress(current)
  }

  emitRemainingText(streamText: string): void {
    if (
      (this.canStreamText || this.canStreamParsedText) &&
      streamText.startsWith(this.lastText)
    ) {
      const tail = streamText.slice(this.lastText.length)
      if (tail.length > 0 && this._onText !== undefined) {
        this._onText(tail)
      }
      return
    }
    if (this.canStreamParsedText && this.lastText.length > 0) {
      throw new AdapterError(
        'Final visible content changed after partial output',
        502,
        'invalid_model_output',
      )
    }
  }

  finalizeToolCalls(
    nativeCalls: readonly unknown[],
    stopped: boolean,
    stderrWrite: (s: string) => void,
  ): ToolCallResult[] {
    if (nativeCalls.length === 0 || this._choice === 'none') {
      if (this.streamedTools.size > 0) {
        throw new AdapterError(
          'A partial tool call was truncated before completion',
          502,
          'incomplete_completion',
        )
      }
      return []
    }
    if (!stopped || this.stoppedBySequence) {
      throw new AdapterError(
        'Guest reached its output limit before the tool call ended',
        502,
        'incomplete_completion',
      )
    }
    const toolCalls: ToolCallResult[] = []
    for (const call of nativeCalls) {
      toolCalls.push(
        this._finalizeSingleToolCall(call, toolCalls.length, stderrWrite),
      )
    }
    if (this.streamedTools.size > toolCalls.length) {
      throw new AdapterError(
        'A streamed tool call was missing from the final response',
        502,
        'invalid_model_output',
      )
    }
    return toolCalls
  }

  private _finalizeSingleToolCall(
    call: unknown,
    index: number,
    stderrWrite: (s: string) => void,
  ): ToolCallResult {
    const parsedCall = parseToolCallOutput(call, this._tools, this._choice)
    if (!parsedCall.schemaValid) {
      stderrWrite(`metal-tool-schema-mismatch name=${parsedCall.name}\n`)
    }
    const state = this.streamedTools.get(index)
    let callId: string
    let nameDelta: string
    let argumentsDelta: string
    if (state !== undefined) {
      if (
        !parsedCall.name.startsWith(state.name) ||
        !parsedCall.argumentsText.startsWith(state.arguments)
      ) {
        throw new AdapterError(
          'Final tool call changed after partial output',
          502,
          'invalid_model_output',
        )
      }
      if (!parsedCall.argumentsText.startsWith(state.emittedArguments)) {
        throw new AdapterError(
          'Final tool arguments changed after partial output',
          502,
          'invalid_model_output',
        )
      }
      callId = state.id
      nameDelta = parsedCall.name.slice(state.emittedName.length)
      argumentsDelta = parsedCall.argumentsText.slice(
        state.emittedArguments.length,
      )
    } else {
      callId = generateToolCallId()
      nameDelta = parsedCall.name
      argumentsDelta = parsedCall.argumentsText
    }
    if (
      this._onTool !== undefined &&
      (nameDelta.length > 0 || argumentsDelta.length > 0)
    ) {
      this._onTool(
        index,
        callId,
        nameDelta,
        argumentsDelta,
        state === undefined || state.emittedName.length === 0,
      )
    }
    return {
      id: callId,
      name: parsedCall.name,
      arguments: parsedCall.arguments,
    }
  }

  private async _emitPartialToolCalls(
    currentTokens: readonly number[],
  ): Promise<Record<string, unknown> | null> {
    if (this._tools.length === 0 || this._choice === 'none') {
      return null
    }
    const visible = stripTrailingStopToken(
      currentTokens,
      this._adapter.stopTokenIds,
    )
    const endThinkTokenId = this._adapter.endThinkTokenId
    if (
      visible.length === 0 ||
      (this._promptOpensThink &&
        endThinkTokenId !== null &&
        !visible.includes(endThinkTokenId))
    ) {
      return null
    }
    const endedWithStopToken = visible.length < currentTokens.length
    const useFinalParse = endedWithStopToken && this._stopSequences.length === 0
    const parsed = await this._adapter.tokenizerRequest(
      'parse-chat',
      useFinalParse
        ? { tokens: [...visible] }
        : { tokens: visible, partial: true },
    )
    if (useFinalParse) {
      this._cachedFinalParseChat = {
        tokens: [...visible],
        response: parsed,
      }
    }
    return this._processPartialChatMessage(parsed['message'])
  }

  private _processPartialChatMessage(
    rawMessage: unknown,
  ): Record<string, unknown> | null {
    if (!isRecord(rawMessage)) {
      throw new AdapterError(
        'Tokenizer returned malformed partial chat',
        502,
        'tokenizer_error',
      )
    }
    const rawCalls = Object.hasOwn(rawMessage, 'tool_calls')
      ? rawMessage['tool_calls']
      : []
    if (rawCalls === null || rawCalls === undefined) {
      return null
    }
    if (!Array.isArray(rawCalls)) {
      throw new AdapterError(
        'Tokenizer returned malformed partial tool calls',
        502,
        'tokenizer_error',
      )
    }
    if (rawCalls.length > 128) {
      throw new AdapterError(
        'Guest emitted too many partial tool calls',
        502,
        'invalid_model_output',
      )
    }
    const allowedNames = resolveAllowedToolNames(this._tools, this._choice)
    for (let index = 0; index < rawCalls.length; index++) {
      this._updatePartialToolCall(index, rawCalls[index], allowedNames)
    }
    return rawMessage
  }

  private _updatePartialToolCall(
    index: number,
    call: unknown,
    allowedNames: readonly string[],
  ): void {
    const { name, argumentsText } = this._parsePartialToolFields(call)
    let state = this.streamedTools.get(index)
    if (state === undefined) {
      state = {
        id: generateToolCallId(),
        name: '',
        arguments: '',
        emittedName: '',
        emittedArguments: '',
      }
      this.streamedTools.set(index, state)
    }
    if (
      name.length > 0 &&
      !allowedNames.some(candidate => candidate.startsWith(name))
    ) {
      throw new AdapterError(
        'Guest started an undeclared tool name',
        502,
        'invalid_model_output',
      )
    }
    if (!name.startsWith(state.name)) {
      throw new AdapterError(
        'Guest tool name changed during streaming',
        502,
        'invalid_model_output',
      )
    }
    if (!argumentsText.startsWith(state.arguments)) {
      throw new AdapterError(
        'Guest tool arguments changed during streaming',
        502,
        'invalid_model_output',
      )
    }
    state.name = name
    state.arguments = argumentsText
    if (name.length === 0) {
      return
    }
    this._emitPartialToolDelta(index, state, name, argumentsText)
  }

  private _parsePartialToolFields(call: unknown): {
    readonly name: string
    readonly argumentsText: string
  } {
    if (!isRecord(call)) {
      throw new AdapterError(
        'Tokenizer returned malformed partial tool call',
        502,
        'tokenizer_error',
      )
    }
    const fn = isRecord(call['function']) ? call['function'] : call
    const name = Object.hasOwn(fn, 'name') ? fn['name'] : ''
    let rawArgs = Object.hasOwn(fn, 'arguments') ? fn['arguments'] : ''
    if (typeof name !== 'string') {
      throw new AdapterError(
        'Tokenizer returned malformed partial tool name',
        502,
        'tokenizer_error',
      )
    }
    if (isRecord(rawArgs)) {
      rawArgs = JSON.stringify(rawArgs)
    }
    if (typeof rawArgs !== 'string') {
      throw new AdapterError(
        'Tokenizer returned malformed partial tool arguments',
        502,
        'tokenizer_error',
      )
    }
    return { name, argumentsText: rawArgs }
  }

  private _emitPartialToolDelta(
    index: number,
    state: StreamedToolState,
    name: string,
    argumentsText: string,
  ): void {
    if (!name.startsWith(state.emittedName)) {
      throw new AdapterError(
        'Guest tool name is not monotonic',
        502,
        'invalid_model_output',
      )
    }
    if (!argumentsText.startsWith(state.emittedArguments)) {
      throw new AdapterError(
        'Guest tool arguments are not monotonic',
        502,
        'invalid_model_output',
      )
    }
    const nameDelta = name.slice(state.emittedName.length)
    const argumentsDelta = argumentsText.slice(state.emittedArguments.length)
    if (
      this._onTool !== undefined &&
      (nameDelta.length > 0 || argumentsDelta.length > 0)
    ) {
      this._onTool(
        index,
        state.id,
        nameDelta,
        argumentsDelta,
        state.emittedName.length === 0,
      )
      state.emittedName = name
      state.emittedArguments = argumentsText
    }
  }

  private _emitParsedContent(
    partialMessage: Record<string, unknown> | null,
  ): boolean {
    const rawContent =
      partialMessage !== null && Object.hasOwn(partialMessage, 'content')
        ? partialMessage['content']
        : ''
    if (typeof rawContent !== 'string') {
      throw new AdapterError(
        'Tokenizer returned malformed partial content',
        502,
        'tokenizer_error',
      )
    }
    if (!rawContent.startsWith(this.lastText)) {
      throw new AdapterError(
        'Guest visible content changed during streaming',
        502,
        'invalid_model_output',
      )
    }
    const stopIdx = findEarliestStopIndex(rawContent, this._stopSequences)
    if (stopIdx >= 0) {
      this.stoppedBySequence = true
      this._emitTextDelta(rawContent.slice(0, stopIdx), true)
      return true
    }
    const safeLen =
      this._stopWindow === 0
        ? rawContent.length
        : Math.max(0, rawContent.length - this._stopWindow + 1)
    this._emitTextDelta(rawContent.slice(0, safeLen), true)
    return false
  }

  private async _emitRawTextProgress(
    current: readonly number[],
  ): Promise<boolean> {
    const visible = stripTrailingStopToken(current, this._adapter.stopTokenIds)
    const endThinkTokenId = this._adapter.endThinkTokenId
    if (
      this._promptOpensThink &&
      endThinkTokenId !== null &&
      !visible.includes(endThinkTokenId)
    ) {
      return false
    }
    const rawDecoded = (await this._incrementalDecode(visible)).replace(
      /\ufffd+$/u,
      '',
    )
    const [decoded, thinkDone] = stripThinking(
      rawDecoded,
      this._promptOpensThink,
      this._adapter.profile.thinkEndTag,
    )
    if (!thinkDone) {
      return false
    }
    const stopIdx = findEarliestStopIndex(decoded, this._stopSequences)
    if (stopIdx >= 0) {
      this.stoppedBySequence = true
      this._emitTextDelta(decoded.slice(0, stopIdx), this.canStreamText)
      return true
    }
    const safeLen =
      this._stopWindow === 0
        ? decoded.length
        : Math.max(0, decoded.length - this._stopWindow + 1)
    this._emitTextDelta(decoded.slice(0, safeLen), this.canStreamText)
    return false
  }

  getCachedDecode(visible: readonly number[]): string | null {
    if (
      this._decodedRawTokens !== null &&
      visible.length === this._decodedRawTokens.length &&
      hasTokenPrefix(visible, this._decodedRawTokens)
    ) {
      return this._decodedRawCache
    }
    return null
  }

  getCachedFinalParseChat(
    visible: readonly number[],
  ): Record<string, unknown> | null {
    const cached = this._cachedFinalParseChat
    if (
      cached !== null &&
      visible.length === cached.tokens.length &&
      hasTokenPrefix(visible, cached.tokens)
    ) {
      return cached.response
    }
    return null
  }

  private _recordFullDecode(visible: readonly number[], decoded: string): void {
    this._decodedRawCache = decoded
    this._decodedRawLen = visible.length
    this._decodedRawTokens = [...visible]
    if (visible.length <= INCREMENTAL_DECODE_MAX_WINDOW) {
      this._ctxStart = 0
      this._ctxLen = visible.length
      this._ctxText = decoded
    } else {
      this._ctxStart = -1
      this._ctxLen = 0
      this._ctxText = ''
    }
  }

  private _appendDecodedTokens(visible: readonly number[]): void {
    if (this._decodedRawTokens === null) {
      this._decodedRawTokens = [...visible]
    } else {
      for (let i = this._decodedRawLen; i < visible.length; i++) {
        this._decodedRawTokens.push(visible[i]!)
      }
    }
    this._decodedRawLen = visible.length
  }

  private async _tryExtendCachedWindow(
    visible: readonly number[],
  ): Promise<string | null> {
    const canReuseWindow =
      this._ctxStart >= 0 &&
      this._ctxLen === this._decodedRawLen &&
      visible.length - this._ctxStart <= INCREMENTAL_DECODE_MAX_WINDOW &&
      (this._ctxStart === 0 ||
        (this._ctxText.length > 0 &&
          this._decodedRawCache.endsWith(this._ctxText)))
    if (!canReuseWindow) {
      return null
    }
    const ctxFull = await this._adapter.decode(visible.slice(this._ctxStart))
    if (this._ctxStart === 0) {
      this._recordFullDecode(visible, ctxFull)
      return ctxFull
    }
    if (!ctxFull.startsWith(this._ctxText)) {
      return null
    }
    this._decodedRawCache += ctxFull.slice(this._ctxText.length)
    this._appendDecodedTokens(visible)
    this._ctxLen = visible.length
    this._ctxText = ctxFull
    return this._decodedRawCache
  }

  private async _trySlideContextWindow(
    visible: readonly number[],
  ): Promise<string | null> {
    if (
      this._decodedRawLen < INCREMENTAL_DECODE_MIN_TOKENS ||
      visible.length - this._decodedRawLen > INCREMENTAL_DECODE_MAX_DELTA
    ) {
      return null
    }
    const ctxStart = this._decodedRawLen - INCREMENTAL_DECODE_CTX_OVERLAP
    const ctxBase = await this._adapter.decode(
      visible.slice(ctxStart, this._decodedRawLen),
    )
    if (ctxBase.length === 0 || !this._decodedRawCache.endsWith(ctxBase)) {
      return null
    }
    const ctxFull = await this._adapter.decode(visible.slice(ctxStart))
    if (!ctxFull.startsWith(ctxBase)) {
      return null
    }
    this._decodedRawCache += ctxFull.slice(ctxBase.length)
    this._appendDecodedTokens(visible)
    this._ctxStart = ctxStart
    this._ctxLen = visible.length
    this._ctxText = ctxFull
    return this._decodedRawCache
  }

  private async _incrementalDecode(
    visible: readonly number[],
  ): Promise<string> {
    if (visible.length === 0) {
      return ''
    }
    const extendsCache =
      this._decodedRawTokens !== null &&
      hasTokenPrefix(visible, this._decodedRawTokens)
    if (extendsCache && visible.length === this._decodedRawLen) {
      return this._decodedRawCache
    }
    if (extendsCache && visible.length > this._decodedRawLen) {
      const extended = await this._tryExtendCachedWindow(visible)
      if (extended !== null) {
        return extended
      }
      if (
        this._ctxStart < 0 ||
        visible.length - this._ctxStart > INCREMENTAL_DECODE_MAX_WINDOW
      ) {
        const slid = await this._trySlideContextWindow(visible)
        if (slid !== null) {
          return slid
        }
      }
    }
    const decoded = await this._adapter.decode(visible)
    this._recordFullDecode(visible, decoded)
    return decoded
  }

  private _emitTextDelta(safeText: string, shouldEmit: boolean): void {
    if (!safeText.startsWith(this.lastText)) {
      return
    }
    const delta = safeText.slice(this.lastText.length)
    if (delta.length > 0 && shouldEmit && this._onText !== undefined) {
      this._onText(delta)
    }
    this.lastText = safeText
  }
}

export class MetalAdapter {
  readonly guestDir: string
  readonly context: number
  readonly modelPath: string | null
  readonly prefixCache: PrefixCacheManager
  readonly lock = new AsyncLock()
  readonly transactionLock = new AsyncLock()
  readonly maxConcurrentRequests: number

  lockTimeoutMs: number
  draftModelPath: string | null
  lastPromptOpensThink = false

  private readonly _batchExecutor:
    | ContinuousBatchExecutor<BatchCompletionRequest, number>
    | undefined
  private readonly _batchScheduler: ContinuousBatchScheduler<
    BatchCompletionRequest,
    number
  > | null
  private readonly _batchMultiReqSlots = new Map<
    string,
    BatchMultiReqSlotState
  >()
  private readonly _batchRequestCachedTokens = new Map<string, number>()
  private _batchSharedPrefixTokens: readonly number[] = []

  private readonly _explicitDraftModel: string | null
  private readonly _tokenizerBin: string | null
  private readonly _tokenizerSockPath: string | null
  private readonly _vocabCachePath: string | null
  private readonly _waitForStageFilePath: string | null
  private readonly _streamProgressFilePath: string | null
  private _lastStreamWaitCycles = 0
  private readonly _prefixReadyFilePath: string | null
  private readonly _prefixSlotsReadyFilePath: string | null
  private readonly _prefixWaitMaxMs: number
  private readonly _stageWaitTimeoutMs: number
  private readonly _startWarmGuest: boolean
  private readonly _deferWarmGuest: boolean
  private readonly _guestLauncherPath: string
  private readonly _devKvmPath: string | null
  private readonly _deadlineMs: number
  private readonly _tokenizerFactory:
    | ((executable: string, model: string) => Promise<TokenizerClient>)
    | undefined
  private readonly _spawnImpl: SpawnLike
  private readonly _env: NodeJS.ProcessEnv
  private readonly _stdoutWrite: (s: string) => void
  private readonly _stderrWrite: (s: string) => void
  private readonly _nodeBin: string
  private readonly _kvmBin: string | null | undefined
  private readonly _hasExplicitProfile: boolean
  private readonly _explicitElfSha256: string | null
  private readonly _explicitModelSha256: string | null
  private readonly _explicitMtpSha256: string | null
  private readonly _kvmFeatureOptions: Pick<
    MetalAdapterOptions,
    | 'repackCachePath'
    | 'repackInPlace'
    | 'repackQ4_0'
    | 'repackTile4'
    | 'snapshotCowPath'
    | 'snapshotSavePath'
  >
  private _kvmFeatureArgs: readonly string[]

  private readonly _explicitQuantProfile: string | null | undefined
  private readonly _explicitMtpQuant: string | null | undefined
  private _profile: ModelFamilyProfile
  private _vocabSize: number
  private _stopTokenIds: ReadonlySet<number>
  private _endoftextTokenId: number
  private _endoftextText: string
  private _endThinkTokenId: number | null

  private _tokenizer: TokenizerClient | TokenizerFn | null
  private _modelBytes = 0
  private _initialized = false
  private _closing = false
  private _persistentPrefixLoaded = false
  private _persistentRamSlotsLoaded = false
  private _prefixLoadPromise: Promise<void> | null = null
  private _prefixSlotsLoadPromise: Promise<void> | null = null
  private _prefixReadyWaitBudgetExhausted = false
  private _prefixSlotsWaitBudgetExhausted = false
  private readonly _prefixWaitCeilingWaiters = new Set<() => void>()
  private _bgHydrateTimer: ReturnType<typeof setImmediate> | null = null
  private _bgHydratePromise: Promise<void> | null = null
  private _bgHydrateSlotId: number | null = null
  private _tokenizerInitPromise: Promise<void> | null = null
  private _activeChild: ChildProcess | null = null
  private _warmProc: ChildProcess | null = null
  private _warmReader: LineReader | null = null
  private _warmSamplerFd: number | null = null
  private _warmSamplerPath: string | null = null
  private _warmShortlistWritten = false
  private _samplerIpcSockPath: string | null = null
  private _ownsSamplerIpcSock = false
  private _warmVcpus: number | null = null
  private _warmIsa: string | null = null
  private readonly _warmBootLock = new AsyncLock()
  private _warmBootPromise: Promise<void> | null = null

  private _pendingHintTokens: number[] = []
  private _pendingHintKey: string | null = null
  private _pendingClearHints = false
  private _lastSentHintKey = ''
  private _activeDraftHints: number[][] = []
  private readonly _hintSequencesCache = new Map<string, number[][]>()

  private readonly _templateCache = new Map<string, TemplateCacheEntry>()
  private _activeTokenizerTemplateKey: string | null = null
  private _activeTokenizerHasGrammarOrTools = false
  private _lastTokenizeStatePreserved = false
  private readonly _staticProbeCache = new Map<string, number[]>()
  private _lastStaticProbeClobberedState = false

  private _pendingReasoningBudget = 0
  private _pendingEndThinkToken = 0

  private _cachedElfSha256: string | null = null
  private _cachedModelSha256: string | null = null
  private _cachedMtpSha256: string | null | undefined = undefined
  private _lastPromptText = ''
  private _lastIsa: string | null = null
  private _lastProof: InferenceReceipt | null = null
  private readonly _rooflineRecords: RooflineCallRecord[] = []
  private _rooflineSeq = 0
  private _pendingDiffTrie: Uint8Array | null = null
  private _diffTrieWritten = false
  private readonly _diffTrieCache = new Map<string, Uint8Array>()
  private readonly _sessionDiffTrie = new SessionDiffTrieMemory()
  private _warmMtpReady = false
  private _warmFusedMultiReqFailed = false
  private _warmDirectPrefillFailed = false
  private _warmDirectPrefillExtFailed = false
  private _batchDiffTrieHits = 0
  private _batchDiffTrieDrafted = 0

  static resolveDraftModelPath(
    guestDir: string,
    draftModel: string | null | undefined = null,
    env: NodeJS.ProcessEnv = process.env,
  ): string | null {
    if ((env['AIAH_METAL_DISABLE_DRAFT'] ?? '').toLowerCase() === 'true') {
      return null
    }
    if (draftModel !== null && draftModel !== undefined) {
      return isRegularFile(draftModel) ? draftModel : null
    }
    const mtpCandidate = join(guestDir, 'mtp.bin')
    if (isRegularFile(mtpCandidate)) {
      return mtpCandidate
    }
    const draftCandidate = join(guestDir, 'draft.gguf')
    if (isRegularFile(draftCandidate)) {
      return draftCandidate
    }
    return null
  }

  static async create(options: MetalAdapterOptions): Promise<MetalAdapter> {
    const adapter = new MetalAdapter(options)
    try {
      await adapter.init()
      return adapter
    } catch (error: unknown) {
      await adapter.close()
      throw error
    }
  }

  constructor(options: MetalAdapterOptions) {
    this._env = options.env ?? process.env
    this.guestDir = options.guestDir
    this.context = options.context ?? DEFAULT_CONTEXT
    this.modelPath = options.model ?? null
    this._explicitDraftModel = options.draftModel ?? null
    this.draftModelPath = MetalAdapter.resolveDraftModelPath(
      this.guestDir,
      this._explicitDraftModel,
      this._env,
    )
    this._tokenizerBin = options.tokenizerBin ?? null
    this._tokenizerSockPath = resolveTokenizerSockPath(options, this._env)
    this._vocabCachePath = resolveVocabCachePath(options, this._env)
    this._tokenizer = options.tokenizer ?? null
    this._tokenizerFactory = options.tokenizerFactory
    this._waitForStageFilePath = options.waitForStageFile ?? null
    this._streamProgressFilePath = options.streamProgressFile ?? null
    this._prefixReadyFilePath = resolvePrefixReadyFile(options, this._env)
    this._prefixSlotsReadyFilePath = resolvePrefixSlotsReadyFile(
      options,
      this._env,
    )
    this._prefixWaitMaxMs = resolvePrefixWaitMaxMs(options, this._env)
    this._startWarmGuest = options.startWarmGuest ?? false
    this._deferWarmGuest = options.deferWarmGuest ?? false
    const timing = resolveTimingConfig(options)
    this._stageWaitTimeoutMs = timing.stageWaitTimeoutMs
    this.lockTimeoutMs = timing.lockTimeoutMs
    this._guestLauncherPath = timing.guestLauncherPath
    this._deadlineMs = timing.deadlineMs
    const io = resolveRuntimeIo(options, this._env)
    this._spawnImpl = io.spawnImpl
    this._stdoutWrite = io.stdoutWrite
    this._stderrWrite = io.stderrWrite
    this._nodeBin = io.nodeBin
    this._kvmBin = options.kvmBin
    this._devKvmPath = resolveDevKvmPath(options)
    const digests = resolveExplicitProofDigests(options, this._env)
    this._explicitElfSha256 = digests.elfSha256
    this._explicitModelSha256 = digests.modelSha256
    this._explicitMtpSha256 = digests.mtpSha256
    const initialProfile = resolveInitialProfile(options, this._env)
    this._hasExplicitProfile = initialProfile.hasExplicitProfile
    this._explicitQuantProfile = initialProfile.quantProfile
    this._explicitMtpQuant = initialProfile.mtpQuant
    this._profile = initialProfile.profile
    this._kvmFeatureOptions = {
      snapshotCowPath: options.snapshotCowPath,
      snapshotSavePath: options.snapshotSavePath,
      repackTile4: options.repackTile4,
      repackQ4_0: options.repackQ4_0,
      repackInPlace: options.repackInPlace,
      repackCachePath: options.repackCachePath,
    }
    this._kvmFeatureArgs = resolveWarmKvmFeatureArgs(
      this._kvmFeatureOptions,
      this._env,
      this._profile.id,
    )
    this._vocabSize = this._profile.vocabSize
    this._stopTokenIds = this._profile.defaultStopTokenIds
    this._endoftextTokenId = this._profile.defaultEndoftextTokenId
    this._endoftextText = this._profile.defaultEndoftextText
    this._endThinkTokenId = this._profile.defaultEndThinkTokenId

    this.prefixCache = new PrefixCacheManager({
      context: this.context,
      profile: this._profile,
      vocabSize: this._vocabSize,
      modelPath: this.modelPath,
      prefixCacheDir: resolvePrefixCacheDir(options, this._env),
      prefixSlotsCacheDir: resolvePrefixSlotsCacheDir(options, this._env),
      asyncPersist: options.asyncPersist ?? false,
      streamingWeights: this._streamProgressFilePath !== null,
      canUseWarmGuest: () => this.canUseWarmGuest(),
      isMtpActive: () => this.isMtpActive(),
      warmBridge: this._createWarmBridge(),
    })
    this.maxConcurrentRequests = resolveMaxConcurrentRequests(
      options,
      this._env,
    )
    this._batchExecutor = options.batchExecutor
    this._batchScheduler = this._createBatchScheduler(options)
    this._applyTokenizerModelInfo()
  }

  private _createBatchScheduler(
    options: MetalAdapterOptions,
  ): ContinuousBatchScheduler<BatchCompletionRequest, number> | null {
    if (this.maxConcurrentRequests <= 1) {
      return null
    }
    return new ContinuousBatchScheduler<BatchCompletionRequest, number>(
      {
        executeWave: batch => this.executeBatchWave(batch),
        onSlotRelease: (handle, reason) =>
          this._onBatchSlotRelease(handle, reason),
      },
      {
        maxBatchSize: this.maxConcurrentRequests,
        maxQueueSize: resolveBatchQueueSize(options, this._env),
        coalesceWindowMs: resolveBatchCoalesceWindowMs(options, this._env),
        onWave: options.onBatchWave,
      },
    )
  }

  get batchScheduler(): ContinuousBatchScheduler<
    BatchCompletionRequest,
    number
  > | null {
    return this._batchScheduler
  }

  getBatchTelemetry(): ContinuousBatchTelemetry | null {
    return this._batchScheduler?.getTelemetry() ?? null
  }

  get lastProof(): InferenceReceipt | null {
    return this._lastProof
  }

  getRooflineRecords(): readonly RooflineCallRecord[] {
    return [...this._rooflineRecords]
  }

  getRooflineStepSummary(options?: RooflineSummaryOptions): string {
    const isa = this._lastIsa ?? this._warmIsa ?? undefined
    const proof = this._lastProof
    return renderRooflineStepSummary(this._rooflineRecords, {
      modelName: this._profile.id,
      ...(isa !== undefined ? { isa } : {}),
      ...(proof !== null
        ? {
            proofReceiptSha256: proof.receiptSha256,
            proofHeader: formatProofHeader(proof),
          }
        : {}),
      ...options,
    })
  }

  get sessionDiffTrieSize(): number {
    return this._sessionDiffTrie.size
  }

  async buildDiffTrieForPrompt(
    promptText: string,
    responseFormat?: ResponseFormat | null,
  ): Promise<Uint8Array | null> {
    const hasJsonSchema =
      responseFormat !== undefined &&
      responseFormat !== null &&
      responseFormat.type === 'json_schema'
    if (
      this._isDiffTrieDisabled() ||
      (!looksLikeCodeOrDiff(promptText) && !hasJsonSchema)
    ) {
      return null
    }
    const cacheKey = createHash('sha256')
      .update(promptText, 'utf8')
      .update('\0')
      .update(hasJsonSchema ? JSON.stringify(responseFormat) : '', 'utf8')
      .digest('hex')
    let packed = this._diffTrieCache.get(cacheKey) ?? null
    if (packed !== null) {
      return packed
    }
    const sessionSeeds = this._sessionDiffTrie.getSeedCandidates()
    const candidates = extractDiffTrieCandidates(
      promptText,
      DIFF_TRIE_MAX_CANDIDATES,
      responseFormat,
      sessionSeeds,
    )
    if (candidates.length === 0) {
      return null
    }
    packed = await this._buildDiffTrieForCandidates(candidates)
    if (packed === null) {
      return null
    }
    this._storeDiffTrieCache(cacheKey, packed)
    return packed
  }

  async prepareDiffTrieForPrompt(
    promptText: string,
    responseFormat?: ResponseFormat | null,
  ): Promise<Uint8Array | null> {
    const packed = await this.buildDiffTrieForPrompt(promptText, responseFormat)
    if (packed === null) {
      this._clearPendingDiffTrie()
      return null
    }
    this._pendingDiffTrie = packed
    this._writeDiffTrieToWarmShm(packed)
    return packed
  }

  private _isDiffTrieDisabled(): boolean {
    const raw = (this._env['AIAH_METAL_DISABLE_DIFF_TRIE'] ?? '').toLowerCase()
    return raw === '1' || raw === 'true'
  }

  private _clearPendingDiffTrie(): void {
    this._pendingDiffTrie = null
    if (this._warmSamplerFd !== null && this._diffTrieWritten) {
      try {
        pwriteAllSync(
          this._warmSamplerFd,
          Buffer.alloc(DIFF_TRIE_HEADER_BYTES),
          SAMPLER_SYNC_BYTES + SAMPLER_DIFF_TRIE_OFFSET,
        )
        this._diffTrieWritten = false
      } catch {}
    }
  }

  private _writeDiffTrieToWarmShm(packed: Uint8Array): void {
    if (
      this._warmSamplerFd === null ||
      packed.byteLength === 0 ||
      packed.byteLength > SAMPLER_DIFF_TRIE_MAX_BYTES
    ) {
      return
    }
    try {
      pwriteAllSync(
        this._warmSamplerFd,
        packed,
        SAMPLER_SYNC_BYTES + SAMPLER_DIFF_TRIE_OFFSET,
      )
      this._diffTrieWritten = true
    } catch {}
  }

  private _storeDiffTrieCache(key: string, buf: Uint8Array): void {
    this._diffTrieCache.delete(key)
    if (this._diffTrieCache.size >= DIFF_TRIE_CACHE_MAX_ENTRIES) {
      const oldest = this._diffTrieCache.keys().next().value
      if (oldest !== undefined) {
        this._diffTrieCache.delete(oldest)
      }
    }
    this._diffTrieCache.set(key, buf)
  }

  private async _buildDiffTrieForCandidates(
    candidates: readonly string[],
  ): Promise<Uint8Array | null> {
    if (this._tokenizer === null) {
      return null
    }
    try {
      let seqs = await this._tokenizeHintFragmentsBatched(candidates)
      if (seqs === null) {
        seqs = await this._tokenizeHintFragmentsIndividually(
          candidates.slice(0, DIFF_TRIE_INDIVIDUAL_CAP),
        )
      }
      if (seqs === null || seqs.length === 0) {
        return null
      }
      const packed = packDiffTrieBuffer(seqs, SAMPLER_DIFF_TRIE_MAX_BYTES)
      return packed.byteLength <= SAMPLER_DIFF_TRIE_MAX_BYTES ? packed : null
    } catch {
      return null
    }
  }

  get profile(): ModelFamilyProfile {
    return this._profile
  }

  get modelFamily(): ModelFamilyProfile['id'] {
    return this._profile.id
  }

  get vocabSize(): number {
    return this._vocabSize
  }

  get stopTokenIds(): ReadonlySet<number> {
    return this._stopTokenIds
  }

  get endoftextTokenId(): number {
    return this._endoftextTokenId
  }

  get endoftextText(): string {
    return this._endoftextText
  }

  get endThinkTokenId(): number | null {
    return this._endThinkTokenId
  }

  get warmGuestAlive(): boolean {
    return this._warmProc !== null && !isChildExited(this._warmProc)
  }

  get warmVcpus(): number | null {
    return this._warmVcpus
  }

  get warmIsa(): string | null {
    return this._warmIsa
  }

  get samplerIpcSockPath(): string | null {
    return this._samplerIpcSockPath
  }

  get lastCachedTokens(): number {
    return this.prefixCache.lastCachedTokens
  }

  set lastCachedTokens(value: number) {
    this.prefixCache.lastCachedTokens = value
  }

  get highRamPath(): string | null {
    return this.prefixCache.highRamPath
  }

  get highRamFd(): number | null {
    return this.prefixCache.highRamFd
  }

  async init(options?: MetalAdapterInitOptions): Promise<void> {
    if (this._initialized) {
      return
    }
    if (this.modelPath === null) {
      this._initialized = true
      return
    }
    const startWarmDuringInit =
      this._startWarmGuest && !(options?.deferWarmGuest ?? this._deferWarmGuest)
    this._refreshModelMetadata(this.modelPath)
    this._allocateHighRam()
    try {
      if (
        this._waitForStageFilePath !== null &&
        this._waitForStageFilePath.length > 0
      ) {
        await this._initWithStageWait(
          this.modelPath,
          this._waitForStageFilePath,
          startWarmDuringInit,
        )
      } else {
        await this._initWithoutStageWait(startWarmDuringInit)
      }
      this._initialized = true
    } catch (error: unknown) {
      await this._cleanupFailedInit()
      throw error
    }
  }

  isMtpActive(): boolean {
    if (
      this._profile.mtp === null ||
      this.draftModelPath === null ||
      this.draftModelPath.length === 0
    ) {
      return false
    }
    if (
      (this._env['AIAH_METAL_DISABLE_DRAFT'] ?? '').toLowerCase() === 'true'
    ) {
      return false
    }
    return (
      basename(this.draftModelPath).endsWith('mtp.bin') &&
      isRegularFile(this.draftModelPath)
    )
  }

  canUseWarmGuest(): boolean {
    if ((this._env['AIAH_METAL_WARM_GUEST'] ?? '1') === '0') {
      return false
    }
    if ((this._env['AIAH_METAL_VMM'] ?? '') === 'qemu') {
      return false
    }
    if (this.modelPath === null || this.prefixCache.highRamPath === null) {
      return false
    }
    const kvmBin = this._resolveKvmBin()
    if (kvmBin === null || !isExecutableFile(kvmBin)) {
      return false
    }
    if (this._devKvmPath !== null && !existsSync(this._devKvmPath)) {
      return false
    }
    return isRegularFile(join(this.guestDir, 'aiah-metal.elf'))
  }

  startWarmGuestBackground(): Promise<void> | null {
    if (this._closing || !this.canUseWarmGuest()) {
      return null
    }
    if (this._warmBootPromise !== null) {
      return this._warmBootPromise
    }
    if (this.warmGuestAlive) {
      return null
    }
    const promise = this._ensureWarmGuest()
      .then(() => undefined)
      .catch((error: unknown) => {
        this._stderrWrite(
          `metal-warm-preboot-failed error=${formatErrorMessage(error)}\n`,
        )
      })
      .finally(() => {
        if (this._warmBootPromise === promise) {
          this._warmBootPromise = null
        }
      })
    this._warmBootPromise = promise
    return promise
  }

  invalidatePrefixCache(): void {
    this.prefixCache.invalidate()
    this._sessionDiffTrie.clear()
  }

  async close(): Promise<void> {
    this._closing = true
    this._batchScheduler?.close()
    this._batchRequestCachedTokens.clear()
    this._sessionDiffTrie.clear()
    this._notifyPrefixWaitCeilingWaiters()
    this._cancelScheduledBackgroundHydration()
    await this._awaitBackgroundHydration()
    await this.prefixCache.joinPersist()
    await this._awaitWarmBootTimeout()
    await this._closeWarmGuest()
    if (this._activeChild !== null) {
      killChildGroup(this._activeChild, 'SIGKILL')
      this._activeChild = null
    }
    if (isTokenizerClient(this._tokenizer)) {
      try {
        await this._tokenizer.close()
      } catch {}
    }
    this._tokenizer = null
    if (this._ownsSamplerIpcSock) {
      safeUnlinkSync(this._samplerIpcSockPath)
    }
    this._samplerIpcSockPath = null
    this._ownsSamplerIpcSock = false
    this.prefixCache.invalidate()
    this._releaseHighRam()
  }

  async tokenizerRequest(
    op: string,
    payload: Record<string, unknown>,
  ): Promise<Record<string, unknown>> {
    if (isTokenizerClient(this._tokenizer)) {
      return this._tokenizer.request({ op, ...payload })
    }
    if (typeof this._tokenizer === 'function') {
      return this._tokenizer(op, payload)
    }
    throw new AdapterError(
      'Tokenizer is not initialized',
      502,
      'tokenizer_error',
    )
  }

  async tokenizePrompt(
    messages: unknown,
    responseFormat: unknown = null,
    tools: readonly NormalizedTool[] | null = null,
    toolChoice: string | null = null,
    parallelToolCalls = true,
    preserveState = false,
    prewarmGrammar = false,
  ): Promise<number[]> {
    this._lastTokenizeStatePreserved = false
    const templatePayload = buildTemplatePayload(
      messages,
      responseFormat,
      tools,
      toolChoice,
      parallelToolCalls,
    )
    const rawPayload = templatePayload as unknown as Record<string, unknown>
    const templateKey = isTokenizerClient(this._tokenizer)
      ? stableStringify(templatePayload)
      : null
    const cached = this._lookupCachedTemplateTokens(
      templateKey,
      preserveState,
      prewarmGrammar,
    )
    if (cached !== null) {
      return cached
    }
    const requestPayload = buildApplyTemplateRequestPayload(
      rawPayload,
      preserveState,
      prewarmGrammar,
    )
    const applied = await this._applyPromptTemplate(
      requestPayload,
      !preserveState,
    )
    const tokens = applied.tokens ?? (await this._fetchFallbackPromptTokens())
    this._recordAppliedTemplateState({
      templateKey,
      rawPayload,
      tokens,
      promptText: applied.promptText,
      opensThink: applied.opensThink,
      preserveState,
      statePreserved:
        preserveState && (applied.statePreserved || applied.tokens !== null),
      prewarmGrammar,
    })
    return tokens
  }

  private _recordAppliedTemplateState(params: {
    readonly templateKey: string | null
    readonly rawPayload: Record<string, unknown>
    readonly tokens: readonly number[]
    readonly promptText: string
    readonly opensThink: boolean
    readonly preserveState: boolean
    readonly statePreserved: boolean
    readonly prewarmGrammar: boolean
  }): void {
    const hasGrammarOrTools = templateHasGrammarOrTools(params.rawPayload)
    if (!params.preserveState) {
      this._activeTokenizerTemplateKey = params.templateKey
      this._activeTokenizerHasGrammarOrTools = hasGrammarOrTools
    } else if (!params.statePreserved) {
      this._activeTokenizerTemplateKey = null
      this._activeTokenizerHasGrammarOrTools = true
    }
    if (params.templateKey !== null) {
      this._setTemplateCacheEntry(params.templateKey, {
        tokens: [...params.tokens],
        promptText: params.promptText,
        opensThink: params.opensThink,
        hasGrammarOrTools,
        grammarPrewarmed: params.prewarmGrammar || !hasGrammarOrTools,
      })
    }
    this._lastTokenizeStatePreserved = params.statePreserved
  }

  private _setTemplateCacheEntry(
    templateKey: string,
    entry: TemplateCacheEntry,
  ): void {
    this._templateCache.delete(templateKey)
    if (this._templateCache.size >= TEMPLATE_CACHE_MAX_ENTRIES) {
      const oldestKey = this._templateCache.keys().next().value
      if (oldestKey !== undefined) {
        this._templateCache.delete(oldestKey)
      }
    }
    this._templateCache.set(templateKey, entry)
  }

  private _lookupCachedTemplateTokens(
    templateKey: string | null,
    preserveState: boolean,
    prewarmGrammar: boolean,
  ): number[] | null {
    if (templateKey === null) {
      return null
    }
    const entry = this._templateCache.get(templateKey)
    if (entry === undefined) {
      return null
    }
    if (preserveState) {
      this._templateCache.delete(templateKey)
      this._templateCache.set(templateKey, entry)
      this._lastTokenizeStatePreserved = true
      return [...entry.tokens]
    }
    const isActiveExact = templateKey === this._activeTokenizerTemplateKey
    const needsGrammarPrewarm =
      prewarmGrammar && entry.hasGrammarOrTools && !entry.grammarPrewarmed
    const isPurePlainChat =
      !prewarmGrammar &&
      !entry.hasGrammarOrTools &&
      !this._activeTokenizerHasGrammarOrTools &&
      this._activeTokenizerTemplateKey !== null
    if ((!isActiveExact || needsGrammarPrewarm) && !isPurePlainChat) {
      return null
    }
    this._templateCache.delete(templateKey)
    this._templateCache.set(templateKey, entry)
    this.lastPromptOpensThink = entry.opensThink
    this._lastPromptText = entry.promptText
    return [...entry.tokens]
  }

  private async _fetchFallbackPromptTokens(): Promise<number[]> {
    const encoded = await this.tokenizerRequest('prompt-tokens', {})
    const parsed = parseOptionalPromptTokens(encoded['tokens'])
    if (parsed === null) {
      throw new AdapterError(
        'Tokenizer helper returned invalid token IDs',
        502,
        'tokenizer_error',
      )
    }
    return parsed
  }

  async promptTokens(body: unknown): Promise<number> {
    if (!isRecord(body)) {
      throw new AdapterError('Request body must be a JSON object')
    }
    const messages = body['messages']
    if (!Array.isArray(messages)) {
      throw new AdapterError('messages must be a list')
    }
    const acquired = await this.transactionLock.acquire(this.lockTimeoutMs)
    if (!acquired) {
      throw new AdapterError('The metal guest is busy', 503, 'server_busy')
    }
    try {
      const tools = normalizeTools(body['tools'])
      const rawChoice = Object.hasOwn(body, 'tool_choice')
        ? body['tool_choice']
        : 'auto'
      const choice = normalizeToolChoice(tools, rawChoice)
      const parallel = Object.hasOwn(body, 'parallel_tool_calls')
        ? body['parallel_tool_calls']
        : true
      if (typeof parallel !== 'boolean') {
        throw new AdapterError('parallel_tool_calls must be a boolean')
      }
      const responseFormat = body['response_format'] ?? null
      const prewarmGrammar = responseFormat !== null || tools.length > 0
      const tokens = await this.tokenizePrompt(
        messages,
        responseFormat,
        tools,
        choice,
        parallel,
        false,
        prewarmGrammar,
      )
      return tokens.length
    } finally {
      this.transactionLock.release()
    }
  }

  async decode(tokens: readonly number[]): Promise<string> {
    const result = await this.tokenizerRequest('detokenize', {
      tokens: [...tokens],
    })
    const content = result['content']
    if (typeof content !== 'string') {
      throw new AdapterError(
        'Tokenizer helper did not return decoded text',
        502,
        'tokenizer_error',
      )
    }
    return content
  }

  async staticPrefixCheckpoint(
    messages: unknown,
    responseFormat: unknown = null,
    tools: readonly NormalizedTool[] | null = null,
    toolChoice: string | null = null,
    parallelToolCalls = true,
    fullTokens: readonly number[] | null = null,
  ): Promise<number> {
    this._lastStaticProbeClobberedState = false
    if (!Array.isArray(messages) || messages.length === 0) {
      return 0
    }
    const leadingMessages = this._extractLeadingSystemMessages(messages)
    const hasTools = tools !== null && tools.length > 0
    const hasFormat = responseFormat !== null && responseFormat !== undefined
    if (leadingMessages.length === 0 && !hasTools && !hasFormat) {
      return 0
    }
    const probeMessages = [...leadingMessages, { role: 'user', content: '' }]
    const staticTokens = await this._resolveStaticProbeTokens(
      probeMessages,
      responseFormat,
      tools,
      toolChoice,
      parallelToolCalls,
    )
    if (staticTokens === null) {
      return 0
    }
    const resolvedFull =
      fullTokens ??
      (await this.tokenizePrompt(
        messages,
        responseFormat,
        tools,
        toolChoice,
        parallelToolCalls,
      ))
    return alignStaticCheckpoint(
      staticTokens,
      resolvedFull,
      this._profile.prefixCheckpointTokens,
    )
  }

  async generate(
    tokens: readonly number[],
    count: number,
    options: GenerateOptions = {},
  ): Promise<number[]> {
    if (tokens.length + count - 1 > this.context) {
      throw new AdapterError(
        `Request exceeds the ${this.context}-token guest context`,
        400,
        'context_length_exceeded',
      )
    }
    if (!this.lock.tryAcquire()) {
      throw new AdapterError('The metal guest is busy', 503, 'server_busy')
    }
    const ctx = this._createGenerateContext(tokens, count, options)
    let deadlineTimer: ReturnType<typeof setTimeout> | null = null
    let cleanupCancel: (() => void) | null = null
    try {
      const hints = this._consumePendingHints()
      if (ctx.useWarm) {
        await this._prepareWarmRun(ctx, hints)
      } else {
        await this._prepareColdRun(ctx, hints.activeHints)
      }
      this._activeChild = ctx.proc
      cleanupCancel = this._attachCancelMonitor(ctx, options.signal)
      deadlineTimer = this._startDeadlineTimer(ctx)
      await this._sendRunTrigger(ctx)
      await this._runGuestOutputLoop(ctx)
      return await this._finalizeGenerateRun(ctx, deadlineTimer)
    } catch (error: unknown) {
      return await this._handleGenerateError(ctx, error)
    } finally {
      cleanupCancel?.()
      if (deadlineTimer !== null) {
        clearTimeout(deadlineTimer)
      }
      if (!ctx.useWarm) {
        ctx.reader?.close()
      }
      this._activeChild = null
      this._emitTelemetry(ctx)
      safeUnlinkSync(ctx.samplerPath)
      this.lock.release()
      if (!this.transactionLock.locked) {
        this._scheduleBackgroundRamSlotHydration()
      }
    }
  }

  async completion(
    body: unknown,
    callbacks?: CompletionCallbacks,
  ): Promise<CompletionResult> {
    if (this._batchScheduler !== null) {
      return await this._completionBatched(body, callbacks)
    }
    const acquired = await this.transactionLock.acquire(this.lockTimeoutMs)
    if (!acquired) {
      throw new AdapterError('The metal guest is busy', 503, 'server_busy')
    }
    if (this.prefixCache.isMachineInFlight()) {
      this.invalidatePrefixCache()
    }
    try {
      const result = await this._completion(body, callbacks)
      if (this.prefixCache.isMachineInFlight()) {
        await this.prefixCache.commitPrefixCache()
      }
      return result
    } catch (error: unknown) {
      await this._handleCompletionError(error)
      throw error
    } finally {
      this.transactionLock.release()
      this._scheduleBackgroundRamSlotHydration()
    }
  }

  private _writeWarmMultiReqExts(
    samplerFd: number,
    packet: MultiReqWaveInput,
  ): void {
    const isDirectSpecExt =
      packet.op === MULTIREQ_OP_RUN_LOCKSTEP_SPEC &&
      packet.tokenCounts !== undefined &&
      packet.tokenCounts.length > 0 &&
      packet.tokenCounts.every(
        cnt => (cnt & MULTIREQ_TOK_FLAG_DIRECT_COMMIT) !== 0,
      )
    if (
      (packet.op === MULTIREQ_OP_PREFILL_SHARED || isDirectSpecExt) &&
      packet.tokens !== undefined &&
      packet.tokens.length > MULTIREQ_MAX_TOKENS
    ) {
      const prefillExt = encodeMultiReqPrefillExt(packet.tokens)
      pwriteAllSync(
        samplerFd,
        prefillExt,
        SAMPLER_SYNC_BYTES +
          SAMPLER_MULTIREQ_OFFSET +
          MULTIREQ_PREFILL_EXT_OFFSET,
      )
    }
    if (packet.op === MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP) {
      const acOffset =
        SAMPLER_SYNC_BYTES +
        SAMPLER_MULTIREQ_OFFSET +
        MULTIREQ_AUTOCOMMIT_EXT_OFFSET
      pwriteAllSync(
        samplerFd,
        packet.autoCommit !== undefined
          ? encodeMultiReqAutoCommitExt(packet.autoCommit)
          : Buffer.alloc(4),
        acOffset,
      )
    }
  }

  private _readWarmMultiReqExts(
    samplerFd: number,
    packet: MultiReqWaveInput,
    decoded: MultiReqWaveOutput,
  ): MultiReqWaveOutput {
    if (
      packet.op === MULTIREQ_OP_RUN_LOCKSTEP_SPEC &&
      decoded.status === MULTIREQ_STATUS_DONE &&
      decoded.totalTokens > MULTIREQ_MAX_TOKENS
    ) {
      const extraCount =
        Math.min(decoded.totalTokens, MULTIREQ_MAX_DIRECT_TOKENS) -
        MULTIREQ_MAX_TOKENS
      const extBytes = extraCount * 4
      const tokExtRaw = preadExactSync(
        samplerFd,
        extBytes,
        SAMPLER_SYNC_BYTES +
          SAMPLER_MULTIREQ_OFFSET +
          MULTIREQ_PREFILL_EXT_OFFSET,
      )
      const argmaxExtRaw = preadExactSync(
        samplerFd,
        extBytes,
        SAMPLER_SYNC_BYTES +
          SAMPLER_MULTIREQ_OFFSET +
          MULTIREQ_ARGMAX_EXT_OFFSET,
      )
      const tokView = new DataView(
        tokExtRaw.buffer,
        tokExtRaw.byteOffset,
        tokExtRaw.byteLength,
      )
      const argmaxView = new DataView(
        argmaxExtRaw.buffer,
        argmaxExtRaw.byteOffset,
        argmaxExtRaw.byteLength,
      )
      const extraTokens: number[] = []
      const extraArgmax: number[] = []
      for (let i = 0; i < extraCount; i++) {
        extraTokens.push(tokView.getUint32(i * 4, true))
        extraArgmax.push(argmaxView.getUint32(i * 4, true))
      }
      return {
        ...decoded,
        tokens: [...decoded.tokens, ...extraTokens],
        argmaxOut: [...decoded.argmaxOut, ...extraArgmax],
      }
    }
    if (
      packet.op === MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP &&
      packet.autoCommit !== undefined
    ) {
      const acRaw = preadExactSync(
        samplerFd,
        MULTIREQ_AUTOCOMMIT_EXT_BYTES,
        SAMPLER_SYNC_BYTES +
          SAMPLER_MULTIREQ_OFFSET +
          MULTIREQ_AUTOCOMMIT_EXT_OFFSET,
      )
      const acOut = decodeMultiReqAutoCommitExt(acRaw, decoded.nReqs)
      if (acOut.autoCommitted) {
        return {
          ...decoded,
          autoCommitted: true,
          autoAcceptCounts: acOut.acceptCountsOut,
        }
      }
    }
    return decoded
  }

  async runWarmMultiReqWave(
    packet: MultiReqWaveInput,
  ): Promise<MultiReqWaveOutput> {
    const acquired = await this.lock.acquire(this.lockTimeoutMs)
    if (!acquired) {
      throw new AdapterError('The metal guest is busy', 503, 'server_busy')
    }
    try {
      await this.prefixCache.joinPersist()
      const { proc, reader } = await this._ensureWarmGuest()
      const samplerFd = this._warmSamplerFd
      const stdin = proc.stdin
      if (samplerFd === null || stdin === null) {
        throw new AdapterError(
          'Warm guest sampler file is unavailable',
          502,
          'guest_error',
        )
      }
      const encoded = encodeMultiReqPacket({
        ...packet,
        status: packet.status ?? MULTIREQ_STATUS_PENDING,
      })
      this._writeWarmMultiReqExts(samplerFd, packet)
      pwriteAllSync(
        samplerFd,
        encoded,
        SAMPLER_SYNC_BYTES + SAMPLER_MULTIREQ_OFFSET,
      )
      const sentinelReq = Buffer.alloc(56)
      sentinelReq.writeUInt32LE(MULTIREQ_PERSISTENT_SENTINEL >>> 0, 0)
      pwriteAllSync(samplerFd, sentinelReq, PERSISTENT_REQ_BYTES)
      await writeStdinAsync(stdin, 'go\n')
      await this._waitForWarmMultiReqReady(reader)
      const raw = preadExactSync(
        samplerFd,
        SAMPLER_MULTIREQ_PACKET_BYTES,
        SAMPLER_SYNC_BYTES + SAMPLER_MULTIREQ_OFFSET,
      )
      return this._readWarmMultiReqExts(
        samplerFd,
        packet,
        decodeMultiReqPacket(raw),
      )
    } finally {
      this.lock.release()
    }
  }

  private async _waitForWarmMultiReqReady(reader: LineReader): Promise<void> {
    const abort = new AbortController()
    const timer = setTimeout(() => {
      abort.abort(new Error('deadline'))
    }, this._deadlineMs)
    try {
      while (true) {
        let line: string | null
        try {
          line = await reader.readLine(undefined, abort.signal)
        } catch (error: unknown) {
          if (abort.signal.aborted) {
            await this._closeWarmGuest()
            throw new AdapterError(
              'Warm guest timed out during multi-request wave',
              504,
              'timeout',
            )
          }
          throw error
        }
        if (line === null) {
          await this._closeWarmGuest()
          throw new AdapterError(
            'Warm guest exited during multi-request wave',
            502,
            'guest_error',
          )
        }
        const trimmed = line.trim()
        if (trimmed === 'request-done' || trimmed === 'guest-ready') {
          return
        }
        if (DIAGNOSTIC_LINES.has(trimmed)) {
          this._stderrWrite(`${trimmed}\n`)
        }
      }
    } finally {
      clearTimeout(timer)
    }
  }

  protected async executeBatchWave(
    batch: ReadonlyArray<BatchSlotHandle<BatchCompletionRequest>>,
  ): Promise<ReadonlyArray<BatchStepResult<number>>> {
    if (this._batchExecutor !== undefined) {
      return await this._batchExecutor.executeWave(batch)
    }
    const hasFallbackReq = batch.some(h =>
      requiresBatchFallbackForSampler(h.request.validated),
    )
    const activeMultiReq = batch.filter(h =>
      this._batchMultiReqSlots.has(h.requestId),
    )
    if (this.canUseWarmGuest()) {
      if (!hasFallbackReq && (batch.length > 1 || activeMultiReq.length > 0)) {
        return await this._executeBatchWaveMultiReq(batch)
      }
      if (hasFallbackReq && activeMultiReq.length > 0) {
        return await this._executeMixedActiveMultiReqAndFallback(
          batch,
          activeMultiReq,
        )
      }
    }
    return await this._executeBatchWaveFallback(batch)
  }

  private async _runMultiReqChecked(
    packet: MultiReqWaveInput,
    label: string,
  ): Promise<MultiReqWaveOutput> {
    const out = await this.runWarmMultiReqWave(packet)
    if (out.status !== MULTIREQ_STATUS_DONE || out.nanMask !== 0) {
      throw new AdapterError(
        `Warm guest multi-request ${label} failed (status=${out.status}, nanMask=${out.nanMask})`,
        502,
        'guest_error',
      )
    }
    return out
  }

  private _effectivePromptTokens(
    handle: BatchSlotHandle<BatchCompletionRequest>,
  ): readonly number[] {
    return handle.request.tokens.length > 0
      ? handle.request.tokens
      : [this._endoftextTokenId]
  }

  private async _prefillSharedPrefixSlot0(
    prefixTokens: readonly number[],
    startOffset = 0,
  ): Promise<void> {
    if (startOffset === 0) {
      this.prefixCache.machine.invalidate()
    }
    for (
      let offset = startOffset;
      offset < prefixTokens.length;
      offset += MULTIREQ_MAX_PREFILL_TOKENS
    ) {
      const chunk = prefixTokens.slice(
        offset,
        offset + MULTIREQ_MAX_PREFILL_TOKENS,
      )
      await this._runMultiReqChecked(
        {
          op: MULTIREQ_OP_PREFILL_SHARED,
          nReqs: 1,
          sharedPrefixLen: 0,
          totalTokens: chunk.length,
          slotIds: [0],
          basePositions: [offset],
          tokenCounts: [chunk.length],
          tokens: chunk,
        },
        'OP_PREFILL_SHARED',
      )
    }
  }

  private _getReusableSlot0PrefixTokens(): readonly number[] | null {
    const cache = this.prefixCache.machine.cache
    if (
      cache === null ||
      !this.prefixCache.prefixCacheEnabled ||
      !this.prefixCache.currentModelIdentityMatches()
    ) {
      return null
    }
    if (
      cache.context !== this.context ||
      cache.abi !== this._profile.prefixCacheAbi ||
      !Number.isInteger(cache.checkpoint) ||
      cache.checkpoint < MULTIREQ_SHARED_PREFIX_MIN_LEN ||
      cache.checkpoint % 16 !== 0 ||
      cache.checkpoint >= this.context ||
      cache.tokens.length !== cache.checkpoint
    ) {
      return null
    }
    return cache.tokens
  }

  private async _ensureSlot0HydratedForBatch(): Promise<void> {
    await this._awaitBackgroundHydration()
    if (
      this.prefixCache.deferredPrefixBin !== null ||
      this.prefixCache.deferredMtpBin !== null
    ) {
      await this._ensureWarmGuest()
      await this.prefixCache.hydrateWarmGuest()
    }
  }

  private _planNewBatchSlotPrefixes(
    newHandles: ReadonlyArray<BatchSlotHandle<BatchCompletionRequest>>,
    hasExistingSlots: boolean,
  ): {
    readonly sharedPrefix: readonly number[]
    readonly perHandlePrefixLen: number[]
    readonly slot0RestoreLen: number
  } {
    const prompts = newHandles.map(h => this._effectivePromptTokens(h))
    if (hasExistingSlots) {
      const loaded = this._batchSharedPrefixTokens
      if (loaded.length < MULTIREQ_SHARED_PREFIX_MIN_LEN) {
        return {
          sharedPrefix: [],
          perHandlePrefixLen: prompts.map(() => 0),
          slot0RestoreLen: 0,
        }
      }
      const perHandlePrefixLen = prompts.map(prompt =>
        prompt.length > loaded.length &&
        tokenLcp(prompt, loaded) >= loaded.length
          ? loaded.length
          : 0,
      )
      return { sharedPrefix: loaded, perHandlePrefixLen, slot0RestoreLen: 0 }
    }

    const first = prompts[0]!
    let commonCandidate = 0
    if (prompts.length >= 2) {
      let shared = first.length
      let minLen = first.length
      for (let i = 1; i < prompts.length; i++) {
        const cur = prompts[i]!
        shared = Math.min(shared, tokenLcp(first, cur))
        minLen = Math.min(minLen, cur.length)
      }
      commonCandidate = Math.min(shared, minLen - 1)
    }

    const slot0 = this._getReusableSlot0PrefixTokens()
    if (slot0 !== null) {
      const slot0Matches = prompts.map(
        prompt =>
          prompt.length > slot0.length &&
          tokenLcp(prompt, slot0) >= slot0.length,
      )
      const allMatchSlot0 = slot0Matches.every(Boolean)
      if (allMatchSlot0 && commonCandidate > slot0.length) {
        return {
          sharedPrefix: first.slice(0, commonCandidate),
          perHandlePrefixLen: prompts.map(() => commonCandidate),
          slot0RestoreLen: slot0.length,
        }
      }
      if (slot0Matches.some(Boolean)) {
        return {
          sharedPrefix: slot0,
          perHandlePrefixLen: slot0Matches.map(m => (m ? slot0.length : 0)),
          slot0RestoreLen: slot0.length,
        }
      }
    }

    if (commonCandidate < MULTIREQ_SHARED_PREFIX_MIN_LEN) {
      return {
        sharedPrefix: [],
        perHandlePrefixLen: prompts.map(() => 0),
        slot0RestoreLen: 0,
      }
    }
    return {
      sharedPrefix: first.slice(0, commonCandidate),
      perHandlePrefixLen: prompts.map(() => commonCandidate),
      slot0RestoreLen: 0,
    }
  }

  private async _hydrateBatchSharedPrefix(
    sharedPrefix: readonly number[],
    slot0RestoreLen: number,
  ): Promise<void> {
    if (slot0RestoreLen > 0) {
      const restored = await this.runWarmMultiReqWave({
        op: MULTIREQ_OP_RESTORE_SHARED_SLOT0,
        nReqs: 1,
        sharedPrefixLen: slot0RestoreLen,
        totalTokens: 0,
        slotIds: [0],
      })
      if (restored.status === MULTIREQ_STATUS_DONE && restored.nanMask === 0) {
        if (sharedPrefix.length > slot0RestoreLen) {
          await this._prefillSharedPrefixSlot0(sharedPrefix, slot0RestoreLen)
        }
        this._batchSharedPrefixTokens = sharedPrefix
        return
      }
    }
    await this._prefillSharedPrefixSlot0(sharedPrefix, 0)
    this._batchSharedPrefixTokens = sharedPrefix
  }

  private _buildInitialBatchSlotState(
    handle: BatchSlotHandle<BatchCompletionRequest>,
    prompt: readonly number[],
    prefixLen: number,
  ): BatchMultiReqSlotState {
    const history: number[] = []
    if (prefixLen > 0) {
      appendBoundedHistory(history, prompt.slice(0, prefixLen))
    }
    const endThinkToken =
      handle.request.promptOpensThink && this._endThinkTokenId !== null
        ? this._endThinkTokenId
        : 0
    const reasoningBudget = handle.request.promptOpensThink
      ? handle.request.count < 320
        ? Math.min(256, Math.max(0, handle.request.count - 64))
        : 256
      : 0
    return {
      slotId: handle.slotId,
      pos: prefixLen,
      sharedPrefixLen: prefixLen,
      promptConsumed: prefixLen,
      lastToken: this._endoftextTokenId,
      history,
      initialized: false,
      inThinking: endThinkToken > 0,
      reasoningBudget,
      reasoningTokens: 0,
      endThinkToken,
      diffTrie: handle.request.diffTrie ?? null,
    }
  }

  private async _admitNewBatchMultiReqSlots(
    newHandles: ReadonlyArray<BatchSlotHandle<BatchCompletionRequest>>,
    hasExistingSlots: boolean,
  ): Promise<
    Array<{
      readonly handle: BatchSlotHandle<BatchCompletionRequest>
      readonly state: BatchMultiReqSlotState
      readonly prompt: readonly number[]
    }>
  > {
    if (!hasExistingSlots && this.prefixCache.prefixCacheEnabled) {
      await this._ensureSlot0HydratedForBatch()
    }
    const { sharedPrefix, perHandlePrefixLen, slot0RestoreLen } =
      this._planNewBatchSlotPrefixes(newHandles, hasExistingSlots)
    if (
      sharedPrefix.length > 0 &&
      !tokenSlicesEqual(sharedPrefix, this._batchSharedPrefixTokens)
    ) {
      await this._hydrateBatchSharedPrefix(sharedPrefix, slot0RestoreLen)
    }

    const snapshotSlotIds: number[] = []
    const resetSlotIds: number[] = []
    for (let i = 0; i < newHandles.length; i++) {
      const slotId = newHandles[i]!.slotId
      if (perHandlePrefixLen[i]! > 0) {
        snapshotSlotIds.push(slotId)
      } else {
        resetSlotIds.push(slotId)
      }
    }
    if (snapshotSlotIds.length > 0) {
      await this._runMultiReqChecked(
        {
          op: MULTIREQ_OP_SNAPSHOT_DN_SLOT,
          nReqs: snapshotSlotIds.length,
          sharedPrefixLen: sharedPrefix.length,
          totalTokens: 0,
          slotIds: snapshotSlotIds,
        },
        'OP_SNAPSHOT_DN_SLOT',
      )
    }
    for (const slotId of resetSlotIds) {
      await this._runMultiReqChecked(
        {
          op: MULTIREQ_OP_RESET_SLOT,
          nReqs: 1,
          sharedPrefixLen: 0,
          totalTokens: 0,
          slotIds: [slotId],
        },
        'OP_RESET_SLOT',
      )
    }

    const admitted: Array<{
      readonly handle: BatchSlotHandle<BatchCompletionRequest>
      readonly state: BatchMultiReqSlotState
      readonly prompt: readonly number[]
    }> = []
    for (let i = 0; i < newHandles.length; i++) {
      const handle = newHandles[i]!
      const prompt = this._effectivePromptTokens(handle)
      const state = this._buildInitialBatchSlotState(
        handle,
        prompt,
        perHandlePrefixLen[i]!,
      )
      this._batchMultiReqSlots.set(handle.requestId, state)
      this._batchRequestCachedTokens.set(
        handle.requestId,
        perHandlePrefixLen[i]!,
      )
      admitted.push({ handle, state, prompt })
    }
    return admitted
  }

  protected canUseDirectSuffixPrefill(): boolean {
    if (this._warmDirectPrefillFailed) {
      return false
    }
    const raw = (
      this._env['AIAH_METAL_DIRECT_SUFFIX_PREFILL'] ?? ''
    ).toLowerCase()
    if (raw === '0' || raw === 'false') {
      return false
    }
    if (raw === '1' || raw === 'true') {
      return true
    }
    return (
      this.runWarmMultiReqWave === MetalAdapter.prototype.runWarmMultiReqWave
    )
  }

  protected canUseDirectSuffixPrefillExt(): boolean {
    return (
      this.canUseDirectSuffixPrefill() &&
      !this._warmDirectPrefillExtFailed &&
      this.modelFamily !== 'gemma4'
    )
  }

  private async _runBatchSuffixPrefillWave(
    sharedPrefixLen: number,
    nReqs: number,
    slotIds: readonly number[],
    basePositions: readonly number[],
    tokenCounts: readonly number[],
    finishesMask: readonly boolean[],
    packedTokens: readonly number[],
  ): Promise<MultiReqWaveOutput | null> {
    const isExtendedWave =
      packedTokens.length > MULTIREQ_MAX_SPEC_TOTAL ||
      tokenCounts.some(cnt => cnt > MULTIREQ_MAX_SPEC_PER_REQ)
    if (this.canUseDirectSuffixPrefill()) {
      // Send flagged DIRECT_COMMIT over OP_RUN_LOCKSTEP_SPEC (not
      // OP_RUN_LOCKSTEP): older guest ELFs validate raw token_counts[r] <= 8
      // and total_tokens <= 32 in OP_RUN_LOCKSTEP_SPEC and immediately reject
      // with STATUS_ERROR before mutating any KV/DeltaNet state, guaranteeing
      // a zero-corruption fallback (64 -> 32 DIRECT_COMMIT -> legacy spec+commit).
      const flaggedCounts = tokenCounts.map(
        (cnt, idx) =>
          cnt |
          MULTIREQ_TOK_FLAG_DIRECT_COMMIT |
          (finishesMask[idx]
            ? MULTIREQ_TOK_FLAG_LM_LAST_ONLY
            : MULTIREQ_TOK_FLAG_SKIP_LM),
      )
      const directOut = await this.runWarmMultiReqWave({
        op: MULTIREQ_OP_RUN_LOCKSTEP_SPEC,
        nReqs,
        sharedPrefixLen,
        totalTokens: packedTokens.length,
        slotIds,
        basePositions,
        tokenCounts: flaggedCounts,
        tokens: packedTokens,
      })
      if (directOut.status === MULTIREQ_STATUS_DONE) {
        if (directOut.nanMask !== 0) {
          throw new AdapterError(
            `Warm guest OP_RUN_LOCKSTEP_SPEC direct suffix prefill failed (status=${String(directOut.status)}, nanMask=${String(directOut.nanMask)})`,
            502,
            'guest_error',
          )
        }
        return directOut
      }
      if (isExtendedWave) {
        this._warmDirectPrefillExtFailed = true
        return null
      }
      this._warmDirectPrefillFailed = true
    }

    const waveOut = await this._runMultiReqChecked(
      {
        op: MULTIREQ_OP_RUN_LOCKSTEP_SPEC,
        nReqs,
        sharedPrefixLen,
        totalTokens: packedTokens.length,
        slotIds,
        basePositions,
        tokenCounts,
        tokens: packedTokens,
      },
      'OP_RUN_LOCKSTEP_SPEC',
    )
    await this._runMultiReqChecked(
      {
        op: MULTIREQ_OP_COMMIT_SPEC,
        nReqs,
        sharedPrefixLen,
        totalTokens: 0,
        slotIds,
        tokenCounts,
      },
      'OP_COMMIT_SPEC',
    )
    return waveOut
  }

  private async _prefillBatchMultiReqSuffixGroup(
    sharedPrefixLen: number,
    groupItems: ReadonlyArray<{
      readonly handle: BatchSlotHandle<BatchCompletionRequest>
      readonly state: BatchMultiReqSlotState
      readonly prompt: readonly number[]
    }>,
    resultsByRequestId: Map<string, BatchStepResult<number>>,
  ): Promise<void> {
    while (true) {
      const pending = groupItems.filter(
        item => item.state.promptConsumed < item.prompt.length,
      )
      if (pending.length === 0) {
        break
      }
      const slotIds: number[] = []
      const basePositions: number[] = []
      const tokenCounts: number[] = []
      const finishesMask: boolean[] = []
      const packedTokens: number[] = []
      const chunks: Array<readonly number[]> = []
      const useExt = this.canUseDirectSuffixPrefillExt()
      const perReqCap = useExt
        ? MULTIREQ_MAX_DIRECT_PER_REQ
        : MULTIREQ_MAX_SPEC_PER_REQ
      let totalRemainingCap = useExt
        ? MULTIREQ_MAX_DIRECT_TOKENS
        : MULTIREQ_MAX_SPEC_TOTAL

      for (let i = 0; i < pending.length; i++) {
        const item = pending[i]!
        const slotsLeft = pending.length - i - 1
        const maxForThisSlot = Math.min(
          perReqCap,
          totalRemainingCap - slotsLeft,
        )
        const remaining = item.prompt.length - item.state.promptConsumed
        const cnt = Math.min(maxForThisSlot, remaining)
        const chunk = item.prompt.slice(
          item.state.promptConsumed,
          item.state.promptConsumed + cnt,
        )
        slotIds.push(item.handle.slotId)
        basePositions.push(item.state.pos)
        tokenCounts.push(cnt)
        finishesMask.push(item.state.promptConsumed + cnt >= item.prompt.length)
        for (const tok of chunk) {
          packedTokens.push(tok)
        }
        chunks.push(chunk)
        totalRemainingCap -= cnt
      }

      const waveOut = await this._runBatchSuffixPrefillWave(
        sharedPrefixLen,
        pending.length,
        slotIds,
        basePositions,
        tokenCounts,
        finishesMask,
        packedTokens,
      )
      if (waveOut === null) {
        continue
      }
      if (waveOut.argmaxOut.length < packedTokens.length) {
        throw new AdapterError(
          `Warm guest suffix prefill returned ${waveOut.argmaxOut.length} argmax tokens, expected ${packedTokens.length}`,
          502,
          'guest_error',
        )
      }

      let tokOff = 0
      for (let i = 0; i < pending.length; i++) {
        const { handle, state, prompt } = pending[i]!
        const cnt = tokenCounts[i]!
        const chunk = chunks[i]!
        state.pos += cnt
        state.promptConsumed += cnt
        appendBoundedHistory(state.history, chunk)
        if (state.promptConsumed >= prompt.length) {
          const token0 = this._applyBatchReasoningBudget(
            state,
            waveOut.argmaxOut[tokOff + cnt - 1]!,
          )
          state.lastToken = token0
          state.initialized = true
          appendBoundedHistory(state.history, [token0])
          const isStop = this._stopTokenIds.has(token0)
          const hitMax = handle.tokensGenerated + 1 >= handle.request.count
          resultsByRequestId.set(handle.requestId, {
            token: token0,
            tokens: [token0],
            done: isStop || hitMax,
            finishReason: isStop ? 'stop' : hitMax ? 'length' : undefined,
          })
        }
        tokOff += cnt
      }
    }
  }

  private _applyBatchReasoningBudget(
    state: BatchMultiReqSlotState,
    rawToken: number,
  ): number {
    if (state.inThinking && state.endThinkToken > 0) {
      if (state.reasoningTokens >= state.reasoningBudget) {
        state.inThinking = false
        return state.endThinkToken
      }
      if (rawToken === state.endThinkToken) {
        state.inThinking = false
      } else {
        state.reasoningTokens += 1
      }
    }
    return rawToken
  }

  private _verifySpecSlotOutput(
    handle: BatchSlotHandle<BatchCompletionRequest>,
    state: BatchMultiReqSlotState,
    argmaxOut: readonly number[],
    tokOff: number,
    cnt: number,
    drafts: readonly number[],
  ): {
    readonly accepted: number[]
    readonly done: boolean
    readonly finishReason: string | undefined
  } {
    const remainingBudget = Math.max(
      1,
      handle.request.count - handle.tokensGenerated,
    )
    const accepted: number[] = []
    let done = false
    let finishReason: string | undefined
    for (let k = 0; k < cnt; k++) {
      const pred = this._applyBatchReasoningBudget(
        state,
        argmaxOut[tokOff + k]!,
      )
      accepted.push(pred)
      if (this._stopTokenIds.has(pred)) {
        done = true
        finishReason = 'stop'
        break
      }
      if (accepted.length >= remainingBudget) {
        done = true
        finishReason = 'length'
        break
      }
      if (k < drafts.length && pred === drafts[k]) {
        continue
      }
      break
    }
    return { accepted, done, finishReason }
  }

  protected canUseWarmMultiReqMtp(): boolean {
    const raw = (
      this._env['AIAH_METAL_DISABLE_MULTIREQ_MTP'] ?? ''
    ).toLowerCase()
    if (raw === '1' || raw === 'true') {
      return false
    }
    return this._warmMtpReady
  }

  protected canUseFusedMultiReqDraftRun(): boolean {
    if (this._warmFusedMultiReqFailed) {
      return false
    }
    const raw = (
      this._env['AIAH_METAL_FUSED_MULTIREQ_DRAFT'] ?? ''
    ).toLowerCase()
    if (raw === '0' || raw === 'false') {
      return false
    }
    if (raw === '1' || raw === 'true') {
      return true
    }
    return (
      this.runWarmMultiReqWave === MetalAdapter.prototype.runWarmMultiReqWave
    )
  }

  getBatchDiffTrieStats(): {
    readonly hits: number
    readonly drafted: number
  } {
    return {
      hits: this._batchDiffTrieHits,
      drafted: this._batchDiffTrieDrafted,
    }
  }

  private async _draftMultiReqMtpBatch(
    sharedPrefixLen: number,
    groupItems: ReadonlyArray<{
      readonly handle: BatchSlotHandle<BatchCompletionRequest>
      readonly state: BatchMultiReqSlotState
    }>,
    indices: readonly number[],
    maxDraftCaps: readonly number[],
  ): Promise<Map<number, number[]>> {
    const draftsByIndex = new Map<number, number[]>()
    if (indices.length === 0) {
      return draftsByIndex
    }
    const slotIds: number[] = []
    const basePositions: number[] = []
    const tokenCounts: number[] = []
    const rootTokens: number[] = []
    for (const idx of indices) {
      const { handle, state } = groupItems[idx]!
      slotIds.push(handle.slotId)
      basePositions.push(state.pos)
      tokenCounts.push(maxDraftCaps[idx]!)
      rootTokens.push(state.lastToken)
    }
    const out = await this.runWarmMultiReqWave({
      op: MULTIREQ_OP_DRAFT_MTP_BATCH,
      nReqs: indices.length,
      sharedPrefixLen,
      totalTokens: rootTokens.length,
      slotIds,
      basePositions,
      tokenCounts,
      tokens: rootTokens,
    })
    if (out.status !== MULTIREQ_STATUS_DONE || out.nanMask !== 0) {
      // Graceful fallback: disable multi-req MTP drafting for this guest
      // session and let n-gram + exact target verification proceed.
      this._warmMtpReady = false
      return draftsByIndex
    }
    let off = 0
    for (let m = 0; m < indices.length; m++) {
      const idx = indices[m]!
      const cnt = Math.min(
        out.tokenCounts[m] ?? 0,
        maxDraftCaps[idx]!,
        Math.max(0, out.argmaxOut.length - off),
      )
      if (cnt > 0) {
        draftsByIndex.set(idx, out.argmaxOut.slice(off, off + cnt))
      }
      off += out.tokenCounts[m] ?? 0
    }
    return draftsByIndex
  }

  private _computeSlotMaxDraft(
    handle: BatchSlotHandle<BatchCompletionRequest>,
    state: BatchMultiReqSlotState,
    slotsAfter: number,
    remainingBudgetTotal: number,
  ): number {
    const maxReasoningDraft =
      state.inThinking && state.endThinkToken > 0
        ? Math.max(0, state.reasoningBudget - state.reasoningTokens)
        : MULTIREQ_SPEC_MAX_DRAFT
    if (maxReasoningDraft === 0) {
      return 0
    }
    const remainingBudget = Math.max(
      1,
      handle.request.count - handle.tokensGenerated,
    )
    const maxPosDraft = Math.max(0, this.context - 1 - state.pos)
    const maxTotalDraft = Math.max(0, remainingBudgetTotal - 1 - slotsAfter)
    return Math.min(
      MULTIREQ_SPEC_MAX_DRAFT,
      maxReasoningDraft,
      remainingBudget - 1,
      maxPosDraft,
      maxTotalDraft,
      MULTIREQ_MAX_SPEC_PER_REQ - 1,
    )
  }

  private _lookupSlotDiffTrieDrafts(
    state: BatchMultiReqSlotState,
    maxDraft: number,
  ): number[] {
    if (state.diffTrie === null || maxDraft <= 0 || state.history.length < 2) {
      return []
    }
    const prev2 = state.history[state.history.length - 2]!
    const prev1 = state.history[state.history.length - 1]!
    const raw = lookupDiffTrie(state.diffTrie, prev2, prev1, maxDraft)
    if (raw.length === 0) {
      return []
    }
    const out: number[] = []
    for (let i = 0; i < raw.length; i++) {
      const tok = raw[i]!
      if (tok >= this._vocabSize) {
        break
      }
      out.push(tok)
    }
    return out
  }

  private _collectBatchHostDrafts(
    groupItems: ReadonlyArray<{
      readonly handle: BatchSlotHandle<BatchCompletionRequest>
      readonly state: BatchMultiReqSlotState
    }>,
  ): {
    readonly maxDraftCaps: number[]
    readonly candidateDrafts: number[][]
    readonly mtpNeedIndices: number[]
  } {
    const maxDraftCaps: number[] = []
    const candidateDrafts: number[][] = []
    const mtpNeedIndices: number[] = []
    let remainingBudgetTotal = MULTIREQ_MAX_SPEC_TOTAL

    for (let i = 0; i < groupItems.length; i++) {
      const { handle, state } = groupItems[i]!
      const maxDraft = this._computeSlotMaxDraft(
        handle,
        state,
        groupItems.length - i - 1,
        remainingBudgetTotal,
      )
      // Priority 1: per-slot n-gram from slot's own prompt+output history.
      let bestDrafts = buildMultiReqNgramDrafts(state.history, maxDraft)
      // Priority 1.5: per-slot schema & PR-diff symbol trie ahead of MTP.
      if (bestDrafts.length < 2 && maxDraft >= 1) {
        const trieDrafts = this._lookupSlotDiffTrieDrafts(state, maxDraft)
        if (trieDrafts.length > bestDrafts.length) {
          bestDrafts = trieDrafts
          this._batchDiffTrieHits += 1
          this._batchDiffTrieDrafted += trieDrafts.length
        }
      }
      maxDraftCaps.push(maxDraft)
      candidateDrafts.push(bestDrafts)
      if (
        bestDrafts.length < 2 &&
        bestDrafts.length < maxDraft &&
        maxDraft >= 1 &&
        state.pos >= 1
      ) {
        mtpNeedIndices.push(i)
      }
      remainingBudgetTotal -= 1 + maxDraft
    }

    return { maxDraftCaps, candidateDrafts, mtpNeedIndices }
  }

  private _buildMultiReqAutoCommitConfig(
    groupItems: ReadonlyArray<{
      readonly handle: BatchSlotHandle<BatchCompletionRequest>
      readonly state: BatchMultiReqSlotState
    }>,
  ): MultiReqAutoCommitConfig | undefined {
    const stopTokens = [...this._stopTokenIds]
    if (stopTokens.length > MULTIREQ_MAX_STOP_TOKENS) {
      return undefined
    }
    let endThinkTok = 0
    const reasoningRem: number[] = []
    const remainingBudget: number[] = []
    for (let i = 0; i < groupItems.length; i++) {
      const { handle, state } = groupItems[i]!
      if (state.inThinking && state.endThinkToken > 0) {
        if (endThinkTok !== 0 && endThinkTok !== state.endThinkToken) {
          return undefined
        }
        endThinkTok = state.endThinkToken
        reasoningRem.push(
          Math.max(0, state.reasoningBudget - state.reasoningTokens),
        )
      } else {
        reasoningRem.push(MULTIREQ_REASONING_INACTIVE)
      }
      remainingBudget.push(
        Math.max(1, handle.request.count - handle.tokensGenerated),
      )
    }
    return {
      endThinkTok,
      stopTokens,
      reasoningRem,
      remainingBudget,
    }
  }

  private async _tryRunFusedMultiReqDraftWave(
    sharedPrefixLen: number,
    groupItems: ReadonlyArray<{
      readonly handle: BatchSlotHandle<BatchCompletionRequest>
      readonly state: BatchMultiReqSlotState
    }>,
    maxDraftCaps: readonly number[],
    candidateDrafts: ReadonlyArray<readonly number[]>,
    mtpNeedSet: ReadonlySet<number>,
  ): Promise<{
    readonly slotIds: number[]
    readonly tokenCounts: number[]
    readonly plannedDrafts: number[][]
    readonly waveOut: MultiReqWaveOutput
  } | null> {
    const slotIds: number[] = []
    const basePositions: number[] = []
    const reqTokenCounts: number[] = []
    const packedTokens: number[] = []

    for (let i = 0; i < groupItems.length; i++) {
      const { handle, state } = groupItems[i]!
      slotIds.push(handle.slotId)
      basePositions.push(state.pos)
      if (mtpNeedSet.has(i)) {
        reqTokenCounts.push(MULTIREQ_DRAFT_FLAG_MTP | maxDraftCaps[i]!)
        packedTokens.push(state.lastToken)
      } else {
        const drafts = candidateDrafts[i]!.slice(0, maxDraftCaps[i]!)
        reqTokenCounts.push(1 + drafts.length)
        packedTokens.push(state.lastToken)
        for (const draftTok of drafts) {
          packedTokens.push(draftTok)
        }
      }
    }

    const autoCommit = this._buildMultiReqAutoCommitConfig(groupItems)
    const waveOut = await this.runWarmMultiReqWave({
      op: MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP,
      nReqs: groupItems.length,
      sharedPrefixLen,
      totalTokens: packedTokens.length,
      slotIds,
      basePositions,
      tokenCounts: reqTokenCounts,
      tokens: packedTokens,
      ...(autoCommit !== undefined ? { autoCommit } : {}),
    })
    if (waveOut.status !== MULTIREQ_STATUS_DONE) {
      this._warmFusedMultiReqFailed = true
      return null
    }
    if (waveOut.nanMask !== 0) {
      throw new AdapterError(
        `Warm guest OP_DRAFT_AND_RUN_LOCKSTEP failed (status=${String(waveOut.status)}, nanMask=${String(waveOut.nanMask)})`,
        502,
        'guest_error',
      )
    }
    const tokenCounts: number[] = []
    const plannedDrafts: number[][] = []
    let tokOff = 0
    for (let i = 0; i < groupItems.length; i++) {
      const cnt = waveOut.tokenCounts[i] ?? 1
      tokenCounts.push(cnt)
      plannedDrafts.push(waveOut.tokens.slice(tokOff + 1, tokOff + cnt))
      tokOff += cnt
    }
    if (waveOut.argmaxOut.length < tokOff) {
      throw new AdapterError(
        `Warm guest fused speculative decode returned ${waveOut.argmaxOut.length} argmax tokens, expected ${tokOff}`,
        502,
        'guest_error',
      )
    }
    return { slotIds, tokenCounts, plannedDrafts, waveOut }
  }

  private async _runBatchSpecWaveFallback(
    sharedPrefixLen: number,
    groupItems: ReadonlyArray<{
      readonly handle: BatchSlotHandle<BatchCompletionRequest>
      readonly state: BatchMultiReqSlotState
    }>,
    maxDraftCaps: readonly number[],
    candidateDrafts: number[][],
    mtpNeedIndices: readonly number[],
  ): Promise<{
    readonly slotIds: number[]
    readonly tokenCounts: number[]
    readonly plannedDrafts: number[][]
    readonly waveOut: MultiReqWaveOutput
  }> {
    if (mtpNeedIndices.length > 0 && this.canUseWarmMultiReqMtp()) {
      const mtpDrafts = await this._draftMultiReqMtpBatch(
        sharedPrefixLen,
        groupItems,
        mtpNeedIndices,
        maxDraftCaps,
      )
      for (const [idx, drafts] of mtpDrafts.entries()) {
        if (drafts.length > candidateDrafts[idx]!.length) {
          candidateDrafts[idx] = drafts
        }
      }
    }

    const slotIds: number[] = []
    const basePositions: number[] = []
    const tokenCounts: number[] = []
    const packedTokens: number[] = []
    const plannedDrafts: number[][] = []
    let remainingTotal = MULTIREQ_MAX_SPEC_TOTAL

    for (let i = 0; i < groupItems.length; i++) {
      const { handle, state } = groupItems[i]!
      const slotsAfter = groupItems.length - i - 1
      const maxAllowed = Math.max(
        0,
        Math.min(
          maxDraftCaps[i]!,
          remainingTotal - 1 - slotsAfter,
          MULTIREQ_MAX_SPEC_PER_REQ - 1,
        ),
      )
      const drafts = candidateDrafts[i]!.slice(0, maxAllowed)
      const cnt = 1 + drafts.length
      slotIds.push(handle.slotId)
      basePositions.push(state.pos)
      tokenCounts.push(cnt)
      packedTokens.push(state.lastToken)
      for (const draftTok of drafts) {
        packedTokens.push(draftTok)
      }
      plannedDrafts.push(drafts)
      remainingTotal -= cnt
    }

    const waveOut = await this._runMultiReqChecked(
      {
        op: MULTIREQ_OP_RUN_LOCKSTEP_SPEC,
        nReqs: groupItems.length,
        sharedPrefixLen,
        totalTokens: packedTokens.length,
        slotIds,
        basePositions,
        tokenCounts,
        tokens: packedTokens,
      },
      'OP_RUN_LOCKSTEP_SPEC',
    )
    if (waveOut.argmaxOut.length < packedTokens.length) {
      throw new AdapterError(
        `Warm guest speculative decode returned ${waveOut.argmaxOut.length} argmax tokens, expected ${packedTokens.length}`,
        502,
        'guest_error',
      )
    }
    return { slotIds, tokenCounts, plannedDrafts, waveOut }
  }

  private async _commitBatchMultiReqWave(
    waveOut: MultiReqWaveOutput,
    sharedPrefixLen: number,
    slotIds: readonly number[],
    acceptCounts: readonly number[],
  ): Promise<void> {
    if (waveOut.autoCommitted === true) {
      const guestCounts = waveOut.autoAcceptCounts ?? []
      if (
        guestCounts.length !== acceptCounts.length ||
        acceptCounts.some((cnt, idx) => guestCounts[idx] !== cnt)
      ) {
        throw new AdapterError(
          `Warm guest OP_DRAFT_AND_RUN_LOCKSTEP auto-commit mismatch (guest=[${guestCounts.join(',')}], host=[${acceptCounts.join(',')}])`,
          502,
          'guest_error',
        )
      }
      return
    }
    await this._runMultiReqChecked(
      {
        op: MULTIREQ_OP_COMMIT_SPEC,
        nReqs: slotIds.length,
        sharedPrefixLen,
        totalTokens: 0,
        slotIds,
        tokenCounts: acceptCounts,
      },
      'OP_COMMIT_SPEC',
    )
  }

  private async _decodeBatchMultiReqGroup(
    sharedPrefixLen: number,
    groupItems: ReadonlyArray<{
      readonly handle: BatchSlotHandle<BatchCompletionRequest>
      readonly state: BatchMultiReqSlotState
    }>,
    resultsByRequestId: Map<string, BatchStepResult<number>>,
  ): Promise<void> {
    const { maxDraftCaps, candidateDrafts, mtpNeedIndices } =
      this._collectBatchHostDrafts(groupItems)

    const fusedEnv = (
      this._env['AIAH_METAL_FUSED_MULTIREQ_DRAFT'] ?? ''
    ).toLowerCase()
    const canUseFused =
      (this.canUseWarmMultiReqMtp() ||
        this._profile.id !== 'qwen35' ||
        fusedEnv === '1' ||
        fusedEnv === 'true') &&
      this.canUseFusedMultiReqDraftRun()
    const fused = canUseFused
      ? await this._tryRunFusedMultiReqDraftWave(
          sharedPrefixLen,
          groupItems,
          maxDraftCaps,
          candidateDrafts,
          this.canUseWarmMultiReqMtp()
            ? new Set(mtpNeedIndices)
            : new Set<number>(),
        )
      : null
    const { slotIds, tokenCounts, plannedDrafts, waveOut } =
      fused ??
      (await this._runBatchSpecWaveFallback(
        sharedPrefixLen,
        groupItems,
        maxDraftCaps,
        candidateDrafts,
        mtpNeedIndices,
      ))

    const acceptCounts: number[] = []
    const verified: Array<{
      readonly accepted: number[]
      readonly done: boolean
      readonly finishReason: string | undefined
    }> = []
    let tokOff = 0
    for (let i = 0; i < groupItems.length; i++) {
      const cnt = tokenCounts[i]!
      const outcome = this._verifySpecSlotOutput(
        groupItems[i]!.handle,
        groupItems[i]!.state,
        waveOut.argmaxOut,
        tokOff,
        cnt,
        plannedDrafts[i]!,
      )
      verified.push(outcome)
      acceptCounts.push(outcome.accepted.length)
      tokOff += cnt
    }

    await this._commitBatchMultiReqWave(
      waveOut,
      sharedPrefixLen,
      slotIds,
      acceptCounts,
    )

    for (let i = 0; i < groupItems.length; i++) {
      const { handle, state } = groupItems[i]!
      const { accepted, done, finishReason } = verified[i]!
      state.pos += accepted.length
      state.lastToken = accepted[accepted.length - 1]!
      appendBoundedHistory(state.history, accepted)
      resultsByRequestId.set(handle.requestId, {
        token: accepted[0]!,
        tokens: accepted,
        done,
        finishReason,
      })
    }
  }

  private async _executeBatchWaveMultiReq(
    batch: ReadonlyArray<BatchSlotHandle<BatchCompletionRequest>>,
  ): Promise<ReadonlyArray<BatchStepResult<number>>> {
    const newHandles: Array<BatchSlotHandle<BatchCompletionRequest>> = []
    const decodeItems: Array<{
      readonly handle: BatchSlotHandle<BatchCompletionRequest>
      readonly state: BatchMultiReqSlotState
    }> = []
    for (const handle of batch) {
      const existing = this._batchMultiReqSlots.get(handle.requestId)
      if (existing === undefined || !existing.initialized) {
        newHandles.push(handle)
      } else {
        decodeItems.push({ handle, state: existing })
      }
    }

    const resultsByRequestId = new Map<string, BatchStepResult<number>>()
    if (newHandles.length > 0) {
      const admitted = await this._admitNewBatchMultiReqSlots(
        newHandles,
        decodeItems.length > 0,
      )
      for (const group of groupBySharedPrefix(admitted)) {
        await this._prefillBatchMultiReqSuffixGroup(
          group.sharedPrefixLen,
          group.items,
          resultsByRequestId,
        )
      }
    }
    if (decodeItems.length > 0) {
      for (const group of groupBySharedPrefix(decodeItems)) {
        await this._decodeBatchMultiReqGroup(
          group.sharedPrefixLen,
          group.items,
          resultsByRequestId,
        )
      }
    }
    return batch.map(handle => resultsByRequestId.get(handle.requestId)!)
  }

  private async _ensureActiveTokenizerTemplate(
    validated: ValidatedCompletionBody,
    tokens: readonly number[],
  ): Promise<void> {
    if (!isTokenizerClient(this._tokenizer)) {
      return
    }
    const templateKey = stableStringify(
      buildTemplatePayload(
        validated.messages,
        validated.responseFormat,
        validated.tools,
        validated.toolChoice,
        validated.parallelToolCalls,
      ),
    )
    if (templateKey !== this._activeTokenizerTemplateKey) {
      await this._restoreTemplateState(
        validated.messages,
        validated.responseFormat,
        validated.tools,
        validated.toolChoice,
        validated.parallelToolCalls,
        tokens,
      )
    }
  }

  private async _generateBatchFallbackRequest(
    request: BatchCompletionRequest,
    requestId?: string,
  ): Promise<number[]> {
    const acquired = await this.transactionLock.acquire(this.lockTimeoutMs)
    if (!acquired) {
      throw new ServerBusyError('The metal guest is busy')
    }
    if (this.prefixCache.isMachineInFlight()) {
      this.invalidatePrefixCache()
    }
    try {
      const { validated, tokens, count, promptOpensThink } = request
      const mutableTokens = [...tokens]
      const { sampler, reasoningBudget } = this._buildSamplerSetup({
        validated,
        tokens: mutableTokens,
        count,
        promptOpensThink,
      })
      const { reuseCheckpoint, saveCheckpoint, prefixWaitMs } =
        await this._planCompletionPrefix(validated, tokens)
      this.prefixCache.lastCachedTokens = reuseCheckpoint
      if (requestId !== undefined) {
        this._batchRequestCachedTokens.set(requestId, reuseCheckpoint)
      }
      if (sampler !== null || validated.tools.length > 0) {
        await this._ensureActiveTokenizerTemplate(validated, tokens)
      }
      await this._prepareDraftHints(
        validated.responseFormat,
        validated.tools,
        validated.toolChoice,
        validated.messages,
      )
      if (this.canUseWarmGuest()) {
        if (request.diffTrie !== undefined) {
          this._pendingDiffTrie = request.diffTrie
        } else {
          await this.prepareDiffTrieForPrompt(
            request.promptText ?? stableStringify(validated.messages),
            validated.responseFormat,
          )
        }
      }
      this.prefixCache.machine.markStarted()
      this._pendingReasoningBudget = reasoningBudget
      this._pendingEndThinkToken =
        promptOpensThink && this._endThinkTokenId !== null
          ? this._endThinkTokenId
          : 0
      const generated = await this.generate(tokens, count, {
        batchTokenDrain: true,
        sampler,
        signal: request.signal,
        reuseCheckpoint,
        saveCheckpoint,
        prefixWaitMs,
      })
      this.prefixCache.machine.markSaved()
      if (this.prefixCache.isMachineInFlight()) {
        await this.prefixCache.commitPrefixCache()
      }
      return generated
    } catch (error: unknown) {
      await this._handleCompletionError(error)
      throw error
    } finally {
      this.transactionLock.release()
      this._scheduleBackgroundRamSlotHydration()
    }
  }

  private _pruneAbortedDrainHandles(
    handles: ReadonlyArray<BatchSlotHandle<BatchCompletionRequest>>,
    finishReasons: Map<string, string>,
  ): Array<BatchSlotHandle<BatchCompletionRequest>> {
    const live: Array<BatchSlotHandle<BatchCompletionRequest>> = []
    for (const handle of handles) {
      if (handle.request.signal?.aborted) {
        finishReasons.set(handle.requestId, 'cancelled')
        this._batchMultiReqSlots.delete(handle.requestId)
      } else {
        live.push(handle)
      }
    }
    return live
  }

  private _recordDrainWaveStep(
    remaining: ReadonlyArray<BatchSlotHandle<BatchCompletionRequest>>,
    stepResults: ReadonlyArray<BatchStepResult<number>>,
    accumulated: Map<string, number[]>,
    finishReasons: Map<string, string>,
  ): Array<BatchSlotHandle<BatchCompletionRequest>> {
    const nextRemaining: Array<BatchSlotHandle<BatchCompletionRequest>> = []
    for (let i = 0; i < remaining.length; i++) {
      const handle = remaining[i]!
      const step = stepResults[i]!
      const acc = accumulated.get(handle.requestId) ?? []
      const waveTokens = step.tokens?.length ? step.tokens : [step.token]
      acc.push(...waveTokens)
      accumulated.set(handle.requestId, acc)
      const reachedBudget =
        handle.tokensGenerated + acc.length >= handle.request.count
      if (handle.request.signal?.aborted) {
        finishReasons.set(handle.requestId, 'cancelled')
        this._batchMultiReqSlots.delete(handle.requestId)
      } else if (step.done || reachedBudget) {
        finishReasons.set(
          handle.requestId,
          step.finishReason ?? (reachedBudget ? 'length' : 'stop'),
        )
        this._batchMultiReqSlots.delete(handle.requestId)
      } else {
        nextRemaining.push(handle)
      }
    }
    return nextRemaining
  }

  private async _drainActiveMultiReqSlots(
    activeMultiReq: ReadonlyArray<BatchSlotHandle<BatchCompletionRequest>>,
  ): Promise<Map<string, BatchStepResult<number>>> {
    const accumulated = new Map<string, number[]>()
    const finishReasons = new Map<string, string>()
    let remaining: Array<BatchSlotHandle<BatchCompletionRequest>> = [
      ...activeMultiReq,
    ]
    let stepDelta = 0
    while (remaining.length > 0) {
      remaining = this._pruneAbortedDrainHandles(remaining, finishReasons)
      if (remaining.length === 0) {
        break
      }
      const stepHandles = remaining.map(handle => {
        const added = accumulated.get(handle.requestId)?.length ?? 0
        return {
          ...handle,
          pos: handle.pos + added,
          tokensGenerated: handle.tokensGenerated + added,
          stepIndex: handle.stepIndex + stepDelta,
        }
      })
      const stepResults = await this._executeBatchWaveMultiReq(stepHandles)
      stepDelta += 1
      remaining = this._recordDrainWaveStep(
        remaining,
        stepResults,
        accumulated,
        finishReasons,
      )
    }
    if (this._batchMultiReqSlots.size === 0) {
      this._batchSharedPrefixTokens = []
    }
    const results = new Map<string, BatchStepResult<number>>()
    for (const handle of activeMultiReq) {
      const tokens = accumulated.get(handle.requestId) ?? []
      const finishReason = finishReasons.get(handle.requestId) ?? 'stop'
      results.set(
        handle.requestId,
        tokens.length === 0
          ? { token: this._endoftextTokenId, done: true, finishReason }
          : { token: tokens[0]!, tokens, done: true, finishReason },
      )
    }
    return results
  }

  private async _executeMixedActiveMultiReqAndFallback(
    batch: ReadonlyArray<BatchSlotHandle<BatchCompletionRequest>>,
    activeMultiReq: ReadonlyArray<BatchSlotHandle<BatchCompletionRequest>>,
  ): Promise<ReadonlyArray<BatchStepResult<number>>> {
    const resultsByRequestId =
      await this._drainActiveMultiReqSlots(activeMultiReq)
    const fallbackHandles = batch.filter(
      handle => !resultsByRequestId.has(handle.requestId),
    )
    if (fallbackHandles.length > 0) {
      const fallbackResults =
        await this._executeBatchWaveFallback(fallbackHandles)
      for (let i = 0; i < fallbackHandles.length; i++) {
        resultsByRequestId.set(
          fallbackHandles[i]!.requestId,
          fallbackResults[i]!,
        )
      }
    }
    return batch.map(handle => resultsByRequestId.get(handle.requestId)!)
  }

  private async _executeBatchWaveFallback(
    batch: ReadonlyArray<BatchSlotHandle<BatchCompletionRequest>>,
  ): Promise<ReadonlyArray<BatchStepResult<number>>> {
    const results: Array<BatchStepResult<number>> = []
    for (const handle of batch) {
      if (handle.request.signal?.aborted) {
        results.push({
          token: this._endoftextTokenId,
          done: true,
          finishReason: 'cancelled',
        })
        continue
      }
      let generated: number[]
      try {
        generated = await this._generateBatchFallbackRequest(
          handle.request,
          handle.requestId,
        )
      } catch (error: unknown) {
        if (
          error instanceof AdapterError &&
          error.code === 'client_cancelled' &&
          handle.request.signal?.aborted
        ) {
          results.push({
            token: this._endoftextTokenId,
            done: true,
            finishReason: 'cancelled',
          })
          continue
        }
        throw error
      }
      if (generated.length === 0) {
        results.push({
          token: this._endoftextTokenId,
          done: true,
          finishReason: 'stop',
        })
        continue
      }
      const lastToken = generated[generated.length - 1]!
      const isStop = this._stopTokenIds.has(lastToken)
      results.push({
        token: generated[0]!,
        tokens: generated,
        done: true,
        finishReason: isStop
          ? 'stop'
          : generated.length >= handle.request.count
            ? 'length'
            : 'stop',
      })
    }
    return results
  }

  private async _onBatchSlotRelease(
    handle: BatchSlotHandle<BatchCompletionRequest>,
    reason: 'completed' | 'cancelled' | 'error',
  ): Promise<void> {
    this._batchMultiReqSlots.delete(handle.requestId)
    if (reason !== 'completed') {
      this._batchRequestCachedTokens.delete(handle.requestId)
    }
    if (this._batchMultiReqSlots.size === 0) {
      this._batchSharedPrefixTokens = []
    }
    if (this._batchExecutor?.onSlotRelease !== undefined) {
      await this._batchExecutor.onSlotRelease(handle, reason)
    }
  }

  private async _tokenizePromptSerialized(
    validated: ValidatedCompletionBody,
  ): Promise<{
    readonly tokens: number[]
    readonly promptText: string
    readonly promptOpensThink: boolean
    readonly diffTrie: Uint8Array | null
  }> {
    const tokAcquired = await this.transactionLock.acquire(this.lockTimeoutMs)
    if (!tokAcquired) {
      throw new ServerBusyError('The metal guest is busy')
    }
    try {
      this._lastPromptText = ''
      const tokens = await this.tokenizePrompt(
        validated.messages,
        validated.responseFormat,
        validated.tools,
        validated.toolChoice,
        validated.parallelToolCalls,
      )
      const promptText =
        this._lastPromptText.length > 0
          ? this._lastPromptText
          : stableStringify(validated.messages)
      const diffTrie = await this.buildDiffTrieForPrompt(
        promptText,
        validated.responseFormat,
      )
      return {
        tokens,
        promptText,
        promptOpensThink: this.lastPromptOpensThink,
        diffTrie,
      }
    } finally {
      this.transactionLock.release()
    }
  }

  private async _completionBatched(
    body: unknown,
    callbacks?: CompletionCallbacks,
  ): Promise<CompletionResult> {
    const scheduler = this._batchScheduler!
    const startedAt = performance.now()
    const rooflineSeqBefore = this._rooflineSeq
    const signal = callbacks?.signal
    const validated = validateCompletionBody(body, this._vocabSize)
    if (signal?.aborted) {
      throw new AdapterError('Client disconnected', 499, 'client_cancelled')
    }
    const { tokens, promptText, promptOpensThink, diffTrie } =
      await this._tokenizePromptSerialized(validated)
    if (signal?.aborted) {
      throw new AdapterError('Client disconnected', 499, 'client_cancelled')
    }
    const count = resolveCompletionBudget(
      validated,
      tokens.length,
      this.context,
    )
    const req: CompletionRequestContext = {
      validated,
      tokens,
      promptText,
      count,
      promptOpensThink,
      reuseCheckpoint: 0,
      saveCheckpoint: 0,
      prefixWaitMs: 0,
      startedAt,
      rooflineSeqBefore,
      isBatched: true,
      onText: callbacks?.onText,
      onTool: callbacks?.onTool,
      signal,
    }
    const tracker = new CompletionStreamTracker(this, req)
    const inspectEachToken =
      validated.stopSequences.length > 0 ||
      tracker.canStreamText ||
      (validated.tools.length > 0 &&
        validated.toolChoice !== 'none' &&
        req.onTool !== undefined)
    const emittedTokens: number[] = []
    const batchReq: BatchCompletionRequest = {
      validated,
      tokens,
      promptText,
      count,
      promptOpensThink,
      reuseCheckpoint: 0,
      saveCheckpoint: 0,
      diffTrie,
      signal,
    }
    const runResult = await scheduler.submit(batchReq, {
      startPos: tokens.length,
      maxTokens: count,
      signal,
      onToken: async token => {
        emittedTokens.push(token)
        if (this._stopTokenIds.has(token)) {
          return false
        }
        if (inspectEachToken) {
          const shouldStop = await tracker.emitProgress(emittedTokens)
          return !shouldStop
        }
        return true
      },
    })
    const cachedTokens =
      this._batchRequestCachedTokens.get(runResult.requestId) ?? 0
    this._batchRequestCachedTokens.delete(runResult.requestId)
    const assembledReq: CompletionRequestContext =
      cachedTokens !== req.reuseCheckpoint
        ? { ...req, reuseCheckpoint: cachedTokens }
        : req
    return await this._assembleBatchedCompletionResult(
      assembledReq,
      tracker,
      runResult.tokens,
    )
  }

  private async _assembleBatchedCompletionResult(
    req: CompletionRequestContext,
    tracker: CompletionStreamTracker,
    outputTokens: readonly number[],
  ): Promise<CompletionResult> {
    if (req.validated.tools.length === 0) {
      return await this._assembleCompletionResult(req, tracker, outputTokens)
    }
    const parseAcquired = await this.transactionLock.acquire(this.lockTimeoutMs)
    if (!parseAcquired) {
      throw new ServerBusyError('The metal guest is busy')
    }
    try {
      await this._ensureActiveTokenizerTemplate(req.validated, req.tokens)
      return await this._assembleCompletionResult(req, tracker, outputTokens)
    } finally {
      this.transactionLock.release()
    }
  }

  private _resolveKvmBin(): string | null {
    if (this._kvmBin !== undefined) {
      return this._kvmBin
    }
    const raw = this._env['AIAH_METAL_KVM_BIN']
    return raw !== undefined && raw.length > 0 ? raw : null
  }

  private _refreshModelMetadata(modelPath: string): void {
    const identity = getModelIdentity(modelPath)
    const modelSize = Number(identity[2])
    this._modelBytes =
      Number.isFinite(modelSize) && modelSize > 0 ? modelSize : 0
    this.prefixCache.prefixModelIdentity = identity
    this.prefixCache.highRamBytes = CACHE_ALIAS_BYTES
    this.prefixCache.checkpointMarkerOffset = checkpointMarkerOffset(modelSize)
    this.prefixCache.prefixCacheEnabled = computePrefixCacheEnabled(
      this.context,
      modelSize,
      this._profile,
    )
  }

  private _resolveModelBytes(): number {
    if (this._modelBytes > 0) {
      return this._modelBytes
    }
    if (this.modelPath === null) {
      return 0
    }
    try {
      const size = statSync(this.modelPath).size
      if (Number.isFinite(size) && size > 0) {
        this._modelBytes = size
        return size
      }
    } catch {}
    return 0
  }

  private _allocateHighRam(): void {
    const { fd, path } = createTempFileSync(
      samplerTempDir(),
      'aiah-metal-high-',
      CACHE_ALIAS_BYTES,
    )
    this.prefixCache.highRamFd = fd
    this.prefixCache.highRamPath = path
    this.prefixCache.highRamBytes = CACHE_ALIAS_BYTES
  }

  private _releaseHighRam(): void {
    safeCloseFd(this.prefixCache.highRamFd)
    this.prefixCache.highRamFd = null
    safeUnlinkSync(this.prefixCache.highRamPath)
    this.prefixCache.highRamPath = null
  }

  private _applyTokenizerModelInfo(): void {
    if (!isTokenizerClient(this._tokenizer)) {
      return
    }
    const info = this._tokenizer.modelInfo ?? null
    if (info === null) {
      return
    }
    if (!this._hasExplicitProfile && info.architecture !== null) {
      const detected = tryResolveModelFamilyProfile(info.architecture)
      if (detected !== null) {
        this._profile = applyQwen35MtpQuantProfile(
          applyQwen35QuantProfile(detected, this._explicitQuantProfile),
          this._explicitMtpQuant,
        )
        this._kvmFeatureArgs = resolveWarmKvmFeatureArgs(
          this._kvmFeatureOptions,
          this._env,
          this._profile.id,
        )
      }
    }
    this._vocabSize = info.vocabSize
    this._stopTokenIds =
      info.eogIds.size > 0 ? info.eogIds : this._profile.defaultStopTokenIds
    this._endoftextTokenId =
      info.endoftextId ?? this._profile.defaultEndoftextTokenId
    this._endoftextText =
      info.endoftextText ?? this._profile.defaultEndoftextText
    this._endThinkTokenId = info.endThinkId
    this.prefixCache.applyProfile(this._profile, this._vocabSize)
    if (this.prefixCache.prefixModelIdentity !== null) {
      const modelSize = modelSizeFromIdentity(
        this.prefixCache.prefixModelIdentity,
      )
      if (modelSize !== null) {
        this.prefixCache.prefixCacheEnabled = computePrefixCacheEnabled(
          this.context,
          modelSize,
          this._profile,
        )
      }
    }
  }

  private _reserveSamplerIpcSockPath(): string | null {
    if (this._samplerIpcSockPath !== null) {
      return this._samplerIpcSockPath
    }
    if (
      this._tokenizer !== null ||
      this._tokenizerFactory !== undefined ||
      this._tokenizerBin === null ||
      this.modelPath === null ||
      this._env['AIAH_METAL_DIRECT_SAMPLER_IPC'] === '0' ||
      this._devKvmPath === null
    ) {
      return null
    }
    const sockPath = join(
      samplerTempDir(),
      `aiah-metal-tok-${process.pid}-${randomBytes(6).toString('hex')}.sock`,
    )
    this._samplerIpcSockPath = sockPath
    this._ownsSamplerIpcSock = true
    return sockPath
  }

  private async _tryAttachTokenizerSidecar(): Promise<boolean> {
    if (this._tokenizerSockPath === null) {
      return false
    }
    try {
      const client = await TokenizerSocketClient.connect(
        this._tokenizerSockPath,
      )
      this._tokenizer = client
      this._samplerIpcSockPath =
        this._env['AIAH_METAL_DIRECT_SAMPLER_IPC'] === '0'
          ? null
          : client.samplerIpcSock
      this._ownsSamplerIpcSock = false
      this._applyTokenizerModelInfo()
      return true
    } catch {
      // Sidecar socket unavailable or stale: fall back cleanly to spawning.
      return false
    }
  }

  private async _initTokenizer(): Promise<void> {
    if (this._tokenizer !== null) {
      this._applyTokenizerModelInfo()
      return
    }
    if (this._tokenizerFactory !== undefined) {
      if (this._tokenizerBin === null || this.modelPath === null) {
        throw new Error(
          'tokenizerBin and model are required to start tokenizer',
        )
      }
      this._tokenizer = await this._tokenizerFactory(
        this._tokenizerBin,
        this.modelPath,
      )
      this._applyTokenizerModelInfo()
      return
    }
    if (await this._tryAttachTokenizerSidecar()) {
      return
    }
    if (this._tokenizerBin === null || this.modelPath === null) {
      throw new Error('tokenizerBin and model are required to start tokenizer')
    }
    const sockPath = this._reserveSamplerIpcSockPath()
    const vocabCachePath = this._vocabCachePath
    if (sockPath !== null) {
      if (vocabCachePath !== null) {
        try {
          this._tokenizer = await TokenizerProcess.spawn(
            this._tokenizerBin,
            this.modelPath,
            {
              spawnImpl: this._spawnImpl,
              samplerIpcSock: sockPath,
              vocabCachePath,
            },
          )
          this._applyTokenizerModelInfo()
          return
        } catch {
          safeUnlinkSync(sockPath)
        }
      }
      try {
        this._tokenizer = await TokenizerProcess.spawn(
          this._tokenizerBin,
          this.modelPath,
          { spawnImpl: this._spawnImpl, samplerIpcSock: sockPath },
        )
        this._applyTokenizerModelInfo()
        return
      } catch {
        safeUnlinkSync(sockPath)
        this._samplerIpcSockPath = null
        this._ownsSamplerIpcSock = false
      }
    }
    if (vocabCachePath !== null) {
      try {
        this._tokenizer = await TokenizerProcess.spawn(
          this._tokenizerBin,
          this.modelPath,
          { spawnImpl: this._spawnImpl, vocabCachePath },
        )
        this._applyTokenizerModelInfo()
        return
      } catch {
        // Legacy tokenizer binary without --vocab-cache support: fall back cleanly.
      }
    }
    this._tokenizer = await TokenizerProcess.spawn(
      this._tokenizerBin,
      this.modelPath,
      { spawnImpl: this._spawnImpl },
    )
    this._applyTokenizerModelInfo()
  }

  private async _waitForFile(filePath: string, label: string): Promise<void> {
    const deadline = performance.now() + this._stageWaitTimeoutMs
    while (!existsSync(filePath)) {
      if (this._closing) {
        throw new Error(`Aborted waiting for ${label}: ${filePath}`)
      }
      if (performance.now() >= deadline) {
        throw new Error(`Timed out waiting for ${label}: ${filePath}`)
      }
      await delay(STAGE_POLL_INTERVAL_MS)
    }
  }

  private _notifyPrefixWaitCeilingWaiters(): void {
    for (const notify of this._prefixWaitCeilingWaiters) {
      notify()
    }
    this._prefixWaitCeilingWaiters.clear()
  }

  private _computePrefixWaitCeilingMs(promptTokenCount?: number): number {
    const maxWait = this._prefixWaitMaxMs
    if (promptTokenCount !== undefined && promptTokenCount > 0) {
      const estimatedColdPrefillMs = Math.round(
        promptTokenCount * ESTIMATED_COLD_PREFILL_MS_PER_TOKEN,
      )
      const floorMs = Math.min(MIN_ADAPTIVE_PREFIX_WAIT_MS, maxWait)
      const adaptive = Math.min(
        maxWait,
        Math.max(floorMs, estimatedColdPrefillMs),
      )
      return Math.min(this._stageWaitTimeoutMs, adaptive)
    }
    return Math.min(this._stageWaitTimeoutMs, maxWait)
  }

  private _awaitWithAdaptiveCeiling(
    promise: Promise<void>,
    ceilingMs: number,
    allowCeilingWakeup: boolean,
  ): Promise<'resolved' | 'ceiling'> {
    return new Promise<'resolved' | 'ceiling'>((resolveWait, rejectWait) => {
      let settled = false
      let timer: ReturnType<typeof setTimeout> | null = null
      const onCeilingWakeup = (): void => {
        finish('ceiling')
      }
      const cleanup = (): void => {
        if (timer !== null) {
          clearTimeout(timer)
          timer = null
        }
        if (allowCeilingWakeup) {
          this._prefixWaitCeilingWaiters.delete(onCeilingWakeup)
        }
      }
      const finish = (outcome: 'resolved' | 'ceiling'): void => {
        if (settled) {
          return
        }
        settled = true
        cleanup()
        resolveWait(outcome)
      }
      if (allowCeilingWakeup) {
        this._prefixWaitCeilingWaiters.add(onCeilingWakeup)
      }
      timer = setTimeout(() => {
        finish('ceiling')
      }, ceilingMs)
      promise.then(
        () => {
          finish('resolved')
        },
        (error: unknown) => {
          if (settled) {
            return
          }
          settled = true
          cleanup()
          rejectWait(error)
        },
      )
    })
  }

  private _applyLoadedPersistentSlot0(): void {
    const hasSeparateSlotsReady = this._prefixSlotsReadyFilePath !== null
    if (
      this.prefixCache.prefixCacheEnabled &&
      this.prefixCache.prefixCacheDir !== null
    ) {
      if (
        this.prefixCache.machine.cache === null &&
        !this.prefixCache.isMachineInFlight()
      ) {
        this.prefixCache.loadPersistentPrefixCache({
          loadRamSlots: !hasSeparateSlotsReady,
        })
      } else if (!hasSeparateSlotsReady) {
        this.prefixCache.loadPersistentRamSlots({ merge: true })
      }
    }
    this._persistentPrefixLoaded = true
    if (!hasSeparateSlotsReady) {
      this._persistentRamSlotsLoaded = true
    } else {
      this._startPrefixSlotsReadyWatcher().catch(() => {})
    }
    this._scheduleBackgroundRamSlotHydration()
  }

  private _startPrefixReadyWatcher(): Promise<void> {
    if (this._persistentPrefixLoaded || this._prefixReadyFilePath === null) {
      return Promise.resolve()
    }
    if (this._prefixLoadPromise !== null) {
      return this._prefixLoadPromise
    }
    const readyFilePath = this._prefixReadyFilePath
    const promise = (async () => {
      if (this._tokenizerInitPromise !== null) {
        await this._tokenizerInitPromise
      }
      await this._waitForFile(readyFilePath, 'prefix ready file')
      this._applyLoadedPersistentSlot0()
    })().catch((error: unknown) => {
      if (this._prefixLoadPromise === promise) {
        this._prefixLoadPromise = null
      }
      throw error
    })
    this._prefixLoadPromise = promise
    return promise
  }

  private _applyLoadedPersistentRamSlots(): void {
    if (this._persistentRamSlotsLoaded) {
      return
    }
    if (
      this.prefixCache.prefixCacheEnabled &&
      this.prefixCache.slotsCacheDir !== null
    ) {
      this.prefixCache.loadPersistentRamSlots({ merge: true })
    }
    this._persistentRamSlotsLoaded = true
    this._scheduleBackgroundRamSlotHydration()
  }

  private _tryLoadPersistentRamSlotsNonBlocking(): void {
    if (
      this._persistentRamSlotsLoaded ||
      this._prefixSlotsReadyFilePath === null
    ) {
      return
    }
    if (existsSync(this._prefixSlotsReadyFilePath)) {
      this._applyLoadedPersistentRamSlots()
    } else {
      this._startPrefixSlotsReadyWatcher().catch(() => {})
    }
  }

  private _startPrefixSlotsReadyWatcher(): Promise<void> {
    if (
      this._persistentRamSlotsLoaded ||
      this._prefixSlotsReadyFilePath === null
    ) {
      return Promise.resolve()
    }
    if (this._prefixSlotsLoadPromise !== null) {
      return this._prefixSlotsLoadPromise
    }
    const slotsReadyFilePath = this._prefixSlotsReadyFilePath
    const promise = (async () => {
      if (this._tokenizerInitPromise !== null) {
        await this._tokenizerInitPromise
      }
      await this._waitForFile(slotsReadyFilePath, 'prefix slots ready file')
      this._applyLoadedPersistentRamSlots()
    })().catch((error: unknown) => {
      if (this._prefixSlotsLoadPromise === promise) {
        this._prefixSlotsLoadPromise = null
      }
      throw error
    })
    this._prefixSlotsLoadPromise = promise
    return promise
  }

  private async _ensurePersistentPrefixCacheLoaded(
    options: {
      readonly promptTokenCount?: number
      readonly allowCeilingWakeup?: boolean
    } = {},
  ): Promise<void> {
    if (this._persistentPrefixLoaded || this._prefixReadyFilePath === null) {
      return
    }
    const watcher = this._startPrefixReadyWatcher()
    if (this._prefixReadyWaitBudgetExhausted) {
      watcher.catch(() => {})
      return
    }
    const ceilingMs = this._computePrefixWaitCeilingMs(options.promptTokenCount)
    if (this._stageWaitTimeoutMs <= ceilingMs) {
      await watcher
      return
    }
    watcher.catch(() => {})
    const waitStarted = performance.now()
    const outcome = await this._awaitWithAdaptiveCeiling(
      watcher,
      ceilingMs,
      options.allowCeilingWakeup === true,
    )
    if (outcome === 'ceiling') {
      this._prefixReadyWaitBudgetExhausted = true
      this._stderrWrite(
        `metal-prefix-wait-ceiling-exceeded wait_ms=${round1(performance.now() - waitStarted)} ceiling_ms=${ceilingMs} file=${this._prefixReadyFilePath}\n`,
      )
      this._notifyPrefixWaitCeilingWaiters()
      if (this._prefixSlotsReadyFilePath !== null) {
        this._startPrefixSlotsReadyWatcher().catch(() => {})
      }
    }
  }

  private async _ensurePersistentRamSlotsLoaded(
    promptTokenCount?: number,
  ): Promise<void> {
    if (
      this._persistentRamSlotsLoaded ||
      this._prefixSlotsReadyFilePath === null
    ) {
      return
    }
    const watcher = this._startPrefixSlotsReadyWatcher()
    watcher.catch(() => {})
    if (this._prefixSlotsWaitBudgetExhausted) {
      return
    }
    const ceilingMs = this._computePrefixWaitCeilingMs(promptTokenCount)
    const waitStarted = performance.now()
    try {
      const outcome = await this._awaitWithAdaptiveCeiling(
        watcher,
        ceilingMs,
        false,
      )
      if (outcome === 'ceiling') {
        this._prefixSlotsWaitBudgetExhausted = true
        this._stderrWrite(
          `metal-prefix-slots-wait-ceiling-exceeded wait_ms=${round1(performance.now() - waitStarted)} ceiling_ms=${ceilingMs} file=${this._prefixSlotsReadyFilePath}\n`,
        )
      }
    } catch {}
  }

  private _cancelScheduledBackgroundHydration(): void {
    if (this._bgHydrateTimer !== null) {
      clearImmediate(this._bgHydrateTimer)
      this._bgHydrateTimer = null
    }
  }

  private _hasPendingBackgroundHydration(): boolean {
    return (
      this.prefixCache.deferredPrefixBin !== null ||
      this.prefixCache.hasAnyPendingRamSlotHydration()
    )
  }

  private _scheduleBackgroundRamSlotHydration(): void {
    if (
      this._closing ||
      !this.warmGuestAlive ||
      this._bgHydratePromise !== null ||
      this._bgHydrateTimer !== null ||
      !this._hasPendingBackgroundHydration()
    ) {
      return
    }
    this._bgHydrateTimer = setImmediate(() => {
      this._bgHydrateTimer = null
      this._runBackgroundRamSlotHydration()
    })
  }

  private _runBackgroundRamSlotHydration(): void {
    if (
      this._closing ||
      !this.warmGuestAlive ||
      this.lock.locked ||
      this.transactionLock.locked ||
      this._bgHydratePromise !== null ||
      !this._hasPendingBackgroundHydration()
    ) {
      return
    }
    const promise = (async () => {
      await this.prefixCache.joinPersist()
      if (
        this._closing ||
        !this.warmGuestAlive ||
        this.lock.locked ||
        this.transactionLock.locked
      ) {
        return
      }
      await this._warmBootLock.acquire()
      try {
        if (this._closing || !this.warmGuestAlive || this.lock.locked) {
          return
        }
        if (this.prefixCache.deferredPrefixBin !== null) {
          this._bgHydrateSlotId = 0
          await this.prefixCache.hydrateWarmGuest()
          return
        }
        const nextSlotId = this.prefixCache.nextPendingRamSlotId()
        if (nextSlotId !== null) {
          this._bgHydrateSlotId = nextSlotId
          await this.prefixCache.ensureRamSlotHydrated(nextSlotId)
        }
      } catch {
      } finally {
        this._warmBootLock.release()
      }
    })().finally(() => {
      if (this._bgHydratePromise === promise) {
        this._bgHydratePromise = null
        this._bgHydrateSlotId = null
      }
      if (
        !this._closing &&
        this.warmGuestAlive &&
        !this.lock.locked &&
        !this.transactionLock.locked &&
        this._hasPendingBackgroundHydration()
      ) {
        this._scheduleBackgroundRamSlotHydration()
      }
    })
    this._bgHydratePromise = promise
  }

  private async _awaitBackgroundHydration(
    ctx?: GenerateRunContext,
  ): Promise<void> {
    const pending = this._bgHydratePromise
    if (pending === null) {
      return
    }
    const hydratingSlot = this._bgHydrateSlotId
    const started = performance.now()
    await pending
    if (
      ctx !== undefined &&
      ((ctx.reuseSlot > 0 && hydratingSlot === ctx.reuseSlot) ||
        (ctx.reuseSlot === 0 && ctx.reuseCheckpoint > 0 && hydratingSlot === 0))
    ) {
      ctx.prefixWaitMs += performance.now() - started
    }
  }

  private _loadPersistentCacheOnInit(): void {
    if (this._prefixReadyFilePath !== null) {
      return
    }
    const hasSeparateSlotsReady = this._prefixSlotsReadyFilePath !== null
    if (
      this.prefixCache.prefixCacheEnabled &&
      this.prefixCache.prefixCacheDir !== null
    ) {
      this.prefixCache.loadPersistentPrefixCache({
        loadRamSlots: !hasSeparateSlotsReady,
      })
    }
    this._persistentPrefixLoaded = true
    if (!hasSeparateSlotsReady) {
      this._persistentRamSlotsLoaded = true
    } else {
      this._startPrefixSlotsReadyWatcher().catch(() => {})
    }
  }

  private async _ensureWarmMtpShortlist(): Promise<void> {
    if (
      this._warmShortlistWritten ||
      this._warmSamplerPath === null ||
      this._tokenizer === null ||
      !this.isMtpActive()
    ) {
      return
    }
    try {
      await this.tokenizerRequest('write-shortlist', {
        logits_path: this._warmSamplerPath,
      })
      this._warmShortlistWritten = true
    } catch {}
  }

  private async _initWithStageWait(
    modelPath: string,
    stageFilePath: string,
    startWarmDuringInit: boolean,
  ): Promise<void> {
    const hasSnapshotCow = this._kvmFeatureArgs.includes('--snapshot-cow')
    // When booting from a CoW snapshot with stage file already present, launch
    // aiah-kvm --snapshot-cow in parallel with aiah-metal-codec init when
    // spawning a fresh tokenizer. When attaching to a persistent --tokenizer-sock
    // sidecar, attach first (~1 ms) so aiah-kvm receives the sidecar's real
    // sampler_ipc_sock instead of an unlistened reserved path.
    if (hasSnapshotCow && startWarmDuringInit && existsSync(stageFilePath)) {
      this._refreshModelMetadata(modelPath)
      this.draftModelPath = MetalAdapter.resolveDraftModelPath(
        this.guestDir,
        this._explicitDraftModel,
        this._env,
      )
      if (this._tokenizerSockPath !== null) {
        await this._initTokenizer()
        this._loadPersistentCacheOnInit()
        this.startWarmGuestBackground()
        return
      }
      let resolveTokenizerInit!: () => void
      const tokenizerInitDone = new Promise<void>(resolveDone => {
        resolveTokenizerInit = resolveDone
      })
      this._tokenizerInitPromise = tokenizerInitDone
      this._reserveSamplerIpcSockPath()
      this.startWarmGuestBackground()
      try {
        await this._initTokenizer()
      } finally {
        if (this._tokenizerInitPromise === tokenizerInitDone) {
          this._tokenizerInitPromise = null
        }
        resolveTokenizerInit()
      }
      await this._ensureWarmMtpShortlist()
      this._loadPersistentCacheOnInit()
      return
    }
    // Start TokenizerProcess FIRST so GGUF metadata & chat templates warm
    // up in parallel while guest ELF / MTP staging finishes.
    await this._initTokenizer()
    await this._waitForFile(stageFilePath, 'stage file')
    // Refresh model stat identity AFTER staging/download finishes, since
    // download-model updates model.gguf mtime while writing ranges 1..N.
    this._refreshModelMetadata(modelPath)
    this.draftModelPath = MetalAdapter.resolveDraftModelPath(
      this.guestDir,
      this._explicitDraftModel,
      this._env,
    )
    this._loadPersistentCacheOnInit()
    if (startWarmDuringInit) {
      this.startWarmGuestBackground()
    }
  }

  private async _initWithoutStageWait(
    startWarmDuringInit: boolean,
  ): Promise<void> {
    const hasSnapshotCow = this._kvmFeatureArgs.includes('--snapshot-cow')
    const deferWarmForCache =
      !hasSnapshotCow &&
      this.prefixCache.prefixCacheDir !== null &&
      this._prefixReadyFilePath === null
    if (this._tokenizerSockPath !== null) {
      // Attach to the already-warm tokenizer sidecar (~1 ms) before spawning
      // aiah-kvm so the warm guest gets the sidecar's real sampler_ipc_sock
      // (avoiding a 500 ms connect_sampler_ipc timeout on every persistent go).
      await this._initTokenizer()
      if (!deferWarmForCache && startWarmDuringInit) {
        this.startWarmGuestBackground()
      }
      this._loadPersistentCacheOnInit()
      if (deferWarmForCache && startWarmDuringInit) {
        this.startWarmGuestBackground()
      }
      return
    }
    let resolveTokenizerInit!: () => void
    const tokenizerInitDone = new Promise<void>(resolveDone => {
      resolveTokenizerInit = resolveDone
    })
    this._tokenizerInitPromise = tokenizerInitDone
    this._reserveSamplerIpcSockPath()
    if (!deferWarmForCache && startWarmDuringInit) {
      this.startWarmGuestBackground()
    }
    try {
      await this._initTokenizer()
    } finally {
      if (this._tokenizerInitPromise === tokenizerInitDone) {
        this._tokenizerInitPromise = null
      }
      resolveTokenizerInit()
    }
    await this._ensureWarmMtpShortlist()
    this._loadPersistentCacheOnInit()
    if (deferWarmForCache && startWarmDuringInit) {
      this.startWarmGuestBackground()
    }
  }

  private async _cleanupFailedInit(): Promise<void> {
    this._closing = true
    await this._awaitWarmBootTimeout()
    await this._closeWarmGuest()
    if (isTokenizerClient(this._tokenizer)) {
      try {
        await this._tokenizer.close()
      } catch {}
    }
    this._tokenizer = null
    if (this._ownsSamplerIpcSock) {
      safeUnlinkSync(this._samplerIpcSockPath)
    }
    this._samplerIpcSockPath = null
    this._ownsSamplerIpcSock = false
    this._releaseHighRam()
  }

  private async _awaitWarmBootTimeout(): Promise<void> {
    const pending = this._warmBootPromise
    if (pending === null) {
      return
    }
    if (this._closing) {
      this._warmReader?.close()
      if (this._warmProc !== null && !isChildExited(this._warmProc)) {
        killChildGroup(this._warmProc, 'SIGKILL')
      }
    }
    await Promise.race([pending, delay(WARM_BOOT_CLOSE_WAIT_MS)])
  }

  private _createWarmBridge(): WarmGuestSyncBridge {
    return {
      isWarmAlive: () => this.warmGuestAlive,
      syncFileIn: (filePath, slices, checkpoint = 0) =>
        this._warmSyncCommand(
          formatSyncFileInCmd(checkpoint, filePath, slices),
        ),
      syncFileOut: (filePath, slices) =>
        this._warmSyncCommand(formatSyncFileOutCmd(filePath, slices)),
      syncInBatch: slices =>
        this._warmSyncCommand(formatSyncInBatchCmd(slices)),
      syncOutBatch: slices =>
        this._warmSyncCommand(formatSyncOutBatchCmd(slices)),
      syncDraftInSlices: (filePath, slices) =>
        this._warmSyncCommand(
          formatDraftSlicesCmd('sync-draft-in-slices', filePath, slices),
        ),
      syncDraftOutSlices: (filePath, slices) =>
        this._warmSyncCommand(
          formatDraftSlicesCmd('sync-draft-out-slices', filePath, slices),
        ),
    }
  }

  private async _warmSyncCommand(cmd: string): Promise<boolean> {
    const proc = this._warmProc
    const reader = this._warmReader
    if (
      proc === null ||
      reader === null ||
      isChildExited(proc) ||
      proc.stdin === null
    ) {
      return false
    }
    try {
      await writeStdinAsync(proc.stdin, cmd)
      const reply = await reader.readLine()
      return reply !== null && reply.trim() === 'synced'
    } catch {
      return false
    }
  }

  private async _closeWarmGuest(): Promise<void> {
    await this._warmBootLock.acquire()
    try {
      await this._closeWarmGuestLocked()
    } finally {
      this._warmBootLock.release()
    }
  }

  private async _closeWarmGuestLocked(): Promise<void> {
    const proc = this._warmProc
    const reader = this._warmReader
    this._warmProc = null
    this._warmReader = null
    this._warmVcpus = null
    this._warmIsa = null
    this._warmMtpReady = false
    this._warmFusedMultiReqFailed = false
    this._warmDirectPrefillFailed = false
    this._warmDirectPrefillExtFailed = false
    this._pendingHintTokens = []
    this._pendingHintKey = null
    this._pendingClearHints = false
    this._lastSentHintKey = ''
    this._activeDraftHints = []
    this._pendingDiffTrie = null
    this._diffTrieWritten = false
    this._batchMultiReqSlots.clear()
    this._batchSharedPrefixTokens = []
    this.prefixCache.onWarmGuestClosed(proc !== null)

    reader?.close()
    if (proc !== null) {
      await this._terminateWarmProc(proc)
    }
    safeCloseFd(this._warmSamplerFd)
    this._warmSamplerFd = null
    this._lastStreamWaitCycles = 0
    safeUnlinkSync(this._warmSamplerPath)
    this._warmSamplerPath = null
    this._warmShortlistWritten = false
  }

  private async _terminateWarmProc(proc: ChildProcess): Promise<void> {
    if (!isChildExited(proc)) {
      if (proc.stdin !== null && !proc.stdin.destroyed) {
        try {
          await writeStdinAsync(proc.stdin, 'quit\n')
        } catch {}
        try {
          proc.stdin.end()
        } catch {}
      }
      const graceful = await waitForChildExit(proc, WARM_CLOSE_GRACE_MS)
      if (!graceful.exited && !isChildExited(proc)) {
        killChildGroup(proc, 'SIGKILL')
        await waitForChildExit(proc, WARM_CLOSE_GRACE_MS)
      }
    }
    destroyPipes(proc)
  }

  private async _ensureWarmGuest(): Promise<{
    readonly proc: ChildProcess
    readonly reader: LineReader
  }> {
    await this._warmBootLock.acquire()
    try {
      return await this._ensureWarmGuestLocked()
    } finally {
      this._warmBootLock.release()
    }
  }

  private async _ensureWarmGuestLocked(): Promise<{
    readonly proc: ChildProcess
    readonly reader: LineReader
  }> {
    if (
      this._warmProc !== null &&
      this._warmReader !== null &&
      !isChildExited(this._warmProc)
    ) {
      return { proc: this._warmProc, reader: this._warmReader }
    }
    if (
      this._warmProc !== null ||
      this._warmSamplerFd !== null ||
      this._warmSamplerPath !== null
    ) {
      await this._closeWarmGuestLocked()
    }
    const { proc, reader } = await this._spawnWarmGuest()
    this._warmProc = proc
    this._warmReader = reader
    if (this._closing) {
      await this._closeWarmGuestLocked()
      throw new AdapterError(
        'Persistent metal guest boot aborted during close',
        502,
        'guest_error',
      )
    }
    const ready = await this._readUntilGuestReady(reader)
    if (!ready || this._closing) {
      await this._closeWarmGuestLocked()
      throw new AdapterError(
        'Persistent metal guest failed to boot',
        502,
        'guest_error',
      )
    }
    try {
      await this._ensurePersistentPrefixCacheLoaded({
        allowCeilingWakeup: true,
      })
      await this.prefixCache.hydrateWarmGuest()
    } catch (error: unknown) {
      await this._closeWarmGuestLocked()
      throw error
    }
    return { proc, reader }
  }

  private _openDraftFd(): {
    readonly draftFd: number | null
    readonly draftBytes: number
  } {
    if (
      this.draftModelPath === null ||
      (this._env['AIAH_METAL_DISABLE_DRAFT'] ?? '').toLowerCase() === 'true' ||
      !isRegularFile(this.draftModelPath)
    ) {
      return { draftFd: null, draftBytes: 0 }
    }
    const fd = openSync(this.draftModelPath, 'r')
    const size = fstatSync(fd).size
    if (size <= 0) {
      safeCloseFd(fd)
      return { draftFd: null, draftBytes: 0 }
    }
    return { draftFd: fd, draftBytes: size }
  }

  private async _spawnWarmGuest(): Promise<{
    readonly proc: ChildProcess
    readonly reader: LineReader
  }> {
    const kvmBin = this._resolveKvmBin()
    if (kvmBin === null || this.modelPath === null) {
      throw new AdapterError(
        'Warm guest KVM binary is unavailable',
        502,
        'guest_error',
      )
    }
    const wantRwModel = this._kvmFeatureArgs.includes('--repack-in-place')
    let modelFd: number
    if (wantRwModel) {
      try {
        modelFd = openSync(this.modelPath, 'r+')
      } catch {
        modelFd = openSync(this.modelPath, 'r')
      }
    } else {
      modelFd = openSync(this.modelPath, 'r')
    }
    let draftFd: number | null = null
    try {
      const modelSize = fstatSync(modelFd).size
      const mappedBytes = Math.ceil(modelSize / PAGE_BYTES) * PAGE_BYTES
      const tailRamBytes = 0
      const ramSize = LOW_RAM_BELOW_4G + mappedBytes
      const draftInfo = this._openDraftFd()
      draftFd = draftInfo.draftFd
      const samplerFile = createTempFileSync(
        samplerTempDir(),
        'aiah-metal-warm-',
        SAMPLER_BYTES,
      )
      this._warmSamplerFd = samplerFile.fd
      this._warmSamplerPath = samplerFile.path
      this._warmShortlistWritten = false
      await this._ensureWarmMtpShortlist()
      const samplerIpcSockPath = this._samplerIpcSockPath
      const args = buildWarmGuestArgs({
        guestDir: this.guestDir,
        context: this.context,
        mappedBytes,
        tailRamBytes,
        ramSize,
        draftBytes: draftInfo.draftBytes,
        hasDraft: draftFd !== null,
        samplerPath: samplerFile.path,
        samplerIpcSockPath,
        highRamPath: this.prefixCache.highRamPath,
        streamProgressFilePath: this._streamProgressFilePath,
        persistEnabled:
          this.prefixCache.prefixCacheDir !== null ||
          this.prefixCache.slotsCacheDir !== null,
        vcpus: resolveVcpus(this._env),
        moeSelfSpec:
          this._env['AIAH_METAL_MOE_SELF_SPEC'] === '1' ||
          this._env['AIAH_METAL_MOE_SELF_SPEC']?.toLowerCase() === 'true',
        extraFeatureArgs: this._kvmFeatureArgs,
      })
      const stdio: StdioOptions =
        draftFd !== null
          ? ['pipe', 'pipe', 'inherit', modelFd, draftFd]
          : ['pipe', 'pipe', 'inherit', modelFd]
      const proc = this._spawnImpl(kvmBin, args, {
        stdio,
        detached: true,
        env: this._env,
      })
      if (proc.stdin === null || proc.stdout === null) {
        killChildGroup(proc, 'SIGKILL')
        throw new AdapterError(
          'Persistent metal guest failed to boot',
          502,
          'guest_error',
        )
      }
      proc.stdin.on('error', () => {})
      proc.on('error', () => {})
      return { proc, reader: new LineReader(proc.stdout) }
    } finally {
      safeCloseFd(modelFd)
      safeCloseFd(draftFd)
    }
  }

  private async _readUntilGuestReady(reader: LineReader): Promise<boolean> {
    while (true) {
      const line = await reader.readLine()
      if (line === null) {
        return false
      }
      if (line.startsWith('SMP workers ready: ')) {
        const val = line.slice('SMP workers ready: '.length).trim()
        if (DECIMAL_RE.test(val)) {
          this._warmVcpus = Number.parseInt(val, 10)
        }
      } else if (line.startsWith('SMP unavailable')) {
        this._warmVcpus = 1
      } else if (line.startsWith('ISA: ')) {
        this._warmIsa = line.slice('ISA: '.length).trim()
      } else if (line.trim() === 'Draft model ready (Qwen3.5-4B-MTP)') {
        this._warmMtpReady = true
      } else if (line.trim() === 'guest-ready') {
        return true
      }
    }
  }

  private async _applyPromptTemplate(
    templatePayload: Record<string, unknown>,
    updateThinkState = true,
  ): Promise<{
    readonly promptText: string
    readonly opensThink: boolean
    readonly tokens: number[] | null
    readonly statePreserved: boolean
  }> {
    const template =
      isTokenizerClient(this._tokenizer) &&
      typeof this._tokenizer.applyTemplate === 'function'
        ? await this._tokenizer.applyTemplate(templatePayload)
        : await this.tokenizerRequest('apply-template', templatePayload)
    const prompt = template['prompt']
    if (typeof prompt !== 'string') {
      throw new AdapterError(
        'Tokenizer helper did not return a rendered prompt',
        502,
        'tokenizer_error',
      )
    }
    const opensThink = computeOpensThink(
      prompt,
      this._profile.thinkStartTag,
      this._profile.thinkEndTag,
    )
    if (updateThinkState) {
      this.lastPromptOpensThink = opensThink
      this._lastPromptText = prompt
    }
    return {
      promptText: prompt,
      opensThink,
      tokens: parseOptionalPromptTokens(template['tokens']),
      statePreserved: template['state_preserved'] === true,
    }
  }

  private async _restoreTemplateState(
    messages: unknown,
    responseFormat: unknown,
    tools: readonly NormalizedTool[] | null,
    toolChoice: string | null,
    parallelToolCalls: boolean,
    tokens: readonly number[] | null,
  ): Promise<void> {
    const templatePayload = buildTemplatePayload(
      messages,
      responseFormat,
      tools,
      toolChoice,
      parallelToolCalls,
    )
    const rawPayload = templatePayload as unknown as Record<string, unknown>
    const templateKey = stableStringify(templatePayload)
    const applied = await this._applyPromptTemplate(rawPayload)
    const hasGrammarOrTools = templateHasGrammarOrTools(rawPayload)
    this._activeTokenizerTemplateKey = templateKey
    this._activeTokenizerHasGrammarOrTools = hasGrammarOrTools
    if (tokens !== null) {
      this._setTemplateCacheEntry(templateKey, {
        tokens: [...tokens],
        promptText: applied.promptText,
        opensThink: applied.opensThink,
        hasGrammarOrTools,
        grammarPrewarmed: !hasGrammarOrTools,
      })
    }
  }

  private _extractLeadingSystemMessages(
    messages: readonly unknown[],
  ): Array<Record<string, unknown>> {
    const leading: Array<Record<string, unknown>> = []
    for (const msg of messages) {
      if (
        !isRecord(msg) ||
        (msg['role'] !== 'system' && msg['role'] !== 'developer')
      ) {
        break
      }
      leading.push(msg)
    }
    return leading
  }

  private async _resolveStaticProbeTokens(
    probeMessages: ReadonlyArray<Record<string, unknown>>,
    responseFormat: unknown,
    tools: readonly NormalizedTool[] | null,
    toolChoice: string | null,
    parallelToolCalls: boolean,
  ): Promise<number[] | null> {
    let probeKey: string | null = null
    if (isTokenizerClient(this._tokenizer)) {
      probeKey = stableStringify({
        messages: probeMessages,
        response_format: responseFormat ?? null,
        tools: tools ?? null,
        tool_choice: toolChoice ?? null,
        parallel_tool_calls: parallelToolCalls,
      })
      const cached = this._staticProbeCache.get(probeKey)
      if (cached !== undefined) {
        return cached
      }
    }
    this._lastTokenizeStatePreserved = false
    this._lastStaticProbeClobberedState = true
    let staticTokens: number[]
    try {
      staticTokens = await this.tokenizePrompt(
        probeMessages,
        responseFormat,
        tools,
        toolChoice,
        parallelToolCalls,
        true,
      )
      this._lastStaticProbeClobberedState = !this._lastTokenizeStatePreserved
    } catch (error: unknown) {
      if (error instanceof AdapterError) {
        return null
      }
      throw error
    }
    if (probeKey !== null) {
      if (this._staticProbeCache.size >= 64) {
        this._staticProbeCache.clear()
      }
      this._staticProbeCache.set(probeKey, [...staticTokens])
    }
    return staticTokens
  }

  private async _prepareDraftHints(
    fmt: unknown,
    tools: readonly NormalizedTool[] | null,
    choice: string | null,
    messages?: unknown,
  ): Promise<void> {
    this._pendingHintTokens = []
    this._pendingHintKey = null
    this._pendingClearHints = false
    this._activeDraftHints = []
    const fragments = buildDraftHintFragments(
      fmt,
      tools,
      choice,
      messages,
      this._profile.thinkEndTag,
    )
    if (fragments.length === 0) {
      this._pendingClearHints = this._lastSentHintKey !== ''
      return
    }
    const key = fragments.join('\0')
    const cachedSeqs = await this._resolveHintSequences(key, fragments)
    if (cachedSeqs === null || cachedSeqs.length === 0) {
      this._pendingClearHints = this._lastSentHintKey !== ''
      return
    }
    this._activeDraftHints = cachedSeqs
    if (!this.canUseWarmGuest() || this._lastSentHintKey === key) {
      return
    }
    const hintTokens = this._packHintTokenBuffer(cachedSeqs)
    if (hintTokens.length > 0) {
      this._pendingHintTokens = hintTokens
      this._pendingHintKey = key
    } else {
      this._pendingClearHints = this._lastSentHintKey !== ''
    }
  }

  private async _resolveHintSequences(
    key: string,
    fragments: readonly string[],
  ): Promise<number[][] | null> {
    const existing = this._hintSequencesCache.get(key)
    if (existing !== undefined) {
      return existing
    }
    let seqs = await this._tokenizeHintFragmentsBatched(fragments)
    if (seqs === null) {
      seqs = await this._tokenizeHintFragmentsIndividually(fragments)
    }
    if (seqs === null) {
      return null
    }
    if (this._hintSequencesCache.size >= 64) {
      this._hintSequencesCache.clear()
    }
    this._hintSequencesCache.set(key, seqs)
    return seqs
  }

  private async _tokenizeHintFragmentsBatched(
    fragments: readonly string[],
  ): Promise<number[][] | null> {
    const separatorText = this._endoftextText
    const separatorTokenId = this._endoftextTokenId
    if (
      !isTokenizerClient(this._tokenizer) ||
      fragments.length <= 1 ||
      separatorText.length === 0 ||
      fragments.some(frag => frag.includes(separatorText))
    ) {
      return null
    }
    try {
      const encoded = await this.tokenizerRequest('tokenize', {
        content: fragments.join(separatorText),
        add_special: false,
        parse_special: true,
      })
      const rawToks = encoded['tokens']
      if (!Array.isArray(rawToks)) {
        return null
      }
      const groups: number[][] = []
      let current: number[] = []
      for (const t of rawToks) {
        if (t === separatorTokenId) {
          groups.push(current)
          current = []
        } else if (isValidTokenId(t, this._vocabSize)) {
          current.push(t)
        }
      }
      groups.push(current)
      if (groups.length === fragments.length) {
        return groups.filter(group => group.length >= 3)
      }
      return null
    } catch {
      return null
    }
  }

  private async _tokenizeHintFragmentsIndividually(
    fragments: readonly string[],
  ): Promise<number[][] | null> {
    const seqs: number[][] = []
    for (const frag of fragments) {
      let encoded: Record<string, unknown>
      try {
        encoded = await this.tokenizerRequest('tokenize', {
          content: frag,
          add_special: false,
          parse_special: true,
        })
      } catch {
        return null
      }
      const rawToks = encoded['tokens']
      if (!Array.isArray(rawToks)) {
        continue
      }
      const valid = rawToks.filter(t => isValidTokenId(t, this._vocabSize))
      if (valid.length >= 3) {
        seqs.push(valid)
      }
    }
    return seqs
  }

  private _packHintTokenBuffer(seqs: readonly number[][]): number[] {
    const hintTokens: number[] = []
    for (const valid of seqs) {
      if (hintTokens.length > 0) {
        hintTokens.push(0xff_ff_ff_ff)
      }
      hintTokens.push(...valid)
      if (hintTokens.length >= SAMPLER_HINT_MAX_TOKENS) {
        return hintTokens.slice(0, SAMPLER_HINT_MAX_TOKENS)
      }
    }
    return hintTokens
  }

  private _consumePendingHints(): PendingDraftHints {
    const activeHints = this._activeDraftHints
    this._activeDraftHints = []
    const hintTokens = this._pendingHintTokens.slice(0, SAMPLER_HINT_MAX_TOKENS)
    this._pendingHintTokens = []
    const hintKey = this._pendingHintKey
    this._pendingHintKey = null
    const clearHints = this._pendingClearHints
    this._pendingClearHints = false
    return { activeHints, hintTokens, hintKey, clearHints }
  }

  private _createGenerateContext(
    tokens: readonly number[],
    count: number,
    options: GenerateOptions,
  ): GenerateRunContext {
    const reuseCheckpoint = options.reuseCheckpoint ?? 0
    const saveCheckpoint = options.saveCheckpoint ?? 0
    const reuseSlot = options.reuseSlot ?? this.prefixCache.pendingReuseSlot
    const saveRamSlot =
      options.saveRamSlot ?? this.prefixCache.pendingSaveRamSlot
    const saveCheckpoint2 =
      options.saveCheckpoint2 ?? this.prefixCache.pendingSaveCheckpoint2
    const saveRamSlot2 =
      options.saveRamSlot2 ?? this.prefixCache.pendingSaveRamSlot2
    const useWarm = this.canUseWarmGuest()
    const skipSlot0Save = this.prefixCache.shouldSkipSlot0Save(
      useWarm,
      reuseCheckpoint,
      saveCheckpoint,
      reuseSlot,
      saveRamSlot,
      saveRamSlot2,
    )
    const skipSlot0 =
      !skipSlot0Save &&
      this.prefixCache.shouldSkipSlot0(useWarm, saveCheckpoint, saveRamSlot)
    const guestSaveCheckpoint = skipSlot0Save ? 0 : saveCheckpoint
    return {
      tokens,
      count,
      sampler: options.sampler ?? null,
      onToken: options.onToken,
      batchTokenDrain: options.batchTokenDrain ?? false,
      reuseCheckpoint,
      saveCheckpoint,
      guestSaveCheckpoint,
      reuseSlot,
      saveRamSlot,
      saveCheckpoint2,
      saveRamSlot2,
      skipSlot0Save,
      skipSlot0,
      useWarm,
      startedAt: performance.now(),
      run: new GuestRunMachine(),
      runAbort: new AbortController(),
      proc: null,
      reader: null,
      samplerPath: null,
      generated: [],
      firstTokenMs: null,
      firstSampleMs: null,
      warmWaitMs: null,
      prefixWaitMs: options.prefixWaitMs ?? 0,
      initSamplerMs: null,
      sampleTotalMs: 0,
      sampleEvents: 0,
      specEvents: 0,
      specAcceptedDrafts: 0,
      draftEvents: 0,
      draftAccepted: 0,
      draftDrafted: 0,
      vcpus: null,
      isa: null,
      profile: null,
      cacheRestored: false,
      lastSaved: 0,
      warmCompleted: false,
      errorCode: 'none',
    }
  }

  private async _initSamplerForPath(
    ctx: GenerateRunContext,
    logitsPath: string,
    activeHints: readonly number[][],
  ): Promise<void> {
    if (ctx.sampler === null) {
      return
    }
    const started = performance.now()
    const initPayload: Record<string, unknown> = {
      logits_path: logitsPath,
      ...ctx.sampler,
    }
    if (activeHints.length > 0) {
      initPayload['draft_hints'] = activeHints
    }
    await this.tokenizerRequest('init-sampler', initPayload)
    ctx.initSamplerMs = (ctx.initSamplerMs ?? 0) + (performance.now() - started)
  }

  private async _prepareWarmRun(
    ctx: GenerateRunContext,
    hints: PendingDraftHints,
  ): Promise<void> {
    const tokenCsv = Buffer.from(`${ctx.tokens.join(',')}\0`, 'ascii')
    if (tokenCsv.byteLength > SAMPLER_BYTES - TOKEN_BASE_BYTES) {
      throw new AdapterError(
        'Prompt exceeds guest token buffer',
        400,
        'context_length_exceeded',
      )
    }
    const initialSamplerPath = this._warmSamplerPath
    const canOverlapInit =
      ctx.sampler !== null &&
      initialSamplerPath !== null &&
      (this._warmProc === null || !isChildExited(this._warmProc))
    const warmWaitStarted = performance.now()
    const warmPromise = this.prefixCache
      .joinPersist()
      .then(() => this._awaitBackgroundHydration(ctx))
      .then(() => this._ensureWarmGuest())
      .then(async res => {
        if (
          ctx.reuseSlot === 0 &&
          ctx.reuseCheckpoint > 0 &&
          this.prefixCache.deferredPrefixBin !== null
        ) {
          const hydrateStarted = performance.now()
          await this.prefixCache.hydrateWarmGuest()
          ctx.prefixWaitMs += performance.now() - hydrateStarted
        }
        if (
          ctx.reuseSlot > 0 &&
          this.prefixCache.hasPendingRamSlotHydration(ctx.reuseSlot)
        ) {
          const hydrateStarted = performance.now()
          await this.prefixCache.ensureRamSlotHydrated(ctx.reuseSlot)
          ctx.prefixWaitMs += performance.now() - hydrateStarted
        }
        ctx.warmWaitMs = performance.now() - warmWaitStarted
        return res
      })
    if (canOverlapInit) {
      let overlapInitError: unknown = null
      let overlapInitFailed = false
      const initPromise = this._initSamplerForPath(
        ctx,
        initialSamplerPath,
        hints.activeHints,
      ).catch((error: unknown) => {
        overlapInitError = error
        overlapInitFailed = true
      })
      const [warmResult] = await Promise.all([warmPromise, initPromise])
      ctx.proc = warmResult.proc
      ctx.reader = warmResult.reader
      ctx.vcpus = this._warmVcpus
      ctx.isa = this._warmIsa
      if (
        this._warmSamplerPath !== null &&
        this._warmSamplerPath !== initialSamplerPath
      ) {
        await this._initSamplerForPath(
          ctx,
          this._warmSamplerPath,
          hints.activeHints,
        )
      } else if (overlapInitFailed) {
        throw overlapInitError
      }
    } else {
      const { proc, reader } = await warmPromise
      ctx.proc = proc
      ctx.reader = reader
      ctx.vcpus = this._warmVcpus
      ctx.isa = this._warmIsa
      if (ctx.sampler !== null && this._warmSamplerPath !== null) {
        await this._initSamplerForPath(
          ctx,
          this._warmSamplerPath,
          hints.activeHints,
        )
      }
    }
    this.prefixCache.evictRamSlotsForWrite(ctx.saveRamSlot, ctx.saveRamSlot2)
    this._writeWarmSharedRequest(
      ctx,
      tokenCsv,
      hints.hintTokens,
      hints.hintKey,
      hints.clearHints,
    )
  }

  private _writeWarmSharedRequest(
    ctx: GenerateRunContext,
    tokenCsv: Buffer,
    hintTokens: readonly number[],
    hintKey: string | null,
    clearHints = false,
  ): void {
    const samplerFd = this._warmSamplerFd
    if (samplerFd === null) {
      throw new AdapterError(
        'Warm guest sampler file is unavailable',
        502,
        'guest_error',
      )
    }
    if (hintTokens.length > 0) {
      pwriteAllSync(
        samplerFd,
        packUint32Array(hintTokens),
        SAMPLER_HINT_TOKENS_BYTES,
      )
      this._lastSentHintKey = hintKey ?? ''
      pwriteAllSync(
        samplerFd,
        packUint32(hintTokens.length),
        SAMPLER_HINT_COUNT_BYTES,
      )
    } else if (clearHints && this._lastSentHintKey !== '') {
      this._lastSentHintKey = ''
      pwriteAllSync(
        samplerFd,
        packUint32(SAMPLER_HINT_CLEAR_SENTINEL),
        SAMPLER_HINT_COUNT_BYTES,
      )
    } else {
      pwriteAllSync(samplerFd, packUint32(0), SAMPLER_HINT_COUNT_BYTES)
    }
    this._flushPendingDiffTrieToWarmShm(samplerFd)
    pwriteAllSync(samplerFd, tokenCsv, TOKEN_BASE_BYTES)
    const reqBuf = packPersistentRequest({
      count: ctx.count,
      samplerEnabled: ctx.sampler !== null,
      reuseCheckpoint: ctx.reuseCheckpoint,
      guestSaveCheckpoint: ctx.guestSaveCheckpoint,
      reuseSlot: ctx.reuseSlot,
      saveRamSlot: ctx.saveRamSlot,
      saveCheckpoint2: ctx.saveCheckpoint2,
      saveRamSlot2: ctx.saveRamSlot2,
      reasoningBudget: this._pendingReasoningBudget,
      endThinkToken: this._pendingEndThinkToken,
      writeLogits: computeWriteLogits(ctx.sampler),
      skipSlot0: ctx.skipSlot0,
    })
    pwriteAllSync(samplerFd, reqBuf, PERSISTENT_REQ_BYTES)
  }

  private _flushPendingDiffTrieToWarmShm(samplerFd: number): void {
    const pending = this._pendingDiffTrie
    if (
      pending !== null &&
      pending.byteLength > 0 &&
      pending.byteLength <= SAMPLER_DIFF_TRIE_MAX_BYTES
    ) {
      pwriteAllSync(
        samplerFd,
        pending,
        SAMPLER_SYNC_BYTES + SAMPLER_DIFF_TRIE_OFFSET,
      )
      this._diffTrieWritten = true
      return
    }
    if (this._diffTrieWritten) {
      pwriteAllSync(
        samplerFd,
        Buffer.alloc(DIFF_TRIE_HEADER_BYTES),
        SAMPLER_SYNC_BYTES + SAMPLER_DIFF_TRIE_OFFSET,
      )
      this._diffTrieWritten = false
    }
  }

  private async _prepareColdRun(
    ctx: GenerateRunContext,
    activeHints: readonly number[][],
  ): Promise<void> {
    await this.prefixCache.joinPersist()
    if (!this._persistentPrefixLoaded && this._prefixReadyFilePath !== null) {
      const prefixWaitStarted = performance.now()
      await this._ensurePersistentPrefixCacheLoaded({
        promptTokenCount: ctx.tokens.length,
      })
      ctx.prefixWaitMs += performance.now() - prefixWaitStarted
    }
    if (this.prefixCache.deferredPrefixBin !== null) {
      this.prefixCache.materializeDeferredPrefixBin()
    }
    const childEnv: NodeJS.ProcessEnv = {
      ...this._env,
      AIAH_CONTEXT: String(this.context),
    }
    if (this.prefixCache.highRamPath !== null) {
      childEnv['AIAH_METAL_HIGH_RAM_FILE'] = this.prefixCache.highRamPath
      childEnv['AIAH_METAL_REUSE_TOKENS'] = String(ctx.reuseCheckpoint)
      childEnv['AIAH_METAL_SAVE_TOKENS'] = String(ctx.saveCheckpoint)
    } else if (ctx.reuseCheckpoint > 0 || ctx.saveCheckpoint > 0) {
      throw new AdapterError(
        'Prefix cache backing is unavailable',
        500,
        'cache_error',
      )
    }
    if (ctx.sampler !== null) {
      const samplerFile = createTempFileSync(
        samplerTempDir(),
        'aiah-metal-sampler-',
        SAMPLER_BYTES,
      )
      safeCloseFd(samplerFile.fd)
      ctx.samplerPath = samplerFile.path
      childEnv['AIAH_METAL_SAMPLER_FILE'] = samplerFile.path
      await this._initSamplerForPath(ctx, samplerFile.path, activeHints)
    }
    const proc = this._spawnImpl(
      this._nodeBin,
      [
        this._guestLauncherPath,
        'run',
        this.guestDir,
        '--tokens-stdin',
        String(ctx.count),
      ],
      {
        stdio: ['pipe', 'pipe', 'inherit'],
        detached: true,
        env: childEnv,
      },
    )
    if (proc.stdin === null || proc.stdout === null) {
      killChildGroup(proc, 'SIGKILL')
      throw new AdapterError(
        'Could not run the metal guest',
        502,
        'guest_error',
      )
    }
    proc.stdin.on('error', () => {})
    proc.on('error', () => {})
    ctx.proc = proc
    ctx.reader = new LineReader(proc.stdout)
  }

  private _attachCancelMonitor(
    ctx: GenerateRunContext,
    signal: AbortSignal | undefined,
  ): () => void {
    if (signal === undefined) {
      return () => {}
    }
    const onAbort = (): void => {
      if (ctx.run.transition(GuestRunState.CANCELLED)) {
        killChildGroup(ctx.proc, 'SIGTERM')
        ctx.runAbort.abort(new Error('cancelled'))
      }
    }
    if (signal.aborted) {
      onAbort()
      return () => {}
    }
    signal.addEventListener('abort', onAbort, { once: true })
    return () => {
      signal.removeEventListener('abort', onAbort)
    }
  }

  private _startDeadlineTimer(
    ctx: GenerateRunContext,
  ): ReturnType<typeof setTimeout> {
    return setTimeout(() => {
      if (ctx.run.transition(GuestRunState.TIMED_OUT)) {
        killChildGroup(ctx.proc, 'SIGKILL')
        ctx.runAbort.abort(new Error('deadline'))
      }
    }, this._deadlineMs)
  }

  private async _sendRunTrigger(ctx: GenerateRunContext): Promise<void> {
    const stdin = ctx.proc?.stdin
    if (stdin === null || stdin === undefined) {
      throw new AdapterError(
        'Could not run the metal guest',
        502,
        'guest_error',
      )
    }
    if (ctx.useWarm) {
      await writeStdinAsync(stdin, 'go\n')
      return
    }
    await writeStdinAsync(stdin, `${ctx.tokens.join(',')}\n`)
    stdin.end()
  }

  private async _runGuestOutputLoop(ctx: GenerateRunContext): Promise<void> {
    if (!ctx.run.transition(GuestRunState.RUNNING) || ctx.reader === null) {
      return
    }
    while (!ctx.run.isTerminal) {
      let line: string | null
      try {
        line = await ctx.reader.readLine(undefined, ctx.runAbort.signal)
      } catch (error: unknown) {
        if (ctx.run.isTerminal) {
          break
        }
        throw error
      }
      if (line === null || ctx.run.isTerminal) {
        break
      }
      const shouldStop = await this._handleGuestLine(ctx, line)
      if (shouldStop) {
        break
      }
    }
  }

  private async _handleGuestLine(
    ctx: GenerateRunContext,
    line: string,
  ): Promise<boolean> {
    const trimmed = line.trim()
    if (ctx.useWarm && trimmed === 'request-done') {
      ctx.warmCompleted = true
      return true
    }
    if (this._handleDiagnosticOrMetricLine(ctx, line, trimmed)) {
      return false
    }
    if (trimmed === 'sample') {
      return this._handleSampleEvent(ctx)
    }
    if (trimmed === 'sample-spec') {
      return this._handleSampleSpecEvent(ctx)
    }
    if (line.startsWith('token ')) {
      return this._handleTokenEvent(ctx, line)
    }
    return false
  }

  private _handleDiagnosticOrMetricLine(
    ctx: GenerateRunContext,
    line: string,
    trimmed: string,
  ): boolean {
    if (DIAGNOSTIC_LINES.has(trimmed)) {
      this._stderrWrite(`${trimmed}\n`)
      return true
    }
    if (line.startsWith('SMP workers ready: ')) {
      const val = line.slice('SMP workers ready: '.length).trim()
      if (DECIMAL_RE.test(val)) {
        ctx.vcpus = Number.parseInt(val, 10)
      }
      return true
    }
    if (line.startsWith('SMP unavailable')) {
      ctx.vcpus = 1
      return true
    }
    if (line.startsWith('ISA: ')) {
      ctx.isa = line.slice('ISA: '.length).trim()
      return true
    }
    if (line.startsWith('PROFILE: ')) {
      const parsed = parseProfileLine(line)
      if (parsed !== null) {
        ctx.profile = parsed
      }
      return true
    }
    return this._handleStatsOrCacheLine(ctx, line, trimmed)
  }

  private _handleStatsOrCacheLine(
    ctx: GenerateRunContext,
    line: string,
    trimmed: string,
  ): boolean {
    if (line.startsWith('spec-stats ')) {
      const stats = parseSpecStatsLine(line)
      if (stats !== null) {
        ctx.specEvents += stats[0]
        ctx.specAcceptedDrafts += stats[1]
      }
      return true
    }
    if (line.startsWith('draft-stats ')) {
      const stats = parseDraftStatsLine(line)
      if (stats !== null) {
        ctx.draftEvents += stats[0]
        ctx.draftAccepted += stats[1]
        ctx.draftDrafted += stats[2]
      }
      return true
    }
    if (line.startsWith('sampler-stats ')) {
      applySamplerStatsLine(ctx, line)
      return true
    }
    if (line.startsWith('cache restored: ')) {
      ctx.cacheRestored = trimmed === `cache restored: ${ctx.reuseCheckpoint}`
      return true
    }
    if (line.startsWith('cache saved: ')) {
      const posStr = line.slice('cache saved: '.length).trim()
      const pos = DECIMAL_RE.test(posStr) ? Number.parseInt(posStr, 10) : -1
      if (pos <= ctx.lastSaved || pos > ctx.guestSaveCheckpoint) {
        throw new AdapterError(
          'Guest returned an invalid prefix checkpoint',
          502,
          'guest_error',
        )
      }
      ctx.lastSaved = pos
      return true
    }
    return false
  }

  private async _handleSampleEvent(ctx: GenerateRunContext): Promise<boolean> {
    if (ctx.sampler === null) {
      throw new AdapterError(
        'Guest requested an unavailable sampler',
        502,
        'guest_error',
      )
    }
    if (!ctx.run.transition(GuestRunState.SAMPLING)) {
      return true
    }
    const sampleStarted = performance.now()
    if (ctx.firstSampleMs === null) {
      ctx.firstSampleMs = round1(sampleStarted - ctx.startedAt)
    }
    let token: unknown
    if (isTokenizerClient(this._tokenizer)) {
      token = await this._tokenizer.sampleFast()
    } else {
      const sampled = await this.tokenizerRequest('sample', {})
      token = sampled['token']
    }
    ctx.sampleTotalMs += performance.now() - sampleStarted
    if (!isValidTokenId(token, this._vocabSize)) {
      throw new AdapterError(
        'Native sampler returned an invalid token',
        502,
        'tokenizer_error',
      )
    }
    ctx.sampleEvents += 1
    return !ctx.run.transition(GuestRunState.RUNNING)
  }

  private async _handleSampleSpecEvent(
    ctx: GenerateRunContext,
  ): Promise<boolean> {
    if (ctx.sampler === null) {
      throw new AdapterError(
        'Guest requested an unavailable sampler',
        502,
        'guest_error',
      )
    }
    if (!ctx.run.transition(GuestRunState.SAMPLING)) {
      return true
    }
    const sampleStarted = performance.now()
    if (ctx.firstSampleMs === null) {
      ctx.firstSampleMs = round1(sampleStarted - ctx.startedAt)
    }
    let specTokens: unknown
    if (isTokenizerClient(this._tokenizer)) {
      specTokens = await this._tokenizer.sampleSpecFast()
    } else {
      const sampled = await this.tokenizerRequest('sample-spec', {})
      specTokens = sampled['tokens']
    }
    ctx.sampleTotalMs += performance.now() - sampleStarted
    if (
      !Array.isArray(specTokens) ||
      specTokens.length === 0 ||
      specTokens.some(token => !isValidTokenId(token, this._vocabSize))
    ) {
      throw new AdapterError(
        'Native sampler returned invalid speculative tokens',
        502,
        'tokenizer_error',
      )
    }
    ctx.sampleEvents += specTokens.length
    ctx.specEvents += 1
    ctx.specAcceptedDrafts += specTokens.length - 1
    return !ctx.run.transition(GuestRunState.RUNNING)
  }

  private _parseAndRecordTokenLine(
    ctx: GenerateRunContext,
    line: string,
  ): number {
    const value = line.slice(6).trim()
    if (!DECIMAL_RE.test(value)) {
      throw new AdapterError(
        'Guest returned an invalid token',
        502,
        'guest_error',
      )
    }
    const tokenId = Number.parseInt(value, 10)
    ctx.generated.push(tokenId)
    if (ctx.firstTokenMs === null) {
      ctx.firstTokenMs = round1(performance.now() - ctx.startedAt)
    }
    return tokenId
  }

  private async _handleTokenEvent(
    ctx: GenerateRunContext,
    line: string,
  ): Promise<boolean> {
    const firstToken = this._parseAndRecordTokenLine(ctx, line)
    let hitStopToken = this._stopTokenIds.has(firstToken)
    if (
      ctx.reader !== null &&
      (ctx.batchTokenDrain || ctx.onToken === undefined) &&
      !hitStopToken
    ) {
      while (!ctx.run.isTerminal) {
        const nextLine = ctx.reader.tryReadBufferedLineWithPrefix('token ')
        if (nextLine === null) {
          break
        }
        const nextToken = this._parseAndRecordTokenLine(ctx, nextLine)
        if (this._stopTokenIds.has(nextToken)) {
          hitStopToken = true
          break
        }
      }
    }
    if (ctx.onToken === undefined) {
      return false
    }
    const shouldStop = await ctx.onToken(ctx.generated)
    if (!shouldStop) {
      return false
    }
    if (ctx.run.transition(GuestRunState.STOPPED_BY_CALLBACK)) {
      if (ctx.useWarm) {
        await this._drainWarmEarlyStop(ctx)
      } else {
        killChildGroup(ctx.proc, 'SIGTERM')
      }
    }
    return true
  }

  private async _drainWarmEarlyStop(ctx: GenerateRunContext): Promise<void> {
    const samplerFd = this._warmSamplerFd
    const reader = ctx.reader
    if (samplerFd === null || reader === null) {
      return
    }
    const zero4 = Buffer.alloc(4)
    pwriteAllSync(samplerFd, packUint32(1), PERSISTENT_REQ_BYTES + 20)
    while (true) {
      let drainLine: string | null
      try {
        drainLine = await reader.readLine(undefined, ctx.runAbort.signal)
      } catch {
        break
      }
      if (drainLine === null) {
        break
      }
      const ds = drainLine.trim()
      if (ds === 'request-done') {
        ctx.warmCompleted = true
        break
      }
      if (ds === 'sample') {
        pwriteAllSync(samplerFd, zero4, SAMPLER_SYNC_BYTES)
      } else if (ds === 'sample-spec') {
        pwriteAllSync(samplerFd, zero4, SAMPLER_SYNC_BYTES + 2560)
        pwriteAllSync(samplerFd, packUint32(1), SAMPLER_SYNC_BYTES)
      } else if (ds.startsWith('draft-stats ')) {
        const stats = parseDraftStatsLine(ds)
        if (stats !== null) {
          ctx.draftEvents += stats[0]
          ctx.draftAccepted += stats[1]
          ctx.draftDrafted += stats[2]
        }
      } else if (ds.startsWith('sampler-stats ')) {
        applySamplerStatsLine(ctx, ds)
      }
    }
  }

  private async _finalizeGenerateRun(
    ctx: GenerateRunContext,
    deadlineTimer: ReturnType<typeof setTimeout>,
  ): Promise<number[]> {
    let status: number
    if (ctx.useWarm) {
      if (ctx.warmCompleted) {
        status = 0
      } else {
        await this._closeWarmGuest()
        status = 1
      }
    } else {
      const waitRes =
        ctx.proc !== null
          ? await waitForChildExit(ctx.proc)
          : { exited: true, status: 1 }
      status = waitRes.status
    }
    clearTimeout(deadlineTimer)
    ctx.run.transition(
      status !== 0 ? GuestRunState.FAILED : GuestRunState.COMPLETED,
    )
    this._validateGenerateOutcome(ctx)
    return ctx.generated
  }

  private _validateGenerateOutcome(ctx: GenerateRunContext): void {
    const state = ctx.run.state
    if (state === GuestRunState.TIMED_OUT) {
      throw new AdapterError(
        'Metal guest exceeded its 300 second deadline',
        504,
        'guest_timeout',
      )
    }
    if (state === GuestRunState.CANCELLED) {
      if (ctx.reuseCheckpoint === 0 || ctx.cacheRestored) {
        this.prefixCache.confirmCancelledPrefix(
          ctx.lastSaved,
          ctx.saveCheckpoint,
        )
      }
      throw new AdapterError('Client disconnected', 499, 'client_cancelled')
    }
    if (state === GuestRunState.FAILED) {
      throw new AdapterError('Metal guest failed', 502, 'guest_error')
    }
    if (
      state !== GuestRunState.COMPLETED &&
      state !== GuestRunState.STOPPED_BY_CALLBACK
    ) {
      throw new StateTransitionError(`Unexpected guest run state: ${state}`)
    }
    this._validateGenerateInvariants(ctx, state)
  }

  private _validateGenerateInvariants(
    ctx: GenerateRunContext,
    state:
      | typeof GuestRunState.COMPLETED
      | typeof GuestRunState.STOPPED_BY_CALLBACK,
  ): void {
    if (ctx.generated.length === 0) {
      throw new AdapterError(
        'Metal guest returned no tokens',
        502,
        'guest_error',
      )
    }
    if (ctx.sampler !== null) {
      const countMismatch =
        (state === GuestRunState.COMPLETED &&
          ctx.sampleEvents !== ctx.generated.length) ||
        (state === GuestRunState.STOPPED_BY_CALLBACK &&
          (ctx.sampleEvents < ctx.generated.length ||
            ctx.sampleEvents > ctx.generated.length + MAX_SPEC_DRAFT_LEAD))
      if (countMismatch) {
        throw new AdapterError(
          'Guest and native sampler token counts differ',
          502,
          'tokenizer_error',
        )
      }
    }
    if (ctx.reuseCheckpoint > 0 && !ctx.cacheRestored) {
      throw new AdapterError(
        'Guest did not restore the requested prefix checkpoint',
        502,
        'guest_error',
      )
    }
    if (ctx.guestSaveCheckpoint !== ctx.lastSaved) {
      throw new AdapterError(
        'Guest did not save the requested prefix checkpoint',
        502,
        'guest_error',
      )
    }
  }

  private async _cleanupRunChild(ctx: GenerateRunContext): Promise<void> {
    if (ctx.useWarm) {
      await this._closeWarmGuest()
      return
    }
    killChildGroup(ctx.proc, 'SIGTERM')
    if (ctx.proc !== null && !isChildExited(ctx.proc)) {
      const graceful = await waitForChildExit(ctx.proc, COLD_CLOSE_GRACE_MS)
      if (!graceful.exited && !isChildExited(ctx.proc)) {
        killChildGroup(ctx.proc, 'SIGKILL')
        await waitForChildExit(ctx.proc, COLD_CLOSE_GRACE_MS)
      }
    }
  }

  private async _handleGenerateError(
    ctx: GenerateRunContext,
    error: unknown,
  ): Promise<never> {
    if (error instanceof AdapterError) {
      ctx.run.transition(GuestRunState.FAILED)
      ctx.errorCode = error.code
      await this._cleanupRunChild(ctx)
      throw error
    }
    if (ctx.run.state === GuestRunState.TIMED_OUT) {
      ctx.errorCode = 'guest_timeout'
      await this._cleanupRunChild(ctx)
      throw new AdapterError(
        'Metal guest exceeded its 300 second deadline',
        504,
        'guest_timeout',
      )
    }
    if (ctx.run.state === GuestRunState.CANCELLED) {
      ctx.errorCode = 'client_cancelled'
      await this._cleanupRunChild(ctx)
      if (ctx.reuseCheckpoint === 0 || ctx.cacheRestored) {
        this.prefixCache.confirmCancelledPrefix(
          ctx.lastSaved,
          ctx.saveCheckpoint,
        )
      }
      throw new AdapterError('Client disconnected', 499, 'client_cancelled')
    }
    ctx.run.transition(GuestRunState.FAILED)
    ctx.errorCode = 'guest_error'
    await this._cleanupRunChild(ctx)
    if (isPipeOrOsError(error)) {
      throw new AdapterError(
        'Could not run the metal guest',
        502,
        'guest_error',
      )
    }
    throw error
  }

  private _attachRooflineTelemetry(
    telemetry: Record<string, unknown>,
    ctx: GenerateRunContext,
    totalMs: number,
    prefillSuffixTokens: number,
  ): void {
    telemetry['decode_tok_s'] =
      totalMs > 0 ? round1((ctx.generated.length * 1000) / totalMs) : 0
    if (ctx.specEvents > 0) {
      telemetry['spec_accept_avg'] = round2(
        (ctx.specAcceptedDrafts + ctx.specEvents) / ctx.specEvents,
      )
    }
    if (ctx.draftDrafted > 0) {
      telemetry['draft_hit_pct'] = round1(
        (ctx.draftAccepted * 100) / ctx.draftDrafted,
      )
    }
    const modelBytes = this._resolveModelBytes()
    const activeMs = Math.max(
      1,
      totalMs - ctx.prefixWaitMs - (ctx.warmWaitMs ?? 0),
    )
    if (modelBytes > 0 && activeMs > 0) {
      const prefillPasses = Math.max(1, Math.ceil(prefillSuffixTokens / 128))
      const specTokens =
        ctx.specEvents > 0 ? ctx.specAcceptedDrafts + ctx.specEvents : 0
      const singleTokSteps = Math.max(0, ctx.generated.length - specTokens - 1)
      const weightBytesRead =
        (ctx.specEvents + prefillPasses + singleTokSteps) * modelBytes
      telemetry['est_dram_gb_s'] = round1(
        weightBytesRead / 1e9 / (activeMs / 1000),
      )
    }
  }

  private _emitTelemetry(ctx: GenerateRunContext): void {
    const prefillSuffixTokens = ctx.tokens.length - ctx.reuseCheckpoint
    const totalMs = round1(performance.now() - ctx.startedAt)
    const telemetry: Record<string, unknown> = {
      input_tokens: ctx.tokens.length,
      first_token_ms: ctx.firstTokenMs,
      first_sample_ms: ctx.firstSampleMs,
      sample_ms: round1(ctx.sampleTotalMs),
      output_tokens: ctx.generated.length,
      sample_events: ctx.sampleEvents,
      reused_prefix_tokens: ctx.reuseCheckpoint,
      saved_prefix_tokens: ctx.skipSlot0Save
        ? ctx.saveCheckpoint
        : ctx.lastSaved,
      prefill_suffix_tokens: prefillSuffixTokens,
      total_ms: totalMs,
      vcpus: ctx.vcpus,
      isa: ctx.isa,
      warm_guest: ctx.useWarm,
      error: ctx.errorCode,
    }
    if (ctx.profile !== null) {
      telemetry['profile'] = ctx.profile
    }
    if (ctx.specEvents > 0) {
      telemetry['spec_events'] = ctx.specEvents
      telemetry['spec_accepted_drafts'] = ctx.specAcceptedDrafts
    }
    if (ctx.draftEvents > 0) {
      telemetry['draft_events'] = ctx.draftEvents
      telemetry['draft_accepted'] = ctx.draftAccepted
      telemetry['draft_drafted'] = ctx.draftDrafted
    }
    this._attachRooflineTelemetry(telemetry, ctx, totalMs, prefillSuffixTokens)
    if (ctx.reuseSlot > 0) {
      telemetry['reuse_slot'] = ctx.reuseSlot
    }
    if (ctx.warmWaitMs !== null) {
      telemetry['warm_wait_ms'] = round1(ctx.warmWaitMs)
    }
    if (ctx.useWarm || ctx.prefixWaitMs > 0) {
      telemetry['prefix_wait_ms'] = round1(ctx.prefixWaitMs)
    }
    if (ctx.initSamplerMs !== null) {
      telemetry['init_sampler_ms'] = round1(ctx.initSamplerMs)
    }
    if (this.prefixCache.lastPrefixMismatchAt !== null) {
      telemetry['prefix_mismatch_at'] = this.prefixCache.lastPrefixMismatchAt
    }
    if (this._streamProgressFilePath !== null && this._warmSamplerFd !== null) {
      const sp = readWarmStreamProgress(this._warmSamplerFd)
      if (sp !== null) {
        const deltaCycles = Math.max(
          0,
          sp.waitCycles - this._lastStreamWaitCycles,
        )
        this._lastStreamWaitCycles = sp.waitCycles
        telemetry['stream_state'] = sp.state
        telemetry['stream_verified_bytes'] = sp.verifiedEnd
        if (deltaCycles > 0) {
          telemetry['stream_wait_cycles'] = deltaCycles
        }
      }
    }
    this._recordTelemetryRoofline(telemetry, ctx, totalMs)
    this._stdoutWrite(`metal-generation ${JSON.stringify(telemetry)}\n`)
  }

  private _pushRooflineRecord(record: RooflineCallRecord): void {
    if (this._rooflineRecords.length >= ROOFLINE_RING_CAPACITY) {
      this._rooflineRecords.shift()
    }
    this._rooflineRecords.push(record)
    this._rooflineSeq += 1
  }

  private _recordTelemetryRoofline(
    telemetry: Record<string, unknown>,
    ctx: GenerateRunContext,
    totalMs: number,
  ): void {
    if (ctx.isa !== null) {
      this._lastIsa = ctx.isa
    }
    if (ctx.errorCode !== 'none' || ctx.generated.length === 0) {
      return
    }
    const shmCounters =
      ctx.useWarm && this._warmSamplerFd !== null
        ? readWarmShmPhaseCounters(this._warmSamplerFd)
        : null
    if (shmCounters !== null) {
      if (shmCounters.phaseCycles !== undefined) {
        telemetry['phase_cycles'] = {
          prefill: shmCounters.phaseCycles.prefill ?? 0,
          spec_verify: shmCounters.phaseCycles.specVerify ?? 0,
          mtp_draft: shmCounters.phaseCycles.mtpDraft ?? 0,
          lm_head: shmCounters.phaseCycles.lmHead ?? 0,
          sampler_wait: shmCounters.phaseCycles.sampler ?? 0,
        }
      }
      if (shmCounters.diffTrieHits > 0) {
        telemetry['diff_trie_hits'] = shmCounters.diffTrieHits
        telemetry['diff_trie_drafted'] = shmCounters.diffTrieDrafted
      }
    }
    this._pushRooflineRecord(
      buildRooflineCallRecordFromTelemetry(
        telemetry,
        ctx,
        totalMs,
        shmCounters,
      ),
    )
  }

  private async _completion(
    body: unknown,
    callbacks?: CompletionCallbacks,
  ): Promise<CompletionResult> {
    const startedAt = performance.now()
    const rooflineSeqBefore = this._rooflineSeq
    const validated = validateCompletionBody(body, this._vocabSize)
    this._lastPromptText = ''
    const tokens = await this.tokenizePrompt(
      validated.messages,
      validated.responseFormat,
      validated.tools,
      validated.toolChoice,
      validated.parallelToolCalls,
    )
    const promptText =
      this._lastPromptText.length > 0
        ? this._lastPromptText
        : stableStringify(validated.messages)
    if (callbacks?.signal?.aborted) {
      throw new AdapterError('Client disconnected', 499, 'client_cancelled')
    }
    const count = resolveCompletionBudget(
      validated,
      tokens.length,
      this.context,
    )
    const { reuseCheckpoint, saveCheckpoint, prefixWaitMs } =
      await this._planCompletionPrefix(validated, tokens)
    this.prefixCache.lastCachedTokens = reuseCheckpoint

    const req: CompletionRequestContext = {
      validated,
      tokens,
      promptText,
      count,
      promptOpensThink: this.lastPromptOpensThink,
      reuseCheckpoint,
      saveCheckpoint,
      prefixWaitMs,
      startedAt,
      rooflineSeqBefore,
      onText: callbacks?.onText,
      onTool: callbacks?.onTool,
      signal: callbacks?.signal,
    }
    const tracker = new CompletionStreamTracker(this, req)
    const outputTokens = await this._runCompletionGeneration(req, tracker)
    return this._assembleCompletionResult(req, tracker, outputTokens)
  }

  private async _awaitPrefixReadyForPlan(
    tokens: readonly number[],
  ): Promise<number> {
    let prefixWaitMs = 0
    if (!this._persistentPrefixLoaded && this._prefixReadyFilePath !== null) {
      const prefixWaitStarted = performance.now()
      await this._ensurePersistentPrefixCacheLoaded({
        promptTokenCount: tokens.length,
      })
      prefixWaitMs = performance.now() - prefixWaitStarted
    }
    if (
      !this._persistentRamSlotsLoaded &&
      this._prefixSlotsReadyFilePath !== null
    ) {
      this._tryLoadPersistentRamSlotsNonBlocking()
    }
    if (
      !this._persistentRamSlotsLoaded &&
      this._prefixSlotsReadyFilePath !== null &&
      !this.prefixCache.prefixCacheHits(tokens) &&
      this.prefixCache.bestRamSlotHit(tokens).checkpoint === 0
    ) {
      if (tokens.length >= MIN_PREFIX_SLOT_WAIT_TOKENS) {
        const slotsWaitStarted = performance.now()
        await this._ensurePersistentRamSlotsLoaded(tokens.length)
        prefixWaitMs += performance.now() - slotsWaitStarted
      }
    }
    return prefixWaitMs
  }

  private _shouldProbeStaticPrefix(
    validated: ValidatedCompletionBody,
    tokens: readonly number[],
  ): boolean {
    const hasCacheTarget =
      this.prefixCache.prefixCacheDir !== null ||
      this.prefixCache.slotsCacheDir !== null ||
      this.canUseWarmGuest()
    return (
      hasCacheTarget &&
      this.prefixCache.prefixCacheEnabled &&
      this.prefixCache.highRamPath !== null &&
      hasStaticPromptHeader(
        validated.messages,
        validated.tools,
        validated.responseFormat,
      ) &&
      !this.prefixCache.prefixCacheHits(tokens) &&
      this.prefixCache.bestRamSlotHit(tokens).checkpoint < 64
    )
  }

  private async _planCompletionPrefix(
    validated: ValidatedCompletionBody,
    tokens: readonly number[],
  ): Promise<{
    readonly reuseCheckpoint: number
    readonly saveCheckpoint: number
    readonly prefixWaitMs: number
  }> {
    if (!validated.cachePrompt) {
      this.invalidatePrefixCache()
      return { reuseCheckpoint: 0, saveCheckpoint: 0, prefixWaitMs: 0 }
    }
    const prefixWaitMs = await this._awaitPrefixReadyForPlan(tokens)
    let staticCheckpoint = 0
    if (this._shouldProbeStaticPrefix(validated, tokens)) {
      staticCheckpoint = await this.staticPrefixCheckpoint(
        validated.messages,
        validated.responseFormat,
        validated.tools,
        validated.toolChoice,
        validated.parallelToolCalls,
        tokens,
      )
      if (
        isTokenizerClient(this._tokenizer) &&
        this._lastStaticProbeClobberedState
      ) {
        await this._restoreTemplateState(
          validated.messages,
          validated.responseFormat,
          validated.tools,
          validated.toolChoice,
          validated.parallelToolCalls,
          tokens,
        )
      }
    }
    const plan = this.prefixCache.plan(tokens, staticCheckpoint)
    return {
      reuseCheckpoint: plan.reuseCheckpoint,
      saveCheckpoint: plan.saveCheckpoint,
      prefixWaitMs,
    }
  }

  private _buildSamplerSetup(
    req: Pick<
      CompletionRequestContext,
      'validated' | 'tokens' | 'count' | 'promptOpensThink'
    >,
  ): {
    readonly sampler: Record<string, unknown> | null
    readonly reasoningBudget: number
  } {
    const { params } = req.validated
    const useSampler = requiresNativeSampler(req.validated)
    const samplerParams: Record<string, unknown> = {
      temperature: params.temperature,
      top_p: params.top_p,
      top_k: params.top_k,
      presence_penalty: params.presence_penalty,
      frequency_penalty: params.frequency_penalty,
    }
    if (params.seed !== null) {
      samplerParams['seed'] = params.seed
    }
    let reasoningBudget = 0
    if (req.promptOpensThink) {
      reasoningBudget =
        req.count < 320 ? Math.min(256, Math.max(0, req.count - 64)) : 256
      if (req.count < 320) {
        samplerParams['reasoning_budget'] = reasoningBudget
      }
    }
    if (params.presence_penalty !== 0 || params.frequency_penalty !== 0) {
      samplerParams['prompt_tokens'] = req.tokens
    }
    return {
      sampler: useSampler ? samplerParams : null,
      reasoningBudget,
    }
  }

  private async _runCompletionGeneration(
    req: CompletionRequestContext,
    tracker: CompletionStreamTracker,
  ): Promise<number[]> {
    const { validated } = req
    const { sampler, reasoningBudget } = this._buildSamplerSetup(req)
    const inspectEachToken =
      validated.stopSequences.length > 0 ||
      tracker.canStreamText ||
      (validated.tools.length > 0 &&
        validated.toolChoice !== 'none' &&
        req.onTool !== undefined)
    await this._prepareDraftHints(
      validated.responseFormat,
      validated.tools,
      validated.toolChoice,
      validated.messages,
    )
    if (this.canUseWarmGuest()) {
      await this.prepareDiffTrieForPrompt(
        req.promptText,
        validated.responseFormat,
      )
    }
    this.prefixCache.machine.markStarted()
    this._pendingReasoningBudget = reasoningBudget
    this._pendingEndThinkToken =
      req.promptOpensThink && this._endThinkTokenId !== null
        ? this._endThinkTokenId
        : 0
    const outputTokens = await this.generate(req.tokens, req.count, {
      onToken: inspectEachToken
        ? current => tracker.emitProgress(current)
        : undefined,
      batchTokenDrain: true,
      sampler,
      signal: req.signal,
      reuseCheckpoint: req.reuseCheckpoint,
      saveCheckpoint: req.saveCheckpoint,
      prefixWaitMs: req.prefixWaitMs,
    })
    this.prefixCache.machine.markSaved()
    return outputTokens
  }

  private _assertValidUtf8Output(
    text: string,
    nativeCalls: readonly unknown[] = [],
  ): void {
    const hasBadChar =
      text.includes('\ufffd') ||
      (nativeCalls.length > 0 && JSON.stringify(nativeCalls).includes('\ufffd'))
    if (hasBadChar) {
      throw new AdapterError(
        'Guest output contains an incomplete UTF-8 sequence',
        502,
        'invalid_model_output',
      )
    }
  }

  private async _decodeRawCompletionText(
    req: CompletionRequestContext,
    tracker: CompletionStreamTracker,
    visibleTokens: readonly number[],
  ): Promise<string> {
    const { validated } = req
    let text =
      tracker.getCachedDecode(visibleTokens) ??
      (await this.decode(visibleTokens))
    if (validated.tools.length === 0) {
      const [stripped] = stripThinking(
        text,
        req.promptOpensThink,
        this._profile.thinkEndTag,
      )
      text = stripped
    }
    const stopIdx = findEarliestStopIndex(text, validated.stopSequences)
    if (stopIdx >= 0) {
      text = text.slice(0, stopIdx)
      tracker.stoppedBySequence = true
    }
    this._assertValidUtf8Output(text)
    return text
  }

  private async _assembleCompletionResult(
    req: CompletionRequestContext,
    tracker: CompletionStreamTracker,
    outputTokens: readonly number[],
  ): Promise<CompletionResult> {
    const { validated } = req
    let stopped =
      outputTokens.length > 0 &&
      this._stopTokenIds.has(outputTokens[outputTokens.length - 1]!)
    const visibleTokens = stopped ? outputTokens.slice(0, -1) : outputTokens
    const skipRawDecode =
      validated.tools.length > 0 &&
      validated.stopSequences.length === 0 &&
      !tracker.canStreamText
    let text = skipRawDecode
      ? ''
      : await this._decodeRawCompletionText(req, tracker, visibleTokens)
    let streamText = text
    if (tracker.stoppedBySequence) {
      stopped = true
    }
    let nativeCalls: unknown[] = []
    if (validated.tools.length > 0) {
      const cachedParsedChat = tracker.stoppedBySequence
        ? null
        : tracker.getCachedFinalParseChat(visibleTokens)
      const parsedChat = await this._parseFinalChatResponse(
        text,
        visibleTokens,
        tracker.stoppedBySequence,
        cachedParsedChat,
      )
      text = parsedChat.text
      nativeCalls = parsedChat.nativeCalls
      if (skipRawDecode) {
        this._assertValidUtf8Output(text, nativeCalls)
      }
      if (tracker.canStreamParsedText) {
        streamText = text
      }
    }
    tracker.emitRemainingText(streamText)
    return this._finalizeCompletionPayload(
      req,
      tracker,
      text,
      nativeCalls,
      outputTokens,
      stopped,
    )
  }

  private async _parseFinalChatResponse(
    text: string,
    visibleTokens: readonly number[],
    stoppedBySequence: boolean,
    cachedParsedChat: Record<string, unknown> | null = null,
  ): Promise<{ readonly text: string; readonly nativeCalls: unknown[] }> {
    const parseReq: Record<string, unknown> = stoppedBySequence
      ? { content: text }
      : { tokens: [...visibleTokens] }
    const parsedChat =
      cachedParsedChat ?? (await this.tokenizerRequest('parse-chat', parseReq))
    const parsedMessage = isRecord(parsedChat['message'])
      ? parsedChat['message']
      : null
    if (parsedMessage === null) {
      throw new AdapterError(
        'Tokenizer could not parse the guest chat response',
        502,
        'tokenizer_error',
      )
    }
    const rawContent = parsedMessage['content']
    const finalText = typeof rawContent === 'string' ? rawContent : ''
    const rawCalls = parsedMessage['tool_calls']
    if (
      rawCalls !== undefined &&
      rawCalls !== null &&
      !Array.isArray(rawCalls)
    ) {
      throw new AdapterError(
        'Tokenizer returned malformed tool calls',
        502,
        'tokenizer_error',
      )
    }
    return {
      text: finalText,
      nativeCalls: Array.isArray(rawCalls) ? rawCalls : [],
    }
  }

  private _resolveElfSha256(): string {
    if (this._explicitElfSha256 !== null) {
      return this._explicitElfSha256
    }
    if (this._cachedElfSha256 === null) {
      this._cachedElfSha256 =
        hashSmallFileSha256(join(this.guestDir, 'aiah-metal.elf')) ??
        FALLBACK_SHA256
    }
    return this._cachedElfSha256
  }

  private _resolveModelSha256(): string {
    if (this._explicitModelSha256 !== null) {
      return this._explicitModelSha256
    }
    if (this._cachedModelSha256 === null) {
      this._cachedModelSha256 =
        findModelDigestInGuestDir(this.guestDir) ?? FALLBACK_SHA256
    }
    return this._cachedModelSha256
  }

  private _resolveMtpSha256(): string | undefined {
    if (this._explicitMtpSha256 !== null) {
      return this._explicitMtpSha256
    }
    if (this._cachedMtpSha256 === undefined) {
      this._cachedMtpSha256 = readDigestFileHex(
        join(this.guestDir, 'mtp.sha256'),
      )
    }
    return this._cachedMtpSha256 ?? undefined
  }

  private _computeCompletionProof(
    promptText: string,
    outputText: string,
    outputTokens: readonly number[],
  ): InferenceReceipt | undefined {
    const safeTokens = outputTokens.map(t =>
      Number.isInteger(t) && t >= 0 ? t >>> 0 : 0,
    )
    const mtpSha256 = this._resolveMtpSha256()
    try {
      return computeInferenceReceipt({
        elfSha256: this._resolveElfSha256(),
        modelSha256: this._resolveModelSha256(),
        ...(mtpSha256 !== undefined ? { mtpSha256 } : {}),
        isa: normalizeProofIsa(this._lastIsa ?? this._warmIsa),
        prompt: promptText,
        output: outputText,
        outputTokens: safeTokens,
        zeroUlp: true,
      })
    } catch {
      return undefined
    }
  }

  private _recordCompletionRoofline(
    req: CompletionRequestContext,
    outputTokenCount: number,
    proof: InferenceReceipt | undefined,
  ): void {
    if (req.isBatched !== true && this._rooflineSeq > req.rooflineSeqBefore) {
      if (proof !== undefined && this._rooflineRecords.length > 0) {
        const lastIdx = this._rooflineRecords.length - 1
        this._rooflineRecords[lastIdx] = {
          ...this._rooflineRecords[lastIdx]!,
          proofReceiptSha256: proof.receiptSha256,
        }
      }
      return
    }
    const totalMs = round1(Math.max(0, performance.now() - req.startedAt))
    const decodeTokS =
      outputTokenCount > 0 && totalMs > 0
        ? round1((outputTokenCount * 1000) / totalMs)
        : undefined
    const shmCounters =
      this._warmSamplerFd !== null
        ? readWarmShmPhaseCounters(this._warmSamplerFd)
        : null
    this._pushRooflineRecord({
      inputTokens: req.tokens.length,
      reusedPrefixTokens:
        req.isBatched === true
          ? req.reuseCheckpoint
          : this.prefixCache.lastCachedTokens,
      outputTokens: outputTokenCount,
      totalMs,
      ...(decodeTokS !== undefined ? { decodeTokS } : {}),
      ...(shmCounters?.phaseCycles !== undefined
        ? { phaseCycles: shmCounters.phaseCycles }
        : {}),
      ...(proof !== undefined
        ? { proofReceiptSha256: proof.receiptSha256 }
        : {}),
    })
  }

  private _finalizeCompletionPayload(
    req: CompletionRequestContext,
    tracker: CompletionStreamTracker,
    rawText: string,
    nativeCalls: readonly unknown[],
    outputTokens: readonly number[],
    stopped: boolean,
  ): CompletionResult {
    const { responseFormat, tools, toolChoice } = req.validated
    let text = rawText
    let finishReason: FinishReason = stopped ? 'stop' : 'length'
    let parsed: CompletionParsed = null
    if (responseFormat !== null) {
      const validatedJson = parseAndValidateJsonOutput(text, responseFormat)
      text = validatedJson.text
      parsed = validatedJson.parsed
    }
    const toolCalls = tracker.finalizeToolCalls(
      nativeCalls,
      stopped,
      this._stderrWrite,
    )
    if (toolCalls.length > 0) {
      parsed = { __tool_calls: toolCalls }
      finishReason = 'tool_calls'
    } else if (
      toolChoice === 'required' ||
      (toolChoice !== 'auto' && toolChoice !== 'none' && tools.length > 0)
    ) {
      throw new AdapterError(
        'Guest did not produce the required tool call',
        502,
        'invalid_model_output',
      )
    }
    if (finishReason !== 'stop' && responseFormat !== null) {
      throw new AdapterError(
        'Guest reached its output limit before a stop token',
        502,
        'incomplete_completion',
      )
    }
    const proof = this._computeCompletionProof(
      req.promptText,
      text,
      outputTokens,
    )
    if (proof !== undefined) {
      this._lastProof = proof
    }
    if (text.length > 0 && !this._isDiffTrieDisabled()) {
      this._sessionDiffTrie.recordOutput(text)
    }
    this._recordCompletionRoofline(req, outputTokens.length, proof)
    return {
      text,
      promptTokens: req.tokens.length,
      completionTokens: outputTokens.length,
      parsed,
      finishReason,
      toolCalls,
      cachedTokens:
        req.isBatched === true
          ? req.reuseCheckpoint
          : this.prefixCache.lastCachedTokens,
      ...(proof !== undefined ? { proof } : {}),
    }
  }

  private async _handleCompletionError(error: unknown): Promise<void> {
    if (!(error instanceof AdapterError)) {
      this.invalidatePrefixCache()
      return
    }
    const pending = this.prefixCache.pending
    if (
      error.code === 'client_cancelled' &&
      this.prefixCache.machine.state === PrefixCacheState.CANCELLED_CONFIRMED
    ) {
      await this.prefixCache.commitPrefixCache()
      return
    }
    if (
      pending?.saved === true &&
      (error.code === 'invalid_model_output' ||
        error.code === 'incomplete_completion')
    ) {
      await this.prefixCache.commitPrefixCache()
      return
    }
    if (error.status === 400 && pending?.started !== true) {
      if (this.prefixCache.isMachineInFlight()) {
        this.invalidatePrefixCache()
      }
      return
    }
    this.invalidatePrefixCache()
  }
}

function finiteNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

interface RooflineRowMetrics {
  readonly tokens: number
  readonly wallMs: number
  readonly tokS: number
  readonly specEvents: number
  readonly specAcceptedDrafts: number | null
  readonly specAcceptAvg: number | null
  readonly draftAccepted: number
  readonly draftDrafted: number
  readonly draftHitPct: number | null
  readonly estDramGbS: number | null
  readonly activeMs: number
}

interface RooflineTotals {
  tokens: number
  wallMs: number
  specEvents: number
  specEmitted: number
  draftAccepted: number
  draftDrafted: number
  draftHitPctSum: number
  draftHitPctCount: number
  dramWeightedSum: number
  dramWeightMs: number
}

function extractRooflineRow(rec: Record<string, unknown>): RooflineRowMetrics {
  const tokens = finiteNumber(rec['output_tokens']) ?? 0
  const wallMs = finiteNumber(rec['total_ms']) ?? 0
  const tokS =
    finiteNumber(rec['decode_tok_s']) ??
    (wallMs > 0 ? round1((tokens * 1000) / wallMs) : 0)
  const specEvents = finiteNumber(rec['spec_events']) ?? 0
  const specAcceptedDrafts = finiteNumber(rec['spec_accepted_drafts'])
  const specAcceptAvg =
    finiteNumber(rec['spec_accept_avg']) ??
    (specEvents > 0 && specAcceptedDrafts !== null
      ? round2((specAcceptedDrafts + specEvents) / specEvents)
      : null)
  const draftAccepted = finiteNumber(rec['draft_accepted']) ?? 0
  const draftDrafted = finiteNumber(rec['draft_drafted']) ?? 0
  const draftHitPct =
    finiteNumber(rec['draft_hit_pct']) ??
    (draftDrafted > 0 ? round1((draftAccepted * 100) / draftDrafted) : null)
  const estDramGbS = finiteNumber(rec['est_dram_gb_s'])
  const prefixWaitMs = finiteNumber(rec['prefix_wait_ms']) ?? 0
  const warmWaitMs = finiteNumber(rec['warm_wait_ms']) ?? 0
  const activeMs = Math.max(1, wallMs - prefixWaitMs - warmWaitMs)
  return {
    tokens,
    wallMs,
    tokS,
    specEvents,
    specAcceptedDrafts,
    specAcceptAvg,
    draftAccepted,
    draftDrafted,
    draftHitPct,
    estDramGbS,
    activeMs,
  }
}

function accumulateRooflineTotals(
  totals: RooflineTotals,
  row: RooflineRowMetrics,
): void {
  totals.tokens += row.tokens
  totals.wallMs += row.wallMs
  if (row.specEvents > 0) {
    totals.specEvents += row.specEvents
    if (row.specAcceptedDrafts !== null) {
      totals.specEmitted += row.specAcceptedDrafts + row.specEvents
    } else if (row.specAcceptAvg !== null) {
      totals.specEmitted += row.specAcceptAvg * row.specEvents
    }
  }
  if (row.draftDrafted > 0) {
    totals.draftAccepted += row.draftAccepted
    totals.draftDrafted += row.draftDrafted
  }
  if (row.draftHitPct !== null) {
    totals.draftHitPctSum += row.draftHitPct
    totals.draftHitPctCount += 1
  }
  if (row.estDramGbS !== null) {
    totals.dramWeightedSum += row.estDramGbS * row.activeMs
    totals.dramWeightMs += row.activeMs
  }
}

function formatRooflineCells(
  label: string,
  tokens: number,
  wallMs: number,
  tokS: number,
  specEvents: number,
  specAcceptAvg: number | null,
  draftHitPct: number | null,
  estDramGbS: number | null,
): string[] {
  return [
    label,
    String(Math.round(tokens)),
    wallMs.toFixed(1),
    tokS.toFixed(1),
    specEvents > 0 ? String(Math.round(specEvents)) : '-',
    specAcceptAvg !== null ? specAcceptAvg.toFixed(2) : '-',
    draftHitPct !== null ? `${draftHitPct.toFixed(1)}%` : '-',
    estDramGbS !== null ? estDramGbS.toFixed(1) : '-',
  ]
}

function formatRooflineTotalsCells(totals: RooflineTotals): string[] {
  const roundedWallMs = round1(totals.wallMs)
  const totalTokS =
    roundedWallMs > 0 ? round1((totals.tokens * 1000) / roundedWallMs) : 0
  const totalSpecAcceptAvg =
    totals.specEvents > 0
      ? round2(totals.specEmitted / totals.specEvents)
      : null
  const totalDraftHitPct =
    totals.draftDrafted > 0
      ? round1((totals.draftAccepted * 100) / totals.draftDrafted)
      : totals.draftHitPctCount > 0
        ? round1(totals.draftHitPctSum / totals.draftHitPctCount)
        : null
  const totalEstDramGbS =
    totals.dramWeightMs > 0
      ? round1(totals.dramWeightedSum / totals.dramWeightMs)
      : null
  return formatRooflineCells(
    'Total',
    totals.tokens,
    roundedWallMs,
    totalTokS,
    totals.specEvents,
    totalSpecAcceptAvg,
    totalDraftHitPct,
    totalEstDramGbS,
  )
}

function renderRooflineTable(
  headers: readonly string[],
  rows: ReadonlyArray<readonly string[]>,
): string {
  const widths = headers.map((header, col) =>
    Math.max(header.length, 3, ...rows.map(row => row[col]!.length)),
  )
  const formatRow = (cells: readonly string[]): string =>
    `| ${cells
      .map((cell, col) =>
        col === 0 ? cell.padEnd(widths[col]!) : cell.padStart(widths[col]!),
      )
      .join(' | ')} |`
  const separator = `| ${widths
    .map((width, col) =>
      col === 0 ? `:${'-'.repeat(width - 1)}` : `${'-'.repeat(width - 1)}:`,
    )
    .join(' | ')} |`
  return [formatRow(headers), separator, ...rows.map(formatRow)].join('\n')
}

/**
 * Formats a compact Markdown/terminal Roofline X-Ray summary table from
 * `metal-generation` telemetry records.
 */
export function formatRooflineXRay(
  records: ReadonlyArray<Record<string, unknown>>,
): string {
  if (records.length === 0) {
    return ''
  }

  const headers = [
    'Call',
    'Tokens',
    'Wall ms',
    'tok/s',
    'Spec',
    'Avg Accept',
    'Draft Hit %',
    'Est DRAM GB/s',
  ] as const

  const totals: RooflineTotals = {
    tokens: 0,
    wallMs: 0,
    specEvents: 0,
    specEmitted: 0,
    draftAccepted: 0,
    draftDrafted: 0,
    draftHitPctSum: 0,
    draftHitPctCount: 0,
    dramWeightedSum: 0,
    dramWeightMs: 0,
  }

  const rows: string[][] = []
  for (let i = 0; i < records.length; i++) {
    const row = extractRooflineRow(records[i]!)
    accumulateRooflineTotals(totals, row)
    rows.push(
      formatRooflineCells(
        String(i + 1),
        row.tokens,
        row.wallMs,
        row.tokS,
        row.specEvents,
        row.specAcceptAvg,
        row.draftHitPct,
        row.estDramGbS,
      ),
    )
  }
  rows.push(formatRooflineTotalsCells(totals))

  return renderRooflineTable(headers, rows)
}
