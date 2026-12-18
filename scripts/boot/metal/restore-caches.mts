import { handleDryRunFlag, isMainModule, runMain } from '../../_shared/cli.mts'
import type { ScriptMeta } from '../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Restore multiple GitHub Actions / Vowen bare-metal build and model caches in parallel.',
  help: 'Usage: node scripts/boot/metal/restore-caches.mts --job <key=path> [...] [--dry-run] [--json]',
  category: 'metal',
  tags: ['metal', 'cache', 'restore', 'ci'],
  json: 'native',
  passthroughArgs: true,
  mutates: true,
}

import { execFile } from 'node:child_process'
import {
  chmodSync,
  closeSync,
  constants as fsConstants,
  existsSync,
  linkSync,
  lstatSync,
  mkdirSync,
  openSync,
  realpathSync,
  rmSync,
  symlinkSync,
  writeFileSync,
  writevSync,
} from 'node:fs'
import type { FileHandle } from 'node:fs/promises'
import { open, rm } from 'node:fs/promises'
import http from 'node:http'
import type { IncomingMessage } from 'node:http'
import https from 'node:https'
import path, { join } from 'node:path'
import { promisify } from 'node:util'
import zlib from 'node:zlib'

import {
  CACHE_DOWNLOAD_TIMEOUT_MS,
  buildGetCacheEntryDownloadUrlRequest,
  cacheArchiveFileName,
  cacheModeSkipReason,
  cacheTwirpPost,
  cacheVersion,
  cacheWorkingDirectory,
  createCacheScratchDirectory,
  detectCompressionMethod,
  extractCacheArchive,
  isCacheMissResponse,
  readCacheServiceConfig,
  readGetCacheEntryDownloadUrlResponse,
  removeArchiveQuietly,
  resolveCacheMode,
  restoreCache,
  validateCacheKeySet,
  validateCachePaths,
} from '../../../.vowen/scripts/cache/client.mts'
import type { CacheCompressionMethod } from '../../../.vowen/scripts/cache/client.mts'

const execFileAsync = promisify(execFile)

// Matches prepare.sh's post_sig pipeline byte-for-byte so unchanged prefix
// caches skip redundant re-uploads during the save phase.
const DIR_SIGNATURE_SCRIPT =
  "find \"$1\" -type f -printf '%P %s %T@\\n' 2>/dev/null | sort | sha256sum | awk '{print $1}'"

export const PARALLEL_DOWNLOAD_MIN_BYTES = 8 * 1024 * 1024
export const PARALLEL_DOWNLOAD_CONCURRENCY = 12
export const PARALLEL_DOWNLOAD_CHUNK_BYTES = 4 * 1024 * 1024
const DEFAULT_HEDGE_DELAY_MS = 400
const COALESCE_FLUSH_BYTES = 512 * 1024
const STREAM_WRITEV_FLUSH_BYTES = 1024 * 1024
const ZSTD_DECOMPRESS_CHUNK_BYTES = 1024 * 1024
const MAX_WRITEV_IOVS = 256
const MAX_REDIRECTS = 5
const RANGE_RETRIES = 2
const REDIRECT_STATUSES = new Set([301, 302, 303, 307, 308])

const TAR_BLOCK_BYTES = 512
const TAR_MAX_METADATA_BYTES = 1024 * 1024
const TAR_MAX_TOTAL_METADATA_BYTES = 64 * 1024 * 1024
const TAR_MAX_ENTRIES = 2_000_000

export class PathTraversalError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'PathTraversalError'
  }
}

export class StreamingFallbackError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'StreamingFallbackError'
  }
}

export interface RestoreCacheJob {
  readonly key: string
  readonly paths: string[]
  readonly restoreKeys: string[]
  readonly ensureDir: boolean
  readonly hitFile: string | null
  readonly sigFile: string | null
  readonly readyFile: string | null
  readonly parallelDownload?: boolean
}

export type RestoreCacheFn = (
  paths: string[],
  primaryKey: string,
  restoreKeys?: string[],
) => Promise<string | undefined>

export interface RestoreCacheJobResult {
  readonly key: string
  readonly matchedKey: string | undefined
  readonly exactHit: boolean
}

export interface ParallelRangeDownloadOptions {
  readonly concurrency?: number
  readonly minBytes?: number
  readonly timeoutMs?: number
  readonly chunkSize?: number
  readonly hedgeDelayMs?: number
}

export interface ParallelRangeDownloadResult {
  readonly parallel: boolean
  readonly bytes: number
}

export interface StreamingExtractOptions extends ParallelRangeDownloadOptions {
  readonly compressionMethod?: CacheCompressionMethod
  readonly workingDirectory?: string
}

export interface StreamingExtractResult {
  readonly parallel: boolean
  readonly streamed: boolean
  readonly bytes: number
  readonly entries: number
}

interface HttpAgents {
  readonly httpAgent: http.Agent
  readonly httpsAgent: https.Agent
}

interface OpenedHttpStream {
  readonly finalUrl: string
  readonly response: IncomingMessage
}

interface RangeChunkSpec {
  readonly start: number
  readonly end: number
}

interface RangeChunkState {
  readonly spec: RangeChunkSpec
  state: 'queued' | 'in_flight' | 'hedged' | 'done'
  startedAt: number
  bytesDone: number
  activeAttempts: number
  origController: AbortController | undefined
  hedgeController: AbortController | undefined
}

function parseContentRange(
  header: string | undefined,
):
  | { readonly start: number; readonly end: number; readonly total: number }
  | undefined {
  if (!header) {
    return undefined
  }
  const match = /^bytes\s+(\d+)-(\d+)\/(\d+)$/i.exec(header.trim())
  if (!match) {
    return undefined
  }
  const start = Number(match[1])
  const end = Number(match[2])
  const total = Number(match[3])
  if (
    !Number.isSafeInteger(start) ||
    !Number.isSafeInteger(end) ||
    !Number.isSafeInteger(total) ||
    start < 0 ||
    end < start ||
    end >= total
  ) {
    return undefined
  }
  return { start, end, total }
}

function parseOptionalContentLength(
  rawLength: string | undefined,
): number | undefined {
  return rawLength !== undefined && /^\d+$/.test(rawLength.trim())
    ? Number(rawLength.trim())
    : undefined
}

async function drainIncoming(response: IncomingMessage): Promise<void> {
  if (response.destroyed || response.readableEnded) {
    return
  }
  await new Promise<void>(resolveDrain => {
    const done = () => resolveDrain()
    response.once('end', done)
    response.once('close', done)
    response.once('error', done)
    response.resume()
  })
}

function linkAbortSignal(
  parent: AbortSignal,
  child: AbortController,
): () => void {
  if (parent.aborted) {
    child.abort()
    return () => undefined
  }
  const onAbort = () => child.abort()
  parent.addEventListener('abort', onAbort, { once: true })
  return () => parent.removeEventListener('abort', onAbort)
}

function sleepAbortable(ms: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted) {
    return Promise.resolve()
  }
  return new Promise<void>(resolveWait => {
    const onAbort = () => {
      clearTimeout(timer)
      resolveWait()
    }
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort)
      resolveWait()
    }, ms)
    signal.addEventListener('abort', onAbort, { once: true })
  })
}

async function writeBuffersAt(
  fh: FileHandle,
  buffers: Buffer[],
  startPosition: number,
): Promise<void> {
  let pending = buffers
  let pos = startPosition
  while (pending.length > 0) {
    const { bytesWritten } = await fh.writev(pending, pos)
    if (bytesWritten <= 0) {
      throw new Error('Short write while writing cache archive')
    }
    pos += bytesWritten
    let remaining = bytesWritten
    let idx = 0
    while (idx < pending.length && remaining >= pending[idx]!.length) {
      remaining -= pending[idx]!.length
      idx += 1
    }
    if (idx >= pending.length) {
      break
    }
    if (remaining > 0) {
      pending = [pending[idx]!.subarray(remaining), ...pending.slice(idx + 1)]
    } else {
      pending = pending.slice(idx)
    }
  }
}

function writevAllSync(fd: number, buffers: Buffer[]): void {
  let pending = buffers
  while (pending.length > 0) {
    const bytesWritten = writevSync(fd, pending)
    if (bytesWritten <= 0) {
      throw new Error('Short write while extracting cache archive')
    }
    let remaining = bytesWritten
    let idx = 0
    while (idx < pending.length && remaining >= pending[idx]!.length) {
      remaining -= pending[idx]!.length
      idx += 1
    }
    if (idx >= pending.length) {
      break
    }
    if (remaining > 0) {
      pending = [pending[idx]!.subarray(remaining), ...pending.slice(idx + 1)]
    } else {
      pending = pending.slice(idx)
    }
  }
}

function openSingleHttpRequest(
  rawUrl: string,
  headers: Record<string, string>,
  agents: HttpAgents,
  timeoutMs: number,
  signal?: AbortSignal,
): Promise<IncomingMessage> {
  return new Promise<IncomingMessage>((resolveReq, rejectReq) => {
    if (signal?.aborted) {
      rejectReq(new Error('Download aborted'))
      return
    }
    let parsed: URL
    try {
      parsed = new URL(rawUrl)
    } catch {
      rejectReq(new Error(`Invalid download URL: ${rawUrl}`))
      return
    }
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      rejectReq(new Error(`Unsupported URL protocol: ${parsed.protocol}`))
      return
    }
    const transport = parsed.protocol === 'https:' ? https : http
    const agent =
      parsed.protocol === 'https:' ? agents.httpsAgent : agents.httpAgent
    let settled = false
    const finish = (fn: () => void) => {
      if (settled) {
        return
      }
      settled = true
      signal?.removeEventListener('abort', onAbort)
      fn()
    }
    const req = transport.request(
      parsed,
      { method: 'GET', headers, agent, timeout: timeoutMs },
      res => {
        finish(() => resolveReq(res))
      },
    )
    const onAbort = () => {
      req.destroy(new Error('Download aborted'))
    }
    signal?.addEventListener('abort', onAbort, { once: true })
    req.on('timeout', () => {
      req.destroy(new Error(`HTTP request timed out after ${timeoutMs} ms`))
    })
    req.on('error', err => {
      finish(() => rejectReq(err))
    })
    req.end()
  })
}

async function openHttpStream(
  rawUrl: string,
  headers: Record<string, string>,
  agents: HttpAgents,
  timeoutMs: number,
  signal?: AbortSignal,
): Promise<OpenedHttpStream> {
  let currentUrl = rawUrl
  const reqHeaders: Record<string, string> = { ...headers }
  for (let hop = 0; hop <= MAX_REDIRECTS; hop += 1) {
    const response = await openSingleHttpRequest(
      currentUrl,
      reqHeaders,
      agents,
      timeoutMs,
      signal,
    )
    const status = response.statusCode ?? 0
    const location = response.headers.location
    if (REDIRECT_STATUSES.has(status) && location) {
      const prevOrigin = new URL(currentUrl).origin
      const nextUrl = new URL(location, currentUrl).href
      await drainIncoming(response)
      if (new URL(nextUrl).origin !== prevOrigin) {
        delete reqHeaders['Authorization']
        delete reqHeaders['authorization']
      }
      currentUrl = nextUrl
      continue
    }
    return { finalUrl: currentUrl, response }
  }
  throw new Error(`Too many redirects while fetching ${rawUrl}`)
}

async function streamIncomingToHandle(
  response: IncomingMessage,
  fh: FileHandle,
  startOffset: number,
  expectedBytes: number | undefined,
  signal?: AbortSignal,
): Promise<number> {
  const onAbort = () => {
    response.destroy(new Error('Download aborted'))
  }
  signal?.addEventListener('abort', onAbort, { once: true })
  let buffered: Buffer[] = []
  let bufferedBytes = 0
  let writePos = startOffset
  let totalRead = 0
  const flush = async (): Promise<void> => {
    if (buffered.length === 0) {
      return
    }
    const batch = buffered
    const batchLen = bufferedBytes
    buffered = []
    bufferedBytes = 0
    await writeBuffersAt(fh, batch, writePos)
    writePos += batchLen
  }
  try {
    for await (const rawChunk of response) {
      const chunk = Buffer.isBuffer(rawChunk) ? rawChunk : Buffer.from(rawChunk)
      if (chunk.length === 0) {
        continue
      }
      totalRead += chunk.length
      if (expectedBytes !== undefined && totalRead > expectedBytes) {
        response.destroy()
        throw new Error(
          `Range response exceeded expected length (${totalRead} > ${expectedBytes})`,
        )
      }
      buffered.push(chunk)
      bufferedBytes += chunk.length
      if (
        bufferedBytes >= COALESCE_FLUSH_BYTES ||
        buffered.length >= MAX_WRITEV_IOVS
      ) {
        await flush()
      }
    }
    await flush()
  } finally {
    signal?.removeEventListener('abort', onAbort)
  }
  if (expectedBytes !== undefined && totalRead !== expectedBytes) {
    throw new Error(
      `Truncated response body: got ${totalRead} bytes, expected ${expectedBytes}`,
    )
  }
  return totalRead
}

async function downloadSingleStream(
  url: string,
  fh: FileHandle,
  agents: HttpAgents,
  timeoutMs: number,
): Promise<number> {
  let lastError: unknown
  for (let attempt = 0; attempt <= 1; attempt += 1) {
    try {
      if (attempt > 0) {
        await fh.truncate(0)
      }
      const { response } = await openHttpStream(url, {}, agents, timeoutMs)
      const status = response.statusCode ?? 0
      if (status < 200 || status >= 300) {
        await drainIncoming(response)
        throw new Error(`Cache archive download failed: HTTP ${status}`)
      }
      const parsedLength = parseOptionalContentLength(
        response.headers['content-length'],
      )
      return await streamIncomingToHandle(response, fh, 0, parsedLength)
    } catch (error: unknown) {
      lastError = error
      if (attempt < 1) {
        await new Promise(resolveWait => setTimeout(resolveWait, 250))
      }
    }
  }
  throw lastError
}

function isNonRetryableRangeError(error: unknown): boolean {
  return (
    error instanceof Error &&
    (error.message.includes('Mismatched Content-Range') ||
      /got HTTP 4(?:0[0-79]|1\d|2[0-8])/.test(error.message))
  )
}

function buildRangeChunks(
  totalBytes: number,
  concurrency: number,
  chunkSize: number | undefined,
): RangeChunkSpec[] {
  const effectiveChunkSize =
    chunkSize !== undefined
      ? Math.max(1, chunkSize)
      : Math.max(
          1,
          Math.min(
            PARALLEL_DOWNLOAD_CHUNK_BYTES,
            Math.ceil(totalBytes / concurrency),
          ),
        )
  const specs: RangeChunkSpec[] = []
  for (let start = 0; start < totalBytes; start += effectiveChunkSize) {
    specs.push({
      start,
      end: Math.min(totalBytes - 1, start + effectiveChunkSize - 1),
    })
  }
  return specs
}

async function consumeRangeToMemory(
  response: IncomingMessage,
  expectedBytes: number,
  signal: AbortSignal,
  onProgress: (bytes: number) => void,
): Promise<Buffer[]> {
  const onAbort = () => {
    response.destroy(new Error('Download aborted'))
  }
  signal.addEventListener('abort', onAbort, { once: true })
  const buffers: Buffer[] = []
  let totalRead = 0
  try {
    for await (const rawChunk of response) {
      const chunk = Buffer.isBuffer(rawChunk) ? rawChunk : Buffer.from(rawChunk)
      if (chunk.length === 0) {
        continue
      }
      totalRead += chunk.length
      if (totalRead > expectedBytes) {
        response.destroy()
        throw new Error(
          `Range response exceeded expected length (${totalRead} > ${expectedBytes})`,
        )
      }
      buffers.push(chunk)
      onProgress(totalRead)
    }
  } finally {
    signal.removeEventListener('abort', onAbort)
  }
  if (totalRead !== expectedBytes) {
    throw new Error(
      `Truncated response body: got ${totalRead} bytes, expected ${expectedBytes}`,
    )
  }
  return buffers
}

async function fetchOneRangeToMemory(
  url: string,
  spec: RangeChunkSpec,
  totalBytes: number,
  agents: HttpAgents,
  timeoutMs: number,
  signal: AbortSignal,
  onProgress: (bytes: number) => void,
): Promise<Buffer[]> {
  const { response } = await openHttpStream(
    url,
    { Range: `bytes=${spec.start}-${spec.end}` },
    agents,
    timeoutMs,
    signal,
  )
  const status = response.statusCode ?? 0
  if (status !== 206) {
    await drainIncoming(response)
    throw new Error(
      `Expected HTTP 206 for range ${spec.start}-${spec.end}, got HTTP ${status}`,
    )
  }
  const range = parseContentRange(response.headers['content-range'])
  if (
    range !== undefined &&
    (range.start !== spec.start ||
      range.end !== spec.end ||
      range.total !== totalBytes)
  ) {
    await drainIncoming(response)
    throw new Error(
      `Mismatched Content-Range for ${spec.start}-${spec.end}/${totalBytes}: ${response.headers['content-range']}`,
    )
  }
  return consumeRangeToMemory(
    response,
    spec.end - spec.start + 1,
    signal,
    onProgress,
  )
}

async function downloadRangeToMemory(
  url: string,
  spec: RangeChunkSpec,
  totalBytes: number,
  agents: HttpAgents,
  timeoutMs: number,
  signal: AbortSignal,
  onProgress: (bytes: number) => void,
): Promise<Buffer[]> {
  let lastError: unknown
  for (let attempt = 0; attempt <= RANGE_RETRIES; attempt += 1) {
    try {
      onProgress(0)
      return await fetchOneRangeToMemory(
        url,
        spec,
        totalBytes,
        agents,
        timeoutMs,
        signal,
        onProgress,
      )
    } catch (error: unknown) {
      if (signal.aborted || isNonRetryableRangeError(error)) {
        throw error
      }
      lastError = error
      if (attempt < RANGE_RETRIES) {
        await new Promise(resolveWait =>
          setTimeout(resolveWait, 250 * (attempt + 1)),
        )
      }
    }
  }
  throw lastError
}

function findRangeStraggler(
  chunks: readonly RangeChunkState[],
  nowMs: number,
  hedgeDelayMs: number,
): { candidateIdx: number; earliestWaitMs: number; hasInFlight: boolean } {
  let candidateIdx = -1
  let oldestElapsed = -1
  let earliestWaitMs = hedgeDelayMs
  let hasInFlight = false
  for (let i = 0; i < chunks.length; i += 1) {
    const chunk = chunks[i]!
    if (chunk.state !== 'in_flight') {
      continue
    }
    hasInFlight = true
    const chunkLen = chunk.spec.end - chunk.spec.start + 1
    if (chunk.bytesDone * 5 >= chunkLen * 4) {
      continue
    }
    const elapsed = nowMs - chunk.startedAt
    if (elapsed >= hedgeDelayMs) {
      if (elapsed > oldestElapsed) {
        oldestElapsed = elapsed
        candidateIdx = i
      }
    } else {
      earliestWaitMs = Math.min(earliestWaitMs, hedgeDelayMs - elapsed)
    }
  }
  return { candidateIdx, earliestWaitMs, hasInFlight }
}

interface HedgedRangeWorkStealingParams {
  readonly finalUrl: string
  readonly specs: readonly RangeChunkSpec[]
  readonly totalBytes: number
  readonly concurrency: number
  readonly hedgeDelayMs: number
  readonly agents: HttpAgents
  readonly timeoutMs: number
  readonly signal?: AbortSignal
  readonly onChunkComplete: (
    idx: number,
    buffers: Buffer[],
    start: number,
  ) => Promise<void>
}

async function runHedgedRangeWorkStealing(
  params: HedgedRangeWorkStealingParams,
): Promise<void> {
  const chunks: RangeChunkState[] = params.specs.map(spec => ({
    spec,
    state: 'queued',
    startedAt: 0,
    bytesDone: 0,
    activeAttempts: 0,
    origController: undefined,
    hedgeController: undefined,
  }))
  const globalController = new AbortController()
  const unlinkExternal = params.signal
    ? linkAbortSignal(params.signal, globalController)
    : () => undefined
  let nextIdx = 0
  let completedCount = 0
  let firstError: unknown
  let hasError = false

  const failAll = (error: unknown) => {
    if (!hasError) {
      hasError = true
      firstError = error
      globalController.abort()
    }
  }

  const runAttempt = async (idx: number, isHedge: boolean): Promise<void> => {
    const chunk = chunks[idx]!
    const attemptController = new AbortController()
    const unlink = linkAbortSignal(globalController.signal, attemptController)
    if (isHedge) {
      chunk.hedgeController = attemptController
    } else {
      chunk.origController = attemptController
    }
    try {
      const buffers = await downloadRangeToMemory(
        params.finalUrl,
        chunk.spec,
        params.totalBytes,
        params.agents,
        params.timeoutMs,
        attemptController.signal,
        isHedge
          ? () => undefined
          : bytes => {
              chunk.bytesDone = bytes
            },
      )
      if (chunk.state === 'done' || globalController.signal.aborted) {
        return
      }
      chunk.state = 'done'
      completedCount += 1
      if (isHedge) {
        chunk.origController?.abort()
      } else {
        chunk.hedgeController?.abort()
      }
      await params.onChunkComplete(idx, buffers, chunk.spec.start)
    } catch (error: unknown) {
      chunk.activeAttempts -= 1
      if (
        chunk.state === 'done' ||
        globalController.signal.aborted ||
        chunk.activeAttempts > 0
      ) {
        return
      }
      failAll(error)
    } finally {
      unlink()
    }
  }

  const workerLoop = async (): Promise<void> => {
    while (!globalController.signal.aborted && completedCount < chunks.length) {
      if (params.hedgeDelayMs > 0) {
        const straggler = findRangeStraggler(
          chunks,
          Date.now(),
          params.hedgeDelayMs,
        )
        if (straggler.candidateIdx >= 0) {
          const target = chunks[straggler.candidateIdx]!
          target.state = 'hedged'
          target.activeAttempts += 1
          await runAttempt(straggler.candidateIdx, true)
          continue
        }
      }
      if (nextIdx < chunks.length) {
        const idx = nextIdx
        nextIdx += 1
        const chunk = chunks[idx]!
        chunk.state = 'in_flight'
        chunk.startedAt = Date.now()
        chunk.bytesDone = 0
        chunk.activeAttempts = 1
        await runAttempt(idx, false)
        continue
      }
      if (params.hedgeDelayMs <= 0) {
        return
      }
      const waitCheck = findRangeStraggler(
        chunks,
        Date.now(),
        params.hedgeDelayMs,
      )
      if (!waitCheck.hasInFlight) {
        return
      }
      await sleepAbortable(
        Math.min(25, Math.max(5, waitCheck.earliestWaitMs)),
        globalController.signal,
      )
    }
  }

  try {
    await Promise.all(Array.from({ length: params.concurrency }, workerLoop))
    if (hasError) {
      throw firstError
    }
  } finally {
    unlinkExternal()
    globalController.abort()
    for (const chunk of chunks) {
      chunk.origController?.abort()
      chunk.hedgeController?.abort()
    }
  }
}

async function downloadAllRangesParallel(
  finalUrl: string,
  fh: FileHandle,
  totalBytes: number,
  concurrency: number,
  chunkSize: number | undefined,
  hedgeDelayMs: number,
  agents: HttpAgents,
  timeoutMs: number,
): Promise<ParallelRangeDownloadResult> {
  const specs = buildRangeChunks(totalBytes, concurrency, chunkSize)
  await fh.truncate(totalBytes)
  await runHedgedRangeWorkStealing({
    finalUrl,
    specs,
    totalBytes,
    concurrency,
    hedgeDelayMs,
    agents,
    timeoutMs,
    onChunkComplete: async (_idx, buffers, start) => {
      await writeBuffersAt(fh, buffers, start)
    },
  })
  return { parallel: true, bytes: totalBytes }
}

async function handleProbeResponse(
  probe: OpenedHttpStream,
  fh: FileHandle,
  concurrency: number,
  minBytes: number,
  chunkSize: number | undefined,
  hedgeDelayMs: number,
  agents: HttpAgents,
  timeoutMs: number,
): Promise<ParallelRangeDownloadResult> {
  const status = probe.response.statusCode ?? 0
  if (status === 200) {
    const expectedLength = parseOptionalContentLength(
      probe.response.headers['content-length'],
    )
    const bytes = await streamIncomingToHandle(
      probe.response,
      fh,
      0,
      expectedLength,
    )
    return { parallel: false, bytes }
  }
  if (status === 206) {
    const range = parseContentRange(probe.response.headers['content-range'])
    await drainIncoming(probe.response)
    if (range !== undefined && range.total >= minBytes && concurrency > 1) {
      return downloadAllRangesParallel(
        probe.finalUrl,
        fh,
        range.total,
        concurrency,
        chunkSize,
        hedgeDelayMs,
        agents,
        timeoutMs,
      )
    }
    const bytes = await downloadSingleStream(
      probe.finalUrl,
      fh,
      agents,
      timeoutMs,
    )
    return { parallel: false, bytes }
  }
  await drainIncoming(probe.response)
  if (status === 416) {
    const bytes = await downloadSingleStream(
      probe.finalUrl,
      fh,
      agents,
      timeoutMs,
    )
    return { parallel: false, bytes }
  }
  throw new Error(`Cache archive probe failed: HTTP ${status}`)
}

export async function downloadArchiveWithParallelRanges(
  url: string,
  destPath: string,
  options: ParallelRangeDownloadOptions = {},
): Promise<ParallelRangeDownloadResult> {
  const concurrency = Math.max(
    1,
    options.concurrency ?? PARALLEL_DOWNLOAD_CONCURRENCY,
  )
  const minBytes = options.minBytes ?? PARALLEL_DOWNLOAD_MIN_BYTES
  const hedgeDelayMs = options.hedgeDelayMs ?? DEFAULT_HEDGE_DELAY_MS
  const timeoutMs = options.timeoutMs ?? CACHE_DOWNLOAD_TIMEOUT_MS
  const maxSockets = concurrency * 2
  const agents: HttpAgents = {
    httpAgent: new http.Agent({ keepAlive: true, maxSockets }),
    httpsAgent: new https.Agent({ keepAlive: true, maxSockets }),
  }

  let fh: FileHandle | undefined
  try {
    fh = await open(destPath, 'w', 0o600)
    const probe = await openHttpStream(
      url,
      { Range: 'bytes=0-0' },
      agents,
      timeoutMs,
    )
    return await handleProbeResponse(
      probe,
      fh,
      concurrency,
      minBytes,
      options.chunkSize,
      hedgeDelayMs,
      agents,
      timeoutMs,
    )
  } catch (error: unknown) {
    if (fh !== undefined) {
      await fh.close().catch(() => undefined)
      fh = undefined
    }
    await rm(destPath, { force: true }).catch(() => undefined)
    throw error
  } finally {
    if (fh !== undefined) {
      await fh.close()
    }
    agents.httpAgent.destroy()
    agents.httpsAgent.destroy()
  }
}

// ============================================================================
// Fast Streaming Frontier Zstd/Gzip + POSIX Tar Extraction
// ============================================================================

type TarEntryKind = 'file' | 'directory' | 'symlink' | 'hardlink'

interface TarHeaderRaw {
  readonly name: string
  readonly link: string
  readonly mode: number
  readonly size: number
  readonly type: string
}

interface TarExtensionState {
  global: Map<string, string>
  local: Map<string, string>
  metadataBytes: number
  longName?: string | undefined
  longLink?: string | undefined
}

interface ExtractedTarEntry {
  readonly destination: string
  readonly root: string
  readonly type: TarEntryKind
  readonly mode: number
  readonly linkPath?: string | undefined
  readonly linkDestination?: string | undefined
}

function lstatExists(
  pathname: string,
): ReturnType<typeof lstatSync> | undefined {
  try {
    return lstatSync(pathname)
  } catch (error: unknown) {
    if (
      error &&
      typeof error === 'object' &&
      'code' in error &&
      error.code === 'ENOENT'
    ) {
      return undefined
    }
    throw error
  }
}

function isPathWithinRoot(root: string, target: string): boolean {
  const rel = path.relative(root, target)
  return (
    rel === '' ||
    (!path.isAbsolute(rel) && rel !== '..' && !rel.startsWith(`..${path.sep}`))
  )
}

function canonicalExtractRoot(root: string): string {
  const existing = lstatExists(root)
  if (existing?.isSymbolicLink()) {
    throw new PathTraversalError(
      `Refusing to restore into a symlink cache path: ${root}`,
    )
  }
  const missing: string[] = []
  let parent = root
  while (!lstatExists(parent)) {
    const name = path.basename(parent)
    const next = path.dirname(parent)
    if (next === parent) {
      throw new PathTraversalError(`Cache path has no existing parent: ${root}`)
    }
    missing.unshift(name)
    parent = next
  }
  const resolved = realpathSync(parent)
  return path.resolve(resolved, ...missing)
}

function resolveArchiveMemberPath(
  member: string,
  workingDirectory: string,
  roots: readonly string[],
  label = 'member',
): { readonly destination: string; readonly root: string } {
  if (
    !member ||
    member.includes('\0') ||
    member.startsWith('/') ||
    member.startsWith('\\') ||
    path.win32.parse(member).root !== ''
  ) {
    throw new PathTraversalError(
      `Unsafe absolute or empty cache archive ${label} path: ${JSON.stringify(member)}`,
    )
  }
  const destination = path.resolve(
    workingDirectory,
    member.replace(/[\\/]+/g, path.sep),
  )
  let bestRoot: string | undefined
  for (const root of roots) {
    if (
      isPathWithinRoot(root, destination) &&
      (bestRoot === undefined || root.length > bestRoot.length)
    ) {
      bestRoot = root
    }
  }
  if (bestRoot === undefined) {
    throw new PathTraversalError(
      `Cache archive path is outside the requested paths: ${JSON.stringify(member)}`,
    )
  }
  return { destination, root: bestRoot }
}

function resolveSymlinkDestination(
  linkPath: string,
  destination: string,
  workingDirectory: string,
  roots: readonly string[],
): string {
  if (
    !linkPath ||
    linkPath.includes('\0') ||
    path.isAbsolute(linkPath) ||
    path.win32.parse(linkPath).root !== ''
  ) {
    throw new PathTraversalError(
      `Unsafe cache symlink target: ${JSON.stringify(linkPath)}`,
    )
  }
  const target = path.resolve(
    path.dirname(destination),
    linkPath.replace(/[\\/]+/g, path.sep),
  )
  if (isPathWithinRoot(workingDirectory, target)) {
    return target
  }
  const workspaceRelative = path.relative(workingDirectory, target)
  return resolveArchiveMemberPath(
    workspaceRelative,
    workingDirectory,
    roots,
    'symlink target',
  ).destination
}

function isAllZeroBlock(block: Buffer): boolean {
  for (let i = 0; i < block.length; i += 1) {
    if (block[i] !== 0) {
      return false
    }
  }
  return true
}

function readTarTextField(
  header: Buffer,
  start: number,
  length: number,
): string {
  const field = header.subarray(start, start + length)
  const end = field.indexOf(0)
  const value = field.subarray(0, end < 0 ? field.length : end).toString('utf8')
  if (value.includes('\uFFFD')) {
    throw new StreamingFallbackError(
      'Cache archive contains an invalid UTF-8 path.',
    )
  }
  return value
}

function parseTarNumber(field: Buffer, label: string): number {
  if (field[0]! & 0x80) {
    if (field[0]! & 0x40) {
      throw new StreamingFallbackError(`Cache archive has a negative ${label}.`)
    }
    let value = BigInt(field[0]! & 0x7f)
    for (let i = 1; i < field.length; i += 1) {
      value = (value << 8n) | BigInt(field[i]!)
    }
    if (value > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new StreamingFallbackError(`Cache archive ${label} is too large.`)
    }
    return Number(value)
  }
  const text = field
    .toString('ascii')
    .replace(/[\0 ]+$/u, '')
    .replace(/^\0+/u, '')
  if (!/^[0-7]*$/u.test(text)) {
    throw new StreamingFallbackError(`Cache archive has an invalid ${label}.`)
  }
  const parsed = text ? Number.parseInt(text, 8) : 0
  if (!Number.isSafeInteger(parsed)) {
    throw new StreamingFallbackError(`Cache archive ${label} is too large.`)
  }
  return parsed
}

function verifyTarChecksum(header: Buffer): void {
  const raw = header
    .subarray(148, 156)
    .toString('ascii')
    .replace(/[\0 ]+$/u, '')
    .trim()
  if (!/^[0-7]+$/u.test(raw)) {
    throw new StreamingFallbackError(
      'Cache archive has an invalid header checksum.',
    )
  }
  const expected = Number.parseInt(raw, 8)
  let unsigned = 0
  let signed = 0
  for (let i = 0; i < TAR_BLOCK_BYTES; i += 1) {
    const byte = i >= 148 && i < 156 ? 32 : header[i]!
    unsigned += byte
    signed += byte > 127 ? byte - 256 : byte
  }
  if (expected !== unsigned && expected !== signed) {
    throw new StreamingFallbackError(
      'Cache archive header checksum does not match.',
    )
  }
}

function parseTarHeader(header: Buffer): TarHeaderRaw {
  verifyTarChecksum(header)
  const magic = header.subarray(257, 263).toString('ascii')
  if (magic !== 'ustar\0' && magic !== 'ustar ') {
    throw new StreamingFallbackError(
      'Cache archive header is not POSIX USTAR format.',
    )
  }
  const name = readTarTextField(header, 0, 100)
  const prefix = readTarTextField(header, 345, 155)
  const link = readTarTextField(header, 157, 100)
  const type = header[156] === 0 ? '' : String.fromCharCode(header[156]!)
  return {
    name: prefix ? `${prefix}/${name}` : name,
    link,
    mode: parseTarNumber(header.subarray(100, 108), 'mode'),
    size: parseTarNumber(header.subarray(124, 136), 'entry size'),
    type,
  }
}

function parsePaxRecords(buffer: Buffer): Map<string, string> {
  const values = new Map<string, string>()
  let offset = 0
  while (offset < buffer.length) {
    const space = buffer.indexOf(0x20, offset)
    if (space < 0) {
      throw new StreamingFallbackError('Malformed PAX metadata.')
    }
    const lengthText = buffer.toString('ascii', offset, space)
    if (!/^\d+$/u.test(lengthText)) {
      throw new StreamingFallbackError('Malformed PAX metadata length.')
    }
    const length = Number(lengthText)
    if (
      !Number.isSafeInteger(length) ||
      length <= space - offset + 2 ||
      offset + length > buffer.length ||
      buffer[offset + length - 1] !== 0x0a
    ) {
      throw new StreamingFallbackError('Malformed PAX metadata bounds.')
    }
    const record = buffer.subarray(space + 1, offset + length - 1)
    const equals = record.indexOf(0x3d)
    if (equals <= 0) {
      throw new StreamingFallbackError('Malformed PAX key/value.')
    }
    const key = record.subarray(0, equals).toString('utf8')
    const value = record.subarray(equals + 1).toString('utf8')
    if (
      !key ||
      key.includes('\uFFFD') ||
      value.includes('\uFFFD') ||
      value.includes('\0')
    ) {
      throw new StreamingFallbackError('Invalid PAX text.')
    }
    if (key.startsWith('GNU.sparse')) {
      throw new StreamingFallbackError('Sparse tar entries are unsupported.')
    }
    values.set(key, value)
    offset += length
  }
  return values
}

function parsePaxSize(value: string | undefined, fallback: number): number {
  if (value === undefined) {
    return fallback
  }
  if (!/^\d+$/u.test(value)) {
    throw new StreamingFallbackError('Invalid PAX size.')
  }
  const size = Number(value)
  if (!Number.isSafeInteger(size)) {
    throw new StreamingFallbackError('PAX size is too large.')
  }
  return size
}

function decodeGnuLongName(buffer: Buffer): string {
  const nul = buffer.indexOf(0)
  const value = buffer
    .subarray(0, nul < 0 ? buffer.length : nul)
    .toString('utf8')
    .replace(/\n$/u, '')
  if (!value || value.includes('\uFFFD')) {
    throw new StreamingFallbackError('Invalid GNU long name.')
  }
  return value
}

function mapTarEntryType(type: string): TarEntryKind {
  if (type === '' || type === '0' || type === '7') {
    return 'file'
  }
  if (type === '5') {
    return 'directory'
  }
  if (type === '2') {
    return 'symlink'
  }
  if (type === '1') {
    return 'hardlink'
  }
  throw new StreamingFallbackError(
    `Unsupported cache archive entry type: ${JSON.stringify(type)}`,
  )
}

function isArchiveRootEntry(
  name: string,
  size: number,
  type: TarEntryKind,
): boolean {
  return (
    (name === '' && size === 0) ||
    (type === 'directory' && (name === '.' || name === './'))
  )
}

class FastTarReader {
  private readonly iterator: AsyncIterator<unknown>
  private current: Buffer = Buffer.alloc(0)
  private offset = 0
  private ended = false

  constructor(stream: AsyncIterable<unknown>) {
    this.iterator = stream[Symbol.asyncIterator]()
  }

  async some(maxBytes: number): Promise<Buffer> {
    while (this.offset === this.current.length && !this.ended) {
      const next = await this.iterator.next()
      if (next.done) {
        this.ended = true
        this.current = Buffer.alloc(0)
      } else {
        const val = next.value
        this.current = Buffer.isBuffer(val)
          ? val
          : Buffer.from(val as Uint8Array)
      }
      this.offset = 0
    }
    if (this.ended) {
      return Buffer.alloc(0)
    }
    const end = Math.min(this.current.length, this.offset + maxBytes)
    const slice = this.current.subarray(this.offset, end)
    this.offset = end
    return slice
  }

  async exact(size: number, eofAllowed = false): Promise<Buffer | undefined> {
    if (size === 0) {
      return Buffer.alloc(0)
    }
    if (this.current.length - this.offset >= size) {
      const slice = this.current.subarray(this.offset, this.offset + size)
      this.offset += size
      return slice
    }
    const chunks: Buffer[] = []
    let total = 0
    while (total < size) {
      const chunk = await this.some(size - total)
      if (chunk.length === 0) {
        if (total === 0 && eofAllowed) {
          return undefined
        }
        throw new StreamingFallbackError('Cache archive is truncated.')
      }
      chunks.push(chunk)
      total += chunk.length
    }
    return chunks.length === 1 ? chunks[0] : Buffer.concat(chunks, size)
  }

  async skip(size: number): Promise<void> {
    let remaining = size
    while (remaining > 0) {
      const avail = this.current.length - this.offset
      if (avail > 0) {
        const take = Math.min(remaining, avail)
        this.offset += take
        remaining -= take
        continue
      }
      const chunk = await this.some(
        Math.min(remaining, STREAM_WRITEV_FLUSH_BYTES),
      )
      if (chunk.length === 0) {
        throw new StreamingFallbackError('Cache archive is truncated.')
      }
      remaining -= chunk.length
    }
  }

  async finishZeroPadding(): Promise<void> {
    for (;;) {
      const chunk = await this.some(STREAM_WRITEV_FLUSH_BYTES)
      if (chunk.length === 0) {
        return
      }
      if (!isAllZeroBlock(chunk)) {
        throw new StreamingFallbackError(
          'Cache archive contains data after its end marker.',
        )
      }
    }
  }

  async writeFileBodyCoalesced(fd: number, size: number): Promise<void> {
    let remaining = size
    const iovs: Buffer[] = []
    let iovBytes = 0
    const flush = () => {
      if (iovs.length === 0) {
        return
      }
      writevAllSync(fd, iovs)
      iovs.length = 0
      iovBytes = 0
    }
    while (remaining > 0) {
      const chunk = await this.some(
        Math.min(remaining, STREAM_WRITEV_FLUSH_BYTES),
      )
      if (chunk.length === 0) {
        throw new StreamingFallbackError(
          'Cache archive is truncated inside a file entry.',
        )
      }
      iovs.push(chunk)
      iovBytes += chunk.length
      remaining -= chunk.length
      if (
        iovBytes >= STREAM_WRITEV_FLUSH_BYTES ||
        iovs.length >= MAX_WRITEV_IOVS
      ) {
        flush()
      }
    }
    flush()
    const pad = (TAR_BLOCK_BYTES - (size % TAR_BLOCK_BYTES)) % TAR_BLOCK_BYTES
    if (pad > 0) {
      await this.skip(pad)
    }
  }
}

async function readTarExtension(
  reader: FastTarReader,
  raw: TarHeaderRaw,
  state: TarExtensionState,
): Promise<boolean> {
  if (
    raw.type !== 'x' &&
    raw.type !== 'g' &&
    raw.type !== 'L' &&
    raw.type !== 'K'
  ) {
    return false
  }
  if (raw.size > TAR_MAX_METADATA_BYTES) {
    throw new StreamingFallbackError('Cache archive metadata is too large.')
  }
  state.metadataBytes += raw.size
  if (state.metadataBytes > TAR_MAX_TOTAL_METADATA_BYTES) {
    throw new StreamingFallbackError(
      'Cache archive contains too much metadata.',
    )
  }
  const body = (await reader.exact(raw.size))!
  const pad = (TAR_BLOCK_BYTES - (raw.size % TAR_BLOCK_BYTES)) % TAR_BLOCK_BYTES
  if (pad > 0) {
    await reader.skip(pad)
  }
  if (raw.type === 'x') {
    state.local = parsePaxRecords(body)
  } else if (raw.type === 'g') {
    for (const [k, v] of parsePaxRecords(body)) {
      state.global.set(k, v)
    }
  } else if (raw.type === 'L') {
    state.longName = decodeGnuLongName(body)
  } else {
    state.longLink = decodeGnuLongName(body)
  }
  return true
}

function destinationKey(destination: string): string {
  return process.platform === 'win32' ? destination.toLowerCase() : destination
}

function preflightDestinationOnDisk(
  destination: string,
  root: string,
  type: TarEntryKind,
): ReturnType<typeof lstatSync> | undefined {
  let current = destination
  let targetStat: ReturnType<typeof lstatSync> | undefined
  for (;;) {
    const info = lstatExists(current)
    if (info !== undefined) {
      if (info.isSymbolicLink()) {
        throw new PathTraversalError(
          `Refusing to follow a symlink while restoring cache: ${current}`,
        )
      }
      const isTarget = current === destination
      if (!isTarget && !info.isDirectory()) {
        throw new PathTraversalError(
          `Cache destination parent is not a directory: ${current}`,
        )
      }
      if (isTarget) {
        targetStat = info
        if (type === 'directory' && !info.isDirectory()) {
          throw new PathTraversalError(
            `Cache destination type conflicts with archived directory: ${destination}`,
          )
        }
        if (type !== 'directory' && info.isDirectory()) {
          throw new PathTraversalError(
            `Cache destination type conflicts with archived file: ${destination}`,
          )
        }
        if (type === 'symlink') {
          throw new PathTraversalError(
            `Refusing to replace an existing cache path with an archive symlink: ${destination}`,
          )
        }
      }
    }
    if (current === root) {
      break
    }
    const parent = path.dirname(current)
    if (parent === current) {
      break
    }
    current = parent
  }
  return targetStat
}

function checkAncestorsInArchive(
  destination: string,
  name: string,
  byDestination: ReadonlyMap<string, ExtractedTarEntry>,
): void {
  let parent = path.dirname(destination)
  while (parent !== destination) {
    const ancestor = byDestination.get(destinationKey(parent))
    if (ancestor && ancestor.type !== 'directory') {
      throw new PathTraversalError(
        `Cache archive entry is nested under a non-directory: ${JSON.stringify(name)}`,
      )
    }
    const next = path.dirname(parent)
    if (next === parent) {
      break
    }
    parent = next
  }
}

function createDecompressor(
  method: CacheCompressionMethod,
): zlib.Gunzip | zlib.ZstdDecompress {
  if (method === 'gzip') {
    return zlib.createGunzip({ chunkSize: ZSTD_DECOMPRESS_CHUNK_BYTES })
  }
  if (typeof zlib.createZstdDecompress !== 'function') {
    throw new StreamingFallbackError(
      'Node zlib.createZstdDecompress is unavailable',
    )
  }
  return zlib.createZstdDecompress({ chunkSize: ZSTD_DECOMPRESS_CHUNK_BYTES })
}

function waitForStreamDrain(
  stream: NodeJS.WritableStream & { destroyed?: boolean },
): Promise<void> {
  if (stream.destroyed) {
    return Promise.resolve()
  }
  return new Promise<void>(resolveWait => {
    const done = () => {
      stream.removeListener('drain', done)
      stream.removeListener('close', done)
      stream.removeListener('error', done)
      resolveWait()
    }
    stream.once('drain', done)
    stream.once('close', done)
    stream.once('error', done)
  })
}

class StreamingTarExtractor {
  private readonly workingDirectory: string
  private readonly roots: readonly string[]
  private readonly byDestination = new Map<string, ExtractedTarEntry>()
  private readonly pendingDirModes: Array<{ path: string; mode: number }> = []
  private readonly pendingLinks: ExtractedTarEntry[] = []
  private readonly createdFiles: string[] = []
  entryCount = 0

  constructor(workingDirectory: string, paths: readonly string[]) {
    if (paths.length === 0) {
      throw new Error('Cache restore requires at least one requested path.')
    }
    this.workingDirectory = realpathSync(workingDirectory)
    this.roots = paths.map(item =>
      canonicalExtractRoot(path.resolve(this.workingDirectory, item)),
    )
  }

  private resolveEntryMetadata(
    raw: TarHeaderRaw,
    state: TarExtensionState,
  ): {
    name: string
    linkPath: string
    size: number
    type: TarEntryKind
    mode: number
  } {
    const paxName = state.local.get('path') ?? state.global.get('path')
    const name = paxName ? paxName : (state.longName ?? raw.name)
    const linkPath =
      state.local.get('linkpath') ??
      state.global.get('linkpath') ??
      state.longLink ??
      raw.link
    const size = parsePaxSize(
      state.local.get('size') ?? state.global.get('size'),
      raw.size,
    )
    const type = mapTarEntryType(raw.type)
    state.local.clear()
    state.longName = undefined
    state.longLink = undefined
    if (!name && type === 'file' && size > 0) {
      throw new StreamingFallbackError(
        `Cache archive ${type} entry has an empty path.`,
      )
    }
    state.metadataBytes += Buffer.byteLength(name) + Buffer.byteLength(linkPath)
    if (state.metadataBytes > TAR_MAX_TOTAL_METADATA_BYTES) {
      throw new StreamingFallbackError(
        'Cache archive contains too much path metadata.',
      )
    }
    if (type !== 'file' && size !== 0) {
      throw new StreamingFallbackError(
        'Non-file cache archive entry has a nonzero size.',
      )
    }
    return { name, linkPath, size, type, mode: raw.mode & 0o777 }
  }

  private buildValidatedEntry(
    name: string,
    linkPath: string,
    type: TarEntryKind,
    mode: number,
  ): ExtractedTarEntry {
    const { destination, root } = resolveArchiveMemberPath(
      name,
      this.workingDirectory,
      this.roots,
    )
    const key = destinationKey(destination)
    if (this.byDestination.has(key)) {
      throw new PathTraversalError(
        `Duplicate cache archive path: ${JSON.stringify(name)}`,
      )
    }
    checkAncestorsInArchive(destination, name, this.byDestination)
    let linkDestination: string | undefined
    if (type === 'symlink') {
      linkDestination = resolveSymlinkDestination(
        linkPath,
        destination,
        this.workingDirectory,
        this.roots,
      )
    } else if (type === 'hardlink') {
      if (!linkPath) {
        throw new PathTraversalError('Cache hardlink has no target.')
      }
      linkDestination = resolveArchiveMemberPath(
        linkPath,
        this.workingDirectory,
        this.roots,
        'hardlink target',
      ).destination
    }
    const entry: ExtractedTarEntry = {
      destination,
      root,
      type,
      mode,
      ...(type === 'symlink' || type === 'hardlink'
        ? { linkPath, linkDestination }
        : {}),
    }
    this.byDestination.set(key, entry)
    return entry
  }

  private async extractOneMember(
    reader: FastTarReader,
    raw: TarHeaderRaw,
    state: TarExtensionState,
  ): Promise<void> {
    const { name, linkPath, size, type, mode } = this.resolveEntryMetadata(
      raw,
      state,
    )
    if (isArchiveRootEntry(name, size, type)) {
      return
    }
    const entry = this.buildValidatedEntry(name, linkPath, type, mode)
    const existingTarget = preflightDestinationOnDisk(
      entry.destination,
      entry.root,
      entry.type,
    )
    this.entryCount += 1

    if (entry.type === 'directory') {
      mkdirSync(entry.destination, { recursive: true })
      this.pendingDirModes.push({ path: entry.destination, mode: entry.mode })
      return
    }
    if (entry.type === 'file') {
      mkdirSync(path.dirname(entry.destination), { recursive: true })
      if (existingTarget !== undefined) {
        rmSync(entry.destination, { force: true })
      }
      const flags =
        fsConstants.O_WRONLY |
        fsConstants.O_CREAT |
        fsConstants.O_TRUNC |
        (fsConstants.O_NOFOLLOW ?? 0)
      const fd = openSync(entry.destination, flags, 0o600)
      this.createdFiles.push(entry.destination)
      try {
        await reader.writeFileBodyCoalesced(fd, size)
      } finally {
        closeSync(fd)
      }
      if (process.platform !== 'win32') {
        chmodSync(entry.destination, entry.mode)
      }
      return
    }
    this.pendingLinks.push(entry)
  }

  private finalizeLinksAndModes(): void {
    for (const entry of this.pendingLinks) {
      if (entry.type !== 'hardlink') {
        continue
      }
      const target = this.byDestination.get(
        destinationKey(entry.linkDestination!),
      )
      if (!target || target.type !== 'file') {
        throw new PathTraversalError(
          `Cache hardlink target is not a regular archive file: ${JSON.stringify(entry.linkPath)}`,
        )
      }
      mkdirSync(path.dirname(entry.destination), { recursive: true })
      if (lstatExists(entry.destination) !== undefined) {
        rmSync(entry.destination, { force: true })
      }
      linkSync(target.destination, entry.destination)
      this.createdFiles.push(entry.destination)
    }
    for (const entry of this.pendingLinks) {
      if (entry.type !== 'symlink') {
        continue
      }
      if (lstatExists(entry.destination) !== undefined) {
        throw new PathTraversalError(
          `Refusing to replace an existing cache path with an archive symlink: ${entry.destination}`,
        )
      }
      mkdirSync(path.dirname(entry.destination), { recursive: true })
      const target = entry.linkPath!.replace(/[\\/]+/g, path.sep)
      const targetRecord = this.byDestination.get(
        destinationKey(entry.linkDestination!),
      )
      const kind = targetRecord?.type === 'directory' ? 'dir' : 'file'
      symlinkSync(
        target,
        entry.destination,
        process.platform === 'win32' ? kind : undefined,
      )
      this.createdFiles.push(entry.destination)
    }
    if (process.platform !== 'win32') {
      const sortedDirs = this.pendingDirModes.toSorted(
        (a, b) => b.path.length - a.path.length,
      )
      for (const dir of sortedDirs) {
        chmodSync(dir.path, dir.mode)
      }
    }
  }

  cleanupCreatedFiles(): void {
    for (let i = this.createdFiles.length - 1; i >= 0; i -= 1) {
      try {
        rmSync(this.createdFiles[i]!, { force: true })
      } catch {
        // Best-effort cleanup of partially extracted files.
      }
    }
  }

  async consumeStream(stream: AsyncIterable<unknown>): Promise<number> {
    const reader = new FastTarReader(stream)
    const state: TarExtensionState = {
      global: new Map<string, string>(),
      local: new Map<string, string>(),
      metadataBytes: 0,
    }
    let zeros = 0
    let headers = 0
    for (;;) {
      const header = await reader.exact(TAR_BLOCK_BYTES, true)
      if (!header) {
        break
      }
      if (isAllZeroBlock(header)) {
        zeros += 1
        if (zeros === 2) {
          await reader.finishZeroPadding()
          break
        }
        continue
      }
      if (zeros > 0) {
        throw new StreamingFallbackError(
          'Cache archive has a single zero block before another entry.',
        )
      }
      headers += 1
      if (headers > TAR_MAX_ENTRIES) {
        throw new StreamingFallbackError(
          'Cache archive contains too many entries.',
        )
      }
      const raw = parseTarHeader(header)
      if (await readTarExtension(reader, raw, state)) {
        continue
      }
      await this.extractOneMember(reader, raw, state)
    }
    if (zeros !== 2) {
      throw new StreamingFallbackError(
        'Cache archive is missing its end marker.',
      )
    }
    if (state.local.size > 0 || state.longName || state.longLink) {
      throw new StreamingFallbackError(
        'Cache archive ends with incomplete metadata.',
      )
    }
    this.finalizeLinksAndModes()
    return this.entryCount
  }
}

async function probeStreamingRange(
  url: string,
  minBytes: number,
  concurrency: number,
  agents: HttpAgents,
  timeoutMs: number,
  signal: AbortSignal,
): Promise<{ readonly finalUrl: string; readonly totalBytes: number }> {
  const probe = await openHttpStream(
    url,
    { Range: 'bytes=0-0' },
    agents,
    timeoutMs,
    signal,
  )
  const status = probe.response.statusCode ?? 0
  if (status !== 206) {
    probe.response.destroy()
    throw new StreamingFallbackError(
      `Server did not return HTTP 206 for Range probe (HTTP ${status})`,
    )
  }
  const range = parseContentRange(probe.response.headers['content-range'])
  await drainIncoming(probe.response)
  if (range === undefined || range.total < minBytes || concurrency <= 1) {
    throw new StreamingFallbackError(
      'Archive does not qualify for parallel streaming extraction',
    )
  }
  return { finalUrl: probe.finalUrl, totalBytes: range.total }
}

interface FrontierStreamParams {
  readonly finalUrl: string
  readonly totalBytes: number
  readonly specs: readonly RangeChunkSpec[]
  readonly concurrency: number
  readonly hedgeDelayMs: number
  readonly agents: HttpAgents
  readonly timeoutMs: number
  readonly decompressor: zlib.Gunzip | zlib.ZstdDecompress
  readonly extractor: StreamingTarExtractor
  readonly abortController: AbortController
}

async function runFrontierDecompressAndExtract(
  params: FrontierStreamParams,
): Promise<number> {
  const { decompressor, extractor, abortController, specs } = params
  const completedChunks = new Map<number, Buffer[]>()
  let nextFrontierIndex = 0
  let pumping = false
  let pumpError: unknown

  const pumpFrontier = async (): Promise<void> => {
    if (pumping) {
      return
    }
    pumping = true
    try {
      while (
        completedChunks.has(nextFrontierIndex) &&
        !abortController.signal.aborted
      ) {
        const bufs = completedChunks.get(nextFrontierIndex)!
        completedChunks.delete(nextFrontierIndex)
        nextFrontierIndex += 1
        for (const buf of bufs) {
          if (abortController.signal.aborted || decompressor.destroyed) {
            return
          }
          if (!decompressor.write(buf)) {
            await waitForStreamDrain(decompressor)
          }
        }
      }
      if (
        nextFrontierIndex === specs.length &&
        !abortController.signal.aborted &&
        !decompressor.destroyed
      ) {
        decompressor.end()
      }
    } catch (error: unknown) {
      pumpError = error
      abortController.abort()
      decompressor.destroy(
        error instanceof Error ? error : new Error(String(error)),
      )
    } finally {
      pumping = false
    }
  }

  const consumerPromise = extractor
    .consumeStream(decompressor)
    .catch((error: unknown) => {
      abortController.abort()
      decompressor.destroy()
      if (
        error instanceof PathTraversalError ||
        error instanceof StreamingFallbackError
      ) {
        throw error
      }
      throw new StreamingFallbackError(
        error instanceof Error ? error.message : String(error),
      )
    })

  const producerPromise = runHedgedRangeWorkStealing({
    finalUrl: params.finalUrl,
    specs,
    totalBytes: params.totalBytes,
    concurrency: params.concurrency,
    hedgeDelayMs: params.hedgeDelayMs,
    agents: params.agents,
    timeoutMs: params.timeoutMs,
    signal: abortController.signal,
    onChunkComplete: async (idx, buffers) => {
      completedChunks.set(idx, buffers)
      await pumpFrontier()
    },
  })
    .then(() => pumpFrontier())
    .catch((error: unknown) => {
      abortController.abort()
      decompressor.destroy(
        error instanceof Error ? error : new Error(String(error)),
      )
      throw error
    })

  const [consumerRes, producerRes] = await Promise.allSettled([
    consumerPromise,
    producerPromise,
  ])
  if (consumerRes.status === 'rejected') {
    throw consumerRes.reason
  }
  if (producerRes.status === 'rejected') {
    throw producerRes.reason
  }
  if (pumpError !== undefined) {
    throw pumpError
  }
  return consumerRes.value
}

export async function downloadAndExtractArchiveParallel(
  url: string,
  paths: readonly string[],
  options: StreamingExtractOptions = {},
): Promise<StreamingExtractResult> {
  const compressionMethod = options.compressionMethod ?? 'zstd-without-long'
  const decompressor = createDecompressor(compressionMethod)
  const workingDirectory = options.workingDirectory ?? cacheWorkingDirectory()
  const concurrency = Math.max(
    1,
    options.concurrency ?? PARALLEL_DOWNLOAD_CONCURRENCY,
  )
  const minBytes = options.minBytes ?? PARALLEL_DOWNLOAD_MIN_BYTES
  const hedgeDelayMs = options.hedgeDelayMs ?? DEFAULT_HEDGE_DELAY_MS
  const timeoutMs = options.timeoutMs ?? CACHE_DOWNLOAD_TIMEOUT_MS
  const maxSockets = concurrency * 2
  const agents: HttpAgents = {
    httpAgent: new http.Agent({ keepAlive: true, maxSockets }),
    httpsAgent: new https.Agent({ keepAlive: true, maxSockets }),
  }

  let extractor: StreamingTarExtractor | undefined
  const abortController = new AbortController()
  // Prevent unhandled error events if the decompressor is destroyed during abort.
  decompressor.on('error', () => undefined)

  try {
    const { finalUrl, totalBytes } = await probeStreamingRange(
      url,
      minBytes,
      concurrency,
      agents,
      timeoutMs,
      abortController.signal,
    )
    extractor = new StreamingTarExtractor(workingDirectory, paths)
    const specs = buildRangeChunks(totalBytes, concurrency, options.chunkSize)
    const entries = await runFrontierDecompressAndExtract({
      finalUrl,
      totalBytes,
      specs,
      concurrency,
      hedgeDelayMs,
      agents,
      timeoutMs,
      decompressor,
      extractor,
      abortController,
    })
    return {
      parallel: true,
      streamed: true,
      bytes: totalBytes,
      entries,
    }
  } catch (error: unknown) {
    abortController.abort()
    decompressor.destroy()
    extractor?.cleanupCreatedFiles()
    throw error
  } finally {
    agents.httpAgent.destroy()
    agents.httpsAgent.destroy()
  }
}

export async function restoreCacheParallel(
  paths: string[],
  primaryKey: string,
  restoreKeys?: string[] | undefined,
  options?: ParallelRangeDownloadOptions,
): Promise<string | undefined> {
  if (!resolveCacheMode('restore').allowed) {
    return undefined
  }
  validateCachePaths(paths)
  const keys = [primaryKey, ...(restoreKeys ?? [])]
  validateCacheKeySet(keys)
  const config = readCacheServiceConfig()
  const compressionMethod = await detectCompressionMethod()
  const version = cacheVersion(paths, { compressionMethod })
  let responseJson: unknown
  try {
    responseJson = await cacheTwirpPost(
      config,
      'GetCacheEntryDownloadURL',
      buildGetCacheEntryDownloadUrlRequest(
        primaryKey,
        restoreKeys ?? [],
        version,
      ),
    )
  } catch (error: unknown) {
    if (isCacheMissResponse(error)) {
      return undefined
    }
    throw error
  }
  const entry = readGetCacheEntryDownloadUrlResponse(responseJson)
  if (!entry.ok || !entry.signedDownloadUrl) {
    return undefined
  }
  try {
    await downloadAndExtractArchiveParallel(entry.signedDownloadUrl, paths, {
      ...options,
      compressionMethod,
    })
    return entry.matchedKey
  } catch (error: unknown) {
    if (!(error instanceof StreamingFallbackError)) {
      throw error
    }
  }
  const archivePath = join(
    createCacheScratchDirectory(),
    cacheArchiveFileName(compressionMethod),
  )
  try {
    await downloadArchiveWithParallelRanges(
      entry.signedDownloadUrl,
      archivePath,
      options,
    )
    await extractCacheArchive(archivePath, compressionMethod, paths)
  } finally {
    removeArchiveQuietly(archivePath)
  }
  return entry.matchedKey
}

function takeFlagValue(
  argv: readonly string[],
  index: number,
  flag: string,
): string {
  const value = argv[index + 1]
  if (value === undefined) {
    throw new Error(`Missing value for ${flag}`)
  }
  return value
}

export function parseRestoreCacheJobs(
  argv: readonly string[],
): RestoreCacheJob[] {
  const jobs: RestoreCacheJob[] = []
  let current: {
    key: string
    paths: string[]
    restoreKeys: string[]
    ensureDir: boolean
    hitFile: string | null
    sigFile: string | null
    readyFile: string | null
    parallelDownload: boolean
  } | null = null

  const flush = (): void => {
    if (current === null) {
      return
    }
    if (current.key.length === 0 || current.paths.length === 0) {
      throw new Error('Each --job requires at least --key and --path')
    }
    jobs.push(current)
    current = null
  }

  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i]!
    if (token === '--job') {
      flush()
      current = {
        key: '',
        paths: [],
        restoreKeys: [],
        ensureDir: false,
        hitFile: null,
        sigFile: null,
        readyFile: null,
        parallelDownload: false,
      }
      continue
    }
    if (current === null) {
      throw new Error(`Unexpected argument before --job: ${token}`)
    }
    switch (token) {
      case '--key': {
        current.key = takeFlagValue(argv, i, token)
        i += 1
        break
      }
      case '--restore-key': {
        current.restoreKeys.push(takeFlagValue(argv, i, token))
        i += 1
        break
      }
      case '--path': {
        current.paths.push(takeFlagValue(argv, i, token))
        i += 1
        break
      }
      case '--ensure-dir': {
        current.ensureDir = true
        break
      }
      case '--parallel-download': {
        current.parallelDownload = true
        break
      }
      case '--hit-file': {
        current.hitFile = takeFlagValue(argv, i, token)
        i += 1
        break
      }
      case '--sig-file': {
        current.sigFile = takeFlagValue(argv, i, token)
        i += 1
        break
      }
      case '--ready-file': {
        current.readyFile = takeFlagValue(argv, i, token)
        i += 1
        break
      }
      default: {
        throw new Error(`Unknown restore-caches flag: ${token}`)
      }
    }
  }
  flush()
  return jobs
}

async function computeDirSignature(dirPath: string): Promise<string> {
  if (!existsSync(dirPath)) {
    return ''
  }
  try {
    const { stdout } = await execFileAsync(
      'sh',
      ['-c', DIR_SIGNATURE_SCRIPT, '_', dirPath],
      { encoding: 'utf8' },
    )
    return stdout.trim()
  } catch {
    return ''
  }
}

function isExactKeyMatch(
  primaryKey: string,
  matchedKey: string | undefined,
): boolean {
  return (
    matchedKey !== undefined &&
    matchedKey.toLowerCase() === primaryKey.toLowerCase()
  )
}

async function finalizeRestoreCacheJob(
  job: RestoreCacheJob,
  exactHit: boolean,
): Promise<void> {
  if (job.ensureDir) {
    for (const targetPath of job.paths) {
      mkdirSync(targetPath, { recursive: true })
    }
  }
  if (job.hitFile !== null) {
    writeFileSync(job.hitFile, `${exactHit ? 'true' : 'false'}\n`, 'utf8')
  }
  // Signal readiness before computing the directory signature so consumers
  // (e.g. serve.mts prefix-cache hydration) start immediately without waiting
  // for `find | sort | sha256sum`; callers wait on this process before reading
  // sigFile.
  if (job.readyFile !== null) {
    writeFileSync(job.readyFile, '', 'utf8')
  }
  if (job.sigFile !== null && job.paths.length > 0) {
    const sig = await computeDirSignature(job.paths[0]!)
    if (sig.length > 0) {
      writeFileSync(job.sigFile, `${sig}\n`, 'utf8')
    }
  }
}

export async function runRestoreCacheJob(
  job: RestoreCacheJob,
  restoreFn?: RestoreCacheFn,
  log: (line: string) => void = line => {
    process.stdout.write(`${line}\n`)
  },
): Promise<RestoreCacheJobResult> {
  const effectiveRestoreFn: RestoreCacheFn =
    restoreFn ?? (job.parallelDownload ? restoreCacheParallel : restoreCache)
  let matchedKey: string | undefined
  const modeSkipReason = cacheModeSkipReason('restore')
  if (modeSkipReason) {
    log(`Cache restore skipped for key '${job.key}' — ${modeSkipReason}.`)
  } else {
    try {
      matchedKey = await effectiveRestoreFn([...job.paths], job.key, [
        ...job.restoreKeys,
      ])
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : String(error)
      log(`⚠️ cache restore skipped for key '${job.key}' — ${msg}`)
    }
  }

  const exactHit = isExactKeyMatch(job.key, matchedKey)
  if (matchedKey !== undefined) {
    log(
      `Cache restored from key: ${matchedKey}${exactHit ? '' : ' (restore-key prefix match)'}`,
    )
  } else if (!modeSkipReason) {
    log(`Cache not found for key: ${job.key}`)
  }

  await finalizeRestoreCacheJob(job, exactHit)
  return { key: job.key, matchedKey, exactHit }
}

export function runRestoreCacheJobs(
  jobs: readonly RestoreCacheJob[],
  restoreFn?: RestoreCacheFn,
  log?: (line: string) => void,
): Promise<RestoreCacheJobResult[]> {
  return Promise.all(jobs.map(job => runRestoreCacheJob(job, restoreFn, log)))
}

if (isMainModule(import.meta.url)) {
  await runMain(async () => {
    if (handleDryRunFlag(SCRIPT_META)) {
      return
    }
    const jobs = parseRestoreCacheJobs(process.argv.slice(2))
    await runRestoreCacheJobs(jobs)
  }, SCRIPT_META)
}
